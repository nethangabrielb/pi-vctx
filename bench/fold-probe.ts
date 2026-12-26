/**
 * Asks the model for its next step at real moments from your OMP sessions, once with the full
 * history and once with the history v2 would have sent. Nothing the model proposes is executed:
 * each arm is one bare completion, with no agent loop and no tools attached to anything.
 *
 *   node bench/fold-probe.ts --plan             pick moments, build every request, send nothing
 *   node bench/fold-probe.ts --limit 5          run until 5 moments are complete
 *   node bench/fold-probe.ts --report           print finished pairs for scoring
 *
 * Every arm is saved as it finishes, so rerunning continues where it stopped. It stops on the
 * first 429 or usage-limit error, when the pinned account changes, or when the account's weekly
 * usage has risen by --weekly-budget points (default 3) or its 5-hour usage reaches 80%.
 *
 * Scoring rule, fixed before the first run. A moment is a REFETCH when the folded step goes to get
 * something the archived turns had already shown (by read_ref, by a refs file, or by rereading or
 * rerunning the source) and the full-history step does not. It is BROKEN when the folded step
 * relies on something false or missing, such as a helper that never existed. Otherwise it is OK.
 * v2 adds about one archived result per step, so refetches per step estimate the refetch rate.
 *
 * CHANGED after the 5-moment pilot, to save quota: only the folded arm is sent by default, and the
 * control is the step the session really took with its full history. This favors v2: pilot moment
 * m04 was a refetch under the first rule and is OK under this one (2 of 5 became 1 of 5).
 * --both sends the full-history arm as well. --tag NAME keeps the results of a changed engine apart.
 *
 * READ THE RATE AS AN UPPER BOUND. Every step starts from a history in which nothing was fetched
 * back yet. In a real run content fetched once stays visible, so one need is counted here at every
 * step until it is met. Comparing two tags on the same moments is fair; the rate itself is not.
 */
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { GenerationalEngine } from "../packages/core/index.ts";
import { describeOmpCall } from "../packages/omp-vctx/omp-capsule.ts";

const SESSIONS = path.join(homedir(), ".omp/agent/sessions");
const STATE = path.join(homedir(), ".omp/agent/vctx-probe");
const MODEL = "gpt-6.3-astra";
const MOMENTS = 20;
const MAX_PROMPT = 180_000; // Far enough under the 272k window that no arm can overflow it.
const RUNTIME = { contextWindow: 231_500, provider: "openai-codex", systemPromptTokens: 14_000, cachePriceRatio: 0.05, cacheWriteMultiplier: 1, charsPerToken: 3.96, hasModelCost: true };

interface Moment { id: string; file: string; entryId: string; request: number; promptTokens: number; generations: number }
interface Plan { account?: string; weeklyAtStart?: number; moments: Moment[] }
type Arm = "folded" | "full";

const read = (file: string) => JSON.parse(readFileSync(file, "utf8"));
function save(name: string, value: unknown): void {
  mkdirSync(STATE, { recursive: true, mode: 0o700 });
  const target = path.join(STATE, name), temp = `${target}.${process.pid}.tmp`;
  writeFileSync(temp, `${JSON.stringify(value, null, 1)}\n`, { mode: 0o600 });
  renameSync(temp, target);
}
const argument = process.argv.indexOf("--tag");
const TAG = process.env.PROBE_TAG ?? (argument > 0 ? process.argv[argument + 1] ?? "" : "");
const armFile = (m: Moment, arm: Arm) => `${m.id}-${arm}${TAG && arm === "folded" ? `-${TAG}` : ""}.json`;
const finished = (m: Moment, arm: Arm) => existsSync(path.join(STATE, armFile(m, arm)));
const entriesOf = (file: string): any[] => readFileSync(file, "utf8").split("\n").flatMap((l) => { try { return l ? [JSON.parse(l)] : []; } catch { return []; } });
const billed = (e: any) => (e.type === "message" && e.message.role === "assistant" ? e.message.usage.input + e.message.usage.cacheRead : 0);

function step(message: any) {
  const blocks: any[] = message.content ?? [];
  return {
    text: blocks.filter((b) => b.type === "text").map((b) => b.text).join("\n"),
    calls: blocks.filter((b) => b.type === "toolCall").map((b) => ({ name: b.name, arguments: b.arguments })),
  };
}

function project(messages: any[], id: string): { messages: any[]; generations: number } {
  rmSync(path.join(STATE, "refs", id), { recursive: true, force: true });
  const engine = new GenerationalEngine({ sessionId: id, storageRoot: path.join(STATE, "refs") }, describeOmpCall);
  messages.forEach((m, i) => { if (m.role === "assistant") engine.projectMessages(messages.slice(0, i), RUNTIME); });
  return { messages: engine.projectMessages(messages, RUNTIME).messages as any[], generations: engine.getStats().flushCount };
}

/** Same choices on every run: a fixed seed, one moment per session per round. */
function choose(): Moment[] {
  let seed = 20261224;
  const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32; };
  const pools: Moment[][] = [];
  for (const dir of readdirSync(SESSIONS).sort()) for (const name of readdirSync(path.join(SESSIONS, dir)).sort()) {
    if (!name.endsWith(".jsonl")) continue;
    const file = path.join(SESSIONS, dir, name), entries = entriesOf(file);
    const requests = entries.filter((e) => billed(e) > 0);
    if (requests.length < 40 || requests.some((e) => e.message.model !== MODEL)) continue;
    // Later requests never saw the full history, so there is nothing fair to compare against.
    const cut = entries.findIndex((e) => e.type === "compaction" || e.customType === "vctx-checkpoint");
    const usable = cut < 0 ? entries : entries.slice(0, cut);
    const messages: any[] = [], pool: Moment[] = [];
    const engine = new GenerationalEngine({ sessionId: "choose", storageRoot: mkdtempSync(path.join(tmpdir(), "vctx-choose-")) }, describeOmpCall);
    let request = 0;
    for (const e of usable) {
      if (e.type !== "message") continue;
      if (billed(e) > 0) {
        request++;
        engine.projectMessages(messages, RUNTIME);
        const next = step(e.message), generations = engine.getStats().flushCount;
        if (generations > 0 && billed(e) <= MAX_PROMPT && (next.calls.length > 0 || next.text)) pool.push({ id: "", file, entryId: e.id, request, promptTokens: billed(e), generations });
      }
      messages.push(e.message);
    }
    rmSync(engine.config.storageRoot, { recursive: true, force: true });
    if (pool.length > 0) pools.push(pool);
  }
  for (let i = pools.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [pools[i], pools[j]] = [pools[j]!, pools[i]!]; }
  const chosen: Moment[] = [];
  while (chosen.length < MOMENTS && pools.some((p) => p.length > 0)) for (const pool of pools) {
    if (pool.length > 0 && chosen.length < MOMENTS) chosen.push({ ...pool.splice(Math.floor(random() * pool.length), 1)[0]!, id: `m${String(chosen.length + 1).padStart(2, "0")}` });
  }
  return chosen;
}

/** Rebuilds the request from the log: OMP resolves images, we supply the original prompt and tools. */
async function build(moment: Moment, host: any, readRef: unknown) {
  const entries = entriesOf(moment.file), at = entries.findIndex((e) => e.id === moment.entryId);
  const before = entries.slice(0, at), dir = mkdtempSync(path.join(tmpdir(), "vctx-probe-"));
  try {
    const copy = path.join(dir, path.basename(moment.file));
    writeFileSync(copy, before.map((e) => JSON.stringify(e)).join("\n") + "\n", { mode: 0o600 });
    const session = await host.SessionManager.open(copy, dir, undefined, { suppressBreadcrumb: true });
    const history: any[] = session.buildSessionContext().messages;
    const head = before.findLast((e) => e.customType === "committed-head").data;
    const level = before.findLast((e) => e.type === "thinking_level_change")?.thinkingLevel;
    const tools = head.wire.tools.some((t: any) => t.name === "read_ref") ? head.wire.tools : [...head.wire.tools, readRef];
    const folded = project(history, moment.id);
    return {
      actual: step(entries[at].message), generations: folded.generations,
      reasoning: ["minimal", "low", "medium", "high", "xhigh"].includes(level) ? level : "high",
      contexts: { full: { systemPrompt: head.systemPrompt, tools, messages: host.convertToLlm(history) }, folded: { systemPrompt: head.systemPrompt, tools, messages: host.convertToLlm(folded.messages) } } as Record<Arm, any>,
    };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

class Stop extends Error {}

const say = (line: unknown) => process.stderr.write(`${line}\n`);

/** One HTTP attempt per call. OMP's client retries 429s for minutes, which would hide the limit. */
function guard(inner: typeof fetch) {
  const controller = new AbortController();
  const seen: { requests: number; status?: number; quota: Record<string, string> } = { requests: 0, quota: {} };
  const once = async (input: any, init: any) => {
    if (seen.requests++ > 0) { controller.abort(); throw new Error("probe allows one attempt"); }
    const response = await inner(input, init);
    seen.status = response.status;
    response.headers.forEach((value, key) => { if (/^x-codex-(primary|secondary)-(used-percent|reset-at|window-minutes)$/.test(key)) seen.quota[key.slice(8)] = value; });
    if (response.status !== 200) controller.abort();
    return response;
  };
  return { fetch: once as unknown as typeof fetch, signal: controller.signal, seen };
}

export function checkQuota(plan: Plan, quota: Record<string, string>, budget: number): void {
  const [short, week] = [Number(quota["primary-used-percent"]), Number(quota["secondary-used-percent"])];
  if (Number.isFinite(week)) {
    // Usage below the baseline means the week has reset, so the budget starts over.
    if (plan.weeklyAtStart === undefined || week < plan.weeklyAtStart) { plan.weeklyAtStart = week; save("plan.json", plan); }
    if (week - plan.weeklyAtStart >= budget) throw new Stop(`weekly usage rose from ${plan.weeklyAtStart}% to ${week}%, the budget of ${budget} points`);
  }
  if (short >= 80) throw new Stop(`5-hour usage is at ${short}%`);
}

async function run(host: any, ctx: any, options: { limit: number; budget: number; mode: string; arms: Arm[] }): Promise<void> {
  const { complete } = await import("@oh-my-pi/pi-ai" as string);
  const planFile = path.join(STATE, "plan.json");
  const plan: Plan = existsSync(planFile) ? read(planFile) : { moments: choose() };
  save("plan.json", plan);
  const readRef = plan.moments.flatMap((m) => entriesOf(m.file)).findLast((e) => e.customType === "committed-head" && e.data.wire.tools.some((t: any) => t.name === "read_ref"))!.data.wire.tools.find((t: any) => t.name === "read_ref");
  const model = ctx.modelRegistry.find("openai-codex", MODEL);
  if (!model) throw new Stop(`${MODEL} is not available`);
  const dry = options.mode !== "run";
  const key = dry ? undefined : await ctx.modelRegistry.getApiKeyWithCredentialForProvider("openai-codex", "vctx-fold-probe", { modelId: MODEL });
  if (!dry) {
    if (!key?.apiKey) throw new Stop("no signed-in Codex account is available");
    const account = String(key.credentialId ?? key.credential?.id ?? "unknown");
    if (plan.account !== undefined && plan.account !== account) throw new Stop(`OMP chose account ${account}, but this probe is pinned to ${plan.account}. Rerun when that account is available`);
    plan.account = account;
    save("plan.json", plan);
  }
  // A fake token shaped like the real one lets --plan build the exact wire body offline.
  const fake = `x.${Buffer.from(JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: "none" } })).toString("base64url")}.x`;
  let done = 0;
  for (const moment of plan.moments) {
    if (done >= options.limit) break;
    if (!dry && options.arms.every((arm) => finished(moment, arm))) { done++; continue; }
    const request = await build(moment, host, readRef);
    for (const arm of options.arms) {
      if (!dry && finished(moment, arm)) continue;
      let body = "";
      const guarded = guard(dry
        ? (async (_: any, init: any) => { body = Buffer.from(init.body instanceof Uint8Array ? decompress(init) : String(init.body)).toString(); return options.mode === "fake429" ? new Response('{"error":{"type":"usage_limit_reached"}}', { status: 429 }) : new Response("offline", { status: 400 }); }) as typeof fetch
        : fetch);
      const started = Date.now();
      const message = await complete(model, request.contexts[arm], { apiKey: key?.apiKey ?? fake, reasoning: request.reasoning, preferWebsockets: false, sessionId: `vctx-probe-${moment.id}-${arm}`, fetch: guarded.fetch, signal: guarded.signal })
        .catch((error: unknown) => ({ stopReason: "error", errorMessage: String(error), content: [], usage: {} }));
      const { seen } = guarded;
      if (dry) {
        const wire = body ? JSON.parse(body) : { input: [] }, kinds: Record<string, number> = {};
        for (const item of wire.input) kinds[item.type ?? item.role] = (kinds[item.type ?? item.role] ?? 0) + 1;
        say(`${moment.id} ${arm.padEnd(6)} logged ${Math.round(moment.promptTokens / 1000)}k  gens ${request.generations}  body ${Math.round(body.length / 1024)}KB  unresolved ${(body.match(/blob:sha256/g) ?? []).length}  tier ${wire.service_tier ?? "default"}  effort ${wire.reasoning?.effort}  attempts ${seen.requests}  ${JSON.stringify(kinds)}`);
        if (seen.status === 429) throw new Stop("429 (simulated)");
        continue;
      }
      if (seen.requests === 0) throw new Stop(`request guard was bypassed or the call failed early: ${message.errorMessage}`);
      if (seen.status === 429 || /usage.?limit|rate.?limit|too many requests/i.test(message.errorMessage ?? "")) throw new Stop(`Codex limit reached (HTTP ${seen.status}). Quota: ${JSON.stringify(seen.quota)}`);
      if (message.stopReason === "error" || message.stopReason === "aborted") throw new Stop(`${moment.id} ${arm} failed (HTTP ${seen.status}): ${String(message.errorMessage).slice(0, 300)}`);
      save(armFile(moment, arm), { moment, arm, generations: request.generations, actual: request.actual, step: step(message), usage: message.usage, quota: seen.quota, ms: Date.now() - started });
      say(`${moment.id} ${arm.padEnd(6)} ${message.usage.input + message.usage.cacheRead} prompt, ${message.usage.output} out, ${Math.round((Date.now() - started) / 1000)}s, 5h ${seen.quota["primary-used-percent"] ?? "?"}%, week ${seen.quota["secondary-used-percent"] ?? "?"}%`);
      checkQuota(plan, seen.quota, options.budget);
    }
    done++;
  }
  say(`${dry ? "Planned" : "Complete"}: ${done} of ${plan.moments.length} moments`);
}

function decompress(init: any): Uint8Array {
  const encoding = new Headers(init.headers).get("content-encoding");
  return encoding === "zstd" ? (globalThis as any).Bun.zstdDecompressSync(init.body) : encoding === "gzip" ? (globalThis as any).Bun.gunzipSync(init.body) : init.body;
}

/**
 * Loaded by OMP as an extension, only for its login and model client. OMP runs in RPC mode and is
 * never sent a prompt, so no agent turn can start. The hook must return at once: OMP gives up on
 * it after 30s and carries on.
 */
export default function (pi: any): void {
  const work = async (ctx: any) => {
    let code = 0;
    try {
      await run(pi.pi, ctx, { limit: Number(process.env.PROBE_LIMIT), budget: Number(process.env.PROBE_BUDGET), mode: process.env.PROBE_MODE!, arms: process.env.PROBE_BOTH ? ["folded", "full"] : ["folded"] });
    } catch (error) {
      code = error instanceof Stop ? 3 : 1;
      say(error instanceof Stop ? `Stopped: ${error.message}. Finished arms are saved; rerun to continue.` : (error as Error).stack);
    }
    process.exit(code);
  };
  pi.on("session_start", (_event: unknown, ctx: any) => void work(ctx));
  // Second lock: if a turn ever did start, end the process before it reaches the model.
  pi.on("before_agent_start", () => process.exit(4));
}

function main(): void {
  const args = process.argv.slice(2);
  const value = (name: string, fallback: string) => (args.includes(name) ? args[args.indexOf(name) + 1] ?? fallback : fallback);
  if (args.includes("--report")) {
    for (const m of (read(path.join(STATE, "plan.json")) as Plan).moments) if (finished(m, "folded")) {
      const folded = read(path.join(STATE, armFile(m, "folded"))), full = finished(m, "full") ? read(path.join(STATE, armFile(m, "full"))) : undefined;
      console.log(`\n##### ${m.id} request ${m.request}`);
      for (const [name, s] of [["ACTUAL", folded.actual], ["FULL", full?.step], ["FOLDED", folded.step]] as const) if (s) console.log(`--- ${name}\n${s.text}${s.calls.map((c: any) => `\n[${c.name}] ${c.arguments.title ?? ""}\n${c.arguments.code ?? JSON.stringify(c.arguments)}`).join("")}`);
    }
    return;
  }
  const mode = args.includes("--plan") ? "plan" : args.includes("--simulate-429") ? "fake429" : "run";
  const cwd = mkdtempSync(path.join(tmpdir(), "vctx-probe-cwd-"));
  const self = path.join(import.meta.dirname, "fold-probe.ts");
  const child = spawn("omp", ["--mode", "rpc", "--no-session", "--no-extensions", "-e", self, "--no-skills", "--no-rules", "--no-context-files", "--no-title", "--no-lsp", "--tools", "read", "--model", `openai-codex/${MODEL}`], {
    // An open stdin keeps RPC mode waiting. Its stdout carries protocol frames, so progress uses stderr.
    cwd, stdio: ["pipe", "ignore", "inherit"],
    env: { ...process.env, PROBE_MODE: mode, PROBE_TAG: TAG, PROBE_BOTH: args.includes("--both") ? "1" : "", PROBE_LIMIT: value("--limit", String(MOMENTS)), PROBE_BUDGET: value("--weekly-budget", "3") },
  });
  child.on("exit", (code) => {
    rmSync(cwd, { recursive: true, force: true });
    process.exitCode = code ?? 1;
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
