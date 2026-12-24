/**
 * Replays real Oh My Pi sessions through a context engine and prices every request.
 *
 * The engine is a black box: it receives the messages that existed before each request and
 * whatever it returns is billed. Tokens come from the provider's own usage where it reported
 * them (assistant output) and from a calibrated density elsewhere. Only counts are printed,
 * never session text.
 *
 * It also totals what no context engine can fix (see `habits`). To judge a harness change, compare
 * the days before it with `--since` the day it landed.
 *
 *   node bench/omp-replay.ts [--sessions DIR] [--since YYYY-MM-DD] [--min-requests N] [--fault 0.28] [--per-session]
 */
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import path from "node:path";
import { GenerationalEngine, VirtualContextEngine, type ContextEngine, type RuntimeContextInfo, type VctxMessageLike } from "../src/core/index.ts";
import { describeOmpCall } from "../src/omp-capsule.ts";

// Regression over 1,554 consecutive requests (R2 = 0.988): results bill at 3.96 chars/token and
// all output, hidden reasoning included, stays in the next prompt.
const CHARS_PER_TOKEN = 3.96;
const RESULT_FRAMING = 12;
const IMAGE_TOKENS = 765;
// Two real remote compactions left ~31k of summary and wrote ~5.5k output tokens.
const SUMMARY_TOKENS = 31_000;
const COMPACTION_OUTPUT = 5_500;
const OUTPUT_PRICE = 5; // output / input price ratio
const REFETCH_OUTPUT = 430;
const REFETCH_RESULT = 800;

interface Message extends VctxMessageLike {
  timestamp?: number;
  usage?: { input: number; output: number; cacheRead: number; cacheWrite: number; cost: Record<string, number> };
  model?: string;
}
interface Request {
  /** Messages in history when the request was sent. */
  upto: number;
  inputPrice: number;
  cacheRatio: number;
  /** A miss the engine did not cause: account switch, expiry, thinking change. */
  coldCached?: number;
  billed: number;
}
interface Session { name: string; system: number; messages: Message[]; requests: Request[]; shipped: "v1" | "v2" | "native" }

export interface Projector {
  project(messages: Message[], runtime: RuntimeContextInfo): { messages: readonly VctxMessageLike[]; folded: number };
  record?(message: Message, args: Record<string, unknown>): void;
}

function textChars(content: unknown): { chars: number; images: number } {
  if (typeof content === "string") return { chars: content.length, images: 0 };
  let chars = 0, images = 0;
  if (Array.isArray(content)) for (const block of content as Array<Record<string, unknown>>) {
    if (block.type === "text") chars += String(block.text ?? "").length;
    else if (block.type === "image") images += 1;
    else if (block.type === "toolCall") chars += JSON.stringify(block.arguments ?? {}).length + String(block.name).length;
  }
  return { chars, images };
}

function messageTokens(message: Message): number {
  if (message.role === "assistant" && message.usage) return message.usage.output;
  const { chars, images } = textChars(message.content);
  return chars / CHARS_PER_TOKEN + images * IMAGE_TOKENS + RESULT_FRAMING;
}

function load(file: string, root: string): Session | undefined {
  const messages: Message[] = [];
  const requests: Request[] = [];
  let system: number | undefined, last = 0, reset = false, shipped: Session["shipped"] = "native";
  for (const line of readFileSync(file, "utf8").split("\n")) {
    if (!line) continue;
    let entry: any;
    try { entry = JSON.parse(line); } catch { continue; }
    if (entry.type === "compaction") reset = true;
    else if (entry.type === "custom" && entry.customType === "vctx-checkpoint") { reset = true; shipped = entry.data?.version === 2 ? "v2" : "v1"; }
    else if (entry.type === "custom_message") {
      messages.push({ role: "custom", content: entry.content, timestamp: Date.parse(entry.timestamp) });
    } else if (entry.type === "message") {
      const message = entry.message as Message;
      if (message.role !== "assistant") { messages.push(message); continue; }
      const usage = message.usage!;
      const prompt = usage.input + usage.cacheRead + usage.cacheWrite;
      if (!(prompt > 0)) continue; // aborted before the provider answered
      if ((usage.cost.input ?? 0) + (usage.cost.cacheRead ?? 0) > 0 && message.model?.startsWith("gpt-")) {
        system ??= Math.max(4_000, Math.min(16_000, prompt - messages.reduce((n, m) => n + messageTokens(m), 0)));
        const cacheRatio = 0.05;
        const inputPrice = usage.input ? usage.cost.input! / usage.input : usage.cost.cacheRead! / usage.cacheRead / cacheRatio;
        const cold = last > 0 && !reset && usage.cacheRead < 0.5 * Math.min(last, prompt);
        requests.push({ upto: messages.length, inputPrice, cacheRatio, billed: usage.cost.input! + usage.cost.cacheRead!, ...(cold && { coldCached: usage.cacheRead }) });
        last = prompt;
        reset = false;
      }
      messages.push(message);
    }
  }
  return system === undefined ? undefined : { name: path.relative(root, file), system, messages, requests, shipped };
}

interface Outcome { cost: number; flushes: number; compactions: number; peak: number; promptTokens: number }

function replay(session: Session, window: number, faultRate: number, projector?: Projector): Outcome {
  const out: Outcome = { cost: 0, flushes: 0, compactions: 0, peak: 0, promptTokens: 0 };
  const tokens = session.messages.map(messageTokens);
  const args = new Map<string, Record<string, unknown>>();
  let compactedAt = 0, fed = 0;
  let previous: Array<{ ref: unknown; key?: string; tokens: number }> = [];
  for (const request of session.requests) {
    for (; fed < request.upto; fed++) {
      const message = session.messages[fed]!;
      if (message.role === "assistant") for (const b of message.content as Array<any>) if (b.type === "toolCall") args.set(b.id, b.arguments ?? {});
      if (message.role === "toolResult") projector?.record?.(message, args.get(message.toolCallId!) ?? {});
    }
    const history = session.messages.slice(compactedAt, request.upto);
    const base = session.system + (compactedAt ? SUMMARY_TOKENS : 0);
    const projected = projector?.project(history, {
      contextWindow: window, provider: "openai-codex", systemPromptTokens: base,
      cachePriceRatio: request.cacheRatio, cacheWriteMultiplier: 1, charsPerToken: CHARS_PER_TOKEN, hasModelCost: true,
    });
    const originals = new Map(history.map((m, i) => [m as unknown, tokens[compactedAt + i]!]));
    let sent = (projected?.messages ?? history).map((m) => {
      const known = originals.get(m);
      return known !== undefined ? { ref: m as unknown, tokens: known } : { ref: undefined, key: JSON.stringify(m), tokens: messageTokens({ ...(m as Message), usage: undefined }) };
    });
    let prompt = base + sent.reduce((n, m) => n + m.tokens, 0);
    let same = 0;
    while (same < sent.length && same < previous.length && sent[same]!.ref === previous[same]!.ref && sent[same]!.key === previous[same]!.key) same++;
    let cached = previous.length ? base + previous.slice(0, same).reduce((n, m) => n + m.tokens, 0) : 0;
    if (request.coldCached !== undefined) cached = Math.min(cached, request.coldCached);
    const { inputPrice: price, cacheRatio: c } = request;
    if (projected?.folded) {
      out.flushes++;
      out.cost += projected.folded * faultRate * (prompt * c + REFETCH_OUTPUT * OUTPUT_PRICE + REFETCH_RESULT) * price;
    }
    if (prompt >= window) {
      out.compactions++;
      out.cost += (prompt * c + COMPACTION_OUTPUT * OUTPUT_PRICE) * price;
      compactedAt = request.upto;
      sent = [];
      prompt = session.system + SUMMARY_TOKENS;
      cached = Math.min(cached, session.system);
    }
    out.cost += (cached * c + Math.max(0, prompt - cached)) * price;
    out.peak = Math.max(out.peak, prompt);
    out.promptTokens += prompt;
    // An empty array would read as "no previous request"; keep the system prefix warm.
    previous = sent.length ? sent : [{ ref: undefined, key: "summary", tokens: 0 }];
  }
  return out;
}

function projector(engine: ContextEngine): Projector {
  return {
    record: (m, input) => void engine.recordAndWrapToolResult({ toolCallId: m.toolCallId!, toolName: m.toolName ?? "tool", input, content: m.content as never, isError: m.isError === true }),
    project: (messages, runtime) => {
      const r = engine.projectMessages(messages, runtime);
      return { messages: r.messages, folded: r.foldedInBatch };
    },
  };
}

const configFor = (session: Session, root: string) => ({ sessionId: session.name.replaceAll("/", "_"), storageRoot: root });
const v1 = (session: Session, root: string) => projector(new VirtualContextEngine(configFor(session, root)));
const v2 = (session: Session, root: string) => projector(new GenerationalEngine(configFor(session, root), describeOmpCall));

/** Spend that comes from how OMP is used, not from context size. Rows can overlap: a todo call can also be priority. */
function habits(files: string[]): void {
  let total = 0, priority = 0, priorityCalls = 0, solo = 0, soloCalls = 0, batched = 0, side = 0;
  const purposes = new Map<string, number>();
  for (const file of files) for (const line of readFileSync(file, "utf8").split("\n")) {
    if (!line) continue;
    let entry: any;
    try { entry = JSON.parse(line); } catch { continue; }
    if (entry.type === "model_usage") {
      const cost = entry.usage?.cost?.total ?? 0;
      total += cost; side += cost;
      purposes.set(entry.purpose, (purposes.get(entry.purpose) ?? 0) + cost);
    }
    if (entry.type !== "message" || entry.message.role !== "assistant") continue;
    const { usage, content, model, serviceTier } = entry.message;
    const cost = usage?.cost?.total ?? 0;
    total += cost;
    // OMP meters priority at twice the default tier for GPT models.
    if (serviceTier === "priority" && model?.startsWith("gpt-")) { priority += cost / 2; priorityCalls++; }
    const calls = (content as Array<any>).filter((b) => b.type === "toolCall");
    // The todo text itself is needed either way; the extra round trip is not.
    if (calls.length === 1 && calls[0].name === "todo") { solo += cost - (usage?.cost?.output ?? 0); soloCalls++; }
    else if (calls.some((b) => b.name === "todo" || /\btool\.todo\(/.test(b.arguments?.code ?? ""))) batched++;
  }
  const row = (name: string, cost: number, note: string) => console.log(`${name.padEnd(24)} $${cost.toFixed(2).padStart(7)}  ${(total ? cost / total * 100 : 0).toFixed(1).padStart(5)}%  ${note}`);
  console.log(`\nHabits: ${files.length} transcripts, $${total.toFixed(2)} metered in all\n`);
  row("priority tier premium", priority, `${priorityCalls} calls`);
  row("todo-only round trips", solo, `${soloCalls} of ${soloCalls + batched} todo updates`);
  row("side requests", side, [...purposes].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([name, cost]) => `${name} $${cost.toFixed(2)}`).join(", "));
}

function option(name: string, fallback: string): string {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] ?? fallback : fallback;
}

function main(): void {
  const root = option("sessions", path.join(homedir(), ".omp/agent/sessions"));
  const minRequests = Number(option("min-requests", "20"));
  const fault = Number(option("fault", "0.28"));
  // Session files, and the folders their subagents write to, start with the session's UTC start time.
  const since = option("since", "");
  const files = (readdirSync(root, { recursive: true }) as string[])
    .filter((f) => f.endsWith(".jsonl") && path.basename(f) !== "changes.jsonl" && (/\d{4}-\d\d-\d\d(?=T)/.exec(f)?.[0] ?? "") >= since)
    .map((f) => path.join(root, f));
  habits(files);
  const sessions = files.sort((a, b) => statSync(b).size - statSync(a).size).map((f) => load(f, root)).filter((s) => s !== undefined && s.requests.length >= minRequests) as Session[];
  if (sessions.length === 0) return console.log(`\nNo session here has ${minRequests} metered GPT requests yet, so there is nothing to replay.`);
  const temp = mkdtempSync(path.join(tmpdir(), "vctx-omp-replay-"));
  const WINDOW = 231_500; // OMP's resolved threshold for the 272k model
  const arms: Array<{ name: string; window: number; fault: number; make?: (s: Session, dir: string) => Projector }> = [
    { name: "native @231k", window: WINDOW, fault: 0 },
    { name: "native @100k", window: 100_000, fault: 0 },
    { name: "v1", window: WINDOW, fault: 0.043, make: v1 },
    { name: "v2, 4% refetched", window: WINDOW, fault: 0.043, make: v2 },
    { name: `v2, ${Math.round(fault * 100)}% refetched`, window: WINDOW, fault, make: v2 },
  ];
  try {
    const results = arms.map((arm, i) => sessions.map((s) => replay(s, arm.window, arm.fault, arm.make?.(s, path.join(temp, String(i))))));
    let actual = 0, predicted = 0;
    sessions.forEach((s, i) => {
      const billed = s.requests.reduce((n, r) => n + r.billed, 0);
      // The refetch bill is hypothetical, so score vctx against reality without it.
      const own = s.shipped === "native" ? results[0]![i]!.cost : replay(s, WINDOW, 0, (s.shipped === "v2" ? v2 : v1)(s, path.join(temp, "check"))).cost;
      actual += billed; predicted += own;
      if (process.argv.includes("--per-session")) console.log(`${String(s.requests.length).padStart(4)} req  shipped=${s.shipped.padEnd(6)} billed $${billed.toFixed(2).padStart(6)}  replay $${own.toFixed(2).padStart(6)} (${((own / billed - 1) * 100).toFixed(1)}%)  ${arms.map((a, k) => `${a.name} $${results[k]![i]!.cost.toFixed(2)}`).join(" | ")}`);
    });
    console.log(`\nValidation: ${sessions.length} sessions, billed input-side $${actual.toFixed(2)}, replay of what actually ran $${predicted.toFixed(2)} (${((predicted / actual - 1) * 100).toFixed(1)}%)\n`);
    const baseline = results[0]!.reduce((n, r) => n + r.cost, 0);
    const requests = sessions.reduce((n, s) => n + s.requests.length, 0);
    arms.forEach((arm, k) => {
      const rows = results[k]!, sum = (f: (r: Outcome) => number) => rows.reduce((n, r) => n + f(r), 0), cost = sum((r) => r.cost);
      console.log(`${arm.name.padEnd(24)} $${cost.toFixed(2).padStart(7)}  ${((cost / baseline - 1) * 100).toFixed(1).padStart(6)}%  flushes ${String(sum((r) => r.flushes)).padStart(3)}  compactions ${String(sum((r) => r.compactions)).padStart(2)}  peak ${Math.round(Math.max(...rows.map((r) => r.peak)) / 1000)}k  mean ${Math.round(sum((r) => r.promptTokens) / requests / 1000)}k`);
    });
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
}

main();
