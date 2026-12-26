import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import {
  DEFAULT_ENGINE_SETTINGS,
  OwnCacheMeter,
  VirtualContextEngine,
  estimateMessagesTokens,
  type VctxMessageLike,
} from "../packages/core/index.ts";

interface ReplayMessage extends VctxMessageLike {
  role: "user" | "assistant" | "toolResult";
  content: Array<{ type: "text"; text: string }>;
  toolCallId?: string;
  toolName?: string;
  isError?: boolean;
  inputArgs?: Record<string, unknown>;
}

interface ReplayTrace {
  id: string;
  source: "synthetic" | "session";
  assistantTurns: number;
  peakRawTokens: number;
  messages: ReplayMessage[];
  /** Optional map of turnIndex (1-indexed assistant turn) -> refId to simulate a page fault. */
  simulatedFaults?: Record<number, string>;
}

interface PricingModel {
  name: string;
  cacheReadRatio: number;
  cacheWriteMultiplier: number;
}

const PRICING_MODELS: readonly PricingModel[] = [
  { name: "deepseek_c002_w100", cacheReadRatio: 0.02, cacheWriteMultiplier: 1.0 },
  { name: "deepseek_c01_w100", cacheReadRatio: 0.1, cacheWriteMultiplier: 1.0 },
  { name: "anthropic_c01_w125", cacheReadRatio: 0.1, cacheWriteMultiplier: 1.25 },
];

interface ArmResult {
  arm: "vanilla" | "naive-rolling" | "pi-vctx";
  turns: number;
  totalRawPromptTokens: number;
  warmCacheHitRate: number;
  overallCacheHitRate: number;
  flushes: number;
  foldedCount: number;
  faults: number;
  pinnedCount: number;
  effectiveTokens: Record<string, number>;
}

interface TraceComparison {
  traceId: string;
  source: "synthetic" | "session";
  assistantTurns: number;
  peakRawTokens: number;
  arms: Record<ArmResult["arm"], ArmResult>;
}

function makePayload(seed: string, chars: number): string {
  const line = `// ${seed}: payload segment for deterministic cache-economics replay\n`;
  const repeats = Math.max(1, Math.ceil(chars / line.length));
  return line.repeat(repeats).slice(0, chars);
}

function buildSyntheticTraces(): ReplayTrace[] {
  const traces: ReplayTrace[] = [];

  // 1. Long-horizon codebase audit: 36 turns, 20 large reads (~8-14KB each) + simulated fault on obs_001.
  {
    const messages: ReplayMessage[] = [
      { role: "user", content: [{ type: "text", text: "Audit all 20 modules and fix architectural defects." }] },
    ];
    for (let t = 1; t <= 36; t++) {
      messages.push({
        role: "assistant",
        content: [{ type: "text", text: `Turn ${t}: inspecting next module and cross-referencing findings.` }],
      });
      if (t <= 22) {
        const fileName = t === 1 ? "src/auth.ts" : `src/modules/module_${String(t).padStart(2, "0")}.ts`;
        const sizeChars = t % 3 === 0 ? 48_000 : 32_000; // 8k-12k tokens each
        messages.push({
          role: "toolResult",
          toolCallId: `tc_lh_${t}`,
          toolName: "read",
          inputArgs: { path: fileName },
          content: [{ type: "text", text: makePayload(fileName, sizeChars) }],
          isError: false,
        });
      } else if (t === 26) {
        // Re-read src/auth.ts (triggers fault pinning in pi-vctx!)
        messages.push({
          role: "toolResult",
          toolCallId: `tc_lh_${t}`,
          toolName: "read",
          inputArgs: { path: "src/auth.ts" },
          content: [{ type: "text", text: makePayload("src/auth.ts", 32_000) }],
          isError: false,
        });
      } else {
        messages.push({
          role: "toolResult",
          toolCallId: `tc_lh_${t}`,
          toolName: "grep",
          inputArgs: { pattern: `symbol_${t}` },
          content: [{ type: "text", text: makePayload(`grep_${t}`, 2_400) }],
          isError: false,
        });
      }
    }
    traces.push({
      id: "synthetic:long-horizon-audit-36t",
      source: "synthetic",
      assistantTurns: 36,
      peakRawTokens: estimateMessagesTokens(messages),
      messages,
    });
  }

  // 2. Short-horizon bug fix: 10 turns, ~16k total tokens (must NEVER prematurely flush!).
  {
    const messages: ReplayMessage[] = [
      { role: "user", content: [{ type: "text", text: "Fix off-by-one error in pagination helper." }] },
    ];
    for (let t = 1; t <= 10; t++) {
      messages.push({
        role: "assistant",
        content: [{ type: "text", text: `Turn ${t}: checking pagination code and test output.` }],
      });
      messages.push({
        role: "toolResult",
        toolCallId: `tc_sh_${t}`,
        toolName: t % 2 === 0 ? "bash" : "read",
        inputArgs: t % 2 === 0 ? { command: "npm test" } : { path: `src/page_${t}.ts` },
        content: [{ type: "text", text: makePayload(`short_${t}`, 6_000) }],
        isError: false,
      });
    }
    traces.push({
      id: "synthetic:short-horizon-fix-10t",
      source: "synthetic",
      assistantTurns: 10,
      peakRawTokens: estimateMessagesTokens(messages),
      messages,
    });
  }

  // 3. Error-heavy debugging loop: 28 turns mixing large failing stack traces (isError=true) and file reads.
  {
    const messages: ReplayMessage[] = [
      { role: "user", content: [{ type: "text", text: "Debug flaky integration suite until green." }] },
    ];
    for (let t = 1; t <= 28; t++) {
      messages.push({
        role: "assistant",
        content: [{ type: "text", text: `Turn ${t}: analyzing failure trace and inspecting related files.` }],
      });
      const isErr = t % 4 === 0;
      messages.push({
        role: "toolResult",
        toolCallId: `tc_err_${t}`,
        toolName: isErr ? "bash" : "read",
        inputArgs: isErr ? { command: `npm test -- case_${t}` } : { path: `src/svc_${t}.ts` },
        content: [{ type: "text", text: makePayload(isErr ? `ERROR_TRACE_${t}` : `svc_${t}`, 24_000) }],
        isError: isErr,
      });
    }
    traces.push({
      id: "synthetic:error-heavy-debug-28t",
      source: "synthetic",
      assistantTurns: 28,
      peakRawTokens: estimateMessagesTokens(messages),
      messages,
    });
  }

  return traces;
}

function collectJsonlFiles(dir: string, out: string[] = []): string[] {
  let entries: string[];
  try {
    entries = readdirSync(dir);
  } catch {
    return out;
  }
  for (const name of entries) {
    const full = path.join(dir, name);
    try {
      const st = statSync(full);
      if (st.isDirectory()) {
        collectJsonlFiles(full, out);
      } else if (name.endsWith(".jsonl")) {
        out.push(full);
      }
    } catch {
      // skip unreadable entries
    }
  }
  return out;
}

/**
 * Parses a real Pi session JSONL into an anonymized structural ReplayTrace
 * (preserving exact byte lengths, roles, tool names, error flags, and file-key structure
 * without retaining or printing any raw user/session text).
 */
function loadAnonymizedSessionTrace(filePath: string, index: number): ReplayTrace | undefined {
  let raw: string;
  try {
    raw = readFileSync(filePath, "utf8");
  } catch {
    return undefined;
  }

  const lines = raw.split("\n").filter((l) => l.trim().length > 0);
  const byId = new Map<string, Record<string, unknown>>();
  let leafId: string | undefined;

  for (const line of lines) {
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }
    if (parsed.type === "session") continue;
    if (typeof parsed.id === "string") {
      byId.set(parsed.id, parsed);
      leafId = parsed.id;
    }
  }

  if (!leafId) return undefined;

  // Walk active leaf back to root.
  const branch: Record<string, unknown>[] = [];
  let cursor: string | null | undefined = leafId;
  const visited = new Set<string>();
  while (cursor && !visited.has(cursor)) {
    visited.add(cursor);
    const entry = byId.get(cursor);
    if (!entry) break;
    branch.push(entry);
    cursor = typeof entry.parentId === "string" ? entry.parentId : null;
  }
  branch.reverse();

  // Extract tool call inputs by toolCallId (only anonymized artifact key shape, never raw secrets).
  const toolCallArgShape = new Map<string, Record<string, unknown>>();
  const anonFileMap = new Map<string, string>();
  let anonFileSeq = 0;

  const getAnonPath = (rawPath: string): string => {
    let mapped = anonFileMap.get(rawPath);
    if (!mapped) {
      anonFileSeq += 1;
      mapped = `repo/file_${String(anonFileSeq).padStart(3, "0")}.ts`;
      anonFileMap.set(rawPath, mapped);
    }
    return mapped;
  };

  const messages: ReplayMessage[] = [];
  let assistantTurns = 0;
  let msgSeq = 0;

  for (const entry of branch) {
    if (entry.type !== "message" || !entry.message || typeof entry.message !== "object") {
      continue;
    }
    const msg = entry.message as Record<string, unknown>;
    const role = msg.role;
    if (role !== "user" && role !== "assistant" && role !== "toolResult") {
      continue;
    }

    msgSeq += 1;
    let charLen = 0;

    if (typeof msg.content === "string") {
      charLen = msg.content.length;
    } else if (Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (!block || typeof block !== "object") continue;
        const b = block as Record<string, unknown>;
        if (b.type === "text" && typeof b.text === "string") {
          charLen += b.text.length;
        } else if (b.type === "thinking" && typeof b.thinking === "string") {
          charLen += b.thinking.length;
        } else if (b.type === "toolCall") {
          const callId = typeof b.id === "string" ? b.id : "";
          const args = b.arguments && typeof b.arguments === "object" ? (b.arguments as Record<string, unknown>) : {};
          charLen += (typeof b.name === "string" ? b.name.length : 0) + JSON.stringify(args).length;
          if (callId) {
            const p =
              typeof args.path === "string"
                ? args.path
                : typeof args.file_path === "string"
                  ? args.file_path
                  : undefined;
            toolCallArgShape.set(callId, p ? { path: getAnonPath(p) } : { command: `anon_cmd_${callId}` });
          }
        }
      }
    }

    const syntheticText = makePayload(`s${index}_m${msgSeq}`, Math.max(8, charLen));

    if (role === "assistant") {
      assistantTurns += 1;
      messages.push({ role: "assistant", content: [{ type: "text", text: syntheticText }] });
    } else if (role === "user") {
      messages.push({ role: "user", content: [{ type: "text", text: syntheticText }] });
    } else {
      const toolCallId = typeof msg.toolCallId === "string" ? msg.toolCallId : `tc_${msgSeq}`;
      const toolName = typeof msg.toolName === "string" ? msg.toolName : "tool";
      const isError = msg.isError === true;
      messages.push({
        role: "toolResult",
        toolCallId,
        toolName,
        isError,
        inputArgs: toolCallArgShape.get(toolCallId) ?? {},
        content: [{ type: "text", text: syntheticText }],
      });
    }
  }

  if (assistantTurns === 0 || messages.length === 0) {
    return undefined;
  }

  return {
    id: `session:${String(index).padStart(2, "0")}_${assistantTurns}t`,
    source: "session",
    assistantTurns,
    peakRawTokens: estimateMessagesTokens(messages),
    messages,
  };
}

function replayArm(
  trace: ReplayTrace,
  arm: ArmResult["arm"],
  storageRoot: string,
  cachePriceRatio: number,
): ArmResult {
  const meter = new OwnCacheMeter({ maxHistory: 4 });
  const effectiveTokens: Record<string, number> = {};
  for (const model of PRICING_MODELS) {
    effectiveTokens[model.name] = 0;
  }

  let engine: VirtualContextEngine | undefined;
  if (arm === "pi-vctx") {
    engine = new VirtualContextEngine({
      sessionId: `${trace.id}-${arm}`,
      storageRoot,
      ...DEFAULT_ENGINE_SETTINGS,
      cachePriceRatio,
    });
  } else if (arm === "naive-rolling") {
    // Classic rolling observation masking: fold every cold tool result immediately once outside hot window.
    engine = new VirtualContextEngine({
      sessionId: `${trace.id}-${arm}`,
      storageRoot,
      ...DEFAULT_ENGINE_SETTINGS,
      minBatchTokens: 1,
      cachePriceRatio: 0.999,
      estimatedRemainingTurns: 1_000,
    });
  }

  const systemPrompt = "System prompt for deterministic benchmark replay. ".repeat(35);
  const runningHistory: ReplayMessage[] = [];
  let turnIndex = 0;

  for (const msg of trace.messages) {
    if (msg.role === "assistant") {
      // Every assistant response corresponds to one LLM provider call sent with runningHistory.
      turnIndex += 1;
      let outboundMessages: ReplayMessage[] = runningHistory;
      let didFlush = false;

      if (engine && runningHistory.length > 0) {
        const projected = engine.projectMessages(runningHistory, {
          contextWindow: 200_000,
          provider: "commandcode",
          systemPromptTokens: Math.ceil(systemPrompt.length / 4),
        });
        outboundMessages = projected.messages;
        didFlush = projected.didFlush;
      }

      const payload = {
        model: "deepseek/deepseek-v4.1-flash",
        system: systemPrompt,
        messages: outboundMessages.map((m) => ({
          role: m.role,
          toolCallId: m.toolCallId,
          content: m.content,
        })),
      };

      const stats = engine?.getStats();
      const rec = meter.recordRequest(payload, {
        didFlush,
        flushCount: stats?.flushCount ?? 0,
        faultCount: stats?.faultCount ?? 0,
        pinnedCount: stats?.pinnedCount ?? 0,
        foldedCount: stats?.foldedCount ?? 0,
      });

      const uncached = Math.max(0, rec.promptTokens - rec.cacheHitTokens);
      for (const pricing of PRICING_MODELS) {
        effectiveTokens[pricing.name] =
          (effectiveTokens[pricing.name] ?? 0) +
          uncached * pricing.cacheWriteMultiplier +
          rec.cacheHitTokens * pricing.cacheReadRatio;
      }
    }

    if (msg.role === "toolResult" && engine && msg.toolCallId) {
      engine.recordAndWrapToolResult({
        toolCallId: msg.toolCallId,
        toolName: msg.toolName ?? "tool",
        input: msg.inputArgs ?? {},
        content: msg.content,
        isError: msg.isError === true,
      });
    }

    runningHistory.push(msg);
  }

  const mStats = meter.getStats();
  const eStats = engine?.getStats();

  return {
    arm,
    turns: mStats.turns,
    totalRawPromptTokens: mStats.cumulativePromptTokens,
    warmCacheHitRate: mStats.warmCumulativeHitRate,
    overallCacheHitRate: mStats.cumulativeHitRate,
    flushes: eStats?.flushCount ?? 0,
    foldedCount: eStats?.foldedCount ?? 0,
    faults: eStats?.faultCount ?? 0,
    pinnedCount: eStats?.pinnedCount ?? 0,
    effectiveTokens,
  };
}

function pct(ratio: number): string {
  return `${(ratio * 100).toFixed(1)}%`;
}

function deltaPct(candidate: number, baseline: number): string {
  if (baseline <= 0) return "0.0%";
  const d = ((candidate - baseline) / baseline) * 100;
  return `${d >= 0 ? "+" : ""}${d.toFixed(1)}%`;
}

function parseCliArgs(argv: string[]): {
  sessionsDir?: string;
  limit: number;
  minTurns: number;
  minTokens: number;
  includeSynthetic: boolean;
  cacheRatio: number;
} {
  let sessionsDir: string | undefined;
  let limit = 10;
  let minTurns = 15;
  let minTokens = 40_000;
  let includeSynthetic = true;
  let cacheRatio = DEFAULT_ENGINE_SETTINGS.cachePriceRatio;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--sessions" && argv[i + 1]) {
      sessionsDir = argv[++i];
    } else if (arg === "--limit" && argv[i + 1]) {
      limit = Number(argv[++i]) || limit;
    } else if (arg === "--min-turns" && argv[i + 1]) {
      minTurns = Number(argv[++i]) || minTurns;
    } else if (arg === "--min-tokens" && argv[i + 1]) {
      minTokens = Number(argv[++i]) || minTokens;
    } else if (arg === "--cache-ratio" && argv[i + 1]) {
      cacheRatio = Number(argv[++i]) || cacheRatio;
    } else if (arg === "--no-synthetic") {
      includeSynthetic = false;
    }
  }

  return { sessionsDir, limit, minTurns, minTokens, includeSynthetic, cacheRatio };
}

function main(): void {
  const args = parseCliArgs(process.argv.slice(2));
  const traces: ReplayTrace[] = [];

  if (args.includeSynthetic) {
    traces.push(...buildSyntheticTraces());
  }

  if (args.sessionsDir) {
    const files = collectJsonlFiles(args.sessionsDir)
      .map((file) => {
        try {
          const st = statSync(file);
          return { file, size: st.size };
        } catch {
          return { file, size: 0 };
        }
      })
      .filter((item) => item.size >= 120_000 && item.size <= 8_000_000)
      .sort((a, b) => b.size - a.size)
      .slice(0, args.limit * 4);

    const loaded: ReplayTrace[] = [];
    let idx = 1;
    for (const { file } of files) {
      const trace = loadAnonymizedSessionTrace(file, idx);
      if (trace && trace.assistantTurns >= args.minTurns && trace.peakRawTokens >= args.minTokens) {
        loaded.push(trace);
        idx += 1;
        if (loaded.length >= args.limit) break;
      }
    }
    loaded.sort((a, b) => b.peakRawTokens - a.peakRawTokens);
    traces.push(...loaded.slice(0, args.limit));
  }

  const tempRoot = mkdtempSync(path.join(tmpdir(), "pi-vctx-tier1-"));
  const results: TraceComparison[] = [];

  try {
    for (const trace of traces) {
      const vanilla = replayArm(trace, "vanilla", tempRoot, args.cacheRatio);
      const rolling = replayArm(trace, "naive-rolling", tempRoot, args.cacheRatio);
      const vctx = replayArm(trace, "pi-vctx", tempRoot, args.cacheRatio);
      results.push({
        traceId: trace.id,
        source: trace.source,
        assistantTurns: trace.assistantTurns,
        peakRawTokens: trace.peakRawTokens,
        arms: {
          vanilla,
          "naive-rolling": rolling,
          "pi-vctx": vctx,
        },
      });
    }
  } finally {
    rmSync(tempRoot, { recursive: true, force: true });
  }

  console.log("\n=== Tier 1 Offline Replay Benchmark (Own-Cache LCP Economics) ===\n");
  for (const row of results) {
    const v = row.arms.vanilla;
    const r = row.arms["naive-rolling"];
    const p = row.arms["pi-vctx"];
    const vDS = v.effectiveTokens.deepseek_c01_w100 ?? 0;
    const rDS = r.effectiveTokens.deepseek_c01_w100 ?? 0;
    const pDS = p.effectiveTokens.deepseek_c01_w100 ?? 0;
    const vAn = v.effectiveTokens.anthropic_c01_w125 ?? 0;
    const rAn = r.effectiveTokens.anthropic_c01_w125 ?? 0;
    const pAn = p.effectiveTokens.anthropic_c01_w125 ?? 0;

    console.log(`Trace: ${row.traceId} (turns=${row.assistantTurns}, peakRaw=${row.peakRawTokens.toLocaleString()} tok)`);
    console.log(
      `  vanilla       | raw=${v.totalRawPromptTokens.toLocaleString().padStart(10)} | warmHit=${pct(v.warmCacheHitRate).padStart(6)} | flushes= 0 | billed(c=0.1,w=1.0)=${Math.round(vDS).toLocaleString().padStart(9)} | billed(c=0.1,w=1.25)=${Math.round(vAn).toLocaleString().padStart(9)}`,
    );
    console.log(
      `  naive-rolling | raw=${r.totalRawPromptTokens.toLocaleString().padStart(10)} | warmHit=${pct(r.warmCacheHitRate).padStart(6)} | flushes=${String(r.flushes).padStart(2)} | billed(c=0.1,w=1.0)=${Math.round(rDS).toLocaleString().padStart(9)} (${deltaPct(rDS, vDS).padStart(6)}) | billed(c=0.1,w=1.25)=${Math.round(rAn).toLocaleString().padStart(9)} (${deltaPct(rAn, vAn).padStart(6)})`,
    );
    console.log(
      `  pi-vctx       | raw=${p.totalRawPromptTokens.toLocaleString().padStart(10)} | warmHit=${pct(p.warmCacheHitRate).padStart(6)} | flushes=${String(p.flushes).padStart(2)} | billed(c=0.1,w=1.0)=${Math.round(pDS).toLocaleString().padStart(9)} (${deltaPct(pDS, vDS).padStart(6)}) | billed(c=0.1,w=1.25)=${Math.round(pAn).toLocaleString().padStart(9)} (${deltaPct(pAn, vAn).padStart(6)}) | folded=${p.foldedCount} faults=${p.faults} pins=${p.pinnedCount}`,
    );
    console.log("");
  }

  // Aggregate summary across all replayed traces
  const sum = (arm: ArmResult["arm"], key: string) =>
    results.reduce((acc, row) => acc + (row.arms[arm].effectiveTokens[key] ?? 0), 0);

  const vTotal02 = sum("vanilla", "deepseek_c002_w100");
  const rTotal02 = sum("naive-rolling", "deepseek_c002_w100");
  const pTotal02 = sum("pi-vctx", "deepseek_c002_w100");
  const vTotalDS = sum("vanilla", "deepseek_c01_w100");
  const rTotalDS = sum("naive-rolling", "deepseek_c01_w100");
  const pTotalDS = sum("pi-vctx", "deepseek_c01_w100");
  const vTotalAn = sum("vanilla", "anthropic_c01_w125");
  const rTotalAn = sum("naive-rolling", "anthropic_c01_w125");
  const pTotalAn = sum("pi-vctx", "anthropic_c01_w125");

  console.log(`=== Aggregate Across All Traces (engine gate c=${args.cacheRatio}) ===`);
  console.log(
    `  DeepSeek 50x (c=0.02, w=1.00):    vanilla=${Math.round(vTotal02).toLocaleString()} | naive-rolling=${Math.round(rTotal02).toLocaleString()} (${deltaPct(rTotal02, vTotal02)}) | pi-vctx=${Math.round(pTotal02).toLocaleString()} (${deltaPct(pTotal02, vTotal02)} vs vanilla, ${deltaPct(pTotal02, rTotal02)} vs rolling)`,
  );
  console.log(
    `  Standard 10x (c=0.10, w=1.00):    vanilla=${Math.round(vTotalDS).toLocaleString()} | naive-rolling=${Math.round(rTotalDS).toLocaleString()} (${deltaPct(rTotalDS, vTotalDS)}) | pi-vctx=${Math.round(pTotalDS).toLocaleString()} (${deltaPct(pTotalDS, vTotalDS)} vs vanilla, ${deltaPct(pTotalDS, rTotalDS)} vs rolling)`,
  );
  console.log(
    `  Anthropic 10x (c=0.10, w=1.25):   vanilla=${Math.round(vTotalAn).toLocaleString()} | naive-rolling=${Math.round(rTotalAn).toLocaleString()} (${deltaPct(rTotalAn, vTotalAn)}) | pi-vctx=${Math.round(pTotalAn).toLocaleString()} (${deltaPct(pTotalAn, vTotalAn)} vs vanilla, ${deltaPct(pTotalAn, rTotalAn)} vs rolling)`,
  );

  const outDir = path.resolve(import.meta.dirname, "results");
  mkdirSync(outDir, { recursive: true });
  const outPath = path.join(outDir, "tier1-report.json");
  writeFileSync(outPath, `${JSON.stringify({ generatedAt: new Date().toISOString(), results }, null, 2)}\n`, "utf8");
  console.log(`\nSaved JSON report to ${outPath}`);
}

main();
