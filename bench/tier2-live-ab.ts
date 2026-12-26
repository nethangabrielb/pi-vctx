import { spawn, spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { BENCHMARK_TASKS, type BenchmarkTask } from "./fixtures.ts";

type ArmName = "vanilla" | "pi-vctx" | "naive-rolling";

interface TurnUsage {
  turn: number;
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  totalTokens: number;
  costTotal: number;
  durationMs: number;
}

interface MeterSummary {
  turns: number;
  warmCumulativeHitRate: number;
  cumulativeHitRate: number;
  flushCount: number;
  faultCount: number;
  pinnedCount: number;
  foldedCount: number;
}

interface LiveRunResult {
  taskId: string;
  arm: ArmName;
  runIndex: number;
  runNonce: string;
  contextBudget?: number;
  passed: boolean;
  exitCode: number | null;
  timedOut: boolean;
  wallClockMs: number;
  assistantTurns: number;
  toolCalls: number;
  readRefCalls: number;
  compactions: number;
  compactionsAborted: number;
  compactionDurationMs: number;
  compactionCostUsd: number;
  hsaWrapsObserved: number;
  providerInputTokens: number;
  providerOutputTokens: number;
  providerCacheReadTokens: number;
  providerCacheWriteTokens: number;
  providerTotalTokens: number;
  providerWarmCacheHitRate: number;
  providerCostUsd: number;
  medianTurnMs: number;
  p95TurnMs: number;
  meter?: MeterSummary;
  stderrSnippet?: string;
}

const PI_EXTENSION_PATH = path.resolve(import.meta.dirname, "../packages/pi-vctx/index.ts");

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return sorted[idx] ?? 0;
}

function readLatestVctxMetrics(workDir: string): MeterSummary | undefined {
  const vctxRoot = path.join(workDir, ".pi", "vctx");
  if (!existsSync(vctxRoot)) return undefined;

  const sessionDirs = readdirSync(vctxRoot);
  for (const dir of sessionDirs) {
    const metricsFile = path.join(vctxRoot, dir, "metrics.jsonl");
    if (!existsSync(metricsFile)) continue;
    const raw = readFileSync(metricsFile, "utf8").trim();
    if (!raw) continue;
    const lines = raw.split("\n");
    let warmPrompt = 0;
    let warmHit = 0;
    let last: Record<string, unknown> | undefined;
    for (const line of lines) {
      try {
        const parsed = JSON.parse(line) as Record<string, unknown>;
        if (parsed.source !== "provider") continue;
        last = parsed;
        if (parsed.isFirstTurn === false) {
          warmPrompt += Number(parsed.promptTokens ?? 0);
          warmHit += Number(parsed.cacheHitTokens ?? 0);
        }
      } catch {
        // ignore malformed line
      }
    }
    if (!last) continue;
    return {
      turns: Number(last.turn ?? lines.length),
      warmCumulativeHitRate: warmPrompt > 0 ? warmHit / warmPrompt : 0,
      cumulativeHitRate: Number(last.cumulativeHitRate ?? 0),
      flushCount: Number(last.flushCount ?? 0),
      faultCount: Number(last.faultCount ?? 0),
      pinnedCount: Number(last.pinnedCount ?? 0),
      foldedCount: Number(last.foldedCount ?? 0),
    };
  }
  return undefined;
}

async function runSingleArm(
  task: BenchmarkTask,
  arm: ArmName,
  runIndex: number,
  provider: string,
  model: string,
  thinking: string,
  timeoutMs: number,
  contextBudgetOverride?: number,
  keepRecentOverride?: number,
  modelContextWindow = 1_000_000,
): Promise<LiveRunResult> {
  const workDir = mkdtempSync(path.join(tmpdir(), `pi-vctx-live-${task.id}-${arm}-`));
  const sessionDir = path.join(workDir, ".bench-sessions");
  mkdirSync(sessionDir, { recursive: true });
  task.setup(workDir);

  const effectiveBudget = contextBudgetOverride ?? task.defaultContextBudget;
  if (effectiveBudget !== undefined && effectiveBudget > 0 && effectiveBudget < modelContextWindow) {
    const reserveTokens = Math.max(16_384, modelContextWindow - effectiveBudget);
    const keepRecentTokens = keepRecentOverride ?? task.defaultKeepRecentTokens ?? 15_000;
    const piDir = path.join(workDir, ".pi");
    mkdirSync(piDir, { recursive: true });
    writeFileSync(
      path.join(piDir, "settings.json"),
      JSON.stringify(
        {
          compaction: {
            enabled: true,
            reserveTokens,
            keepRecentTokens,
          },
        },
        null,
        2,
      ),
      "utf8",
    );
  }

  const runNonce = randomUUID().slice(0, 12);
  const prompt = task.buildPrompt(runNonce);

  const args: string[] = [
    "--provider",
    provider,
    "--model",
    model,
    "--thinking",
    thinking,
    "--mode",
    "json",
    "--approve",
    "--session-dir",
    sessionDir,
    "--no-context-files",
    "--no-skills",
    "--no-prompt-templates",
    "--no-themes",
    "--no-mcp",
  ];

  const env: NodeJS.ProcessEnv = { ...process.env };
  if (arm === "vanilla") {
    args.push("--tools", "read,grep,find,ls,edit,write,bash");
  } else {
    args.push("--tools", "read,grep,find,ls,edit,write,bash,read_ref");
    args.push("-e", PI_EXTENSION_PATH);
    env.VCTX_STORAGE_ROOT = path.join(workDir, ".pi", "vctx");
    const overrides = arm === "naive-rolling" ? task.naiveRollingEnv : task.vctxEnv;
    for (const [k, v] of Object.entries(overrides)) {
      env[k] = v;
    }
  }
  args.push("--", prompt);

  const startedAt = Date.now();
  const turns: TurnUsage[] = [];
  let toolCalls = 0;
  let readRefCalls = 0;
  let compactions = 0;
  let compactionsAborted = 0;
  let compactionStartTs: number | undefined;
  let compactionDurationMs = 0;
  let compactionCostUsd = 0;
  let hsaWrapsObserved = 0;
  let timedOut = false;
  let stderrChunks = "";

  const exitCode = await new Promise<number | null>((resolve) => {
    const child = spawn("pi", args, {
      cwd: workDir,
      env,
      stdio: ["ignore", "pipe", "pipe"],
    });

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill("SIGTERM");
      setTimeout(() => child.kill("SIGKILL"), 3000);
    }, timeoutMs);

    let stdoutBuffer = "";
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      stdoutBuffer += chunk;
      let nlIndex = stdoutBuffer.indexOf("\n");
      while (nlIndex !== -1) {
        const line = stdoutBuffer.slice(0, nlIndex).replace(/\r$/, "");
        stdoutBuffer = stdoutBuffer.slice(nlIndex + 1);
        nlIndex = stdoutBuffer.indexOf("\n");
        if (!line.trim()) continue;
        try {
          const event = JSON.parse(line) as Record<string, unknown>;
          if (event.type === "compaction_start") {
            compactionStartTs = Date.now();
          } else if (event.type === "compaction_end") {
            if (compactionStartTs !== undefined) {
              compactionDurationMs += Date.now() - compactionStartTs;
              compactionStartTs = undefined;
            }
            if (event.aborted === true) {
              compactionsAborted += 1;
            } else {
              compactions += 1;
              const resultObj =
                event.result && typeof event.result === "object"
                  ? (event.result as Record<string, unknown>)
                  : undefined;
              const usageObj =
                resultObj?.usage && typeof resultObj.usage === "object"
                  ? (resultObj.usage as Record<string, unknown>)
                  : undefined;
              const costObj =
                usageObj?.cost && typeof usageObj.cost === "object"
                  ? (usageObj.cost as Record<string, unknown>)
                  : undefined;
              compactionCostUsd += Number(costObj?.total ?? 0);
            }
          } else if (event.type === "tool_execution_start") {
            toolCalls += 1;
            if (event.toolName === "read_ref") {
              readRefCalls += 1;
            }
          } else if (event.type === "message_end" && event.message && typeof event.message === "object") {
            const msg = event.message as Record<string, unknown>;
            if (msg.role === "assistant" && msg.usage && typeof msg.usage === "object") {
              const u = msg.usage as Record<string, unknown>;
              const cost = (u.cost && typeof u.cost === "object" ? u.cost : {}) as Record<string, unknown>;
              turns.push({
                turn: turns.length + 1,
                input: Number(u.input ?? 0),
                output: Number(u.output ?? 0),
                cacheRead: Number(u.cacheRead ?? 0),
                cacheWrite: Number(u.cacheWrite ?? 0),
                totalTokens: Number(u.totalTokens ?? 0),
                costTotal: Number(cost.total ?? 0),
                durationMs: Number(msg.durationMs ?? 0),
              });
            } else if (msg.role === "toolResult" && Array.isArray(msg.content)) {
              for (const b of msg.content) {
                if (
                  b &&
                  typeof b === "object" &&
                  (b as Record<string, unknown>).type === "text" &&
                  typeof (b as Record<string, unknown>).text === "string" &&
                  ((b as Record<string, unknown>).text as string).startsWith("EMPTY_RESULT:")
                ) {
                  hsaWrapsObserved += 1;
                }
              }
            }
          }
        } catch {
          // ignore non-JSON diagnostic lines
        }
      }
    });

    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk: string) => {
      if (stderrChunks.length < 4000) {
        stderrChunks += chunk;
      }
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      resolve(code);
    });
  });

  const wallClockMs = Date.now() - startedAt;

  // External objective verifier: run node --test on the workspace.
  const [verifyBin, verifyArgs] = task.verifyCommand;
  const verifyRes = spawnSync(verifyBin, verifyArgs, {
    cwd: workDir,
    encoding: "utf8",
    timeout: 20_000,
  });
  const passed = !timedOut && verifyRes.status === 0;

  const meter = arm === "vanilla" ? undefined : readLatestVctxMetrics(workDir);

  let providerInputTokens = 0;
  let providerOutputTokens = 0;
  let providerCacheReadTokens = 0;
  let providerCacheWriteTokens = 0;
  let providerTotalTokens = 0;
  let providerCostUsd = 0;
  let warmInputDenominator = 0;
  let warmCacheReadNumerator = 0;
  const turnDurations: number[] = [];

  for (const t of turns) {
    providerInputTokens += t.input;
    providerOutputTokens += t.output;
    providerCacheReadTokens += t.cacheRead;
    providerCacheWriteTokens += t.cacheWrite;
    providerTotalTokens += t.totalTokens;
    providerCostUsd += t.costTotal;
    if (t.durationMs > 0) turnDurations.push(t.durationMs);
    if (t.turn >= 2) {
      warmCacheReadNumerator += t.cacheRead;
      warmInputDenominator += t.input + t.cacheRead + t.cacheWrite;
    }
  }

  rmSync(workDir, { recursive: true, force: true });

  return {
    taskId: task.id,
    arm,
    runIndex,
    runNonce,
    contextBudget: effectiveBudget,
    passed,
    exitCode,
    timedOut,
    wallClockMs,
    assistantTurns: turns.length,
    toolCalls,
    readRefCalls,
    compactions,
    compactionsAborted,
    compactionDurationMs,
    compactionCostUsd,
    hsaWrapsObserved,
    providerInputTokens,
    providerOutputTokens,
    providerCacheReadTokens,
    providerCacheWriteTokens,
    providerTotalTokens,
    providerWarmCacheHitRate: warmInputDenominator > 0 ? warmCacheReadNumerator / warmInputDenominator : 0,
    providerCostUsd: providerCostUsd + compactionCostUsd,
    medianTurnMs: percentile(turnDurations, 0.5),
    p95TurnMs: percentile(turnDurations, 0.95),
    meter,
    stderrSnippet: stderrChunks.trim() ? stderrChunks.trim().slice(0, 500) : undefined,
  };
}

function pct(r: number): string {
  return `${(r * 100).toFixed(1)}%`;
}

function detectModelContextWindow(provider: string, model: string): number {
  const probe = spawnSync(
    "pi",
    ["--provider", provider, "--model", model, "--mode", "rpc", "--no-session", "--no-mcp", "--no-tools"],
    {
      input: '{"id":"1","type":"get_state"}\n',
      encoding: "utf8",
      timeout: 15_000,
    },
  );
  if (probe.stdout) {
    for (const line of probe.stdout.split("\n")) {
      if (!line.trim()) continue;
      try {
        const parsed = JSON.parse(line) as Record<string, unknown>;
        const data = parsed.data && typeof parsed.data === "object" ? (parsed.data as Record<string, unknown>) : undefined;
        const md = data?.model && typeof data.model === "object" ? (data.model as Record<string, unknown>) : undefined;
        if (parsed.type === "response" && typeof md?.contextWindow === "number" && md.contextWindow > 0) {
          return md.contextWindow;
        }
      } catch {
        // ignore non-JSON lines
      }
    }
  }
  return 1_000_000;
}

function parseArgs(argv: string[]): {
  provider: string;
  model: string;
  thinking: string;
  timeoutMs: number;
  runs: number;
  contextBudget?: number;
  keepRecent?: number;
  modelContext?: number;
  taskFilter?: string;
  armFilter?: ArmName;
  outPath?: string;
} {
  let provider = "commandcode";
  let model = "deepseek/deepseek-v4.1-flash";
  let thinking = "low";
  let timeoutMs = 240_000;
  let runs = 1;
  let contextBudget: number | undefined;
  let keepRecent: number | undefined;
  let modelContext: number | undefined;
  let taskFilter: string | undefined;
  let armFilter: ArmName | undefined;
  let outPath: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--provider" && argv[i + 1]) provider = argv[++i]!;
    else if (a === "--model" && argv[i + 1]) model = argv[++i]!;
    else if (a === "--thinking" && argv[i + 1]) thinking = argv[++i]!;
    else if (a === "--timeout-ms" && argv[i + 1]) timeoutMs = Number(argv[++i]) || timeoutMs;
    else if (a === "--runs" && argv[i + 1]) runs = Math.max(1, Math.floor(Number(argv[++i]) || 1));
    else if (a === "--context-budget" && argv[i + 1]) contextBudget = Number(argv[++i]) || undefined;
    else if (a === "--keep-recent" && argv[i + 1]) keepRecent = Number(argv[++i]) || undefined;
    else if (a === "--model-context" && argv[i + 1]) modelContext = Number(argv[++i]) || modelContext;
    else if (a === "--task" && argv[i + 1]) taskFilter = argv[++i];
    else if (a === "--arm" && argv[i + 1]) armFilter = argv[++i] as ArmName;
    else if (a === "--out" && argv[i + 1]) outPath = argv[++i];
  }
  return {
    provider,
    model,
    thinking,
    timeoutMs,
    runs,
    contextBudget,
    keepRecent,
    modelContext,
    taskFilter,
    armFilter,
    outPath,
  };
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));
  const selectedTasks = opts.taskFilter
    ? BENCHMARK_TASKS.filter((t) => t.id === opts.taskFilter)
    : BENCHMARK_TASKS;

  if (selectedTasks.length === 0) {
    console.error(`No matching task for --task ${opts.taskFilter}`);
    process.exit(1);
  }

  const resolvedModelContext = opts.modelContext ?? detectModelContextWindow(opts.provider, opts.model);

  console.log(
    `\n=== Tier 2 Live A/B Benchmark (${opts.provider} / ${opts.model}, window=${resolvedModelContext.toLocaleString()}, thinking=${opts.thinking}, runs=${opts.runs}) ===\n`,
  );

  const allResults: LiveRunResult[] = [];

  for (const task of selectedTasks) {
    const arms = opts.armFilter ? task.arms.filter((a) => a === opts.armFilter) : task.arms;
    if (arms.length === 0) continue;
    const budgetLabel = opts.contextBudget ?? task.defaultContextBudget;
    console.log(
      `--- Task: ${task.id} (${task.title})${budgetLabel ? ` [budget=${budgetLabel.toLocaleString()} tok]` : ""} ---`,
    );

    const taskResults: LiveRunResult[] = [];
    for (let r = 1; r <= opts.runs; r++) {
      for (const arm of arms) {
        process.stdout.write(`  [run ${r}/${opts.runs}] arm=${arm} ... `);
        const res = await runSingleArm(
          task,
          arm,
          r,
          opts.provider,
          opts.model,
          opts.thinking,
          opts.timeoutMs,
          opts.contextBudget,
          opts.keepRecent,
          resolvedModelContext,
        );
        allResults.push(res);
        taskResults.push(res);

        const meterInfo = res.meter
          ? `meterWarmHit=${pct(res.meter.warmCumulativeHitRate)} flushes=${res.meter.flushCount} folded=${res.meter.foldedCount} faults=${res.meter.faultCount} pins=${res.meter.pinnedCount}`
          : "meterWarmHit=n/a";
        const cmpInfo = `cmp=${res.compactions}${res.compactionsAborted > 0 ? `(cancel=${res.compactionsAborted})` : ""} (${(res.compactionDurationMs / 1000).toFixed(1)}s, $${res.compactionCostUsd.toFixed(5)})`;

        console.log(
          `${res.passed ? "PASS" : res.timedOut ? "TIMEOUT" : "FAIL"} | turns=${res.assistantTurns} tools=${res.toolCalls} read_ref=${res.readRefCalls} ${cmpInfo} | provWarmHit=${pct(res.providerWarmCacheHitRate)} | ${meterInfo} | in=${res.providerInputTokens.toLocaleString()} cacheRd=${res.providerCacheReadTokens.toLocaleString()} out=${res.providerOutputTokens.toLocaleString()} | cost=$${res.providerCostUsd.toFixed(5)} | wall=${(res.wallClockMs / 1000).toFixed(1)}s (p95=${(res.p95TurnMs / 1000).toFixed(1)}s)`,
        );
        if (!res.passed && res.stderrSnippet) {
          console.log(`    stderr: ${res.stderrSnippet}`);
        }
      }
    }

    if (opts.runs > 1) {
      console.log(`  Summary (${task.id}, N=${opts.runs}):`);
      for (const arm of arms) {
        const group = taskResults.filter((x) => x.arm === arm);
        const passed = group.filter((x) => x.passed).length;
        const medCost = percentile(group.map((x) => x.providerCostUsd), 0.5);
        const medWall = percentile(group.map((x) => x.wallClockMs), 0.5);
        const medP95 = percentile(group.map((x) => x.p95TurnMs), 0.5);
        const medHit = percentile(group.map((x) => x.providerWarmCacheHitRate), 0.5);
        const totalCmp = group.reduce((a, x) => a + x.compactions, 0);
        const totalCmpMs = group.reduce((a, x) => a + x.compactionDurationMs, 0);
        const totalReadRef = group.reduce((a, x) => a + x.readRefCalls, 0);
        console.log(
          `    ${arm.padEnd(13)} | pass=${passed}/${group.length} | medCost=$${medCost.toFixed(5)} | medWall=${(medWall / 1000).toFixed(1)}s | medP95=${(medP95 / 1000).toFixed(1)}s | medProvHit=${pct(medHit)} | compactions=${totalCmp} (${(totalCmpMs / 1000).toFixed(1)}s) | read_ref=${totalReadRef}`,
        );
      }
    }
    console.log("");
  }

  const outDir = path.resolve(import.meta.dirname, "results");
  mkdirSync(outDir, { recursive: true });
  const outPath = opts.outPath
    ? path.resolve(opts.outPath)
    : path.join(outDir, "tier2-report.json");
  mkdirSync(path.dirname(outPath), { recursive: true });
  writeFileSync(
    outPath,
    `${JSON.stringify({ generatedAt: new Date().toISOString(), ...opts, results: allResults }, null, 2)}\n`,
    "utf8",
  );
  console.log(`Saved Tier 2 JSON report to ${outPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
