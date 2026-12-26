import { lstatSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
  CheckpointLog,
  computeAdaptiveMinBatchTokens,
  DEFAULT_ENGINE_SETTINGS,
  detectGateMode,
  estimateMessagesTokens,
  estimateTextTokens,
  GenerationalEngine,
  providerPromptTokens,
  ProviderUsageMeter,
  sanitizeSessionId,
  VirtualContextEngine,
  VirtualContextStore,
  type AnyCheckpoint,
  type EngineStats,
  type CallDescriber,
  type ContextEngine,
  type EngineConfigInput,
  type GateDecisionReason,
  type GateMode,
  type MeterStats,
  type ResolvedGateMode,
  type RuntimeContextInfo,
  type VctxMessageLike,
} from "../core/index.ts";

const CHECKPOINT_ENTRY_TYPE = "vctx-checkpoint";
const STATUS_KEY = "vctx";
const DEFAULT_CONTEXT_WINDOW = 200_000;
const DEFAULT_COMPACTION_RESERVE_TOKENS = 16_384;
const DEFAULT_RETENTION_DAYS = 7;
const MS_PER_DAY = 86_400_000;

const ReadRefParams = Type.Object({
  id: Type.String({
    description:
      'Reference ID to retrieve (e.g. "obs_001") or "manifest" for the L2 session event ledger.',
  }),
  startLine: Type.Optional(
    Type.Integer({
      minimum: 1,
      description: "Optional 1-indexed inclusive starting line number.",
    }),
  ),
  endLine: Type.Optional(
    Type.Integer({
      minimum: 1,
      description: "Optional 1-indexed inclusive ending line number.",
    }),
  ),
  startByteOffset: Type.Optional(
    Type.Integer({
      minimum: 0,
      description:
        "Optional byte offset into the startLine line, for resuming a long line truncated by the byte cap.",
    }),
  ),
});

function parseEnvNumber(name: string, fallback: number, min: number, max?: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < min) return fallback;
  if (max !== undefined && parsed > max) return fallback;
  return parsed;
}

function parseEnvMode(raw: string | undefined): GateMode {
  if (raw === "api" || raw === "local" || raw === "auto") {
    return raw;
  }
  return DEFAULT_ENGINE_SETTINGS.mode;
}

function parseEnvBoolean(name: string, fallback: boolean): boolean {
  const raw = process.env[name]?.trim().toLowerCase();
  if (!raw) return fallback;
  if (raw === "0" || raw === "false" || raw === "no" || raw === "off") {
    return false;
  }
  if (raw === "1" || raw === "true" || raw === "yes" || raw === "on") {
    return true;
  }
  return fallback;
}

function expandPath(raw: string, cwd: string): string {
  if (raw === "~") return os.homedir();
  if (raw.startsWith("~/")) return path.join(os.homedir(), raw.slice(2));
  return path.resolve(cwd, raw);
}

function defaultAgentDir(cwd: string): string {
  const raw = process.env.PI_CODING_AGENT_DIR?.trim();
  return raw ? expandPath(raw, cwd) : path.join(os.homedir(), ".pi", "agent");
}

function isRealDir(dirPath: string): boolean {
  try {
    const st = lstatSync(dirPath);
    return !st.isSymbolicLink() && st.isDirectory();
  } catch {
    return false;
  }
}

function resolveStorageRoot(sessionId: string, cwd: string, storageRoot?: string): string {
  const envRoot = process.env.VCTX_STORAGE_ROOT?.trim();
  if (envRoot) return expandPath(envRoot, cwd);
  if (storageRoot) return storageRoot;

  const defaultRoot = path.join(defaultAgentDir(cwd), "vctx");
  const sanitized = sanitizeSessionId(sessionId);
  const piDir = path.join(cwd, ".pi");
  const legacyRoot = path.join(piDir, "vctx");
  if (
    !isRealDir(path.join(defaultRoot, sanitized)) &&
    isRealDir(piDir) &&
    isRealDir(legacyRoot) &&
    isRealDir(path.join(legacyRoot, sanitized))
  ) {
    return legacyRoot;
  }
  return defaultRoot;
}

function buildConfig(sessionId: string, cwd: string, storageRoot?: string): EngineConfigInput {
  return {
    sessionId,
    storageRoot: resolveStorageRoot(sessionId, cwd, storageRoot),
    hotWindowTurns: Math.floor(
      parseEnvNumber("VCTX_HOT_WINDOW", DEFAULT_ENGINE_SETTINGS.hotWindowTurns, 0),
    ),
    minBatchTokens: Math.floor(
      parseEnvNumber("VCTX_MIN_BATCH_TOKENS", DEFAULT_ENGINE_SETTINGS.minBatchTokens, 1),
    ),
    cachePriceRatio: parseEnvNumber(
      "VCTX_CACHE_PRICE_RATIO",
      DEFAULT_ENGINE_SETTINGS.cachePriceRatio,
      0,
      1,
    ),
    localHighWaterRatio: parseEnvNumber(
      "VCTX_LOCAL_HIGH_WATER",
      DEFAULT_ENGINE_SETTINGS.localHighWaterRatio,
      0.1,
      0.99,
    ),
    estimatedRemainingTurns: parseEnvNumber(
      "VCTX_ESTIMATED_REMAINING_TURNS",
      DEFAULT_ENGINE_SETTINGS.estimatedRemainingTurns,
      1,
    ),
    hardCeilingRatio: parseEnvNumber(
      "VCTX_HARD_CEILING",
      DEFAULT_ENGINE_SETTINGS.hardCeilingRatio,
      0.1,
      0.99,
    ),
    mode: parseEnvMode(process.env.VCTX_MODE),
    enableHsaEmptyWrap: parseEnvBoolean(
      "VCTX_HSA_EMPTY_WRAP",
      DEFAULT_ENGINE_SETTINGS.enableHsaEmptyWrap,
    ),
    maxReadRefBytes: Math.floor(
      parseEnvNumber("VCTX_READ_REF_MAX_BYTES", DEFAULT_ENGINE_SETTINGS.maxReadRefBytes, 0),
    ),
  };
}

function deriveModelCachePricing(ctx: ExtensionContext): {
  cachePriceRatio?: number;
  cacheWriteMultiplier?: number;
  source: "env" | "model" | "default";
} {
  // Explicit VCTX_CACHE_PRICE_RATIO env override always wins.
  const hasEnvOverride =
    process.env.VCTX_CACHE_PRICE_RATIO !== undefined &&
    process.env.VCTX_CACHE_PRICE_RATIO.trim().length > 0;

  const cost = ctx.model?.cost;
  const inputRate = cost?.input ?? 0;
  const cacheReadRate = cost?.cacheRead ?? 0;
  const cacheWriteRate = cost?.cacheWrite ?? 0;

  const cacheWriteMultiplier =
    inputRate > 0 && cacheWriteRate > inputRate ? cacheWriteRate / inputRate : 1.0;

  if (hasEnvOverride) {
    return { cacheWriteMultiplier, source: "env" };
  }

  if (inputRate > 0 && cacheReadRate > 0) {
    return {
      cachePriceRatio: Math.max(0, Math.min(1, cacheReadRate / inputRate)),
      cacheWriteMultiplier,
      source: "model",
    };
  }

  return { cacheWriteMultiplier, source: "default" };
}

export interface StatusDetails {
  stats: EngineStats;
  meter?: MeterStats;
  mode: ResolvedGateMode;
  window: number;
  minBatch: number;
  readRatio: number;
  writeRatio: number;
  priceSource: string;
}

interface OmpRuntime {
  storageRoot: string;
  thresholdTokens?: number;
  thresholdCompaction: boolean;
  presentation: {
    statusLine(stats: EngineStats, meter: MeterStats, mode: ResolvedGateMode): string;
    foldNotice(count: number, saved: number): string;
    statusDetails(ctx: ExtensionContext, details: StatusDetails): string;
  };
  describeCall?: CallDescriber;
}

function resolveEffectiveContextWindow(pi: ExtensionAPI, ctx: ExtensionContext, omp?: OmpRuntime): number {
  const model = ctx.model;
  const rawWindow = model?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;

  let reserveTokens = DEFAULT_COMPACTION_RESERVE_TOKENS;
  if (omp) {
    // OMP's resolved threshold includes provider caps, model overrides and the reserve.
    if (omp.thresholdTokens !== undefined) reserveTokens = Math.max(0, rawWindow - omp.thresholdTokens);
  } else {
    try {
      const compaction = pi.getSettings().compaction;
      const modelKey = model ? `${model.provider}/${model.id}` : undefined;
      const overrideReserve = modelKey ? compaction?.modelOverrides?.[modelKey]?.reserveTokens : undefined;
      const configuredReserve = overrideReserve ?? compaction?.reserveTokens;
      if (typeof configuredReserve === "number" && Number.isFinite(configuredReserve) && configuredReserve >= 0) {
        reserveTokens = configuredReserve;
      }
    } catch {
      // Fallback to default reserveTokens if settings are unavailable before runner bind.
    }
  }

  const usableWindow = Math.max(8_192, rawWindow - reserveTokens);
  const envCapRaw = process.env.VCTX_CONTEXT_WINDOW?.trim();
  if (envCapRaw) {
    const parsed = Number(envCapRaw);
    if (Number.isFinite(parsed) && parsed >= 8_192) {
      return Math.min(usableWindow, Math.floor(parsed));
    }
  }
  return usableWindow;
}

function systemPromptTokens(prompt: string | string[], charsPerToken: number): number {
  // OMP supplies prompt sections; Pi supplies a single string.
  if (typeof prompt === "string") return estimateTextTokens(prompt, charsPerToken);
  let tokens = 0;
  for (const part of prompt) tokens += estimateTextTokens(part, charsPerToken);
  return tokens;
}

function buildRuntimeInfo(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  charsPerToken = 4,
  omp?: OmpRuntime,
): RuntimeContextInfo {
  const model = ctx.model;
  const pricing = deriveModelCachePricing(ctx);
  const effectiveContextWindow = resolveEffectiveContextWindow(pi, ctx, omp);
  const hasExplicitMinBatch =
    process.env.VCTX_MIN_BATCH_TOKENS !== undefined &&
    process.env.VCTX_MIN_BATCH_TOKENS.trim().length > 0;

  const cost = model?.cost;
  const hasModelCost = (cost?.input ?? 0) > 0 || (cost?.cacheRead ?? 0) > 0;

  return {
    contextWindow: effectiveContextWindow,
    provider: model?.provider,
    baseUrl: model?.baseUrl,
    modelId: model?.id,
    systemPromptTokens: systemPromptTokens(ctx.getSystemPrompt(), charsPerToken),
    cachePriceRatio: pricing.cachePriceRatio,
    cacheWriteMultiplier: pricing.cacheWriteMultiplier,
    minBatchTokens: hasExplicitMinBatch
      ? undefined
      : computeAdaptiveMinBatchTokens(effectiveContextWindow, DEFAULT_ENGINE_SETTINGS.minBatchTokens),
    charsPerToken,
    hasModelCost,
  };
}

function computeProjectedEquivChars(
  messages: readonly VctxMessageLike[],
  systemPrompt: string | string[],
): number {
  const nonSystem = messages.filter((msg) => msg.role !== "system");
  const baseTokens = estimateMessagesTokens(nonSystem, 4) + systemPromptTokens(systemPrompt, 4);
  return baseTokens * 4;
}

function formatPercent(ratio: number): string {
  return `${(ratio * 100).toFixed(1)}%`;
}

export function formatFlushReason(reason: GateDecisionReason): string {
  switch (reason) {
    case "break_even":
      return "break-even";
    case "hard_ceiling":
      return "safety ceiling";
    case "local_high_water":
      return "local high-water";
    default:
      return reason.replace(/_/g, " ");
  }
}

export function formatAutoFlushNotification(
  foldedInBatch: number,
  reclaimedTokens: number,
  reason: GateDecisionReason,
): string {
  const itemLabel = foldedInBatch === 1 ? "tool result" : "tool results";
  return `⚡ pi-vctx folded ${foldedInBatch} ${itemLabel} (~${reclaimedTokens.toLocaleString()} tokens reclaimed, ${formatFlushReason(reason)})`;
}

export function registerVctx(pi: ExtensionAPI, omp?: OmpRuntime) {
  let engine: ContextEngine | undefined;
  let checkpointLog = new CheckpointLog();
  let meter: ProviderUsageMeter | undefined;
  let pendingFlushForMeter = false;
  let observedCharsPerToken = 4;
  let lastProjectedEquivChars = 0;

  const runtimeFor = (ctx: ExtensionContext) => buildRuntimeInfo(pi, ctx, observedCharsPerToken, omp);
  const sessionMessages = (ctx: ExtensionContext): readonly VctxMessageLike[] => {
    if (!omp) return ctx.sessionManager.buildSessionProjection().messages;
    const manager = ctx.sessionManager as unknown as {
      buildSessionContext(): { messages: VctxMessageLike[] };
    };
    return manager.buildSessionContext().messages;
  };

  const createEngine = (config: EngineConfigInput): ContextEngine =>
    process.env.VCTX_ENGINE?.trim() === "legacy"
      ? new VirtualContextEngine(config)
      : new GenerationalEngine(config, omp?.describeCall);

  const ensureEngine = (ctx: ExtensionContext): ContextEngine => {
    const sessionId = ctx.sessionManager.getSessionId() || "default";
    if (!engine || engine.config.sessionId !== sessionId) {
      const config = buildConfig(sessionId, ctx.cwd, omp?.storageRoot);
      engine = createEngine(config);
      checkpointLog = new CheckpointLog();
      meter = new ProviderUsageMeter({
        metricsPath: engine.store.metricsPath,
        safeRoot: engine.store.storageRoot,
      });
      pendingFlushForMeter = false;
      observedCharsPerToken = 4;
      lastProjectedEquivChars = 0;
    }
    return engine;
  };

  const saveCheckpoint = (checkpoint: AnyCheckpoint | undefined): void => {
    if (!checkpoint) return;
    if (checkpoint.version === 2) {
      // The capsule engine already saves only its newest generation.
      pi.appendEntry(CHECKPOINT_ENTRY_TYPE, checkpoint);
      return;
    }
    checkpointLog.save(checkpoint, (entry) => pi.appendEntry(CHECKPOINT_ENTRY_TYPE, entry));
  };

  const updateStatusBar = (ctx: ExtensionContext): void => {
    if (!ctx.hasUI || !engine || !meter) return;
    const stats = engine.getStats();
    const m = meter.getStats();
    const mode = detectGateMode(runtimeFor(ctx), engine.config.mode);
    if (omp) {
      ctx.ui.setStatus(STATUS_KEY, omp.presentation.statusLine(stats, m, mode));
      return;
    }
    const cacheText = m.warmTurns > 0 ? formatPercent(m.warmCumulativeHitRate) : "--";
    ctx.ui.setStatus(
      STATUS_KEY,
      `vctx[${mode}] cache:${cacheText} folded:${stats.foldedCount} pins:${stats.pinnedCount} flushes:${stats.flushCount}`,
    );
  };

  const rehydrateFromSession = (ctx: ExtensionContext, pruneOldSessions = false): void => {
    const sessionId = ctx.sessionManager.getSessionId() || "default";
    const config = buildConfig(sessionId, ctx.cwd, omp?.storageRoot);
    if (pruneOldSessions) {
      const retentionDays = parseEnvNumber("VCTX_RETENTION_DAYS", DEFAULT_RETENTION_DAYS, 0);
      if (retentionDays > 0) {
        try {
          VirtualContextStore.pruneExpiredSessions(
            config.storageRoot,
            retentionDays * MS_PER_DAY,
            sessionId,
          );
        } catch {
          // Never abort session startup on cleanup errors.
        }
      }
    }
    engine = createEngine(config);
    meter = new ProviderUsageMeter({
      metricsPath: engine.store.metricsPath,
      safeRoot: engine.store.storageRoot,
    });
    pendingFlushForMeter = false;
    observedCharsPerToken = 4;
    lastProjectedEquivChars = 0;

    const checkpoints: unknown[] = [];
    for (const entry of ctx.sessionManager.getBranch()) {
      if (entry.type === "custom" && entry.customType === CHECKPOINT_ENTRY_TYPE) {
        checkpoints.push(entry.data);
      } else if (entry.type === "message" && entry.message.role === "assistant" && entry.message.usage) {
        // Rebuild branch totals without appending duplicate rows on resume.
        meter.restoreUsage(entry.message.usage);
      }
    }
    checkpointLog = new CheckpointLog();
    if (engine instanceof GenerationalEngine) {
      engine.restoreFromCheckpoints(checkpoints);
    } else {
      const { checkpoint, damaged } = checkpointLog.restore(checkpoints, sessionId);
      engine.restoreFromCheckpoints(checkpoint ? [checkpoint] : []);
      if (damaged && ctx.hasUI) {
        ctx.ui.notify(
          "pi-vctx: a saved checkpoint is missing or unreadable. Restored the rest; the next checkpoint saves the full state.",
          "warning",
        );
      }
    }
    updateStatusBar(ctx);
  };

  pi.on("session_start", (_event, ctx) => {
    rehydrateFromSession(ctx, true);
  });

  pi.on("session_tree", (_event, ctx) => {
    rehydrateFromSession(ctx, false);
  });

  pi.on("tool_result", (event, ctx) => {
    const active = ensureEngine(ctx);
    const result = active.recordAndWrapToolResult({
      toolCallId: event.toolCallId,
      toolName: event.toolName,
      input: event.input,
      content: event.content,
      isError: event.isError,
      parentToolCallId: event.parentToolCallId,
    });

    if (result.detectedFault) {
      saveCheckpoint(active.exportCheckpoint());
      updateStatusBar(ctx);
    }

    if (result.didWrapHsa && result.wrappedContent) {
      return { content: result.wrappedContent };
    }
  });

  const canReadRef = (): boolean => {
    if (omp) return true;
    if (typeof pi.getActiveTools !== "function") return true;
    const activeTools = pi.getActiveTools();
    if (!Array.isArray(activeTools) || !activeTools.every((t) => typeof t === "string")) {
      return true;
    }
    return activeTools.includes("read_ref");
  };

  const project = <T extends VctxMessageLike>(event: { messages: T[] }, ctx: ExtensionContext) => {
    const readRefActive = canReadRef();
    if (!readRefActive && (!engine || engine.getStats().flushCount === 0)) {
      lastProjectedEquivChars = 0;
      return undefined;
    }
    const active = ensureEngine(ctx);
    const projected = active.projectMessages(event.messages, {
      ...runtimeFor(ctx),
      allowFlush: readRefActive,
    });

    // Calibrate charsPerToken from the exact message+system estimator used by the gate,
    // never from JSON-serialized provider wire payloads.
    lastProjectedEquivChars = computeProjectedEquivChars(
      projected.messages,
      ctx.getSystemPrompt(),
    );

    if (projected.didFlush && projected.checkpoint) {
      pendingFlushForMeter = true;
      saveCheckpoint(projected.checkpoint);
      updateStatusBar(ctx);
      if (ctx.hasUI) {
        ctx.ui.notify(
          omp
            ? omp.presentation.foldNotice(projected.foldedInBatch, projected.reclaimedTokens)
            : formatAutoFlushNotification(
                projected.foldedInBatch,
                projected.reclaimedTokens,
                projected.gateDecision.reason,
              ),
          "info",
        );
      }
    }

    if (!projected.didModify) {
      return undefined;
    }
    return { messages: projected.messages };
  };

  // Pi's plain context hook omits mid-conversation system messages. OMP only emits context.
  if (omp) pi.on("context", project);
  else pi.on("context_with_system", project);

  pi.on("message_end", (event, ctx) => {
    const msg = event.message;
    if (msg.role !== "assistant" || !msg.usage) return;
    const actualInputTokens = providerPromptTokens(msg.usage);
    // An aborted attempt with no usage must not consume the pending flush.
    if (!(actualInputTokens > 0)) return;
    const active = ensureEngine(ctx);
    const stats = active.getStats();
    try {
      meter!.recordUsage(msg.usage, {
        didFlush: pendingFlushForMeter,
        flushCount: stats.flushCount,
        faultCount: stats.faultCount,
        pinnedCount: stats.pinnedCount,
        foldedCount: stats.foldedCount,
      });
    } catch {
      // Metrics persistence must not interrupt a response or calibration.
    }
    pendingFlushForMeter = false;
    updateStatusBar(ctx);

    if (lastProjectedEquivChars >= 4_000 && actualInputTokens >= 1_000) {
      const sampleRatio = Math.max(
        2.0,
        Math.min(5.5, lastProjectedEquivChars / actualInputTokens),
      );
      // Smooth update so tokenizer density adapts to the active model & repo without jitter.
      observedCharsPerToken = observedCharsPerToken * 0.4 + sampleRatio * 0.6;
    }
  });

  pi.on("session_before_compact", (event, ctx) => {
    if (!parseEnvBoolean("VCTX_INTERCEPT_COMPACT", true)) {
      return undefined;
    }
    // Manual compaction and recovery retries must remain native on both hosts.
    if (omp ? !omp.thresholdCompaction : event.reason === "manual" || event.willRetry) {
      return undefined;
    }

    const readRefActive = canReadRef();
    if (!readRefActive && (!engine || engine.getStats().flushCount === 0)) {
      return undefined;
    }

    const active = ensureEngine(ctx);
    const runtimeInfo = runtimeFor(ctx);
    const messages = sessionMessages(ctx);
    const estimate = active.canEmergencyFold(messages, runtimeInfo);

    // Case A: Existing foldedMap already keeps projected context safely below the ceiling.
    // Cancel Pi's redundant compaction with ZERO new folds (100% prefix cache preservation).
    if (
      active.getStats().foldedCount > 0 &&
      estimate.projectedTokensBefore < runtimeInfo.contextWindow * 0.92
    ) {
      return { cancel: true };
    }

    if (!readRefActive) {
      return undefined;
    }

    // Case C: Not enough eligible cold tokens for a meaningful batch -> fall back to Pi compaction
    // instead of thrashing 1 file per turn.
    if (!estimate.canFold) {
      if (ctx.hasUI) {
        ctx.ui.notify(
          `pi-vctx can free only ~${Math.round(estimate.reclaimableTokens).toLocaleString()} tokens, so built-in compaction is running instead.`,
          "info",
        );
      }
      return undefined;
    }

    // Case B: One atomic batch fold frees real headroom below the ceiling.
    const folded = active.forceBatchFold(messages, runtimeInfo);
    if (!folded.didFlush || !folded.checkpoint) {
      return undefined;
    }

    pendingFlushForMeter = true;
    saveCheckpoint(folded.checkpoint);
    updateStatusBar(ctx);

    if (ctx.hasUI) {
      ctx.ui.notify(
        omp
          ? omp.presentation.foldNotice(folded.foldedCount, folded.reclaimedTokens)
          : `pi-vctx folded ${folded.foldedCount} cold tool result(s) (~${folded.reclaimedTokens.toLocaleString()} tokens), skipping LLM compaction.`,
        "info",
      );
    }

    return { cancel: true };
  });

  pi.registerTool({
    name: "read_ref",
    ...(omp && { loadMode: "essential" }),
    label: "Read Ref",
    description:
      'Retrieve archived tool output ("obs_001"), a capsule ("gen_001"), or the session ledger ("manifest").',
    promptSnippet:
      'Retrieve paged-out tool outputs by ref ID (e.g. "obs_001") or inspect the L2 manifest with "manifest".',
    parameters: ReadRefParams,
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
    },
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const active = ensureEngine(ctx);
      const paged = active.pageInAndPin(
        params.id,
        params.startLine,
        params.endLine,
        params.startByteOffset,
      );

      if (paged.checkpoint) {
        saveCheckpoint(paged.checkpoint);
        updateStatusBar(ctx);
      }

      return {
        content: [{ type: "text", text: paged.text }],
        details: {
          refId: paged.refId,
          found: paged.found,
          isManifest: paged.isManifest,
          pinned: paged.pinned,
          faultRecorded: paged.faultRecorded,
          artifactKey: paged.artifactKey,
          truncated: paged.truncated,
          nextStartLine: paged.nextStartLine,
          nextByteOffset: paged.nextByteOffset,
        },
        isError: !paged.found,
      };
    },
  });

  pi.registerCommand("vctx", {
    description: "Inspect or control the Virtual Context Engine (status | manifest | flush; legacy: pins | unpin <key>)",
    getArgumentCompletions: (prefix) => {
      const subcommands = ["status", "manifest", "flush"];
      if (engine instanceof VirtualContextEngine) subcommands.push("pins", "unpin");
      return subcommands
        .filter((cmd) => cmd.startsWith(prefix.trim().toLowerCase()))
        .map((cmd) => ({ value: cmd, label: cmd }));
    },
    handler: async (args, ctx) => {
      const active = ensureEngine(ctx);
      const trimmed = args.trim();
      const [subcommand = "status", ...rest] = trimmed.split(/\s+/);
      const arg = rest.join(" ").trim();

      switch (subcommand.toLowerCase()) {
        case "":
        case "status": {
          const stats = active.getStats();
          const m = meter?.getStats();
          const runtime = runtimeFor(ctx);
          const pricing = deriveModelCachePricing(ctx);
          const mode = detectGateMode(runtime, active.config.mode);
          const effectiveC = runtime.cachePriceRatio ?? active.config.cachePriceRatio;
          const effectiveW = runtime.cacheWriteMultiplier ?? 1.0;
          const effectiveMinBatch = runtime.minBatchTokens ?? active.config.minBatchTokens;
          if (omp) {
            const message = omp.presentation.statusDetails(ctx, {
              stats, meter: m, mode, window: runtime.contextWindow, minBatch: effectiveMinBatch,
              readRatio: effectiveC, writeRatio: effectiveW, priceSource: pricing.source,
            });
            ctx.ui.notify(message, "info");
            return;
          }
          const lines = [
            `pi-vctx status (session ${stats.sessionId})`,
            `  mode: ${mode} (configured: ${stats.mode}) | window: ${runtime.contextWindow.toLocaleString()} | minBatch: ${effectiveMinBatch.toLocaleString()}`,
            `  pricing: c=${effectiveC.toFixed(3)} (${pricing.source}), w=${effectiveW.toFixed(2)}`,
            `  refs: ${stats.refsCount} | folded: ${stats.foldedCount} | pinned: ${stats.pinnedCount}`,
            `  flushes: ${stats.flushCount} | faults: ${stats.faultCount} | saved: ~${stats.tokensSavedTotal.toLocaleString()} tokens`,
            m?.turns
              ? `  provider cache: turns=${m.turns} warmHit=${m.warmTurns ? formatPercent(m.warmCumulativeHitRate) : "--"} overallHit=${formatPercent(m.cumulativeHitRate)}`
              : "  provider cache: no usage reported",
          ];
          ctx.ui.notify(lines.join("\n"), "info");
          return;
        }
        case "manifest": {
          ctx.ui.notify(active.getManifestText(), "info");
          return;
        }
        case "flush": {
          if (!canReadRef()) {
            ctx.ui.notify(
              omp ? "◇ VCTX · read_ref is inactive; skipped flush" : "pi-vctx: skipped flush because read_ref is not active.",
              "info",
            );
            return;
          }
          const messages = sessionMessages(ctx);
          const folded = active.forceBatchFold(
            messages,
            runtimeFor(ctx),
          );
          if (!folded.didFlush || !folded.checkpoint) {
            ctx.ui.notify(omp ? "◇ VCTX · No cold outputs to fold" : "pi-vctx: no eligible cold tool outputs to fold.", "info");
            return;
          }
          pendingFlushForMeter = true;
          saveCheckpoint(folded.checkpoint);
          updateStatusBar(ctx);
          ctx.ui.notify(
            omp
              ? omp.presentation.foldNotice(folded.foldedCount, folded.reclaimedTokens)
              : `pi-vctx flushed ${folded.foldedCount} tool result(s), reclaiming ~${folded.reclaimedTokens.toLocaleString()} tokens.`,
            "info",
          );
          return;
        }
        case "pins": {
          const pins = active.getPinnedArtifacts();
          ctx.ui.notify(
            pins.length > 0 ? `Pinned artifacts:\n${pins.join("\n")}` : "No pinned artifacts.",
            "info",
          );
          return;
        }
        case "unpin": {
          if (!arg) {
            ctx.ui.notify("Usage: /vctx unpin <artifactKey>", "warning");
            return;
          }
          const removed = active.unpinArtifact(arg);
          if (removed) {
            saveCheckpoint(active.exportCheckpoint());
            updateStatusBar(ctx);
            ctx.ui.notify(`Unpinned ${arg}.`, "info");
          } else {
            ctx.ui.notify(`Artifact not pinned: ${arg}`, "warning");
          }
          return;
        }
        default: {
          ctx.ui.notify(
            `Unknown /vctx subcommand "${subcommand}". Use: status | manifest | flush | pins | unpin <key>`,
            "warning",
          );
        }
      }
    },
  });
  return rehydrateFromSession;
}
