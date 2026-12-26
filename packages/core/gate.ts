import type {
  EngineConfig,
  GateDecision,
  GateMode,
  ResolvedGateMode,
  RuntimeContextInfo,
  VctxMessageLike,
} from "./types.ts";

export const DEFAULT_ENGINE_SETTINGS: Omit<EngineConfig, "sessionId" | "storageRoot"> = {
  hotWindowTurns: 8,
  minHotWindowTurns: 2,
  hotWindowMaxRatio: 0.3,
  minBatchTokens: 20_000,
  estimatedRemainingTurns: 12,
  cachePriceRatio: 0.1,
  hardCeilingRatio: 0.8,
  localHighWaterRatio: 0.65,
  minFoldableTokens: 120,
  mode: "auto",
  enableHsaEmptyWrap: true,
  maxReadRefBytes: 32_768,
};

const LOCAL_PROVIDER_NAMES = new Set([
  "llama.cpp",
  "llama-cpp",
  "llamacpp",
  "ollama",
  "vllm",
  "sglang",
  "lmstudio",
  "lm-studio",
  "basalt",
  "local",
  "local-openai",
  "mlx",
  "mlx-lm",
  "koboldcpp",
  "text-generation-webui",
]);

const LOCAL_HOST_PATTERNS = [
  /^localhost$/i,
  /^127(?:\.\d{1,3}){3}$/,
  /^0\.0\.0\.0$/,
  /^::1$/,
  /^\[::1\]$/,
  /\.local$/i,
];

const PRIVATE_NETWORK_HOST_PATTERNS = [
  /^10(?:\.\d{1,3}){3}$/,
  /^172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}$/,
  /^192\.168(?:\.\d{1,3}){2}$/,
  /^100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2}$/,
  /\.ts\.net$/i,
];

const IMAGE_ESTIMATED_TOKENS = 1_200;
const MESSAGE_FRAMING_TOKENS = 4;

export function estimateTextTokens(text: string, charsPerToken = 4): number {
  if (text.length === 0) {
    return 0;
  }
  const divisor = Number.isFinite(charsPerToken) && charsPerToken > 0 ? charsPerToken : 4;
  return Math.ceil(text.length / divisor);
}

export function estimateContentTokens(content: unknown, charsPerToken = 4): number {
  if (typeof content === "string") {
    return estimateTextTokens(content, charsPerToken);
  }
  if (!Array.isArray(content)) {
    if (content === undefined || content === null) {
      return 0;
    }
    return estimateTextTokens(JSON.stringify(content), charsPerToken);
  }

  let tokens = 0;
  for (const item of content) {
    if (typeof item === "string") {
      tokens += estimateTextTokens(item, charsPerToken);
      continue;
    }
    if (item === null || typeof item !== "object") {
      continue;
    }
    const block = item as Record<string, unknown>;
    if (block.type === "text" && typeof block.text === "string") {
      tokens += estimateTextTokens(block.text, charsPerToken);
    } else if (block.type === "thinking" && typeof block.thinking === "string") {
      tokens += estimateTextTokens(block.thinking, charsPerToken);
    } else if (block.type === "toolCall") {
      const nameLen = typeof block.name === "string" ? block.name.length : 0;
      const argsLen = block.arguments !== undefined ? JSON.stringify(block.arguments).length : 0;
      tokens += Math.ceil((nameLen + argsLen) / (charsPerToken > 0 ? charsPerToken : 4));
    } else if (block.type === "image") {
      tokens += IMAGE_ESTIMATED_TOKENS;
    } else {
      tokens += estimateTextTokens(JSON.stringify(block), charsPerToken);
    }
  }
  return tokens;
}

export function estimateMessageTokens(message: VctxMessageLike, charsPerToken = 4): number {
  return MESSAGE_FRAMING_TOKENS + estimateContentTokens(message.content, charsPerToken);
}

export function estimateMessagesTokens(messages: readonly VctxMessageLike[], charsPerToken = 4): number {
  let total = 0;
  for (const message of messages) {
    total += estimateMessageTokens(message, charsPerToken);
  }
  return total;
}

export function isLocalProvider(
  provider?: string,
  baseUrl?: string,
  options: { hasModelCost?: boolean } = {},
): boolean {
  if (provider) {
    const normalizedProvider = provider.trim().toLowerCase();
    if (LOCAL_PROVIDER_NAMES.has(normalizedProvider)) {
      return true;
    }
    if (
      normalizedProvider.includes("llama") ||
      normalizedProvider.includes("ollama") ||
      normalizedProvider.includes("vllm") ||
      normalizedProvider.includes("basalt")
    ) {
      return true;
    }
  }

  if (baseUrl) {
    const trimmed = baseUrl.trim();
    if (trimmed.length > 0) {
      try {
        const parsed = new URL(trimmed);
        const hostname = parsed.hostname.toLowerCase();
        if (LOCAL_HOST_PATTERNS.some((pattern) => pattern.test(hostname))) {
          return true;
        }
        // Treat LAN / Tailscale endpoints as local fixed-KV rigs unless non-zero API
        // billing rates indicate a proxied cloud gateway (e.g. internal LiteLLM).
        if (
          !options.hasModelCost &&
          PRIVATE_NETWORK_HOST_PATTERNS.some((pattern) => pattern.test(hostname))
        ) {
          return true;
        }
      } catch {
        if (/(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])/i.test(trimmed)) {
          return true;
        }
      }
    }
  }

  return false;
}

export function detectGateMode(
  runtime: Pick<RuntimeContextInfo, "provider" | "baseUrl" | "hasModelCost">,
  configuredMode: GateMode,
): ResolvedGateMode {
  if (configuredMode === "api" || configuredMode === "local") {
    return configuredMode;
  }
  return isLocalProvider(runtime.provider, runtime.baseUrl, {
    hasModelCost: runtime.hasModelCost,
  })
    ? "local"
    : "api";
}

export type ApiGateConfig = Pick<
  EngineConfig,
  "estimatedRemainingTurns" | "cachePriceRatio" | "minBatchTokens" | "hardCeilingRatio"
>;

export type LocalGateConfig = Pick<EngineConfig, "localHighWaterRatio" | "minBatchTokens">;

export function shouldFlushApi(
  coldTokensB: number,
  suffixTokensS: number,
  totalTokens: number,
  contextWindow: number,
  config: ApiGateConfig,
  cacheWriteMultiplier = 1.0,
): GateDecision {
  const c = Math.max(0, Math.min(1, config.cachePriceRatio));
  const w = Math.max(1, Number.isFinite(cacheWriteMultiplier) ? cacheWriteMultiplier : 1.0);
  const r = Math.max(0, config.estimatedRemainingTurns);
  const expectedSavings = r * c * coldTokensB;
  const recomputePenalty = (w - c) * suffixTokensS;

  if (coldTokensB <= 0) {
    return {
      shouldFlush: false,
      mode: "api",
      reason: "no_candidates",
      coldTokensB,
      suffixTokensS,
      totalTokens,
      contextWindow,
      expectedSavings,
      recomputePenalty,
    };
  }

  // Imminent overflow (>= 95% of window): flush any available cold tokens to prevent hard API failure.
  if (contextWindow > 0 && totalTokens >= contextWindow * 0.95) {
    return {
      shouldFlush: true,
      mode: "api",
      reason: "hard_ceiling",
      coldTokensB,
      suffixTokensS,
      totalTokens,
      contextWindow,
      expectedSavings,
      recomputePenalty,
    };
  }

  // Enforce minBatchTokens BEFORE the 0.78 safety ceiling so hovering near the ceiling
  // never degenerates into 1-item-per-turn rolling cache thrashing.
  // (The >= 0.95 imminent-overflow bypass is handled above; the local-mode
  // equivalent lives in shouldFlushLocal.)
  if (coldTokensB < config.minBatchTokens) {
    return {
      shouldFlush: false,
      mode: "api",
      reason: "below_min_batch",
      coldTokensB,
      suffixTokensS,
      totalTokens,
      contextWindow,
      expectedSavings,
      recomputePenalty,
    };
  }

  if (contextWindow > 0 && totalTokens >= contextWindow * config.hardCeilingRatio) {
    return {
      shouldFlush: true,
      mode: "api",
      reason: "hard_ceiling",
      coldTokensB,
      suffixTokensS,
      totalTokens,
      contextWindow,
      expectedSavings,
      recomputePenalty,
    };
  }

  const floatTolerance = Math.max(1e-9, recomputePenalty * 1e-9);
  if (expectedSavings - recomputePenalty > floatTolerance) {
    return {
      shouldFlush: true,
      mode: "api",
      reason: "break_even",
      coldTokensB,
      suffixTokensS,
      totalTokens,
      contextWindow,
      expectedSavings,
      recomputePenalty,
    };
  }

  return {
    shouldFlush: false,
    mode: "api",
    reason: "not_profitable",
    coldTokensB,
    suffixTokensS,
    totalTokens,
    contextWindow,
    expectedSavings,
    recomputePenalty,
  };
}

export function shouldFlushLocal(
  coldTokensB: number,
  totalTokens: number,
  contextWindow: number,
  config: LocalGateConfig,
): GateDecision {
  if (coldTokensB <= 0) {
    return {
      shouldFlush: false,
      mode: "local",
      reason: "no_candidates",
      coldTokensB,
      suffixTokensS: 0,
      totalTokens,
      contextWindow,
      expectedSavings: 0,
      recomputePenalty: 0,
    };
  }

  // Imminent overflow (>= 95% of fixed KV window): bypass minBatchTokens so local rigs
  // never hit hard KV overflow when only small cold payloads remain.
  if (contextWindow > 0 && totalTokens >= contextWindow * 0.95) {
    return {
      shouldFlush: true,
      mode: "local",
      reason: "local_high_water",
      coldTokensB,
      suffixTokensS: 0,
      totalTokens,
      contextWindow,
      expectedSavings: 0,
      recomputePenalty: 0,
    };
  }

  if (coldTokensB < config.minBatchTokens) {
    return {
      shouldFlush: false,
      mode: "local",
      reason: "below_min_batch",
      coldTokensB,
      suffixTokensS: 0,
      totalTokens,
      contextWindow,
      expectedSavings: 0,
      recomputePenalty: 0,
    };
  }

  if (contextWindow > 0 && totalTokens / contextWindow >= config.localHighWaterRatio) {
    return {
      shouldFlush: true,
      mode: "local",
      reason: "local_high_water",
      coldTokensB,
      suffixTokensS: 0,
      totalTokens,
      contextWindow,
      expectedSavings: 0,
      recomputePenalty: 0,
    };
  }

  return {
    shouldFlush: false,
    mode: "local",
    reason: "below_high_water",
    coldTokensB,
    suffixTokensS: 0,
    totalTokens,
    contextWindow,
    expectedSavings: 0,
    recomputePenalty: 0,
  };
}

export interface EvaluateGateInput {
  coldTokensB: number;
  suffixTokensS: number;
  totalTokens: number;
  runtime: RuntimeContextInfo;
  config: Pick<
    EngineConfig,
    | "mode"
    | "estimatedRemainingTurns"
    | "cachePriceRatio"
    | "minBatchTokens"
    | "hardCeilingRatio"
    | "localHighWaterRatio"
  >;
}

export function computeAdaptiveMinBatchTokens(
  effectiveContextWindow: number,
  capTokens = DEFAULT_ENGINE_SETTINGS.minBatchTokens,
): number {
  if (!Number.isFinite(effectiveContextWindow) || effectiveContextWindow <= 0) {
    return capTokens;
  }
  const scaled = Math.floor(effectiveContextWindow * 0.35);
  return Math.min(capTokens, Math.max(4_000, scaled));
}

export function evaluateGate(input: EvaluateGateInput): GateDecision {
  const mode = detectGateMode(input.runtime, input.config.mode);
  const effectiveMinBatchTokens = input.runtime.minBatchTokens ?? input.config.minBatchTokens;

  if (mode === "local") {
    return shouldFlushLocal(
      input.coldTokensB,
      input.totalTokens,
      input.runtime.contextWindow,
      {
        localHighWaterRatio: input.config.localHighWaterRatio,
        minBatchTokens: effectiveMinBatchTokens,
      },
    );
  }
  const effectiveApiConfig: ApiGateConfig = {
    ...input.config,
    minBatchTokens: effectiveMinBatchTokens,
    cachePriceRatio:
      input.runtime.cachePriceRatio !== undefined
        ? input.runtime.cachePriceRatio
        : input.config.cachePriceRatio,
  };
  return shouldFlushApi(
    input.coldTokensB,
    input.suffixTokensS,
    input.totalTokens,
    input.runtime.contextWindow,
    effectiveApiConfig,
    input.runtime.cacheWriteMultiplier ?? 1.0,
  );
}
