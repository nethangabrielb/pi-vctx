import { estimateTextTokens } from "./gate.ts";
import { appendLineSafeNoFollow } from "./store.ts";
import type { MeterSnapshotInput, MeterStats, MeterTurnRecord } from "./types.ts";

const TRAILING_HISTORY_KEYS = new Set(["messages", "input", "contents"]);

function canonicalSerialize(value: unknown, isTopLevel = false): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value) ?? "null";
  }

  if (Array.isArray(value)) {
    const items = value.map((item) => canonicalSerialize(item, false));
    return `[${items.join(",")}]`;
  }

  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).filter((key) => record[key] !== undefined);
  keys.sort((a, b) => {
    if (isTopLevel) {
      const aTrailing = TRAILING_HISTORY_KEYS.has(a) ? 1 : 0;
      const bTrailing = TRAILING_HISTORY_KEYS.has(b) ? 1 : 0;
      if (aTrailing !== bTrailing) {
        return aTrailing - bTrailing;
      }
    }
    return a < b ? -1 : a > b ? 1 : 0;
  });

  const parts = keys.map((key) => `${JSON.stringify(key)}:${canonicalSerialize(record[key], false)}`);
  return `{${parts.join(",")}}`;
}

export function serializePayloadForPrefix(payload: unknown): string {
  if (typeof payload === "string") {
    return payload;
  }
  return canonicalSerialize(payload, true);
}

export function computeCommonPrefixChars(a: string, b: string): number {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a.charCodeAt(i) === b.charCodeAt(i)) {
    i += 1;
  }
  return i;
}

interface MeterOptions {
  metricsPath?: string;
  safeRoot?: string;
}

export interface OwnCacheMeterOptions extends MeterOptions {
  maxHistory?: number;
}

class CacheMeter {
  private readonly metricsPath?: string;
  private readonly safeRoot?: string;
  private turnCount = 0;
  private cumulativePromptTokens = 0;
  private cumulativeCacheHitTokens = 0;
  private warmTurns = 0;
  private warmPromptTokens = 0;
  private warmCacheHitTokens = 0;
  private lastTurnHitRate = 0;
  private lastFlushCount = 0;
  private lastFaultCount = 0;
  private lastPinnedCount = 0;
  private lastFoldedCount = 0;

  constructor(options: MeterOptions = {}) {
    this.metricsPath = options.metricsPath;
    this.safeRoot = options.safeRoot;
  }

  protected accumulate(promptTokens: number, cacheHitTokens: number): void {
    const hitRate = promptTokens > 0 ? cacheHitTokens / promptTokens : 0;
    this.turnCount += 1;
    this.cumulativePromptTokens += promptTokens;
    this.cumulativeCacheHitTokens += cacheHitTokens;
    this.lastTurnHitRate = hitRate;

    if (this.turnCount > 1) {
      this.warmTurns += 1;
      this.warmPromptTokens += promptTokens;
      this.warmCacheHitTokens += cacheHitTokens;
    }
  }

  protected record<T extends { lcpTokens: number } | { source: "provider" }>(
    promptTokens: number, cacheHitTokens: number, snapshot: MeterSnapshotInput, detail: T,
  ) {
    this.accumulate(promptTokens, cacheHitTokens);
    if (snapshot.flushCount !== undefined) this.lastFlushCount = snapshot.flushCount;
    if (snapshot.faultCount !== undefined) this.lastFaultCount = snapshot.faultCount;
    if (snapshot.pinnedCount !== undefined) this.lastPinnedCount = snapshot.pinnedCount;
    if (snapshot.foldedCount !== undefined) this.lastFoldedCount = snapshot.foldedCount;

    const cumulativeHitRate =
      this.cumulativePromptTokens > 0
        ? this.cumulativeCacheHitTokens / this.cumulativePromptTokens
        : 0;

    const record = {
      turn: this.turnCount,
      timestamp: new Date().toISOString(),
      promptTokens,
      ...detail,
      cacheHitTokens,
      hitRate: this.lastTurnHitRate,
      isFirstTurn: this.turnCount === 1,
      didFlush: snapshot.didFlush ?? false,
      cumulativePromptTokens: this.cumulativePromptTokens,
      cumulativeCacheHitTokens: this.cumulativeCacheHitTokens,
      cumulativeHitRate,
      flushCount: this.lastFlushCount,
      faultCount: this.lastFaultCount,
      pinnedCount: this.lastPinnedCount,
      foldedCount: this.lastFoldedCount,
    };

    if (this.metricsPath) {
      appendLineSafeNoFollow(this.metricsPath, `${JSON.stringify(record)}\n`, this.safeRoot);
    }

    return record;
  }

  getStats(): MeterStats {
    return {
      turns: this.turnCount,
      lastTurnHitRate: this.lastTurnHitRate,
      cumulativePromptTokens: this.cumulativePromptTokens,
      cumulativeCacheHitTokens: this.cumulativeCacheHitTokens,
      cumulativeHitRate:
        this.cumulativePromptTokens > 0
          ? this.cumulativeCacheHitTokens / this.cumulativePromptTokens
          : 0,
      warmTurns: this.warmTurns,
      warmCumulativeHitRate:
        this.warmPromptTokens > 0 ? this.warmCacheHitTokens / this.warmPromptTokens : 0,
      flushCount: this.lastFlushCount,
      faultCount: this.lastFaultCount,
      pinnedCount: this.lastPinnedCount,
      foldedCount: this.lastFoldedCount,
    };
  }

  reset(): void {
    this.turnCount = 0;
    this.cumulativePromptTokens = 0;
    this.cumulativeCacheHitTokens = 0;
    this.warmTurns = 0;
    this.warmPromptTokens = 0;
    this.warmCacheHitTokens = 0;
    this.lastTurnHitRate = 0;
    this.lastFlushCount = 0;
    this.lastFaultCount = 0;
    this.lastPinnedCount = 0;
    this.lastFoldedCount = 0;
  }
}

interface ProviderUsage {
  input: number;
  cacheRead: number;
  cacheWrite: number;
}

// Pi and OMP report uncached input, cache reads and cache writes separately.
// Corrupt usage counts as none, because every caller already skips a response without usage.
export function providerPromptTokens(usage: ProviderUsage): number {
  const parts = [usage.input, usage.cacheRead, usage.cacheWrite];
  return parts.every((n) => Number.isFinite(n) && n >= 0) ? parts.reduce((sum, n) => sum + n, 0) : 0;
}

export class ProviderUsageMeter extends CacheMeter {
  restoreUsage(usage: ProviderUsage): void {
    const prompt = providerPromptTokens(usage);
    if (prompt > 0) this.accumulate(prompt, usage.cacheRead);
  }

  recordUsage(usage: ProviderUsage, snapshot: MeterSnapshotInput = {}) {
    const prompt = providerPromptTokens(usage);
    if (!(prompt > 0)) return;
    return this.record(prompt, usage.cacheRead, snapshot, {
      source: "provider", cacheWriteTokens: usage.cacheWrite,
    });
  }
}

/**
 * Own-cache accounting per arXiv:2611.22238:
 * Measures H_t = min(P_t, LCP_t) strictly against this session's own prior outbound payloads.
 */
export class OwnCacheMeter extends CacheMeter {
  private readonly maxHistory: number;
  private priorPrompts: string[] = [];

  constructor(options: OwnCacheMeterOptions = {}) {
    super(options);
    this.maxHistory = options.maxHistory ?? 8;
  }

  recordRequest(payload: unknown, snapshot: MeterSnapshotInput = {}): MeterTurnRecord {
    const serialized = serializePayloadForPrefix(payload);
    const promptTokens = estimateTextTokens(serialized);

    let maxLcpChars = 0;
    for (const prior of this.priorPrompts) {
      const common = computeCommonPrefixChars(serialized, prior);
      if (common > maxLcpChars) {
        maxLcpChars = common;
      }
    }

    const lcpTokens = Math.floor(maxLcpChars / 4);
    const cacheHitTokens = Math.min(promptTokens, lcpTokens);
    this.priorPrompts.push(serialized);
    if (this.priorPrompts.length > this.maxHistory) {
      this.priorPrompts.shift();
    }
    return this.record(promptTokens, cacheHitTokens, snapshot, { lcpTokens });
  }

  override reset(): void {
    super.reset();
    this.priorPrompts = [];
  }
}
