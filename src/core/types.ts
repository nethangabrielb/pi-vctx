import type { VirtualContextStore } from "./store.ts";

export type GateMode = "auto" | "api" | "local";
export type ResolvedGateMode = "api" | "local";

export interface VctxTextBlock {
  readonly type: "text";
  readonly text: string;
}

export interface VctxImageBlock {
  readonly type: "image";
  readonly data: string;
  readonly mimeType: string;
}

export interface VctxGenericBlock {
  readonly type: string;
}

export type VctxContentBlock = VctxTextBlock | VctxImageBlock | VctxGenericBlock;

export interface VctxMessageLike {
  readonly role: string;
  readonly content?: unknown;
  readonly toolCallId?: string;
  readonly toolName?: string;
  readonly isError?: boolean;
}

export interface VctxToolResultLike extends VctxMessageLike {
  readonly role: "toolResult";
  readonly toolCallId: string;
  readonly toolName?: string;
  readonly isError?: boolean;
  readonly content?: unknown;
}

export interface EngineConfig {
  sessionId: string;
  storageRoot: string;
  hotWindowTurns: number;
  minHotWindowTurns: number;
  hotWindowMaxRatio: number;
  minBatchTokens: number;
  estimatedRemainingTurns: number;
  cachePriceRatio: number;
  hardCeilingRatio: number;
  localHighWaterRatio: number;
  minFoldableTokens: number;
  mode: GateMode;
  enableHsaEmptyWrap: boolean;
  /** Maximum UTF-8 bytes returned by a single read_ref call (0 disables cap). */
  maxReadRefBytes: number;
}

export type EngineConfigInput = Partial<EngineConfig> & {
  sessionId: string;
  storageRoot: string;
};

export interface RefRecord {
  refId: string;
  toolCallId: string;
  toolName: string;
  artifactKey: string;
  summaryTarget: string;
  filePath: string;
  lines: number;
  bytes: number;
  estimatedTokens: number;
  isError: boolean;
  foldable: boolean;
  createdAt: string;
  handle: string;
}

export type ManifestStatus = "resident" | "folded" | "pinned" | "error";

export interface ManifestEntry {
  seq: number;
  refId: string;
  toolCallId: string;
  toolName: string;
  artifactKey: string;
  summaryTarget: string;
  lines: number;
  bytes: number;
  isError: boolean;
  status: ManifestStatus;
  timestamp: string;
}

export interface FoldedState {
  foldedMap: Record<string, string>;
  pinnedArtifacts: string[];
}

export interface EngineCheckpoint extends FoldedState {
  version: 1;
  sessionId: string;
  nextRefSeq: number;
  refs: Record<string, RefRecord>;
  toolCallToRef: Record<string, string>;
  manifest: ManifestEntry[];
  flushCount: number;
  faultCount: number;
  tokensSavedTotal: number;
}

/** What changed since the checkpoint entry `base`. Maps and lists hold only new or changed items. */
export interface CheckpointDelta {
  version: 1;
  /** Tells a change from a full checkpoint. The version is that of the engine, and 2 is the generational one. */
  kind: "delta";
  id: string;
  base: string;
  sessionId: string;
  nextRefSeq: number;
  flushCount: number;
  faultCount: number;
  tokensSavedTotal: number;
  foldedMap?: Record<string, string>;
  refs?: Record<string, RefRecord>;
  toolCallToRef?: Record<string, string>;
  manifest?: ManifestEntry[];
  pinned?: string[];
  unpinned?: string[];
}

export interface RuntimeContextInfo {
  contextWindow: number;
  provider?: string;
  baseUrl?: string;
  modelId?: string;
  systemPromptTokens?: number;
  /** Optional runtime cache-read / input price ratio (e.g. model.cost.cacheRead / model.cost.input). */
  cachePriceRatio?: number;
  /** Optional runtime cache-write / input multiplier (e.g. 1.25 on Anthropic; defaults to 1.0). */
  cacheWriteMultiplier?: number;
  /** Optional adaptive minBatchTokens override derived from the active effective context window. */
  minBatchTokens?: number;
  /** Optional empirical chars-per-token ratio calibrated from provider usage (defaults to 4.0). */
  charsPerToken?: number;
  /** True when the active model reports non-zero API billing rates (distinguishes LAN proxies from free local rigs). */
  hasModelCost?: boolean;
  allowFlush?: boolean;
}

export type GateDecisionReason =
  | "break_even"
  | "hard_ceiling"
  | "local_high_water"
  | "below_min_batch"
  | "not_profitable"
  | "below_high_water"
  | "no_candidates";

export interface GateDecision {
  shouldFlush: boolean;
  mode: ResolvedGateMode;
  reason: GateDecisionReason;
  coldTokensB: number;
  suffixTokensS: number;
  totalTokens: number;
  contextWindow: number;
  expectedSavings: number;
  recomputePenalty: number;
}

export interface RecordToolResultInput {
  toolCallId: string;
  toolName: string;
  input: Record<string, unknown>;
  content: readonly VctxContentBlock[];
  isError: boolean;
  parentToolCallId?: string;
}

export interface RecordToolResultOutput {
  refRecord?: RefRecord;
  wrappedContent?: VctxTextBlock[];
  didWrapHsa: boolean;
  detectedFault: boolean;
  pinnedArtifactKey?: string;
}

export interface ProjectMessagesResult<TMessage extends VctxMessageLike> {
  messages: TMessage[];
  didFlush: boolean;
  didModify: boolean;
  foldedInBatch: number;
  reclaimedTokens: number;
  gateDecision: GateDecision;
  checkpoint?: AnyCheckpoint;
}

export interface EmergencyFoldEstimate {
  canFold: boolean;
  candidateCount: number;
  reclaimableTokens: number;
  projectedTokensBefore: number;
  projectedTokensAfter: number;
}

export interface ForceBatchFoldResult<TMessage extends VctxMessageLike> {
  messages: TMessage[];
  didFlush: boolean;
  foldedCount: number;
  reclaimedTokens: number;
  checkpoint?: AnyCheckpoint;
}

export interface PageInResult {
  found: boolean;
  isManifest: boolean;
  refId: string;
  text: string;
  ref?: RefRecord;
  artifactKey?: string;
  pinned: boolean;
  faultRecorded: boolean;
  truncated?: boolean;
  nextStartLine?: number;
  nextByteOffset?: number;
  checkpoint?: AnyCheckpoint;
}

export interface EngineStats {
  sessionId: string;
  mode: GateMode;
  refsCount: number;
  foldedCount: number;
  pinnedCount: number;
  flushCount: number;
  faultCount: number;
  tokensSavedTotal: number;
  pinnedArtifacts: string[];
}

/** A run of messages replaced by one read_ref call and its result. */
export interface GenerationSegment {
  first: string;
  last: string;
  count: number;
  replacement: VctxMessageLike[];
}

/** One flush. Never changes once written, which is what keeps the prefix cached. */
export interface Generation {
  id: string;
  segments: GenerationSegment[];
  refIds: string[];
  /** Results whose output now lives only on disk. */
  results: number;
  saved: number;
  /** Key of the newest message when this generation was cut. */
  flushedAt: string;
}

export interface GenerationCheckpoint {
  version: 2;
  sessionId: string;
  generation: Generation;
}

export type AnyCheckpoint = EngineCheckpoint | GenerationCheckpoint;

/** Host hook: one line on what a call did, from metadata the core cannot know about. */
export type CallDescriber = (
  call: { name: string; arguments: Record<string, unknown>; intent?: string },
  result: VctxMessageLike | undefined,
) => string | undefined;

/** What a host adapter needs from an engine. */
export interface ContextEngine {
  readonly config: EngineConfig;
  readonly store: VirtualContextStore;
  recordAndWrapToolResult(input: RecordToolResultInput): RecordToolResultOutput;
  projectMessages<T extends VctxMessageLike>(messages: readonly T[], runtime: RuntimeContextInfo): ProjectMessagesResult<T>;
  pageInAndPin(refId: string, startLine?: number, endLine?: number, startByteOffset?: number): PageInResult;
  canEmergencyFold<T extends VctxMessageLike>(messages: readonly T[], runtime: RuntimeContextInfo): EmergencyFoldEstimate;
  forceBatchFold<T extends VctxMessageLike>(messages: readonly T[], runtime: RuntimeContextInfo): ForceBatchFoldResult<T>;
  unpinArtifact(artifactKey: string): boolean;
  getPinnedArtifacts(): string[];
  getManifestText(): string;
  getStats(): EngineStats;
  exportCheckpoint(): AnyCheckpoint | undefined;
  restoreFromCheckpoints(entries: readonly unknown[]): boolean;
}

export interface MeterSnapshotInput {
  didFlush?: boolean;
  flushCount?: number;
  faultCount?: number;
  pinnedCount?: number;
  foldedCount?: number;
}

export interface MeterTurnRecord {
  turn: number;
  timestamp: string;
  promptTokens: number;
  lcpTokens: number;
  cacheHitTokens: number;
  hitRate: number;
  isFirstTurn: boolean;
  didFlush: boolean;
  cumulativePromptTokens: number;
  cumulativeCacheHitTokens: number;
  cumulativeHitRate: number;
  flushCount: number;
  faultCount: number;
  pinnedCount: number;
  foldedCount: number;
}

export interface MeterStats {
  turns: number;
  lastTurnHitRate: number;
  cumulativePromptTokens: number;
  cumulativeCacheHitTokens: number;
  cumulativeHitRate: number;
  warmTurns: number;
  warmCumulativeHitRate: number;
  flushCount: number;
  faultCount: number;
  pinnedCount: number;
  foldedCount: number;
}
