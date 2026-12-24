import { computeHotStartIndex } from "./engine.ts";
import {
  computeAdaptiveMinBatchTokens,
  DEFAULT_ENGINE_SETTINGS,
  detectGateMode,
  estimateMessageTokens,
} from "./gate.ts";
import { applyHsaEmptyWrapper } from "./hsa.ts";
import { countLines, extractArtifactInfo, formatByteSize, formatRefId, sliceTextLines, VirtualContextStore } from "./store.ts";
import type {
  CallDescriber,
  ContextEngine,
  EmergencyFoldEstimate,
  EngineConfig,
  EngineConfigInput,
  EngineStats,
  ForceBatchFoldResult,
  GateDecision,
  Generation,
  GenerationCheckpoint,
  GenerationSegment,
  PageInResult,
  ProjectMessagesResult,
  RecordToolResultInput,
  RecordToolResultOutput,
  RuntimeContextInfo,
  VctxMessageLike,
} from "./types.ts";

// Hot turns are re-billed at full price on every flush, so v2 keeps far fewer than v1's 30%.
const HOT_RATIO = 0.13;
// Fetching a result back costs a whole extra request, so small ones stay readable. In the replay the
// bill is flat from 240 to 1,600 characters, so this keeps as much as it can without paying for it.
const INLINE_CHARS = 1_000;
// Code is archived much sooner: the title and trail already say what it did.
const HIDDEN_CODE_CHARS = 240;
const INLINE_ERROR_CHARS = 2_000;
// Only the latest result of these tools matters, and the model steers by it.
const STATE_TOOLS = new Set(["todo"]);
const FAULT_LINE_CHARS = 30;
const FAULT_CHARS = 400;

interface CallBlock {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  intent?: string;
}

interface PendingRef {
  refId: string;
  text: string;
  images: Array<{ data: string; mimeType: string }>;
  /** False when the capsule still shows the whole output and only the code was archived. */
  outputMoved: boolean;
}

interface FoldPlan {
  generation: Generation;
  refs: PendingRef[];
  /** Tokens removed from the prompt (B). */
  saved: number;
  /** Tokens from the first changed message onward, billed at full price once (S). */
  rewritten: number;
}

interface Analysis {
  plan?: FoldPlan;
  totalTokens: number;
  turnsSinceFlush: number;
}

function blocksOf(message: VctxMessageLike): Array<Record<string, unknown>> {
  if (typeof message.content === "string") return [{ type: "text", text: message.content }];
  if (!Array.isArray(message.content)) return [];
  return message.content.filter((b): b is Record<string, unknown> => b !== null && typeof b === "object");
}

function textOf(message: VctxMessageLike): string {
  return blocksOf(message)
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text as string)
    .join("\n");
}

function callsOf(message: VctxMessageLike): CallBlock[] {
  return blocksOf(message)
    .filter((b) => b.type === "toolCall" && typeof b.id === "string")
    .map((b) => ({
      id: b.id as string,
      name: typeof b.name === "string" ? b.name : "tool",
      arguments: (b.arguments ?? {}) as Record<string, unknown>,
      ...(typeof b.intent === "string" && { intent: b.intent }),
    }));
}

/** Identity that survives cloning, resuming and branching. */
function keyOf(message: VctxMessageLike): string {
  if (message.role === "toolResult") return `result:${message.toolCallId}`;
  const call = message.role === "assistant" ? callsOf(message)[0] : undefined;
  if (call) return `call:${call.id}`;
  const stamp = (message as { timestamp?: unknown }).timestamp;
  return `${message.role}@${stamp ?? JSON.stringify(message.content)}`;
}

function distinctiveLines(text: string): string[] {
  return text.split("\n").map((l) => l.trim()).filter((l) => l.length >= FAULT_LINE_CHARS);
}

function isGenerationCheckpoint(value: unknown): value is GenerationCheckpoint {
  const v = value as GenerationCheckpoint | null;
  return v !== null && typeof v === "object" && v.version === 2 && typeof v.sessionId === "string" && Array.isArray(v.generation?.segments);
}

/**
 * v2 engine: retires whole closed turns into append-only capsules.
 *
 * Layout is [system][frozen capsules][newest capsule][hot turns]. A capsule is never rewritten,
 * so a flush re-bills only the newest capsule and the hot turns behind it. Folding a turn whole
 * also covers what v1 cannot touch (model-written code, reasoning, screenshots) and never leaves
 * a call without its result.
 */
export class GenerationalEngine implements ContextEngine {
  readonly config: EngineConfig;
  readonly store: VirtualContextStore;
  private readonly describe: CallDescriber;
  private generations: Generation[] = [];
  private foldedLines = new Set<string>();
  private nextRefSeq = 1;
  private faultCount = 0;

  constructor(config: EngineConfigInput, describe: CallDescriber = () => undefined) {
    this.config = { ...DEFAULT_ENGINE_SETTINGS, ...config };
    this.store = new VirtualContextStore(this.config.storageRoot, this.config.sessionId);
    this.describe = describe;
    this.nextRefSeq = this.store.getMaxRefSeq() + 1;
  }

  recordAndWrapToolResult(input: RecordToolResultInput): RecordToolResultOutput {
    const hsa = this.config.enableHsaEmptyWrap
      ? applyHsaEmptyWrapper(input.toolName, input.content, input.isError)
      : undefined;
    if (!input.parentToolCallId && this.foldedLines.size > 0) {
      // Match returning content by its text. The command that brings it back is rarely the same.
      let back = 0;
      for (const line of new Set(distinctiveLines(textOf({ role: "toolResult", content: input.content })))) {
        if (this.foldedLines.has(line)) back += line.length;
      }
      if (back >= FAULT_CHARS) this.faultCount += 1;
    }
    return { wrappedContent: hsa?.wrapped ? hsa.content : undefined, didWrapHsa: hsa?.wrapped ?? false, detectedFault: false };
  }

  projectMessages<T extends VctxMessageLike>(messages: readonly T[], runtime: RuntimeContextInfo): ProjectMessagesResult<T> {
    const analysis = this.analyze(messages, runtime);
    const gateDecision = this.gate(analysis, runtime);
    const generation =
      runtime.allowFlush !== false && gateDecision.shouldFlush && analysis.plan
        ? this.commit(analysis.plan, messages)
        : undefined;
    const projected = this.apply(messages);
    return {
      messages: projected,
      didFlush: generation !== undefined,
      didModify: projected.length !== messages.length || projected.some((m, i) => m !== messages[i]),
      foldedInBatch: generation?.results ?? 0,
      reclaimedTokens: generation?.saved ?? 0,
      gateDecision,
      checkpoint: generation && this.checkpoint(generation),
    };
  }

  canEmergencyFold<T extends VctxMessageLike>(messages: readonly T[], runtime: RuntimeContextInfo): EmergencyFoldEstimate {
    const { plan, totalTokens } = this.analyze(messages, runtime);
    const saved = plan?.saved ?? 0;
    const after = totalTokens - saved;
    const minBatch = runtime.minBatchTokens ?? this.config.minBatchTokens;
    return {
      canFold: saved > 0 && (saved >= minBatch || totalTokens >= runtime.contextWindow * 0.95) && after < runtime.contextWindow * 0.92,
      candidateCount: plan?.generation.results ?? 0,
      reclaimableTokens: saved,
      projectedTokensBefore: totalTokens,
      projectedTokensAfter: after,
    };
  }

  forceBatchFold<T extends VctxMessageLike>(messages: readonly T[], runtime: RuntimeContextInfo): ForceBatchFoldResult<T> {
    const { plan } = this.analyze(messages, runtime);
    const generation = plan && this.commit(plan, messages);
    return {
      messages: this.apply(messages),
      didFlush: generation !== undefined,
      foldedCount: generation?.results ?? 0,
      reclaimedTokens: generation?.saved ?? 0,
      checkpoint: generation && this.checkpoint(generation),
    };
  }

  pageInAndPin(id: string, startLine?: number, endLine?: number, startByteOffset?: number): PageInResult {
    const refId = id.trim();
    const maxBytes = this.config.maxReadRefBytes > 0 ? this.config.maxReadRefBytes : undefined;
    const isManifest = refId === "manifest";
    const generation = this.generations.find((g) => g.id === refId);
    const read = isManifest || generation
      ? sliceTextLines(generation ? this.capsuleText(generation) : this.getManifestText(), startLine, endLine, maxBytes, startByteOffset)
      : this.store.readRef(refId, startLine, endLine, { maxBytes, startByteOffset });
    const offset = read.nextByteOffset === undefined ? "" : `, startByteOffset=${read.nextByteOffset}`;
    const more = read.nextStartLine === undefined ? "" : `\n[... truncated | Call read_ref("${refId}", startLine=${read.nextStartLine}${offset}) for the rest]`;
    return {
      found: read.found,
      isManifest,
      refId,
      text: read.found
        ? `[Ref #${refId} | lines ${read.startLine}-${read.endLine} of ${read.totalLines}]\n${read.text}${more}`
        : read.error ?? `Reference "${refId}" not found.`,
      pinned: false,
      faultRecorded: false,
      truncated: read.truncated,
      nextStartLine: read.nextStartLine,
      nextByteOffset: read.nextByteOffset,
    };
  }

  /** Whole turns retire in order, so there is nothing to pin: restored content lives in the hot tail. */
  getPinnedArtifacts(): string[] {
    return [];
  }

  unpinArtifact(): boolean {
    return false;
  }

  getManifestText(): string {
    return this.generations.map((g) => this.capsuleText(g)).join("\n\n") || "No turns archived yet.";
  }

  getStats(): EngineStats {
    const sum = (pick: (g: Generation) => number) => this.generations.reduce((n, g) => n + pick(g), 0);
    return {
      sessionId: this.config.sessionId,
      mode: this.config.mode,
      refsCount: sum((g) => g.refIds.length),
      foldedCount: sum((g) => g.results),
      pinnedCount: 0,
      flushCount: this.generations.length,
      faultCount: this.faultCount,
      tokensSavedTotal: sum((g) => g.saved),
      pinnedArtifacts: [],
    };
  }

  /** Each checkpoint carries only its own generation, so the session log grows linearly. */
  exportCheckpoint(): GenerationCheckpoint | undefined {
    const last = this.generations.at(-1);
    return last && this.checkpoint(last);
  }

  restoreFromCheckpoints(entries: readonly unknown[]): boolean {
    const byId = new Map<string, Generation>();
    for (const entry of entries) {
      if (isGenerationCheckpoint(entry) && entry.sessionId === this.config.sessionId) byId.set(entry.generation.id, entry.generation);
    }
    this.generations = [...byId.values()];
    let maxCheckpointSeq = 0;
    for (const refId of this.generations.flatMap((g) => g.refIds)) {
      const m = /^obs_(\d+)$/.exec(refId);
      if (m) {
        const seq = Number(m[1]);
        if (Number.isSafeInteger(seq) && seq > maxCheckpointSeq) {
          maxCheckpointSeq = seq;
        }
      }
    }
    this.nextRefSeq = Math.max(this.store.getMaxRefSeq(), maxCheckpointSeq) + 1;
    this.foldedLines.clear();
    for (const refId of this.generations.flatMap((g) => g.refIds)) {
      const ref = this.store.readRef(refId);
      if (ref.found) for (const line of distinctiveLines(ref.text)) this.foldedLines.add(line);
    }
    return this.generations.length > 0;
  }

  private checkpoint(generation: Generation): GenerationCheckpoint {
    return { version: 2, sessionId: this.config.sessionId, generation };
  }

  private capsuleText(generation: Generation): string {
    return generation.segments.map((s) => textOf(s.replacement[1]!)).join("\n");
  }

  /** Locates every segment that is still in this history. Compacted or abandoned turns drop out. */
  private locate(messages: readonly VctxMessageLike[]): Array<{ start: number; end: number; segment: GenerationSegment }> {
    if (this.generations.length === 0) return [];
    const index = new Map(messages.map((m, i) => [keyOf(m), i]));
    const found = [];
    for (const segment of this.generations.flatMap((g) => g.segments)) {
      const start = index.get(segment.first);
      const end = index.get(segment.last);
      if (start !== undefined && end !== undefined && end - start + 1 === segment.count) found.push({ start, end: end + 1, segment });
    }
    return found;
  }

  private apply<T extends VctxMessageLike>(messages: readonly T[]): T[] {
    const out: T[] = [];
    let cursor = 0;
    for (const { start, end, segment } of this.locate(messages)) {
      out.push(...messages.slice(cursor, start), ...(segment.replacement as T[]));
      cursor = end;
    }
    out.push(...messages.slice(cursor));
    return out;
  }

  private tokens(message: VctxMessageLike, charsPerToken: number): number {
    // Provider-reported output includes hidden reasoning, which stays in the prompt but not in the text.
    const output = (message as { usage?: { output?: number } }).usage?.output;
    return message.role === "assistant" && output ? output : estimateMessageTokens(message, charsPerToken);
  }

  private analyze(messages: readonly VctxMessageLike[], runtime: RuntimeContextInfo): Analysis {
    const cpt = runtime.charsPerToken ?? 4;
    const raw = messages.map((m) => (m.role === "system" && runtime.systemPromptTokens !== undefined ? 0 : this.tokens(m, cpt)));
    const located = this.locate(messages);
    let frozen = 0;
    let prefix = runtime.systemPromptTokens ?? 0;
    for (const { start, end, segment } of located) {
      for (let i = frozen; i < start; i++) prefix += raw[i]!;
      prefix += segment.replacement.reduce((n, m) => n + estimateMessageTokens(m, cpt), 0);
      frozen = end;
    }
    const live = raw.slice(frozen).reduce((n, t) => n + t, 0);
    const flushedAt = this.generations.at(-1)?.flushedAt;
    let turnsSinceFlush = 0;
    for (let i = messages.length - 1; i >= 0 && keyOf(messages[i]!) !== flushedAt; i--) {
      if (messages[i]!.role === "assistant") turnsSinceFlush += 1;
    }

    const hotTokens = Math.floor(runtime.contextWindow * Math.min(this.config.hotWindowMaxRatio, HOT_RATIO));
    let cut = this.config.hotWindowTurns <= 0 ? messages.length : computeHotStartIndex(messages, this.config.hotWindowTurns, {
      projectedTokensPerMessage: raw,
      maxHotTokens: hotTokens,
      minHotTurns: this.config.minHotWindowTurns,
    });
    // A late result keeps its call hot, so no pair is ever split.
    const pending = new Set(messages.slice(cut).filter((m) => m.role === "toolResult").map((m) => m.toolCallId));
    for (let i = frozen; i < cut; i++) {
      if (callsOf(messages[i]!).some((c) => pending.has(c.id))) cut = i;
    }

    const plan = cut > frozen ? this.plan(messages, raw, frozen, cut, cpt) : undefined;
    if (plan) {
      let before = 0;
      const firstChanged = messages.findIndex((m) => keyOf(m) === plan.generation.segments[0]!.first);
      for (let i = frozen; i < firstChanged; i++) before += raw[i]!;
      plan.rewritten = live - before - plan.saved;
    }
    return { plan, totalTokens: prefix + live, turnsSinceFlush };
  }

  private plan(messages: readonly VctxMessageLike[], raw: readonly number[], from: number, to: number, cpt: number): FoldPlan | undefined {
    const id = `gen_${String(this.generations.length + 1).padStart(3, "0")}`;
    const results = new Map(messages.slice(from, to).filter((m) => m.role === "toolResult").map((m) => [m.toolCallId!, m]));
    const latestState = new Map<string, string>();
    for (const m of messages.slice(from, to)) for (const c of callsOf(m)) if (STATE_TOOLS.has(c.name)) latestState.set(c.name, c.id);
    const refs: PendingRef[] = [];
    const segments: GenerationSegment[] = [];
    let saved = 0;
    let folded = 0;
    let seq = this.nextRefSeq;
    const foldable = (i: number) => messages[i]!.role === "assistant" || messages[i]!.role === "toolResult";

    for (let start = from; start < to; start++) {
      if (!foldable(start)) continue;
      let end = start;
      while (end < to && foldable(end)) end++;
      const span = messages.slice(start, end);
      const segmentRefs: PendingRef[] = [];
      let moved = 0;
      const lines = [segments.length > 0
        ? `[${id}, continued]`
        : `[${id}: earlier turns, archived. Full code and output of each #ref is in ${this.store.refsDir}/<ref>.txt; read or search those files, or call read_ref.]`];
      for (const message of span) {
        if (message.role !== "assistant") continue;
        const said = textOf(message).trim();
        if (said) lines.push(`said: ${said}`);
        for (const call of callsOf(message)) {
          const ref = this.renderCall(call, results.get(call.id), formatRefId(seq), latestState.get(call.name) === call.id, lines);
          if (ref) {
            segmentRefs.push(ref);
            seq += 1;
            if (ref.outputMoved) moved += 1;
          }
        }
      }
      const source = span.find((m) => m.role === "assistant");
      const replacement = source && this.replacement(source, `vctx_${id}_${segments.length}`, id, lines.join("\n"));
      const gain = replacement
        ? raw.slice(start, end).reduce((n, t) => n + t, 0) - replacement.reduce((n, m) => n + estimateMessageTokens(m, cpt), 0)
        : 0;
      if (replacement && gain > 0) {
        segments.push({ first: keyOf(span[0]!), last: keyOf(span.at(-1)!), count: span.length, replacement });
        refs.push(...segmentRefs);
        saved += gain;
        folded += moved;
      } else {
        seq -= segmentRefs.length;
      }
      start = end;
    }
    if (segments.length === 0) return undefined;
    return {
      generation: { id, segments, refIds: refs.map((r) => r.refId), results: folded, saved: Math.round(saved), flushedAt: "" },
      refs,
      saved,
      rewritten: 0,
    };
  }

  private renderCall(call: CallBlock, result: VctxMessageLike | undefined, refId: string, isLatestState: boolean, lines: string[]): PendingRef | undefined {
    const output = result ? textOf(result).trim() : "";
    const images = result
      ? blocksOf(result).filter((b) => b.type === "image" && typeof b.data === "string").map((b) => ({ data: b.data as string, mimeType: String(b.mimeType ?? "image/png") }))
      : [];
    const { title: ownTitle } = call.arguments;
    const title = (typeof ownTitle === "string" && ownTitle) || call.intent || extractArtifactInfo(call.name, call.arguments).summaryTarget;
    const trail = this.describe(call, result);
    const args = typeof call.arguments.code === "string" ? call.arguments.code : JSON.stringify(call.arguments);
    // An outdated plan beside the current one could be followed by mistake.
    const outdated = STATE_TOOLS.has(call.name) && !isLatestState;
    const limit = result?.isError || isLatestState ? INLINE_ERROR_CHARS : outdated ? 0 : INLINE_CHARS;
    const fits = output.length <= limit;
    const needsRef = !fits || images.length > 0 || args.length > HIDDEN_CODE_CHARS;
    const parts = [`${needsRef ? `#${refId} ` : ""}${call.name}: ${title}`];
    if (trail) parts.push(trail);
    if (!fits) parts.push(`${countLines(output)} lines, ${formatByteSize(Buffer.byteLength(output))}`);
    if (images.length > 0) parts.push(`${images.length} image${images.length === 1 ? "" : "s"}: ${refId}*.${extensionOf(images[0]!.mimeType)}`);
    let line = parts.join(" | ");
    if (!result) line += " => no result recorded";
    else if (result.isError) line += ` => ERROR ${output.slice(0, limit)}`;
    else if (fits) line += ` => ${output || "(empty)"}`;
    lines.push(line);
    return needsRef ? { refId, text: `${args}\n\n--- output ---\n${output}`, images, outputMoved: !fits || images.length > 0 } : undefined;
  }

  /**
   * Capsules quote tool output, so they travel as a tool result. A user or system message would
   * give that text authority it must not have.
   */
  private replacement(source: VctxMessageLike, callId: string, generationId: string, text: string): [VctxMessageLike, VctxMessageLike] {
    const kept: Record<string, unknown> = {};
    // Everything else, notably the provider's stored copy of the original output, must not be replayed.
    for (const field of ["api", "provider", "model", "usage", "timestamp"]) {
      const value = (source as unknown as Record<string, unknown>)[field];
      if (value !== undefined) kept[field] = value;
    }
    const call = { ...kept, role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: callId, name: "read_ref", arguments: { id: generationId } }] };
    const result = { role: "toolResult", toolCallId: callId, toolName: "read_ref", content: [{ type: "text", text }], isError: false, timestamp: kept.timestamp };
    return [call as VctxMessageLike, result as VctxMessageLike];
  }

  private commit(plan: FoldPlan, messages: readonly VctxMessageLike[]): Generation {
    for (const ref of plan.refs) {
      this.store.writeRef(ref.refId, ref.text);
      ref.images.forEach((image, i) => {
        this.store.writeAttachment(`${ref.refId}${i === 0 ? "" : `-${i + 1}`}.${extensionOf(image.mimeType)}`, Buffer.from(image.data, "base64"));
      });
      for (const line of distinctiveLines(ref.text)) this.foldedLines.add(line);
    }
    this.nextRefSeq += plan.refs.length;
    const generation = { ...plan.generation, flushedAt: keyOf(messages.at(-1)!) };
    this.generations.push(generation);
    return generation;
  }

  /**
   * Renewal rule. Foldable tokens grow roughly linearly after a flush, so the rent already paid on
   * them is c * B * n / 2. Flushing costs (w - c) * S once. Total cost is lowest when the two are
   * equal, and near that point it is flat, so neither session length nor batch size is guessed.
   */
  private gate({ plan, totalTokens, turnsSinceFlush }: Analysis, runtime: RuntimeContextInfo): GateDecision {
    const window = runtime.contextWindow;
    const mode = detectGateMode(runtime, this.config.mode);
    const c = runtime.cachePriceRatio ?? this.config.cachePriceRatio;
    const w = runtime.cacheWriteMultiplier ?? 1;
    const B = plan?.saved ?? 0;
    const S = plan?.rewritten ?? 0;
    const rent = (c * B * turnsSinceFlush) / 2;
    const penalty = (w - c) * S;
    const decide = (shouldFlush: boolean, reason: GateDecision["reason"]): GateDecision => ({
      shouldFlush, mode, reason, coldTokensB: B, suffixTokensS: S, totalTokens, contextWindow: window,
      expectedSavings: mode === "api" ? rent : 0, recomputePenalty: mode === "api" ? penalty : 0,
    });
    if (!plan) return decide(false, "no_candidates");
    const full = mode === "api" ? ("hard_ceiling" as const) : ("local_high_water" as const);
    if (totalTokens >= window * 0.95) return decide(true, full);
    if (mode === "api" && rent >= penalty) return decide(true, "break_even");
    if (totalTokens < window * (mode === "api" ? this.config.hardCeilingRatio : this.config.localHighWaterRatio)) {
      return decide(false, mode === "api" ? "not_profitable" : "below_high_water");
    }
    // Near the ceiling, still demand a real batch so one turn at a time never thrashes the cache.
    const minBatch = runtime.minBatchTokens ?? computeAdaptiveMinBatchTokens(window, this.config.minBatchTokens);
    return B >= minBatch ? decide(true, full) : decide(false, "below_min_batch");
  }
}

function extensionOf(mimeType: string): string {
  return /^image\/([a-z0-9]+)$/i.exec(mimeType)?.[1]?.toLowerCase() ?? "bin";
}
