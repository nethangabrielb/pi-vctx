import { randomUUID } from "node:crypto";
import type { CheckpointDelta, EngineCheckpoint, ManifestEntry } from "./types.ts";

type FlatRecord = Record<string, unknown>;

function isObject(value: unknown): value is FlatRecord {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function isFullCheckpoint(value: unknown): value is EngineCheckpoint {
  return (
    isObject(value) &&
    value.version === 1 &&
    typeof value.sessionId === "string" &&
    Number.isFinite(value.nextRefSeq) &&
    isObject(value.foldedMap) &&
    Array.isArray(value.pinnedArtifacts) &&
    isObject(value.refs) &&
    isObject(value.toolCallToRef) &&
    Array.isArray(value.manifest)
  );
}

export function isCheckpointDelta(value: unknown): value is CheckpointDelta {
  return (
    isObject(value) &&
    value.version === 1 &&
    value.kind === "delta" &&
    typeof value.id === "string" &&
    typeof value.base === "string" &&
    typeof value.sessionId === "string" &&
    Number.isFinite(value.nextRefSeq) &&
    typeof value.flushCount === "number" &&
    typeof value.faultCount === "number" &&
    typeof value.tokensSavedTotal === "number" &&
    [value.foldedMap, value.refs, value.toolCallToRef].every((map) => map === undefined || isObject(map)) &&
    [value.pinned, value.unpinned, value.manifest].every((list) => list === undefined || Array.isArray(list))
  );
}

/** An entry of the v2 engine, which a session has if it once ran with that engine. */
function isGenerationEntry(value: unknown): boolean {
  return isObject(value) && value.version === 2 && isObject(value.generation);
}

/** Full checkpoints carry no id, so the delta after one names it by its counters and sizes. */
function fullCheckpointId(state: EngineCheckpoint): string {
  return [
    "full",
    state.nextRefSeq,
    Object.keys(state.refs).length,
    Object.keys(state.foldedMap).length,
    state.pinnedArtifacts.length,
    state.manifest.length,
    state.flushCount,
    state.faultCount,
    state.tokensSavedTotal,
  ].join(":");
}

function sameFields(a: object, b: object): boolean {
  if (a === b) return true;
  const left = a as FlatRecord;
  const right = b as FlatRecord;
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length && keys.every((key) => Object.is(left[key], right[key]));
}

/** Entries of `next` that are new or differ. `undefined` if one was removed, which a delta cannot express. */
function changedEntries<T>(
  previous: Record<string, T>,
  next: Record<string, T>,
  same: (a: T, b: T) => boolean,
): Record<string, T> | undefined {
  const changed: Record<string, T> = {};
  let kept = 0;
  for (const [key, value] of Object.entries(next)) {
    const before = previous[key];
    if (before !== undefined) kept++;
    if (before === undefined || !same(before, value)) changed[key] = value;
  }
  return kept === Object.keys(previous).length ? changed : undefined;
}

/** The change from `previous` to `next`, or `undefined` if only a full checkpoint can express it. */
function diff(previous: EngineCheckpoint, base: string, next: EngineCheckpoint): CheckpointDelta | undefined {
  const sameString = (a: string, b: string) => a === b;
  const foldedMap = changedEntries(previous.foldedMap, next.foldedMap, sameString);
  const toolCallToRef = changedEntries(previous.toolCallToRef, next.toolCallToRef, sameString);
  const refs = changedEntries(previous.refs, next.refs, sameFields);
  if (!foldedMap || !toolCallToRef || !refs || next.manifest.length < previous.manifest.length) return undefined;

  const manifest: ManifestEntry[] = [];
  for (const [index, entry] of next.manifest.entries()) {
    const before = previous.manifest[index];
    if (before && before.refId !== entry.refId) return undefined;
    if (!before || !sameFields(before, entry)) manifest.push(entry);
  }

  const pinsBefore = new Set(previous.pinnedArtifacts);
  const pinsAfter = new Set(next.pinnedArtifacts);
  const pinned = next.pinnedArtifacts.filter((key) => !pinsBefore.has(key));
  const unpinned = previous.pinnedArtifacts.filter((key) => !pinsAfter.has(key));

  return {
    version: 1,
    kind: "delta",
    id: randomUUID(),
    base,
    sessionId: next.sessionId,
    nextRefSeq: next.nextRefSeq,
    flushCount: next.flushCount,
    faultCount: next.faultCount,
    tokensSavedTotal: next.tokensSavedTotal,
    ...(Object.keys(foldedMap).length > 0 && { foldedMap }),
    ...(Object.keys(toolCallToRef).length > 0 && { toolCallToRef }),
    ...(Object.keys(refs).length > 0 && { refs }),
    ...(manifest.length > 0 && { manifest }),
    ...(pinned.length > 0 && { pinned }),
    ...(unpinned.length > 0 && { unpinned }),
  };
}

/** Rebuilds a state from its entries in order, changing one working copy in place. */
class StateBuilder {
  private readonly state: EngineCheckpoint;
  private readonly pins: Set<string>;
  private readonly manifestIndex = new Map<string, number>();

  constructor(start: EngineCheckpoint) {
    this.state = {
      ...start,
      foldedMap: { ...start.foldedMap },
      refs: { ...start.refs },
      toolCallToRef: { ...start.toolCallToRef },
      manifest: [...start.manifest],
    };
    this.pins = new Set(start.pinnedArtifacts);
    for (const [index, entry] of start.manifest.entries()) this.manifestIndex.set(entry.refId, index);
  }

  apply(delta: CheckpointDelta): void {
    const { state } = this;
    state.nextRefSeq = delta.nextRefSeq;
    state.flushCount = delta.flushCount;
    state.faultCount = delta.faultCount;
    state.tokensSavedTotal = delta.tokensSavedTotal;
    Object.assign(state.foldedMap, delta.foldedMap);
    Object.assign(state.refs, delta.refs);
    Object.assign(state.toolCallToRef, delta.toolCallToRef);
    for (const entry of delta.manifest ?? []) {
      const index = this.manifestIndex.get(entry.refId);
      if (index === undefined) {
        this.manifestIndex.set(entry.refId, state.manifest.push(entry) - 1);
      } else {
        state.manifest[index] = entry;
      }
    }
    for (const key of delta.pinned ?? []) this.pins.add(key);
    for (const key of delta.unpinned ?? []) this.pins.delete(key);
  }

  build(): EngineCheckpoint {
    return { ...this.state, pinnedArtifacts: [...this.pins].sort() };
  }
}

function emptyCheckpoint(sessionId: string): EngineCheckpoint {
  return {
    version: 1,
    sessionId,
    nextRefSeq: 1,
    foldedMap: {},
    pinnedArtifacts: [],
    refs: {},
    toolCallToRef: {},
    manifest: [],
    flushCount: 0,
    faultCount: 0,
    tokensSavedTotal: 0,
  };
}

export interface CheckpointRestoreResult {
  checkpoint: EngineCheckpoint | undefined;
  /** An entry was missing or unreadable: the state holds everything the other entries say. */
  damaged: boolean;
}

/**
 * Writes the engine state as one full checkpoint followed by the changes, each naming the entry it builds on.
 * A full state is megabytes in a long session and a change a few kilobytes.
 */
export class CheckpointLog {
  private last: { id: string; state: EngineCheckpoint } | undefined;

  /**
   * Reads the entries of one session branch, oldest first, and continues from there. Skips those of other sessions:
   * a forked session starts with its parent's entries, whose stored tool outputs are not in its own directory.
   */
  restore(entries: readonly unknown[], sessionId: string): CheckpointRestoreResult {
    let builder: StateBuilder | undefined;
    let lastId: string | undefined;
    let damaged = false;

    for (const entry of entries) {
      if (isObject(entry) && typeof entry.sessionId === "string" && entry.sessionId !== sessionId) continue;
      if (isGenerationEntry(entry)) continue;
      if (isFullCheckpoint(entry)) {
        builder = new StateBuilder(entry);
        lastId = fullCheckpointId(entry);
        damaged = false;
      } else if (isCheckpointDelta(entry)) {
        // Applied across a gap too: a stale nextRefSeq would overwrite stored tool outputs.
        if (entry.base !== lastId) damaged = true;
        builder ??= new StateBuilder(emptyCheckpoint(sessionId));
        builder.apply(entry);
        lastId = entry.id;
      } else {
        damaged = true;
      }
    }

    const checkpoint = builder?.build();
    // After damage the next save is a full one, which repairs the log.
    this.last = checkpoint && lastId !== undefined && !damaged ? { id: lastId, state: checkpoint } : undefined;
    return { checkpoint, damaged };
  }

  /** Appends `state`, as a change if possible. `state` must not be modified afterwards. */
  save(state: EngineCheckpoint, append: (entry: EngineCheckpoint | CheckpointDelta) => void): void {
    const delta = this.last && diff(this.last.state, this.last.id, state);
    append(delta ?? state);
    this.last = { id: delta?.id ?? fullCheckpointId(state), state };
  }
}
