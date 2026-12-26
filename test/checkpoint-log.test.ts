import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { CheckpointLog, isCheckpointDelta, isFullCheckpoint, type EngineCheckpoint } from "../src/core/index.ts";
import piVctxExtension from "../src/index.ts";

/** The state after `count` tool results; every third is folded and its artifact pinned. */
function stateWith(count: number): EngineCheckpoint {
  const state: EngineCheckpoint = {
    version: 1,
    sessionId: "s",
    nextRefSeq: count + 1,
    foldedMap: {},
    pinnedArtifacts: [],
    refs: {},
    toolCallToRef: {},
    manifest: [],
    flushCount: Math.floor(count / 3),
    faultCount: 0,
    tokensSavedTotal: count * 100,
  };
  for (let seq = 1; seq <= count; seq++) {
    const refId = `obs_${String(seq).padStart(3, "0")}`;
    const folded = seq % 3 === 0;
    const common = {
      refId,
      toolCallId: `call_${seq}`,
      toolName: "read",
      artifactKey: `file:${seq}`,
      summaryTarget: `src/${seq}.ts`,
      lines: seq,
      bytes: seq * 10,
      isError: false,
    };
    state.refs[refId] = { ...common, filePath: refId, estimatedTokens: seq, foldable: true, createdAt: "t", handle: `[${refId}]` };
    state.toolCallToRef[common.toolCallId] = refId;
    state.manifest.push({ ...common, seq, status: folded ? "folded" : "resident", timestamp: "t" });
    if (folded) {
      state.foldedMap[common.toolCallId] = `[${refId}]`;
      state.pinnedArtifacts.push(common.artifactKey);
    }
  }
  state.pinnedArtifacts.sort();
  return state;
}

/** Saves the states in order and returns the entries as they come back from the session file. */
function entriesFor(states: readonly EngineCheckpoint[], log = new CheckpointLog()): unknown[] {
  const entries: unknown[] = [];
  for (const state of states) log.save(state, (entry) => entries.push(JSON.parse(JSON.stringify(entry))));
  return entries;
}

describe("checkpoint log", () => {
  it("saves the first state in full, then changes, and restores every state exactly", () => {
    const states = Array.from({ length: 40 }, (_, index) => stateWith(index + 1));
    const entries = entriesFor(states);

    assert.ok(isFullCheckpoint(entries[0]));
    assert.ok(entries.slice(1).every(isCheckpointDelta));
    for (const [index, state] of states.entries()) {
      const { checkpoint, damaged } = new CheckpointLog().restore(entries.slice(0, index + 1), "s");
      assert.deepEqual(checkpoint, state);
      assert.equal(damaged, false);
    }
  });

  it("restores changed manifest entries and removed pins", () => {
    const before = stateWith(6);
    const after = stateWith(6);
    after.manifest[0]!.status = "folded";
    after.pinnedArtifacts = ["file:1", "file:6"];

    assert.deepEqual(new CheckpointLog().restore(entriesFor([before, after]), "s").checkpoint, after);
  });

  it("continues with changes from a session that has only full checkpoints", () => {
    const log = new CheckpointLog();
    const old = [stateWith(3), stateWith(5)];
    assert.deepEqual(log.restore(old, "s").checkpoint, stateWith(5));

    const added = entriesFor([stateWith(8)], log);
    assert.ok(isCheckpointDelta(added[0]));
    assert.deepEqual(new CheckpointLog().restore([...old, ...added], "s"), { checkpoint: stateWith(8), damaged: false });
  });

  it("builds on the restored point after a jump to an earlier one", () => {
    const log = new CheckpointLog();
    const entries = entriesFor([stateWith(2), stateWith(4), stateWith(9)], log);
    const kept = entries.slice(0, 2);
    assert.deepEqual(log.restore(kept, "s").checkpoint, stateWith(4));

    const branch = [...kept, ...entriesFor([stateWith(5), stateWith(6)], log)];
    assert.deepEqual(new CheckpointLog().restore(branch, "s"), { checkpoint: stateWith(6), damaged: false });
    assert.deepEqual(new CheckpointLog().restore(entries, "s"), { checkpoint: stateWith(9), damaged: false });
  });

  it("starts with a full checkpoint after a jump to before the first one", () => {
    const log = new CheckpointLog();
    entriesFor([stateWith(4)], log);
    assert.deepEqual(log.restore([], "s"), { checkpoint: undefined, damaged: false });
    assert.ok(isFullCheckpoint(entriesFor([stateWith(1)], log)[0]));
  });

  for (const [name, replacement] of [["missing", []], ["unreadable", [{ version: 1, kind: "delta", id: "x" }]]] as const) {
    it(`reports a ${name} entry, keeps the rest and repairs itself with a full checkpoint`, () => {
      const entries = entriesFor([stateWith(2), stateWith(4), stateWith(6)]);
      entries.splice(1, 1, ...replacement);
      const log = new CheckpointLog();
      const { checkpoint, damaged } = log.restore(entries, "s");

      assert.equal(damaged, true);
      assert.equal(checkpoint?.nextRefSeq, 7);
      assert.deepEqual(Object.keys(checkpoint?.refs ?? {}), ["obs_001", "obs_002", "obs_005", "obs_006"]);

      entries.push(...entriesFor([stateWith(7)], log));
      assert.ok(isFullCheckpoint(entries.at(-1)));
      assert.deepEqual(new CheckpointLog().restore(entries, "s"), { checkpoint: stateWith(7), damaged: false });
    });
  }

  it("ignores the parent's entries in a forked session and starts with a full checkpoint", () => {
    const parent = entriesFor([stateWith(3), stateWith(5)]);
    const log = new CheckpointLog();
    assert.deepEqual(log.restore(parent, "fork"), { checkpoint: undefined, damaged: false });

    const states = [1, 2].map((count) => ({ ...stateWith(count), sessionId: "fork" }));
    const branch = [...parent, ...entriesFor(states, log)];
    assert.ok(isFullCheckpoint(branch[2]));
    assert.deepEqual(new CheckpointLog().restore(branch, "fork"), { checkpoint: states[1], damaged: false });
  });

  it("skips entries of the v2 engine without reporting damage", () => {
    const generation = { version: 2, sessionId: "s", generation: { id: "gen_001", segments: [], refIds: [] } };
    const log = new CheckpointLog();
    const [full, delta] = entriesFor([stateWith(2), stateWith(4)]);
    const entries = [generation, full, generation, delta, generation];
    assert.deepEqual(log.restore(entries, "s"), { checkpoint: stateWith(4), damaged: false });

    entries.push(...entriesFor([stateWith(5)], log));
    assert.ok(isCheckpointDelta(entries.at(-1)));
    assert.deepEqual(new CheckpointLog().restore(entries, "s"), { checkpoint: stateWith(5), damaged: false });
    assert.deepEqual(new CheckpointLog().restore([generation], "s"), { checkpoint: undefined, damaged: false });
  });

  it("keeps building on the last saved entry when appending fails", () => {
    const log = new CheckpointLog();
    const entries = entriesFor([stateWith(2)], log);
    assert.throws(() =>
      log.save(stateWith(3), () => {
        throw new Error("disk full");
      }),
    );
    entries.push(...entriesFor([stateWith(4)], log));
    assert.deepEqual(new CheckpointLog().restore(entries, "s"), { checkpoint: stateWith(4), damaged: false });
  });
});

  it("follows the legacy session branch and warns about a damaged one", async (t) => {
    const previousEngine = process.env.VCTX_ENGINE;
    process.env.VCTX_ENGINE = "legacy";
    t.after(() => {
      if (previousEngine === undefined) delete process.env.VCTX_ENGINE;
      else process.env.VCTX_ENGINE = previousEngine;
    });
  it("follows the session branch and warns about a damaged one", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "vctx-log-"));
    const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
    process.env.PI_CODING_AGENT_DIR = path.join(cwd, "agent");
    try {
      const handlers = new Map<string, (event: unknown, ctx: ExtensionContext) => unknown>();
      const messages: unknown[] = [];
      const warnings: string[] = [];
      let branch: Array<{ type: string; customType: string; data: unknown }> = [];
      let command: ((args: string, ctx: ExtensionContext) => Promise<void>) | undefined;
      piVctxExtension({
        on: (event: string, handler: never) => handlers.set(event, handler),
        appendEntry: (customType: string, data: unknown) => branch.push({ type: "custom", customType, data }),
        getSettings: () => ({ compaction: { reserveTokens: 0 } }),
        registerTool: () => {},
        registerCommand: (_name: string, options: { handler: typeof command }) => (command = options.handler),
      } as unknown as ExtensionAPI);
      const ctx = {
        cwd,
        hasUI: true,
        model: { provider: "anthropic", id: "m", contextWindow: 40_000, cost: { input: 3, cacheRead: 0.3, cacheWrite: 3.75 } },
        getSystemPrompt: () => "",
        sessionManager: {
          getSessionId: () => "s",
          getBranch: () => branch,
          buildSessionProjection: () => ({ messages }),
        },
        ui: { setStatus: () => {}, notify: (text: string, level: string) => level === "warning" && warnings.push(text) },
      } as unknown as ExtensionContext;
      const emit = (name: string) => handlers.get(name)!({}, ctx);
      const flushAfterTurns = async (count: number) => {
        for (let i = 0; i < count; i++) {
          const id = `call_${messages.length}`;
          messages.push(
            { role: "user", content: [{ type: "text", text: "next" }] },
            { role: "assistant", content: [{ type: "toolCall", id, name: "read", arguments: { path: `${id}.ts` } }] },
            { role: "toolResult", toolCallId: id, toolName: "read", content: [{ type: "text", text: `${id}\n`.repeat(2000) }], isError: false },
          );
        }
        await command!("flush", ctx);
      };
      const foldedCount = () =>
        Object.keys(new CheckpointLog().restore(branch.map((entry) => entry.data), "s").checkpoint?.foldedMap ?? {}).length;

      emit("session_start");
      const counts: number[] = [];
      for (const turns of [12, 4, 4]) {
        await flushAfterTurns(turns);
        counts.push(foldedCount());
      }
      assert.deepEqual(branch.map((entry) => isFullCheckpoint(entry.data)), [true, false, false]);
      assert.ok(counts[0]! > 0 && counts[1]! > counts[0]! && counts[2]! > counts[1]!, `folded: ${counts}`);

      branch = branch.slice(0, 2);
      emit("session_tree");
      await flushAfterTurns(1);
      assert.equal(branch.length, 3);
      assert.ok(isCheckpointDelta(branch[2]!.data));
      assert.ok(foldedCount() > counts[1]!);
      assert.deepEqual(warnings, []);

      branch.splice(1, 1);
      emit("session_start");
      assert.equal(warnings.length, 1);
      await flushAfterTurns(4);
      assert.ok(isFullCheckpoint(branch.at(-1)!.data));
    } finally {
      if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
      rmSync(cwd, { recursive: true, force: true });
    }
  });
});
