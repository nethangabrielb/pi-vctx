import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { VirtualContextStore } from "../packages/core/store.ts";
import * as presentation from "../packages/omp-vctx/omp-ui.ts";
import piVctxExtension, {
  formatAutoFlushNotification,
  formatFlushReason,
  registerVctx,
} from "../packages/pi-vctx/index.ts";

type EventHandler = (event: unknown, ctx: ExtensionContext) => unknown;
type RegisteredTool = {
  name: string;
  execute: (
    toolCallId: string,
    params: Record<string, unknown>,
    signal: unknown,
    onUpdate: unknown,
    ctx: ExtensionContext,
  ) => Promise<{ content: Array<{ type: string; text: string }>; details: Record<string, unknown>; isError?: boolean }>;
};
type RegisteredCommand = {
  handler: (args: string, ctx: ExtensionContext) => Promise<void>;
};

interface MockHarnessOptions {
  cwd: string;
  sessionId: string;
  hasUI: boolean;
  contextWindow?: number;
  provider?: string;
  baseUrl?: string;
  cost?: { input: number; cacheRead: number; cacheWrite: number };
  branchEntries?: Array<{ type: string; customType?: string; data?: unknown; message?: unknown }>;
  projectionMessages?: Array<Record<string, unknown>>;
  ompThreshold?: number;
  activeTools?: string[];
}

function createMockHarness(options: MockHarnessOptions) {
  const handlers = new Map<string, EventHandler>();
  const tools = new Map<string, RegisteredTool>();
  const commands = new Map<string, RegisteredCommand>();
  const notifications: Array<{ message: string; level: string }> = [];
  const statuses: Array<{ key: string; text: string }> = [];
  const appendedEntries: Array<{ customType: string; data: unknown }> = [];

  let currentSessionId = options.sessionId;
  let branchEntries = options.branchEntries ?? [];
  let projectionMessages = options.projectionMessages ?? [];

  const pi = {
    on(event: string, handler: EventHandler) {
      handlers.set(event, handler);
    },
    appendEntry(customType: string, data: unknown) {
      appendedEntries.push({ customType, data });
    },
    getSettings() {
      return { compaction: { reserveTokens: 0 } };
    },
    registerTool(tool: RegisteredTool) {
      tools.set(tool.name, tool);
    },
    registerCommand(name: string, cmd: RegisteredCommand) {
      commands.set(name, cmd);
    },
    ...(options.activeTools && {
      getActiveTools() {
        return [...options.activeTools!];
      },
    }),
  } as unknown as ExtensionAPI;

  const ctx = {
    cwd: options.cwd,
    hasUI: options.hasUI,
    model: {
      provider: options.provider ?? "anthropic",
      baseUrl: options.baseUrl,
      id: "claude-test",
      contextWindow: options.contextWindow ?? 40_000,
      cost: options.cost ?? { input: 3, cacheRead: 0.3, cacheWrite: 3.75 },
    },
    getSystemPrompt() {
      return options.ompThreshold ? ["First section", "Second section"] : "You are a coding assistant.";
    },
    sessionManager: {
      getSessionId() {
        return currentSessionId;
      },
      getBranch() {
        return branchEntries;
      },
      [options.ompThreshold ? "buildSessionContext" : "buildSessionProjection"]() {
        return { messages: projectionMessages };
      },
    },
    ui: {
      setStatus(key: string, text: string) {
        statuses.push({ key, text });
      },
      notify(message: string, level: string) {
        notifications.push({ message, level });
      },
    },
  } as unknown as ExtensionContext;

  const omp = {
    storageRoot: path.join(options.cwd, "agent", "vctx"),
    thresholdTokens: options.ompThreshold,
    thresholdCompaction: false,
    presentation,
  };
  if (options.ompThreshold) {
    registerVctx(pi, omp);
  } else {
    piVctxExtension(pi);
  }

  return {
    omp,
    emit(eventName: string, event: unknown) {
      const handler = handlers.get(eventName);
      assert.ok(handler, `expected handler for ${eventName}`);
      return handler(event, ctx);
    },
    async callTool(name: string, params: Record<string, unknown>) {
      const tool = tools.get(name);
      assert.ok(tool, `expected tool ${name}`);
      return tool.execute("tc_tool", params, undefined, undefined, ctx);
    },
    async runCommand(name: string, args: string) {
      const cmd = commands.get(name);
      assert.ok(cmd, `expected command ${name}`);
      return cmd.handler(args, ctx);
    },
    setSessionId(id: string) {
      currentSessionId = id;
    },
    setBranchEntries(entries: NonNullable<MockHarnessOptions["branchEntries"]>) {
      branchEntries = entries;
    },
    setProjectionMessages(msgs: Array<Record<string, unknown>>) {
      projectionMessages = msgs;
    },
    notifications,
    statuses,
    appendedEntries,
  };
}

function buildFlushMessages(turns: number, linesPerTool: number, prefix = "tc") {
  const messages: Array<Record<string, unknown>> = [
    { role: "system", content: "Leading system prompt" },
    { role: "user", content: [{ type: "text", text: "Inspect the codebase" }] },
  ];
  const toolEvents: Array<Record<string, unknown>> = [];

  for (let i = 1; i <= turns; i++) {
    const toolCallId = `${prefix}_${i}`;
    const body = Array.from(
      { length: linesPerTool },
      (_, line) => `file_${i}.ts line ${line + 1}: ${"x".repeat(60)}`,
    ).join("\n");

    messages.push({
      role: "assistant",
      content: [
        { type: "text", text: `Reading file_${i}.ts` },
        { type: "toolCall", id: toolCallId, name: "read", arguments: { path: `src/file_${i}.ts` } },
      ],
    });
    const content = [{ type: "text", text: body }];
    toolEvents.push({
      toolCallId,
      toolName: "read",
      input: { path: `src/file_${i}.ts` },
      content,
      isError: false,
    });
    messages.push({
      role: "toolResult",
      toolCallId,
      toolName: "read",
      content,
      isError: false,
    });
  }

  return { messages, toolEvents };
}

function withEnv(vars: Record<string, string | undefined>, fn: () => void | Promise<void>) {
  const prev: Record<string, string | undefined> = {};
  for (const [k, v] of Object.entries(vars)) {
    prev[k] = process.env[k];
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  const restore = () => {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  };
  try {
    const res = fn();
    if (res && typeof (res as Promise<void>).finally === "function") {
      return (res as Promise<void>).finally(restore);
    }
    restore();
  } catch (err) {
    restore();
    throw err;
  }
}

let suiteAgentDir = "";
let prevAgentDir: string | undefined;
let prevStorageRoot: string | undefined;
let prevEngine: string | undefined;

beforeEach(() => {
  prevAgentDir = process.env.PI_CODING_AGENT_DIR;
  prevStorageRoot = process.env.VCTX_STORAGE_ROOT;
  prevEngine = process.env.VCTX_ENGINE;
  delete process.env.VCTX_ENGINE;
  suiteAgentDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-agent-"));
  process.env.PI_CODING_AGENT_DIR = suiteAgentDir;
  delete process.env.VCTX_STORAGE_ROOT;
});

afterEach(() => {
  if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
  if (prevStorageRoot === undefined) delete process.env.VCTX_STORAGE_ROOT;
  else process.env.VCTX_STORAGE_ROOT = prevStorageRoot;
  if (prevEngine === undefined) delete process.env.VCTX_ENGINE;
  else process.env.VCTX_ENGINE = prevEngine;
  if (suiteAgentDir) {
    rmSync(suiteAgentDir, { recursive: true, force: true });
    suiteAgentDir = "";
  }
});

describe("automatic flush notifications and context_with_system", () => {
  it("formats singular, plural, and gate reasons cleanly", () => {
    assert.equal(formatFlushReason("break_even"), "break-even");
    assert.equal(formatFlushReason("hard_ceiling"), "safety ceiling");
    assert.equal(formatFlushReason("local_high_water"), "local high-water");

    assert.equal(
      formatAutoFlushNotification(1, 5200, "break_even"),
      `⚡ pi-vctx folded 1 tool result (~${(5200).toLocaleString()} tokens reclaimed, break-even)`,
    );
    assert.equal(
      formatAutoFlushNotification(80, 104768, "hard_ceiling"),
      `⚡ pi-vctx folded 80 tool results (~${(104768).toLocaleString()} tokens reclaimed, safety ceiling)`,
    );
  });

  it("notifies once on automatic flush when UI is available, preserves system messages, and stays silent on subsequent non-flush turns", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-notify-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "auto-flush-ui",
        hasUI: true,
        contextWindow: 40_000,
      });

      const { messages, toolEvents } = buildFlushMessages(18, 120);
      const midSystem = { role: "system", content: "Mid-conversation tool delta" };
      messages.splice(6, 0, midSystem);

      for (const toolEvent of toolEvents) {
        harness.emit("tool_result", toolEvent);
      }

      const firstProjection = harness.emit("context_with_system", { messages }) as
        | { messages: unknown[] }
        | undefined;
      assert.ok(firstProjection, "expected context_with_system projection to modify messages on flush");
      assert.equal(firstProjection.messages[0], messages[0], "leading system message preserved");
      assert.equal(firstProjection.messages.find((m) => m === midSystem), midSystem, "mid-conversation system message preserved");
      assert.equal(harness.notifications.length, 1);
      assert.equal(harness.notifications[0]!.level, "info");
      assert.match(
        harness.notifications[0]!.message,
        /^⚡ pi-vctx folded \d+ tool results? \(~[\d,]+ tokens reclaimed, (?:break-even|safety ceiling|local high-water)\)$/,
      );

      // Next turn with no new flush must not re-notify.
      const followUpMessages = [
        ...messages,
        { role: "assistant", content: [{ type: "text", text: "Continuing work." }] },
        { role: "user", content: [{ type: "text", text: "Next step?" }] },
      ];
      harness.emit("context_with_system", { messages: followUpMessages });
      assert.equal(harness.notifications.length, 1);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("does not call ctx.ui.notify when hasUI is false", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-headless-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "auto-flush-headless",
        hasUI: false,
        contextWindow: 40_000,
      });

      const { messages, toolEvents } = buildFlushMessages(18, 120);
      for (const toolEvent of toolEvents) {
        harness.emit("tool_result", toolEvent);
      }

      const projected = harness.emit("context_with_system", { messages }) as
        | { messages: unknown[] }
        | undefined;
      assert.ok(projected, "expected flush to still occur in headless mode");
      assert.equal(harness.notifications.length, 0);
      assert.equal(harness.appendedEntries.length, 1);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });
});

describe("extension integration hooks (read_ref, compaction, rehydration, calibration, toggles)", () => {
  it("executes read_ref with byte cap, pagination, manifest view, and checkpoint pinning", async () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-readref-"));
    try {
      await withEnv({ VCTX_ENGINE: "legacy", VCTX_READ_REF_MAX_BYTES: "512" }, async () => {
        const harness = createMockHarness({
          cwd: tempDir,
          sessionId: "read-ref-int",
          hasUI: true,
          contextWindow: 40_000,
        });

        const { messages, toolEvents } = buildFlushMessages(18, 120);
        for (const te of toolEvents) harness.emit("tool_result", te);
        harness.emit("context_with_system", { messages });

        const manifestRes = await harness.callTool("read_ref", { id: "manifest" });
        assert.equal(manifestRes.isError, false);
        assert.match(manifestRes.content[0]!.text, /#obs_001 \| read \| src\/file_1\.ts/);

        const entriesBeforePin = harness.appendedEntries.length;
        const page1 = await harness.callTool("read_ref", { id: "obs_001" });
        assert.equal(page1.isError, false);
        assert.equal(page1.details.pinned, true);
        assert.equal(page1.details.faultRecorded, true);
        assert.equal(page1.details.truncated, true);
        assert.ok(typeof page1.details.nextStartLine === "number");
        assert.match(page1.content[0]!.text, /truncated at 512B/);
        assert.equal(harness.appendedEntries.length, entriesBeforePin + 1);

        const missing = await harness.callTool("read_ref", { id: "obs_999" });
        assert.equal(missing.isError, true);
      });
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("restores provider totals from the active branch without logging prior or empty responses", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "vctx-usage-"));
    try {
      const harness = createMockHarness({ cwd, sessionId: "usage", hasUI: true });
      const response = (input: number, cacheRead: number, cacheWrite = 0) => ({
        type: "message", message: { role: "assistant", usage: { input, cacheRead, cacheWrite, output: 500 } },
      });
      harness.setBranchEntries([response(10, 90), response(0, 0), response(10, 40, 50)]);
      harness.emit("session_start", {});
      await harness.runCommand("vctx", "status");
      assert.match(harness.notifications.at(-1)!.message, /provider cache: turns=2 warmHit=40.0% overallHit=65.0%/);
      harness.setBranchEntries([response(100, 0)]);
      harness.emit("session_tree", {});
      harness.emit("message_end", { message: { role: "toolResult" } });
      harness.emit("message_end", { message: { role: "assistant" } });
      harness.emit("message_end", response(0, 0));
      harness.emit("message_end", response(152, 148_463));
      const file = path.join(suiteAgentDir, "vctx", "usage", "metrics.jsonl");
      const row = JSON.parse(readFileSync(file, "utf8"));
      assert.equal(row.source, "provider");
      assert.equal(row.turn, 2);
      assert.equal(row.promptTokens, 148_615);
      assert.equal(row.cacheHitTokens, 148_463);
      assert.equal(row.hitRate, 148_463 / 148_615);
      assert.equal(row.cumulativeHitRate, 148_463 / 148_715);
      assert.equal(row.isFirstTurn, false);
      assert.equal(row.lcpTokens, undefined);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("shows warm reuse only for API sessions in OMP", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "vctx-omp-display-"));
    try {
      for (const local of [true, false]) {
        const harness = createMockHarness({
          cwd, sessionId: local ? "local" : "api", hasUI: true, ompThreshold: 30_000,
          ...(local && { provider: "llama.cpp", baseUrl: "http://127.0.0.1:8080/v1",
            cost: { input: 0, cacheRead: 0, cacheWrite: 0 } }),
        });
        harness.emit("message_end", { message: {
          role: "assistant", usage: { input: 100, cacheRead: 0, cacheWrite: 0 },
        } });
        harness.emit("message_end", { message: {
          role: "assistant", usage: { input: 10, cacheRead: 150, cacheWrite: 40 },
        } });
        await harness.runCommand("vctx", "status");
        const message = harness.notifications.at(-1)!.message;
        if (local) {
          assert.doesNotMatch(message, /Reuse|Pricing/);
          assert.doesNotMatch(harness.statuses.at(-1)!.text, /reuse/);
        } else {
          assert.match(message, /75.0% warm.*50.0% overall/s);
          assert.match(harness.statuses.at(-1)!.text, /75% reuse/);
        }
      }
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("projects OMP context, restores refs and leaves manual and recovery compaction to the host", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "vctx-omp-"));
    try {
      const { messages, toolEvents } = buildFlushMessages(14, 120);
      const harness = createMockHarness({
        cwd, sessionId: "omp", hasUI: true, contextWindow: 100_000,
        ompThreshold: 30_000, projectionMessages: messages,
      });
      harness.emit("session_start", {});
      for (const event of toolEvents) harness.emit("tool_result", event);
      await harness.runCommand("vctx", "status");
      const ready = harness.notifications.at(-1)!.message;
      assert.match(ready, /Window +30,?000 tokens/);
      assert.match(harness.statuses.at(-1)!.text, /Ready/);
      assert.doesNotMatch(ready, /Reuse|cache:--/);
      // OMP's pre-compaction event has no reason, even for recovery attempts.
      assert.equal(harness.emit("session_before_compact", {}), undefined);
      const projected = harness.emit("context", { messages }) as { messages: unknown[] };
      assert.match(JSON.stringify(projected.messages), /gen_001: earlier turns/);
      assert.doesNotMatch(JSON.stringify(messages), /gen_001/);
      assert.match(harness.notifications.at(-1)!.message, /~[\d.]+k tokens saved · \d+ folded/);
      assert.match(harness.statuses.at(-1)!.text, /~[\d.]+k saved/);
      const response = (input: number) => ({ message: {
        role: "assistant", usage: { input, cacheRead: 0, cacheWrite: 0 },
      } });
      harness.emit("message_end", response(0));
      harness.emit("message_end", response(300));
      harness.emit("message_end", response(400));
      const metrics = path.join(harness.omp.storageRoot, "omp", "metrics.jsonl");
      const rows = readFileSync(metrics, "utf8").trim().split("\n").map(line => JSON.parse(line));
      assert.deepEqual(rows.map(row => [row.turn, row.didFlush, row.flushCount]), [[1, true, 1], [2, false, 1]]);
      harness.omp.thresholdCompaction = true;
      assert.deepEqual(harness.emit("session_before_compact", {}), { cancel: true });
      harness.omp.thresholdCompaction = false;
      assert.equal(harness.emit("session_before_compact", {}), undefined);
      const paged = await harness.callTool("read_ref", { id: "obs_001" });
      assert.match(paged.content[0]!.text, /file_1.ts line 1:/);
      await harness.runCommand("vctx", "status");
      assert.equal(paged.details.pinned, false);
      await harness.runCommand("vctx", "flush");
      assert.match(harness.notifications.at(-1)!.message, /No cold outputs to fold/);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("handles session_before_compact Cases A, B, C, manual/retry passthrough, and VCTX_INTERCEPT_COMPACT=0", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-compact-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "compact-int",
        hasUI: true,
        contextWindow: 40_000,
      });

      const { messages, toolEvents } = buildFlushMessages(14, 120);
      for (const te of toolEvents) harness.emit("tool_result", te);
      harness.setProjectionMessages(messages);

      // Manual /compact and willRetry always pass through to Pi.
      assert.equal(
        harness.emit("session_before_compact", { reason: "manual", willRetry: false }),
        undefined,
      );
      assert.equal(
        harness.emit("session_before_compact", { reason: "threshold", willRetry: true }),
        undefined,
      );

      // VCTX_INTERCEPT_COMPACT=0 disables interception completely.
      withEnv({ VCTX_INTERCEPT_COMPACT: "0" }, () => {
        assert.equal(
          harness.emit("session_before_compact", { reason: "threshold", willRetry: false }),
          undefined,
        );
      });

      // Case B: emergency batch fold reclaims headroom and cancels Pi compaction.
      const resB = harness.emit("session_before_compact", {
        reason: "threshold",
        willRetry: false,
      }) as { cancel: boolean } | undefined;
      assert.deepEqual(resB, { cancel: true });
      assert.equal(harness.appendedEntries.length, 1);

      // Case A: already folded and below 0.92 ceiling -> cancels again with ZERO new folds/checkpoints.
      const resA = harness.emit("session_before_compact", {
        reason: "threshold",
        willRetry: false,
      }) as { cancel: boolean } | undefined;
      assert.deepEqual(resA, { cancel: true });
      assert.equal(harness.appendedEntries.length, 1);

      // Case C: fresh harness with tiny cold batch below minBatch -> falls back to Pi compaction.
      const harnessC = createMockHarness({
        cwd: tempDir,
        sessionId: "compact-case-c",
        hasUI: true,
        contextWindow: 40_000,
      });
      const tiny = buildFlushMessages(3, 10);
      for (const te of tiny.toolEvents) harnessC.emit("tool_result", te);
      harnessC.setProjectionMessages(tiny.messages);
      assert.equal(
        harnessC.emit("session_before_compact", { reason: "threshold", willRetry: false }),
        undefined,
      );
      // Otherwise a slow LLM compaction looks like pi-vctx is broken (#8).
      assert.match(harnessC.notifications.at(-1)!.message, /can free only ~\d[\d,]* tokens.*built-in compaction/);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("rehydrates safely across session_start/session_tree, ignores foreign checkpoints, and prunes expired sessions", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-rehydrate-"));
    try {
      const storageRoot = path.join(suiteAgentDir, "vctx");
      // Create an expired session older than 7 days, plus an expired
      // ref-less session dir (only ref-less dirs are prunable now).
      const expiredStore = new VirtualContextStore(storageRoot, "expired-session");
      expiredStore.writeRef("obs_001", "stale payload");
      const tenDaysAgo = new Date(Date.now() - 10 * 86_400_000);
      utimesSync(expiredStore.refsDir, tenDaysAgo, tenDaysAgo);
      utimesSync(expiredStore.sessionDir, tenDaysAgo, tenDaysAgo);
      const expiredEmptyDir = path.join(storageRoot, "expired-empty-session");
      mkdirSync(expiredEmptyDir, { recursive: true });
      utimesSync(expiredEmptyDir, tenDaysAgo, tenDaysAgo);

      // Pre-existing obs_001 on disk for active session (e.g. from another branch).
      const activeStore = new VirtualContextStore(storageRoot, "sess-main");
      activeStore.writeRef("obs_001", "branch-1 original payload");

      const foreignCheckpoint = {
        version: 1,
        sessionId: "other-session",
        nextRefSeq: 2,
        foldedMap: { tc_foreign: "[Paged out #obs_001]" },
        pinnedArtifacts: ["file:foreign.ts"],
        refs: {},
        toolCallToRef: {},
        manifest: [],
        flushCount: 1,
        faultCount: 0,
        tokensSavedTotal: 1000,
      };

      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "sess-main",
        hasUI: true,
        contextWindow: 40_000,
        branchEntries: [
          { type: "custom", customType: "vctx-checkpoint", data: foreignCheckpoint },
        ],
      });

      harness.emit("session_start", {});
      // Ref-less expired dir pruned on session_start; ref-bearing expired
      // session preserved so a resume can still restore its folded handles.
      assert.equal(existsSync(expiredEmptyDir), false);
      assert.equal(expiredStore.readRef("obs_001").found, true);

      // Foreign checkpoint was ignored, and next fold must NOT overwrite obs_001 on disk!
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      for (const te of toolEvents) harness.emit("tool_result", te);
      const projected = harness.emit("context_with_system", { messages }) as
        | { messages: Array<{ toolCallId?: string; content?: Array<{ text: string }> }> }
        | undefined;
      assert.ok(projected);
      assert.match(JSON.stringify(projected.messages), /#obs_002 read/);
      assert.equal(activeStore.readRef("obs_001").text, "branch-1 original payload");
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("calibrates local charsPerToken from projected messages and reported prompt usage", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-calib-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "local-calib",
        hasUI: false,
        contextWindow: 32_000,
        provider: "llama.cpp",
        baseUrl: "http://127.0.0.1:8080/v1",
        cost: { input: 0, cacheRead: 0, cacheWrite: 0 },
      });

      // Turn 1: ~14k tokens of message text (below 0.65 * 32k = 20.8k).
      const turn1 = buildFlushMessages(8, 100);
      for (const te of turn1.toolEvents) harness.emit("tool_result", te);
      assert.equal(harness.emit("context_with_system", { messages: turn1.messages }), undefined);

      // The provider reports ~4 chars/token on projected messages.
      harness.emit("message_end", {
        message: {
          role: "assistant",
          usage: { input: 14_500, cacheRead: 0, cacheWrite: 0 },
        },
      });

      // Turn 2: ~22k tokens of message text (> 0.65 * 32k = 20.8k) MUST trigger local flush now!
      const turn2 = buildFlushMessages(13, 100);
      for (const te of turn2.toolEvents.slice(8)) harness.emit("tool_result", te);
      const projected = harness.emit("context_with_system", { messages: turn2.messages }) as
        | { messages: unknown[] }
        | undefined;
      assert.ok(projected, "local high-water flush must not be delayed by bloated JSON payload calibration");
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("supports VCTX_HSA_EMPTY_WRAP=0 and never crashes message_end if metrics path is a symlink", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-toggles-"));
    try {
      withEnv({ VCTX_HSA_EMPTY_WRAP: "0" }, () => {
        const harness = createMockHarness({
          cwd: tempDir,
          sessionId: "hsa-disabled",
          hasUI: false,
        });
        const res = harness.emit("tool_result", {
          toolCallId: "tc_empty",
          toolName: "grep",
          input: { pattern: "missing" },
          content: [{ type: "text", text: "" }],
          isError: false,
        });
        assert.equal(res, undefined, "HSA empty wrap must be skipped when VCTX_HSA_EMPTY_WRAP=0");
      });

      // A symlinked log must not interrupt the response or overwrite another file.
      const outside = path.join(tempDir, "outside.txt");
      writeFileSync(outside, "safe", "utf8");
      const sessDir = path.join(suiteAgentDir, "vctx", "symlink-metrics");
      mkdirSync(sessDir, { recursive: true });
      symlinkSync(outside, path.join(sessDir, "metrics.jsonl"));

      const harness2 = createMockHarness({
        cwd: tempDir,
        sessionId: "symlink-metrics",
        hasUI: false,
      });
      assert.doesNotThrow(() => {
        harness2.emit("message_end", { message: {
          role: "assistant", usage: { input: 10, cacheRead: 0, cacheWrite: 0 },
        } });
      });
      assert.equal(readFileSync(outside, "utf8"), "safe");
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("upgrades legacy sessions by default and preserves refs through resume and branch switch", async () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-v2-"));
    const messages: Array<Record<string, unknown>> = [{ role: "user", content: [{ type: "text", text: "go" }], timestamp: 1 }];
    for (let n = 1; n <= 40; n++) {
      messages.push(
        { role: "assistant", timestamp: n + 1, content: [{ type: "toolCall", id: `c${n}`, name: "eval", arguments: { title: `Step ${n}`, code: "x" } }] },
        { role: "toolResult", toolCallId: `c${n}`, toolName: "eval", isError: false, timestamp: n + 1, content: [{ type: "text", text: `row ${n} of the output\n`.repeat(350) }] },
      );
    }
    const options = { cwd: tempDir, sessionId: "v2", hasUI: true, ompThreshold: 60_000, contextWindow: 200_000, projectionMessages: messages };
    try {
      const old = createMockHarness(options);
      withEnv({ VCTX_ENGINE: "legacy" }, () => void old.emit("context", { messages }));
      const legacy = old.appendedEntries[0]!;
      assert.equal((legacy.data as { version: number }).version, 1);

      const first = createMockHarness({ ...options, branchEntries: [{ type: "custom", ...legacy }] });
      first.emit("session_start", {});
      const sent = first.emit("context", { messages }) as { messages: Array<Record<string, unknown>> };
      assert.ok(sent.messages.length < messages.length);
      const entry = first.appendedEntries[0]!;
      assert.equal((entry.data as { version: number }).version, 2);
      const page = await first.callTool("read_ref", { id: "gen_001" });
      assert.match(page.content[0]!.text, /Step 1/);
      await first.runCommand("vctx", "status");

      const second = createMockHarness({ ...options, branchEntries: [{ type: "custom", ...entry }] });
      second.emit("session_start", {});
      assert.deepEqual(second.emit("context", { messages }), sent);
      assert.deepEqual(second.notifications.filter((n) => n.level === "warning"), []);

      const original = await second.callTool("read_ref", { id: "obs_001" });
      assert.match(original.content[0]!.text, /row 1 of the output/);
      assert.doesNotMatch(original.content[0]!.text, /--- output ---/);
      // The legacy engine must not take capsule entries for damaged checkpoints.
      await withEnv({ VCTX_ENGINE: "legacy" }, async () => {
        const back = createMockHarness({ ...options, branchEntries: [{ type: "custom", ...entry }] });
        back.emit("session_start", {});
        assert.deepEqual(back.notifications.filter((n) => n.level === "warning"), []);
      });

      second.setBranchEntries([]);
      second.emit("session_tree", {});
      second.emit("context", { messages: messages.slice(0, 5) });
      assert.equal(second.appendedEntries.length, 0);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("defaults Pi storageRoot to PI_CODING_AGENT_DIR/vctx without touching cwd and honors VCTX_STORAGE_ROOT", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-cwd-"));
    try {
      const harness = createMockHarness({
        cwd,
        sessionId: "private-store",
        hasUI: false,
        contextWindow: 40_000,
        activeTools: ["read", "read_ref"],
      });
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      for (const toolEvent of toolEvents) harness.emit("tool_result", toolEvent);
      const projected = harness.emit("context_with_system", { messages }) as { messages: unknown[] } | undefined;
      assert.ok(projected?.messages);
      assert.equal(existsSync(path.join(cwd, ".pi", "vctx")), false);
      assert.equal(existsSync(path.join(suiteAgentDir, "vctx", "private-store", "refs", "obs_001.txt")), true);

      withEnv({ VCTX_STORAGE_ROOT: ".custom-vctx" }, () => {
        const overrideHarness = createMockHarness({
          cwd,
          sessionId: "env-override",
          hasUI: false,
          contextWindow: 40_000,
          activeTools: ["read", "read_ref"],
        });
        for (const toolEvent of toolEvents) overrideHarness.emit("tool_result", toolEvent);
        overrideHarness.emit("context_with_system", { messages });
        assert.equal(existsSync(path.join(cwd, ".custom-vctx", "env-override", "refs", "obs_001.txt")), true);

        const ompOverride = createMockHarness({
          cwd,
          sessionId: "omp-env-override",
          hasUI: false,
          contextWindow: 40_000,
          ompThreshold: 30_000,
        });
        for (const toolEvent of toolEvents) ompOverride.emit("tool_result", toolEvent);
        ompOverride.emit("context", { messages });
        assert.equal(existsSync(path.join(cwd, ".custom-vctx", "omp-env-override", "refs", "obs_001.txt")), true);
      });

      const legacyRoot = path.join(cwd, ".pi", "vctx");
      const legacyStore = new VirtualContextStore(legacyRoot, "legacy-sess");
      legacyStore.writeRef("obs_001", "legacy payload");
      const legacyHarness = createMockHarness({
        cwd,
        sessionId: "legacy-sess",
        hasUI: false,
        contextWindow: 40_000,
        activeTools: ["read", "read_ref"],
      });
      legacyHarness.emit("session_start", {});
      const legacyRead = await legacyHarness.callTool("read_ref", { id: "obs_001" });
      assert.equal(legacyRead.isError, false);
      assert.match(legacyRead.content[0]!.text, /legacy payload/);
      assert.equal(existsSync(path.join(suiteAgentDir, "vctx", "legacy-sess")), false);
      assert.equal(existsSync(path.join(legacyRoot, "legacy-sess", "refs", "obs_001.txt")), true);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("skips folding in context_with_system, session_before_compact, and /vctx flush when read_ref is absent from active tools", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-subagent-"));
    try {
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      const harness = createMockHarness({
        cwd,
        sessionId: "restricted-child",
        hasUI: true,
        contextWindow: 40_000,
        projectionMessages: messages,
        activeTools: ["read", "edit", "bash"],
      });
      for (const toolEvent of toolEvents) harness.emit("tool_result", toolEvent);

      assert.equal(harness.emit("context_with_system", { messages }), undefined);
      assert.equal(harness.emit("session_before_compact", { reason: "threshold", willRetry: false }), undefined);
      await harness.runCommand("vctx", "flush");
      assert.match(harness.notifications.at(-1)!.message, /read_ref is not active/);
      assert.equal(harness.appendedEntries.length, 0);
      assert.equal(existsSync(path.join(suiteAgentDir, "vctx", "restricted-child", "refs")), false);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("keeps existing folds projected if read_ref becomes inactive mid-session", () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-mid-toggle-"));
    try {
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      const activeTools = ["read", "read_ref"];
      const harness = createMockHarness({
        cwd,
        sessionId: "mid-toggle",
        hasUI: false,
        contextWindow: 40_000,
        projectionMessages: messages,
        activeTools,
      });
      for (const toolEvent of toolEvents) harness.emit("tool_result", toolEvent);
      const first = harness.emit("context_with_system", { messages }) as { messages: unknown[] } | undefined;
      assert.ok(first?.messages);

      activeTools.length = 0;
      activeTools.push("read");
      const afterToggle = harness.emit("context_with_system", { messages }) as { messages: unknown[] } | undefined;
      assert.deepEqual(afterToggle, first);

      const more = buildFlushMessages(18, 120, "extra");
      const extraMessages = [...messages, ...more.messages];
      for (const event of more.toolEvents) harness.emit("tool_result", event);
      const beforeEntries = harness.appendedEntries.length;
      const projectedMore = harness.emit("context_with_system", { messages: extraMessages }) as { messages: unknown[] } | undefined;
      assert.ok(projectedMore?.messages);
      assert.equal(harness.appendedEntries.length, beforeEntries);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });
});
