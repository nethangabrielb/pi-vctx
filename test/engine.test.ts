import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { VirtualContextEngine } from "../packages/core/engine.ts";
import type { VctxMessageLike } from "../packages/core/types.ts";

interface TestMessage extends VctxMessageLike {
  role: "user" | "assistant" | "toolResult";
  content: Array<{ type: "text"; text: string }>;
  toolCallId?: string;
  toolName?: string;
  isError?: boolean;
  timestamp: number;
}

function makeUser(text: string, ts: number): TestMessage {
  return { role: "user", content: [{ type: "text", text }], timestamp: ts };
}

function makeAssistant(text: string, ts: number): TestMessage {
  return { role: "assistant", content: [{ type: "text", text }], timestamp: ts };
}

function makeToolResult(
  toolCallId: string,
  toolName: string,
  text: string,
  ts: number,
  isError = false,
): TestMessage {
  return {
    role: "toolResult",
    toolCallId,
    toolName,
    content: [{ type: "text", text }],
    isError,
    timestamp: ts,
  };
}

function generateFileLines(prefix: string, lineCount: number, lineWidth = 80): string {
  const lines: string[] = [];
  for (let i = 1; i <= lineCount; i++) {
    const body = `${prefix} line ${i}: `.padEnd(lineWidth, "x");
    lines.push(body);
  }
  return lines.join("\n");
}

describe("VirtualContextEngine", () => {
  it("preserves byte-for-byte prefix invariance across 10 turns below break-even threshold", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-prefix-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "prefix-invariance",
        storageRoot: tempDir,
        hotWindowTurns: 3,
        minBatchTokens: 20_000,
        estimatedRemainingTurns: 12,
        cachePriceRatio: 0.1,
      });

      const messages: TestMessage[] = [makeUser("Audit the repository", 1)];
      let prevProjected: TestMessage[] | undefined;

      for (let turn = 1; turn <= 10; turn++) {
        const toolCallId = `tc_${turn}`;
        const fileContent = generateFileLines(`file_${turn}`, 25, 60); // ~375 tokens each -> 10 turns stays well below 20k minBatchTokens

        messages.push(makeAssistant(`Reading file_${turn}.ts`, turn * 10));
        engine.recordAndWrapToolResult({
          toolCallId,
          toolName: "read",
          input: { path: `src/file_${turn}.ts` },
          content: [{ type: "text", text: fileContent }],
          isError: false,
        });
        messages.push(makeToolResult(toolCallId, "read", fileContent, turn * 10 + 1));

        const result = engine.projectMessages(messages, {
          contextWindow: 200_000,
          provider: "anthropic",
        });

        assert.equal(result.didFlush, false, `turn ${turn} should not flush below minBatchTokens`);

        if (prevProjected) {
          const currentPrefix = result.messages.slice(0, prevProjected.length);
          assert.equal(
            JSON.stringify(currentPrefix),
            JSON.stringify(prevProjected),
            `prefix must be byte-for-byte identical on turn ${turn}`,
          );
        }

        prevProjected = result.messages;
      }
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("flushes all eligible cold items in one batch once break-even triggers and stays invariant afterwards", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-batch-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "batch-flush",
        storageRoot: tempDir,
        hotWindowTurns: 2,
        minBatchTokens: 2_000,
        estimatedRemainingTurns: 12,
        cachePriceRatio: 0.1,
      });

      const messages: TestMessage[] = [makeUser("Inspect modules", 1)];

      // 2 cold turns with ~1,500 tokens each (~3,000 total cold tokens > minBatchTokens)
      // followed by 2 small hot turns (~40 tokens suffix S -> R*c*B = 3,600 >> 0.9*S).
      for (let i = 1; i <= 2; i++) {
        const payload = generateFileLines(`cold_${i}`, 80, 75); // ~6000 chars = ~1500 tokens
        const tcId = `tc_cold_${i}`;
        messages.push(makeAssistant(`Read cold_${i}.ts`, i * 10));
        engine.recordAndWrapToolResult({
          toolCallId: tcId,
          toolName: "read",
          input: { path: `src/cold_${i}.ts` },
          content: [{ type: "text", text: payload }],
          isError: false,
        });
        messages.push(makeToolResult(tcId, "read", payload, i * 10 + 1));
      }

      // Add 2 small hot turns so the first 2 turns become cold.
      for (let i = 1; i <= 2; i++) {
        messages.push(makeAssistant(`Hot step ${i}`, 100 + i));
        messages.push(makeToolResult(`tc_hot_${i}`, "ls", "index.ts", 110 + i));
      }

      const originalSnapshot = JSON.stringify(messages);
      const flushResult = engine.projectMessages(messages, {
        contextWindow: 200_000,
        provider: "anthropic",
      });

      // Input messages must never be mutated.
      assert.equal(JSON.stringify(messages), originalSnapshot);

      assert.equal(flushResult.didFlush, true);
      assert.equal(flushResult.gateDecision.reason, "break_even");
      assert.equal(flushResult.foldedInBatch, 2);
      assert.equal(engine.getStats().flushCount, 1);

      const cold1Msg = flushResult.messages.find((m) => m.toolCallId === "tc_cold_1");
      const cold2Msg = flushResult.messages.find((m) => m.toolCallId === "tc_cold_2");
      assert.match(cold1Msg!.content[0]!.text, /^\[Paged out #obs_001 \| read src\/cold_1\.ts \|/);
      assert.match(cold2Msg!.content[0]!.text, /^\[Paged out #obs_002 \| read src\/cold_2\.ts \|/);

      // Next turn without another flush must keep the flushed prefix byte-for-byte identical.
      messages.push(makeAssistant("Next step after flush", 200));
      const nextResult = engine.projectMessages(messages, {
        contextWindow: 200_000,
        provider: "anthropic",
      });
      assert.equal(nextResult.didFlush, false);
      assert.equal(
        JSON.stringify(nextResult.messages.slice(0, flushResult.messages.length)),
        JSON.stringify(flushResult.messages),
      );
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("supports cache-safe fault pinning via read_ref without mutating historical folded handles", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-pin-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "fault-pinning",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 1_000,
        estimatedRemainingTurns: 12,
        cachePriceRatio: 0.1,
      });

      const authPayload = generateFileLines("auth", 60, 80); // ~4800 chars = ~1200 tokens
      const messages: TestMessage[] = [makeUser("Fix auth bug", 1)];

      // Turn 1: read src/auth.ts
      messages.push(makeAssistant("Reading src/auth.ts", 10));
      engine.recordAndWrapToolResult({
        toolCallId: "tc_auth_1",
        toolName: "read",
        input: { path: "./src/auth.ts" },
        content: [{ type: "text", text: authPayload }],
        isError: false,
      });
      messages.push(makeToolResult("tc_auth_1", "read", authPayload, 11));

      // Turn 2 (hot): triggers flush of Turn 1
      messages.push(makeAssistant("Checking tests", 20));
      const flushed = engine.projectMessages(messages, {
        contextWindow: 200_000,
        provider: "anthropic",
      });
      assert.equal(flushed.didFlush, true);
      const frozenHandle = flushed.messages.find((m) => m.toolCallId === "tc_auth_1")!.content[0]!.text;
      assert.match(frozenHandle, /^\[Paged out #obs_001 \| read src\/auth\.ts \|/);

      // Page in obs_001 with line range AND verify manifest retrieval.
      const paged = engine.pageInAndPin("obs_001", 5, 10);
      assert.equal(paged.found, true);
      assert.equal(paged.pinned, true);
      assert.equal(paged.faultRecorded, true);
      assert.equal(paged.artifactKey, "file:src/auth.ts");
      assert.match(paged.text, /\[Ref #obs_001 \| read src\/auth\.ts \| lines 5-10 of 60\]/);
      assert.match(paged.text, /auth line 5:/);
      assert.match(paged.text, /auth line 10:/);
      assert.doesNotMatch(paged.text, /auth line 11:/);

      const manifestRes = engine.pageInAndPin("manifest");
      assert.equal(manifestRes.found, true);
      assert.equal(manifestRes.isManifest, true);
      assert.match(manifestRes.text, /#obs_001 \| read \| src\/auth\.ts \| .* \| status=pinned/);

      // Verify (a) old folded handle stays untouched, (b) src/auth.ts is pinned.
      assert.equal(engine.isPinned("file:src/auth.ts"), true);
      assert.equal(engine.getStats().faultCount, 1);

      // Append a fresh read of src/auth.ts AND another large cold file, then push both cold.
      const otherPayload = generateFileLines("other", 60, 80);
      messages.push(makeToolResult("tc_read_ref_1", "read_ref", paged.text, 25));
      messages.push(makeAssistant("Re-reading src/auth.ts and src/other.ts", 30));

      engine.recordAndWrapToolResult({
        toolCallId: "tc_auth_2",
        toolName: "read",
        input: { path: "src/auth.ts" },
        content: [{ type: "text", text: authPayload }],
        isError: false,
      });
      messages.push(makeToolResult("tc_auth_2", "read", authPayload, 31));

      engine.recordAndWrapToolResult({
        toolCallId: "tc_other_1",
        toolName: "read",
        input: { path: "src/other.ts" },
        content: [{ type: "text", text: otherPayload }],
        isError: false,
      });
      messages.push(makeToolResult("tc_other_1", "read", otherPayload, 32));

      // Push both outside hotWindowTurns = 1.
      messages.push(makeAssistant("Final hot turn", 40));

      const afterSecondFlush = engine.projectMessages(messages, {
        contextWindow: 200_000,
        provider: "anthropic",
      });
      assert.equal(afterSecondFlush.didFlush, true);

      // (a) Old turn's handle is STILL frozen in place!
      const oldAuthAfter = afterSecondFlush.messages.find((m) => m.toolCallId === "tc_auth_1")!;
      assert.equal(oldAuthAfter.content[0]!.text, frozenHandle);

      // (c) Fresh copy of pinned src/auth.ts was NOT folded, while unpinned src/other.ts WAS folded!
      const freshAuthAfter = afterSecondFlush.messages.find((m) => m.toolCallId === "tc_auth_2")!;
      assert.equal(freshAuthAfter.content[0]!.text, authPayload);

      const otherAfter = afterSecondFlush.messages.find((m) => m.toolCallId === "tc_other_1")!;
      // Pinned tc_auth_2 was never written to disk, so tc_other_1 receives obs_002.
      assert.match(otherAfter.content[0]!.text, /^\[Paged out #obs_002 \| read src\/other\.ts \|/);
      assert.deepEqual(readdirSync(engine.store.refsDir).sort(), ["obs_001.txt", "obs_002.txt"]);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("never folds isError tool results or messages inside the hot window, even in forceBatchFold", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-safety-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "safety-exemptions",
        storageRoot: tempDir,
        hotWindowTurns: 2,
        minBatchTokens: 1_000,
      });

      const bigError = generateFileLines("STACKTRACE ERROR", 60, 80);
      const bigColdOk = generateFileLines("COLD OK", 60, 80);
      const bigHotOk = generateFileLines("HOT OK", 60, 80);

      const messages: TestMessage[] = [makeUser("Run tests", 1)];

      // Turn 1 (cold): error result + normal result
      messages.push(makeAssistant("Running tests and reading logs", 10));
      engine.recordAndWrapToolResult({
        toolCallId: "tc_err",
        toolName: "bash",
        input: { command: "npm test" },
        content: [{ type: "text", text: bigError }],
        isError: true,
      });
      messages.push(makeToolResult("tc_err", "bash", bigError, 11, true));

      engine.recordAndWrapToolResult({
        toolCallId: "tc_cold_ok",
        toolName: "read",
        input: { path: "src/app.ts" },
        content: [{ type: "text", text: bigColdOk }],
        isError: false,
      });
      messages.push(makeToolResult("tc_cold_ok", "read", bigColdOk, 12, false));

      // Turn 2 (hot)
      messages.push(makeAssistant("Checking hot file 1", 20));
      engine.recordAndWrapToolResult({
        toolCallId: "tc_hot_ok",
        toolName: "read",
        input: { path: "src/hot.ts" },
        content: [{ type: "text", text: bigHotOk }],
        isError: false,
      });
      messages.push(makeToolResult("tc_hot_ok", "read", bigHotOk, 21, false));

      // Turn 3 (hot)
      messages.push(makeAssistant("Finishing up", 30));

      const forced = engine.forceBatchFold(messages, {
        contextWindow: 200_000,
        provider: "anthropic",
      });

      assert.equal(forced.didFlush, true);
      assert.equal(forced.foldedCount, 1);

      // Error stays verbatim!
      const errMsg = forced.messages.find((m) => m.toolCallId === "tc_err")!;
      assert.equal(errMsg.content[0]!.text, bigError);

      // Hot tool result stays verbatim!
      const hotMsg = forced.messages.find((m) => m.toolCallId === "tc_hot_ok")!;
      assert.equal(hotMsg.content[0]!.text, bigHotOk);

      // Cold non-error tool result IS folded and is the ONLY file written to disk!
      const coldMsg = forced.messages.find((m) => m.toolCallId === "tc_cold_ok")!;
      assert.match(coldMsg.content[0]!.text, /^\[Paged out #obs_001 \| read src\/app\.ts \|/);
      assert.deepEqual(readdirSync(engine.store.refsDir), ["obs_001.txt"]);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("exports and restores checkpoints deterministically across reloads", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ckpt-"));
    try {
      const engine1 = new VirtualContextEngine({
        sessionId: "checkpoint-session",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });

      const payload = generateFileLines("config", 50, 80);
      const messages: TestMessage[] = [
        makeUser("Check config", 1),
        makeAssistant("Reading config.ts", 10),
        makeToolResult("tc_cfg", "read", payload, 11),
        makeAssistant("Working on next step", 20),
      ];

      engine1.recordAndWrapToolResult({
        toolCallId: "tc_cfg",
        toolName: "read",
        input: { path: "src/config.ts" },
        content: [{ type: "text", text: payload }],
        isError: false,
      });

      const projected1 = engine1.forceBatchFold(messages, { contextWindow: 200_000 });
      engine1.pageInAndPin("obs_001");
      const checkpoint = engine1.exportCheckpoint();

      // Rehydrate into a fresh engine instance.
      const engine2 = new VirtualContextEngine({
        sessionId: "checkpoint-session",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });
      const restored = engine2.restoreFromCheckpoints([checkpoint]);
      assert.equal(restored, true);

      const projected2 = engine2.projectMessages(messages, { contextWindow: 200_000 });
      assert.equal(projected2.didFlush, false);
      assert.equal(JSON.stringify(projected2.messages), JSON.stringify(projected1.messages));
      assert.deepEqual(engine2.getPinnedArtifacts(), ["file:src/config.ts"]);
      assert.equal(engine2.getStats().flushCount, 1);
      assert.equal(engine2.getStats().faultCount, 1);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("detects duplicate-read faults when a folded file is re-read directly and pins without mutating history", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-dup-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "dup-read-fault",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });

      const payload = generateFileLines("router", 50, 80);
      const messages: TestMessage[] = [
        makeUser("Inspect router.ts", 1),
        makeAssistant("Reading router.ts", 10),
        makeToolResult("tc_r1", "read", payload, 11),
        makeAssistant("Moving on", 20),
      ];

      engine.recordAndWrapToolResult({
        toolCallId: "tc_r1",
        toolName: "read",
        input: { path: "src/router.ts" },
        content: [{ type: "text", text: payload }],
        isError: false,
      });

      const firstFold = engine.forceBatchFold(messages, { contextWindow: 200_000 });
      assert.equal(firstFold.didFlush, true);
      const oldHandle = firstFold.messages.find((m) => m.toolCallId === "tc_r1")!.content[0]!.text;

      // Model re-reads src/router.ts directly via read tool -> fault detected & pinned.
      const reRead = engine.recordAndWrapToolResult({
        toolCallId: "tc_r2",
        toolName: "read",
        input: { path: "./src/router.ts" },
        content: [{ type: "text", text: payload }],
        isError: false,
      });
      assert.equal(reRead.detectedFault, true);
      assert.equal(reRead.pinnedArtifactKey, "file:src/router.ts");
      assert.equal(engine.isPinned("file:src/router.ts"), true);

      messages.push(makeToolResult("tc_r2", "read", payload, 25));
      messages.push(makeAssistant("Later turn", 30));

      const secondFold = engine.forceBatchFold(messages, { contextWindow: 200_000 });
      assert.equal(secondFold.didFlush, false, "pinned fresh copy must not be folded");
      assert.equal(
        secondFold.messages.find((m) => m.toolCallId === "tc_r1")!.content[0]!.text,
        oldHandle,
        "historical handle must remain frozen",
      );
      assert.equal(
        secondFold.messages.find((m) => m.toolCallId === "tc_r2")!.content[0]!.text,
        payload,
        "fresh re-read must stay resident",
      );
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("prevents emergency-fold thrashing when cold savings are below minBatchTokens", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-emg-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "emergency-thrash-guard",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 5_000,
      });

      // Only 1 small cold file (~1,000 tokens < minBatchTokens 5,000)
      const smallCold = generateFileLines("small", 50, 80);
      const messages: TestMessage[] = [
        makeUser("Check", 1),
        makeAssistant("Reading small.ts", 10),
        makeToolResult("tc_small", "read", smallCold, 11),
        makeAssistant("Hot turn", 20),
      ];
      engine.recordAndWrapToolResult({
        toolCallId: "tc_small",
        toolName: "read",
        input: { path: "src/small.ts" },
        content: [{ type: "text", text: smallCold }],
        isError: false,
      });

      const smallEstimate = engine.canEmergencyFold(messages, {
        contextWindow: 65_000,
        minBatchTokens: 5_000,
      });
      assert.equal(smallEstimate.canFold, false, "should not emergency-fold a tiny 1-file batch");

      // With a lower minBatchTokens threshold satisfied, emergency fold is allowed.
      const batchEstimate = engine.canEmergencyFold(messages, {
        contextWindow: 65_000,
        minBatchTokens: 500,
      });
      assert.equal(batchEstimate.canFold, true);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("bounds hot window by token budget on tight windows so large payloads do not starve folding", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-hotcap-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "hot-window-cap",
        storageRoot: tempDir,
        hotWindowTurns: 8,
        minHotWindowTurns: 2,
        hotWindowMaxRatio: 0.35, // 35% of 40k = 14k max hot tokens
        minBatchTokens: 6_000,
      });

      const messages: TestMessage[] = [makeUser("Audit 7 bulky files", 1)];
      // 7 turns * ~4,000 tokens each = ~28,000 tokens (all 7 would be locked if hotWindowTurns=8 had no token cap!)
      for (let t = 1; t <= 7; t++) {
        const tcId = `tc_bulk_${t}`;
        const payload = generateFileLines(`bulk_${t}`, 200, 80); // ~16k chars = ~4k tokens
        messages.push(makeAssistant(`Reading bulk_${t}.ts`, t * 10));
        engine.recordAndWrapToolResult({
          toolCallId: tcId,
          toolName: "read",
          input: { path: `src/bulk_${t}.ts` },
          content: [{ type: "text", text: payload }],
          isError: false,
        });
        messages.push(makeToolResult(tcId, "read", payload, t * 10 + 1));
      }

      // Turn 8 crosses 0.78 * 40k = 31.2k -> with hot window capped at 14k (~3 turns),
      // turns 1..4 (~16k tokens) become cold and fold cleanly in ONE batch!
      messages.push(makeAssistant("Turn 8 summary", 90));
      const res = engine.projectMessages(messages, {
        contextWindow: 40_000,
        minBatchTokens: 6_000,
        provider: "commandcode",
        cachePriceRatio: 0.02,
        systemPromptTokens: 4_000,
      });

      assert.equal(res.didFlush, true);
      assert.ok(res.foldedInBatch >= 5, `expected deep ceiling batch fold of >=5 cold files, got ${res.foldedInBatch}`);
      // Newest 2 assistant turns (Turn 8 summary + Turn 7 tc_bulk_7) remain strictly untouched!
      assert.equal(
        res.messages.find((m) => m.toolCallId === "tc_bulk_7")!.content[0]!.text.startsWith("[Paged out"),
        false,
      );
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("folds more deeply to 15% hot window on forced hard-ceiling flushes while keeping minHotWindowTurns", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-deep-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "deep-ceiling-flush",
        storageRoot: tempDir,
        hotWindowTurns: 8,
        minHotWindowTurns: 2,
        hotWindowMaxRatio: 0.3, // 30% of 40k = 12k (normally keeps 4 turns of 3k)
        hardCeilingRatio: 0.8,  // 32k ceiling
        minBatchTokens: 14_000,
      });

      // 9 turns * ~3,000 tokens each = ~27k + 6k sys = 33k (> 32k hard ceiling).
      // Under normal 30% (12k) hot window: turns 6..9 stay hot (~12k), cold turns 1..5 = ~15k.
      // Under forced 15% (6k) deep ceiling flush: only minHotWindowTurns (turns 8..9) stay hot,
      // folding turns 1..7 (7 files = ~21k) in ONE deep flush instead of 5 files!
      const messages: TestMessage[] = [makeUser("Audit 9 modules", 1)];
      for (let t = 1; t <= 9; t++) {
        const tcId = `tc_d_${t}`;
        const payload = generateFileLines(`deep_${t}`, 150, 80); // ~12k chars = ~3k tokens
        messages.push(makeAssistant(`Reading deep_${t}.ts`, t * 10));
        engine.recordAndWrapToolResult({
          toolCallId: tcId,
          toolName: "read",
          input: { path: `src/deep_${t}.ts` },
          content: [{ type: "text", text: payload }],
          isError: false,
        });
        messages.push(makeToolResult(tcId, "read", payload, t * 10 + 1));
      }

      const res = engine.projectMessages(messages, {
        contextWindow: 40_000,
        minBatchTokens: 14_000,
        provider: "commandcode",
        cachePriceRatio: 0.02,
        systemPromptTokens: 6_000,
      });

      assert.equal(res.didFlush, true);
      assert.equal(res.gateDecision.reason, "hard_ceiling");
      assert.equal(res.foldedInBatch, 7, "deep ceiling flush should fold turns 1..7 in one shot");
      // Newest 2 turns (tc_d_8 and tc_d_9) remain strictly untouched!
      assert.equal(
        res.messages.find((m) => m.toolCallId === "tc_d_8")!.content[0]!.text.startsWith("[Paged out"),
        false,
      );
      assert.equal(
        res.messages.find((m) => m.toolCallId === "tc_d_9")!.content[0]!.text.startsWith("[Paged out"),
        false,
      );
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("defers disk writes until fold so errors, hot payloads, and pre-redaction secrets never touch disk", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-lazy-write-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "lazy-write",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });

      const unredacted = `${generateFileLines("secret_doc", 50, 80)}\nAPI_KEY=sk-live-secret-99999`;
      const redacted = `${generateFileLines("secret_doc", 50, 80)}\nAPI_KEY=[REDACTED]`;

      engine.recordAndWrapToolResult({
        toolCallId: "tc_secret",
        toolName: "read",
        input: { path: "src/creds.ts" },
        content: [{ type: "text", text: unredacted }],
        isError: false,
      });
      engine.recordAndWrapToolResult({
        toolCallId: "tc_err",
        toolName: "bash",
        input: { command: "npm test" },
        content: [{ type: "text", text: "ERROR: secret token leaked\n".repeat(40) }],
        isError: true,
      });

      // Zero files written before an actual flush.
      assert.equal(existsSync(engine.store.refsDir), false);

      // Downstream redaction hook masked the message before context projection.
      const messages: TestMessage[] = [
        makeUser("Check creds", 1),
        makeAssistant("Reading creds.ts", 10),
        makeToolResult("tc_secret", "read", redacted, 11, false),
        makeToolResult("tc_err", "bash", "ERROR: secret token leaked\n".repeat(40), 12, true),
        makeAssistant("Hot turn", 20),
      ];

      const folded = engine.forceBatchFold(messages, { contextWindow: 200_000 });
      assert.equal(folded.didFlush, true);
      assert.equal(folded.foldedCount, 1);
      assert.deepEqual(readdirSync(engine.store.refsDir), ["obs_001.txt"]);

      const onDisk = readFileSync(path.join(engine.store.refsDir, "obs_001.txt"), "utf8");
      assert.match(onDisk, /\[REDACTED\]/);
      assert.doesNotMatch(onDisk, /sk-live-secret-99999/);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("enforces checkpoint sessionId equality and floors nextRefSeq from disk across branch switches", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-branch-restore-"));
    try {
      const engineA = new VirtualContextEngine({
        sessionId: "session-alpha",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });

      const payload1 = generateFileLines("branchA_file", 50, 80);
      const msgsA: TestMessage[] = [
        makeUser("Branch A", 1),
        makeAssistant("Read A", 10),
        makeToolResult("tc_a1", "read", payload1, 11),
        makeAssistant("Hot", 20),
      ];
      engineA.recordAndWrapToolResult({
        toolCallId: "tc_a1",
        toolName: "read",
        input: { path: "src/a.ts" },
        content: [{ type: "text", text: payload1 }],
        isError: false,
      });
      const foldA = engineA.forceBatchFold(msgsA, { contextWindow: 200_000 });
      assert.equal(foldA.didFlush, true);
      const ckptA = foldA.checkpoint!;

      // 1. A forked session with a different sessionId must reject session-alpha's checkpoints.
      const forkedEngine = new VirtualContextEngine({
        sessionId: "session-fork",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });
      assert.equal(forkedEngine.restoreFromCheckpoints([ckptA]), false);
      assert.deepEqual(forkedEngine.getFoldedMap(), {});

      // 2. Switching to an earlier branch of the SAME session with no checkpoint must NOT
      // overwrite obs_001.txt on disk; new folds must start at obs_002!
      const engineB = new VirtualContextEngine({
        sessionId: "session-alpha",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });
      assert.equal(engineB.restoreFromCheckpoints([]), false);

      const payload2 = generateFileLines("branchB_file", 50, 80);
      const msgsB: TestMessage[] = [
        makeUser("Branch B", 1),
        makeAssistant("Read B", 10),
        makeToolResult("tc_b1", "read", payload2, 11),
        makeAssistant("Hot", 20),
      ];
      engineB.recordAndWrapToolResult({
        toolCallId: "tc_b1",
        toolName: "read",
        input: { path: "src/b.ts" },
        content: [{ type: "text", text: payload2 }],
        isError: false,
      });
      const foldB = engineB.forceBatchFold(msgsB, { contextWindow: 200_000 });
      assert.equal(foldB.didFlush, true);
      assert.match(
        foldB.messages.find((m) => m.toolCallId === "tc_b1")!.content[0]!.text,
        /^\[Paged out #obs_002 \| read src\/b\.ts \|/,
      );

      // Switching back to Branch A still reads original obs_001 content untouched!
      assert.equal(engineA.store.readRef("obs_001").text, payload1);
      assert.equal(engineB.store.readRef("obs_002").text, payload2);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("caps pageInAndPin output at maxReadRefBytes with pagination instructions", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-readcap-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "read-cap",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
        maxReadRefBytes: 400,
      });

      const bigPayload = generateFileLines("biglog", 40, 80);
      const messages: TestMessage[] = [
        makeUser("Inspect log", 1),
        makeAssistant("Reading log", 10),
        makeToolResult("tc_log", "read", bigPayload, 11),
        makeAssistant("Hot", 20),
      ];
      engine.recordAndWrapToolResult({
        toolCallId: "tc_log",
        toolName: "read",
        input: { path: "build.log" },
        content: [{ type: "text", text: bigPayload }],
        isError: false,
      });
      engine.forceBatchFold(messages, { contextWindow: 200_000 });

      const firstPage = engine.pageInAndPin("obs_001");
      assert.equal(firstPage.found, true);
      assert.equal(firstPage.truncated, true);
      assert.ok(firstPage.nextStartLine && firstPage.nextStartLine > 1);
      assert.match(firstPage.text, /truncated at 400B/);
      assert.match(firstPage.text, new RegExp(`startLine=${firstPage.nextStartLine}`));

      const secondPage = engine.pageInAndPin("obs_001", firstPage.nextStartLine);
      assert.equal(secondPage.found, true);
      assert.match(secondPage.text, new RegExp(`biglog line ${firstPage.nextStartLine}:`));
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("preserves mid-conversation system messages untouched and recovers toolCall metadata after reload", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-sys-recover-"));
    try {
      const engine = new VirtualContextEngine({
        sessionId: "sys-recover",
        storageRoot: tempDir,
        hotWindowTurns: 1,
        minBatchTokens: 500,
      });

      const payload = generateFileLines("module", 50, 80);
      const leadingSys = { role: "system", content: "Leading prompt" };
      const midSys = { role: "system", content: "Mid-conversation tool delta" };
      const messages: VctxMessageLike[] = [
        leadingSys,
        makeUser("Inspect", 1),
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "tc_reloaded", name: "read", arguments: { path: "src/recovered.ts" } },
          ],
        },
        makeToolResult("tc_reloaded", "read", payload, 11),
        midSys,
        makeAssistant("Hot turn", 20),
      ];

      // Notice recordAndWrapToolResult was NEVER called (simulating /reload before first flush).
      const folded = engine.forceBatchFold(messages, {
        contextWindow: 200_000,
        systemPromptTokens: 2_000,
      });
      assert.equal(folded.didFlush, true);
      assert.equal(folded.messages[0], leadingSys, "leading system message preserved by reference");
      assert.equal(folded.messages[4], midSys, "mid-conversation system message preserved by reference");
      const foldedTool = folded.messages[3] as TestMessage;
      assert.match(foldedTool.content[0]!.text, /^\[Paged out #obs_001 \| read src\/recovered\.ts \|/);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("rejects checkpoints with non-finite nextRefSeq instead of poisoning the sequence", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-nonfinite-seq-"));
    try {
      const baseCheckpoint = {
        version: 1,
        sessionId: "nonfinite-session",
        nextRefSeq: Number.NaN,
        foldedMap: {},
        pinnedArtifacts: [],
        refs: {},
        toolCallToRef: {},
        manifest: [],
        flushCount: 0,
        faultCount: 0,
        tokensSavedTotal: 0,
      };
      for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
        const engine = new VirtualContextEngine({
          sessionId: "nonfinite-session",
          storageRoot: tempDir,
          hotWindowTurns: 1,
          minBatchTokens: 500,
        });
        assert.equal(engine.restoreFromCheckpoints([{ ...baseCheckpoint, nextRefSeq: bad }]), false);
        // Sequence must stay finite: a subsequent fold must not produce obs_NaN.
        assert.ok(Number.isFinite((engine as unknown as { nextRefSeq: number }).nextRefSeq));
      }
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("keeps packages/core strictly Pi-agnostic with zero Pi imports", () => {
    const coreDir = path.resolve(import.meta.dirname, "../packages/core");
    const files = readdirSync(coreDir).filter((name) => name.endsWith(".ts"));
    assert.ok(files.length >= 6, "expected core TypeScript modules");

    for (const file of files) {
      const source = readFileSync(path.join(coreDir, file), "utf8");
      assert.doesNotMatch(
        source,
        /@(?:earendil-works|mariozechner)\/pi-/,
        `packages/core/${file} must not import Pi packages`,
      );
    }
  });
});
