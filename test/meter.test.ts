import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { OwnCacheMeter, providerPromptTokens, ProviderUsageMeter } from "../packages/core/meter.ts";

describe("Own-cache LCP accounting meter", () => {
  it("reports near-100% prefix retention on normal turns and captures flush drops", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-meter-"));
    const metricsPath = path.join(tempDir, "metrics.jsonl");

    try {
      const meter = new OwnCacheMeter({ metricsPath });
      const systemPrompt = "You are a helpful coding assistant. ".repeat(40);
      const largePayload1 = "const auth = true;\n".repeat(400);
      const largePayload2 = "const db = true;\n".repeat(400);

      const turn1Messages = [
        { role: "user", content: "Inspect auth.ts" },
        { role: "assistant", content: "Reading auth.ts" },
        { role: "toolResult", toolCallId: "tc1", content: largePayload1 },
      ];

      const rec1 = meter.recordRequest(
        { model: "claude", system: systemPrompt, messages: turn1Messages },
        { didFlush: false, flushCount: 0, faultCount: 0, pinnedCount: 0, foldedCount: 0 },
      );
      assert.equal(rec1.isFirstTurn, true);
      assert.equal(rec1.cacheHitTokens, 0);
      assert.equal(rec1.hitRate, 0);

      // Turn 2 appends a small turn without mutating earlier messages.
      const turn2Messages = [
        ...turn1Messages,
        { role: "assistant", content: "Looks good, checking db.ts" },
        { role: "toolResult", toolCallId: "tc2", content: "small output" },
      ];
      const rec2 = meter.recordRequest(
        { model: "claude", system: systemPrompt, messages: turn2Messages },
        { didFlush: false, flushCount: 0, faultCount: 0, pinnedCount: 0, foldedCount: 0 },
      );
      assert.equal(rec2.isFirstTurn, false);
      assert.ok(rec2.hitRate > 0.95, `expected >95% cache hit rate on append turn, got ${rec2.hitRate}`);
      assert.equal(rec2.cacheHitTokens, Math.min(rec2.promptTokens, rec2.lcpTokens));

      // Turn 3 appends another large payload (still no flush).
      const turn3Messages = [
        ...turn2Messages,
        { role: "assistant", content: "Reading db.ts" },
        { role: "toolResult", toolCallId: "tc3", content: largePayload2 },
      ];
      const rec3 = meter.recordRequest(
        { model: "claude", system: systemPrompt, messages: turn3Messages },
        { didFlush: false, flushCount: 0, faultCount: 0, pinnedCount: 0, foldedCount: 0 },
      );
      // LCP matches the entire Turn 2 prompt (~half of Turn 3 since largePayload2 doubled the prompt).
      assert.ok(rec3.lcpTokens >= rec2.promptTokens - 2, "LCP should retain full prior turn prefix");

      // Turn 4 performs a batch flush replacing tc1's large payload with a compact handle.
      const turn4FlushedMessages = [
        { role: "user", content: "Inspect auth.ts" },
        { role: "assistant", content: "Reading auth.ts" },
        { role: "toolResult", toolCallId: "tc1", content: '[Paged out #obs_001 | read auth.ts | Call read_ref("obs_001")]' },
        { role: "assistant", content: "Looks good, checking db.ts" },
        { role: "toolResult", toolCallId: "tc2", content: "small output" },
        { role: "assistant", content: "Reading db.ts" },
        { role: "toolResult", toolCallId: "tc3", content: largePayload2 },
        { role: "assistant", content: "Continuing after flush" },
      ];
      const rec4 = meter.recordRequest(
        { model: "claude", system: systemPrompt, messages: turn4FlushedMessages },
        { didFlush: true, flushCount: 1, faultCount: 0, pinnedCount: 0, foldedCount: 1 },
      );
      assert.equal(rec4.didFlush, true);
      assert.ok(
        rec4.hitRate < 0.35,
        `expected prefix drop on flush turn when early payload changes, got ${rec4.hitRate}`,
      );

      // Turn 5 appends after the flush: cache hit rate immediately recovers to >95%!
      const turn5Messages = [
        ...turn4FlushedMessages,
        { role: "user", content: "Next step" },
      ];
      const rec5 = meter.recordRequest(
        { model: "claude", system: systemPrompt, messages: turn5Messages },
        { didFlush: false, flushCount: 1, faultCount: 0, pinnedCount: 0, foldedCount: 1 },
      );
      assert.ok(rec5.hitRate > 0.95, `expected cache recovery after flush, got ${rec5.hitRate}`);

      // Verify JSONL persistence.
      const lines = readFileSync(metricsPath, "utf8").trim().split("\n");
      assert.equal(lines.length, 5);
      const parsedLast = JSON.parse(lines[4]!);
      assert.equal(parsedLast.turn, 5);
      assert.equal(parsedLast.flushCount, 1);

      const stats = meter.getStats();
      assert.equal(stats.turns, 5);
      assert.equal(stats.warmTurns, 4);
      assert.equal(stats.flushCount, 1);
      assert.equal(stats.foldedCount, 1);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("ignores corrupt provider usage instead of recording impossible hit rates", () => {
    const meter = new ProviderUsageMeter();
    const good = { input: 100, cacheRead: 300, cacheWrite: 0 };
    meter.recordUsage(good);
    for (const bad of [{ cacheRead: -50 }, { input: Number.NaN }, { cacheWrite: Number.POSITIVE_INFINITY }]) {
      assert.equal(providerPromptTokens({ ...good, ...bad }), 0);
      assert.equal(meter.recordUsage({ ...good, ...bad }), undefined);
      meter.restoreUsage({ ...good, ...bad });
    }
    assert.equal(meter.getStats().turns, 1);
  });

  it("isolates own-cache accounting per run", () => {
    const runA = new OwnCacheMeter();
    const runB = new OwnCacheMeter();

    const payload = { system: "shared prompt", messages: [{ role: "user", content: "hello world" }] };
    runA.recordRequest(payload);
    const recB = runB.recordRequest(payload);

    assert.equal(recB.cacheHitTokens, 0, "runB must not credit cache hits from runA");
  });

  it("refuses to follow symlinked metricsPath or safeRoot and writes metrics with 0o600 permissions", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-meter-sec-"));
    try {
      const outsideFile = path.join(tempDir, "outside.txt");
      writeFileSync(outsideFile, "untouched", "utf8");

      const safeRoot = path.join(tempDir, "vctx");
      const sessionDir = path.join(safeRoot, "sess");
      mkdirSync(sessionDir, { recursive: true });

      const symlinkMetrics = path.join(sessionDir, "metrics.jsonl");
      symlinkSync(outsideFile, symlinkMetrics);

      const badMeter = new OwnCacheMeter({ metricsPath: symlinkMetrics, safeRoot });
      assert.throws(() => badMeter.recordRequest({ messages: [] }), /symlink/i);
      assert.equal(readFileSync(outsideFile, "utf8"), "untouched");

      // Normal metrics file is created with 0o600 permissions on POSIX.
      const goodMetrics = path.join(safeRoot, "sess-ok", "metrics.jsonl");
      const goodMeter = new OwnCacheMeter({ metricsPath: goodMetrics, safeRoot });
      goodMeter.recordRequest({ messages: [{ role: "user", content: "hi" }] });
      if (process.platform !== "win32") {
        assert.equal(statSync(goodMetrics).mode & 0o777, 0o600);
      }
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });
});
