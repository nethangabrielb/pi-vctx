import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  computeAdaptiveMinBatchTokens,
  DEFAULT_ENGINE_SETTINGS,
  detectGateMode,
  evaluateGate,
  isLocalProvider,
  shouldFlushApi,
  shouldFlushLocal,
} from "../packages/core/gate.ts";

describe("Dual-mode break-even and local high-water gate", () => {
  const apiConfig = {
    estimatedRemainingTurns: 12,
    cachePriceRatio: 0.1,
    minBatchTokens: 20_000,
    hardCeilingRatio: 0.78,
  };

  it("enforces minBatchTokens in API mode", () => {
    const decision = shouldFlushApi(19_999, 0, 50_000, 200_000, apiConfig);
    assert.equal(decision.shouldFlush, false);
    assert.equal(decision.reason, "below_min_batch");
  });

  it("evaluates strict break-even inequality R * c * B > (1 - c) * S", () => {
    // R=12, c=0.1 -> R*c*B = 1.2 * 30_000 = 36_000.
    // (1-c)*S = 0.9 * 40_000 = 36_000 -> equal is NOT strictly greater -> no flush.
    const equalCase = shouldFlushApi(30_000, 40_000, 90_000, 200_000, apiConfig);
    assert.equal(equalCase.shouldFlush, false);
    assert.equal(equalCase.reason, "not_profitable");
    assert.equal(Math.round(equalCase.expectedSavings), 36_000);
    assert.equal(Math.round(equalCase.recomputePenalty), 36_000);

    // Increase B by 100 tokens -> 1.2 * 30_100 = 36_120 > 36_000 -> flush!
    const profitableCase = shouldFlushApi(30_100, 40_000, 90_100, 200_000, apiConfig);
    assert.equal(profitableCase.shouldFlush, true);
    assert.equal(profitableCase.reason, "break_even");

    // Large suffix S makes eviction unprofitable -> no flush.
    const largeSuffix = shouldFlushApi(25_000, 100_000, 130_000, 200_000, apiConfig);
    assert.equal(largeSuffix.shouldFlush, false);
    assert.equal(largeSuffix.reason, "not_profitable");
  });

  it("triggers API hard safety ceiling at 0.78 without thrashing small batches, and at 0.95 for imminent overflow", () => {
    // At 0.78 * 200k = 156k: small B < minBatchTokens holds off to avoid 1-item-per-turn cache thrashing.
    const smallAt78 = shouldFlushApi(5_000, 150_000, 156_000, 200_000, apiConfig);
    assert.equal(smallAt78.shouldFlush, false);
    assert.equal(smallAt78.reason, "below_min_batch");

    // At 0.78 * 200k = 156k with B >= minBatchTokens: flushes even though break-even is unprofitable.
    const batchAt78 = shouldFlushApi(25_000, 130_000, 156_000, 200_000, apiConfig);
    assert.equal(batchAt78.shouldFlush, true);
    assert.equal(batchAt78.reason, "hard_ceiling");

    // At 0.95 * 200k = 190k (imminent overflow): flushes even when B < minBatchTokens.
    const imminentOverflow = shouldFlushApi(5_000, 185_000, 190_000, 200_000, apiConfig);
    assert.equal(imminentOverflow.shouldFlush, true);
    assert.equal(imminentOverflow.reason, "hard_ceiling");

    // Even at imminent overflow, zero cold tokens cannot flush.
    const noCold = shouldFlushApi(0, 195_000, 195_000, 200_000, apiConfig);
    assert.equal(noCold.shouldFlush, false);
    assert.equal(noCold.reason, "no_candidates");
  });

  it("detects local fixed-KV providers vs hosted API providers", () => {
    assert.equal(isLocalProvider("ollama", undefined), true);
    assert.equal(isLocalProvider("llama.cpp", undefined), true);
    assert.equal(isLocalProvider("vllm", undefined), true);
    assert.equal(isLocalProvider("basalt", undefined), true);
    assert.equal(isLocalProvider("custom", "http://localhost:11434/v1"), true);
    assert.equal(isLocalProvider("custom", "http://127.0.0.1:8080/v1"), true);

    // LAN / Tailscale rigs default to local when no paid model cost is configured,
    // while paid corporate API proxies on private IPs stay in api mode.
    assert.equal(isLocalProvider("custom", "http://192.168.1.50:8080/v1"), true);
    assert.equal(isLocalProvider("custom", "http://10.0.0.42:8000/v1"), true);
    assert.equal(isLocalProvider("custom", "http://100.88.12.3:8080/v1"), true);
    assert.equal(isLocalProvider("custom", "http://rig.tail1234.ts.net:8080/v1"), true);
    assert.equal(
      isLocalProvider("custom", "http://192.168.1.50:4000/v1", { hasModelCost: true }),
      false,
    );
    assert.equal(
      detectGateMode(
        { provider: "custom", baseUrl: "http://10.0.0.42:4000/v1", hasModelCost: true },
        "auto",
      ),
      "api",
    );
    assert.equal(
      detectGateMode(
        { provider: "custom", baseUrl: "http://192.168.1.50:8080/v1", hasModelCost: false },
        "auto",
      ),
      "local",
    );

    assert.equal(isLocalProvider("anthropic", "https://api.anthropic.com"), false);
    assert.equal(isLocalProvider("openai", "https://api.openai.com/v1"), false);
    assert.equal(isLocalProvider("google", "https://generativelanguage.googleapis.com"), false);

    assert.equal(detectGateMode({ provider: "ollama" }, "auto"), "local");
    assert.equal(detectGateMode({ provider: "anthropic" }, "auto"), "api");
    assert.equal(detectGateMode({ provider: "anthropic" }, "local"), "local");
    assert.equal(detectGateMode({ provider: "ollama" }, "api"), "api");
  });

  it("enforces local high-water ratio and minBatchTokens in local mode", () => {
    const localConfig = {
      localHighWaterRatio: 0.65,
      minBatchTokens: 20_000,
    };

    const belowWater = shouldFlushLocal(25_000, 64_000, 100_000, localConfig);
    assert.equal(belowWater.shouldFlush, false);
    assert.equal(belowWater.reason, "below_high_water");

    const belowBatch = shouldFlushLocal(15_000, 70_000, 100_000, localConfig);
    assert.equal(belowBatch.shouldFlush, false);
    assert.equal(belowBatch.reason, "below_min_batch");

    const trigger = shouldFlushLocal(20_000, 65_000, 100_000, localConfig);
    assert.equal(trigger.shouldFlush, true);
    assert.equal(trigger.reason, "local_high_water");

    // Imminent KV overflow (>= 95% of window) bypasses minBatchTokens so local rigs never OOM.
    const imminentLocal = shouldFlushLocal(3_000, 95_000, 100_000, localConfig);
    assert.equal(imminentLocal.shouldFlush, true);
    assert.equal(imminentLocal.reason, "local_high_water");

    const imminentLocalEmpty = shouldFlushLocal(0, 99_000, 100_000, localConfig);
    assert.equal(imminentLocalEmpty.shouldFlush, false);
    assert.equal(imminentLocalEmpty.reason, "no_candidates");

    const viaEvaluate = evaluateGate({
      coldTokensB: 22_000,
      suffixTokensS: 90_000,
      totalTokens: 70_000,
      runtime: {
        contextWindow: 100_000,
        provider: "llama.cpp",
        baseUrl: "http://127.0.0.1:8080/v1",
      },
      config: DEFAULT_ENGINE_SETTINGS,
    });
    assert.equal(viaEvaluate.mode, "local");
    assert.equal(viaEvaluate.shouldFlush, true);
    assert.equal(viaEvaluate.reason, "local_high_water");
  });

  it("uses runtime model cachePriceRatio and cacheWriteMultiplier to avoid premature flushes", () => {
    // At c=0.10, B=25_000, S=25_000, R=12: savings = 30_000 > penalty 22_500 -> flushes.
    const atTenth = evaluateGate({
      coldTokensB: 25_000,
      suffixTokensS: 25_000,
      totalTokens: 60_000,
      runtime: { contextWindow: 1_000_000, provider: "commandcode", cachePriceRatio: 0.1 },
      config: DEFAULT_ENGINE_SETTINGS,
    });
    assert.equal(atTenth.shouldFlush, true);

    // At c=0.02 (50x cheap cache like DeepSeek V4.1 Flash): savings = 6_000 < penalty 24_500 -> stays cached!
    const atFiftieth = evaluateGate({
      coldTokensB: 25_000,
      suffixTokensS: 25_000,
      totalTokens: 60_000,
      runtime: { contextWindow: 1_000_000, provider: "commandcode", cachePriceRatio: 0.02 },
      config: DEFAULT_ENGINE_SETTINGS,
    });
    assert.equal(atFiftieth.shouldFlush, false);
    assert.equal(atFiftieth.reason, "not_profitable");

    // Anthropic cacheWrite surcharge w=1.25 raises recompute penalty from (1 - 0.1)*S = 0.9*S to (1.25 - 0.1)*S = 1.15*S.
    // B=30_000, S=35_000, R=12, c=0.1 -> savings = 36_000.
    // At w=1.0: penalty = 31_500 (flushes). At w=1.25: penalty = 40_250 (holds off).
    const noWriteSurcharge = shouldFlushApi(30_000, 35_000, 80_000, 200_000, apiConfig, 1.0);
    assert.equal(noWriteSurcharge.shouldFlush, true);

    const withWriteSurcharge = shouldFlushApi(30_000, 35_000, 80_000, 200_000, apiConfig, 1.25);
    assert.equal(withWriteSurcharge.shouldFlush, false);
    assert.equal(withWriteSurcharge.reason, "not_profitable");
  });

  it("scales adaptive minBatchTokens across small local and large cloud windows", () => {
    assert.equal(computeAdaptiveMinBatchTokens(1_000_000), 20_000);
    assert.equal(computeAdaptiveMinBatchTokens(200_000), 20_000);
    assert.equal(computeAdaptiveMinBatchTokens(65_000), 20_000);
    assert.equal(computeAdaptiveMinBatchTokens(40_000), 14_000);
    assert.equal(computeAdaptiveMinBatchTokens(32_000), 11_200);
    assert.equal(computeAdaptiveMinBatchTokens(10_000), 4_000);

    // Local 32k model with adaptive minBatchTokens=11200 flushes cleanly once batch reaches 11.2k above 0.65 high-water.
    const localSmall = evaluateGate({
      coldTokensB: 12_000,
      suffixTokensS: 9_000,
      totalTokens: 22_000,
      runtime: {
        contextWindow: 32_000,
        provider: "ollama",
        minBatchTokens: computeAdaptiveMinBatchTokens(32_000),
      },
      config: DEFAULT_ENGINE_SETTINGS,
    });
    assert.equal(localSmall.mode, "local");
    assert.equal(localSmall.shouldFlush, true);
    assert.equal(localSmall.reason, "local_high_water");
  });
});
