# VCTX Benchmark Report

Sections 1–4 describe the **legacy engine** (`hotWindowMaxRatio = 0.30` normally, `0.15` during forced `hard_ceiling`/`local_high_water` flushes with `minHotWindowTurns = 2`, adaptive `minBatchTokens = 35%` capped at `20k`, `hardCeilingRatio = 0.80` with `0.95` imminent-overflow bypass, dynamic `model.contextWindow - compaction.reserveTokens`, dynamic model-cost `c`/`w`, and self-calibrating `charsPerToken`).

## 1. Methodology

- **Tier 1 (`bench/tier1-replay.ts`):** Deterministic replay of 6 anonymized real long-horizon Pi sessions (`190-326` turns, `166k-368k` peak raw tokens) through 3 arms (`vanilla`, `naive-rolling`, `pi-vctx`), scored with `OwnCacheMeter` (`H_t = min(P_t, LCP_t)`).
- **Tier 2 (`bench/tier2-live-ab.ts`):** Live 1-to-1 paired headless Pi (`--mode json`) A/B runs on isolated synthetic repos (`bench/fixtures.ts`) with objective `node --test` verifiers and unique per-run prompt nonces to eliminate cross-arm prefix-cache leakage.
- **Zero manual tuning:** Every live `pi-vctx` run uses pure default configuration (zero `VCTX_*` env overrides) against native vanilla Pi under an identical `40k` effective context budget configured via workspace `.pi/settings.json` (`compaction.reserveTokens = model.contextWindow - 40000`, `keepRecentTokens = 10000`).

---

## 2. Tier 1: Real Long-Horizon Pi Sessions (6 Sessions, 190 to 326 Turns, 166k to 368k Peak)

| Pricing Regime | Vanilla (Unfolded) | Naive Rolling Masking | `pi-vctx` (Default) | `pi-vctx` Warm Cache Hit |
| --- | ---: | ---: | ---: | ---: |
| **Anthropic 10x (`c=0.10, w=1.25`)** | 28,897,645 | 19,175,426 (-33.6%, 838 flushes) | **17,799,909 (-38.4% vs. vanilla, -7.2% vs. rolling)** | **97.4% - 99.1%** (1-3 flushes/session) |
| **Standard 10x (`c=0.10, w=1.00`)** | 28,457,749 | 17,052,204 (-40.1%, 838 flushes) | **17,213,695 (-39.5% vs. vanilla)** | **97.4% - 99.1%** (1-3 flushes/session) |
| **DeepSeek 50x (`c=0.02, w=1.00`)** | 7,099,216 | 10,204,753 (**+43.7%**, 838 flushes) | **5,557,154 (-21.7% vs. vanilla, -45.5% vs. rolling)** | **97.8% - 99.0%** (1-2 flushes/session) |

---

## 3. Tier 2: Live Paired Compaction Gauntlet (`40k` Cap, 3 Models Across 2 Providers)

Workload (`compaction-gauntlet`): 3 early spec files containing 6 exact non-guessable production constants + 14 bulky service modules (~95k raw tokens if read in full) + cross-file config sync verified by `node --test` (`360s` per-run timeout).

| Provider / Model | Window / Auto `c, w` | Arm | Result | Turns | LLM Compactions (Pause) | Prov Warm Hit | Own-Cache Hit | Uncached In | Cache Read | Cost (USD) | Wall (p95) |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `commandcode` / `deepseek/deepseek-v4.1-flash` (`low`) | `1,000,000` / `0.02, 1.00` | `vanilla` | **TIMEOUT** | 15 | 2 (37.1s) | 65.1% | n/a | 111,171 | 202,240 | $0.02126 | 360.1s (15.5s) |
| `commandcode` / `deepseek/deepseek-v4.1-flash` (`low`) | `1,000,000` / `0.02, 1.00` | `pi-vctx` | **PASS** | 22 | **0 (0.0s)** | 61.7% | 52.6% | 200,342 | 318,208 | $0.03350 | **197.0s** (20.0s) |
| `commandcode` / `z-ai/glm-5.3-flash` (`low`) | `1,048,576` / `0.20, 1.00` | `vanilla` | PASS | 21 | 3 (36.9s) | 68.4% | n/a | 142,129 | 301,280 | $0.03455 | 91.0s (3.4s) |
| `commandcode` / `z-ai/glm-5.3-flash` (`low`) | `1,048,576` / `0.20, 1.00` | `pi-vctx` | **PASS** | 21 | **0 (0.0s)** | 60.7% | 49.1% | 180,000 | 273,280 | $0.03591 | **52.0s** (3.7s) |
| `openai-codex` / `gpt-6.3-astra` (`medium`) | `272,000` / `0.05, 1.25` | `vanilla` | PASS | 23 | 0 (0.0s) | 96.6% | n/a | 5,596 | 90,440 | $0.12074 | 64.7s (4.7s) |
| `openai-codex` / `gpt-6.3-astra` (`medium`) | `272,000` / `0.05, 1.25` | `pi-vctx` | **PASS** | 23 | **0 (0.0s)** | **96.8%** | **96.7%** | **5,460** | 88,505 | **$0.11892** | 69.2s (**4.2s**) |

*Note:*
- *`google/gemini-3.8-flash` on `commandcode` returned an immediate Turn-2 upstream error on both arms during this pass and is omitted.*

### Key Takeaways

- **100% elimination of LLM compaction pauses across all 3 models:** `pi-vctx` triggered **0 LLM compactions (`0.0s`)** vs. vanilla's **5 LLM compactions (`74.0s` stalled)**.
- **Major wall-clock wins under context pressure:**
  - `deepseek/deepseek-v4.1-flash`: `pi-vctx` **passed in `197.0s`** while vanilla **timed out at `360.1s`** after 2 compactions (**-45%** wall time).
  - `z-ai/glm-5.3-flash`: `pi-vctx` **passed in `52.0s`** vs. vanilla's **`91.0s`** (**-43%** wall time, identical 21 turns, near-identical cost `$0.0359` vs. `$0.0346`).
- **Zero-overhead frontier parity:** On `openai-codex / gpt-6.3-astra` (`medium`), the model used targeted line-range reads (~5.5k tokens total) and `pi-vctx` stayed completely passive (`0` flushes, `96.8%` provider cache hit vs. `96.7%` own-cache meter, lower cost `$0.11892` vs. `$0.12074`, lower p95 `4.2s` vs. `4.7s`).
- **Long-horizon cost savings (Tier 1, realistic 200k+ windows):** On 6 real 190-326 turn Pi sessions, `pi-vctx` cut billed tokens **-38.4% to -39.5%** at `c = 0.10` and **-21.7%** at `c = 0.02` (vs. naive rolling masking inflating `c = 0.02` cost by **+43.7%**), holding **97.4%-99.1%** warm cache hit rates with only 1-3 flushes per session.

## 4. Live Production Trace (Full `272k` Window, Real Application Repo)

An anonymized **152-turn live coding session** in a production TypeScript repository complements the offline replays (Tier 1) and the `40k`-capped synthetic gauntlet (Tier 2). The session used `pi-vctx` with default settings on `gpt-6.3-astra` (`272k` context window):

| Session Phase | Turns | Provider Actual Input Tokens | Flushes | Folded Tool Results | Page Faults | LLM Compactions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Passive growth (prefix cache intact) | 1 - 128 | up to 254,493 | 0 | 0 | 0 | 0 |
| Single atomic batch flush | 129 | **77,243 (-69.6%)** | 1 | 80 | 0 | 0 |
| Continued post-flush work | 130 - 152 | 77,243 -> 108,288 | 1 (no new flush) | 80 | **0** | **0** |

- **Zero premature churn:** `pi-vctx` stayed completely passive across the first 128 turns, preserving full prefix caching until the session approached the effective window ceiling.
- **One flush replaced LLM compaction:** At turn 129, a single programmatic batch fold evicted 80 cold tool results and cut actual provider input tokens by **177,250 tokens (-69.6%)** with zero LLM compaction pause.
- **Zero thrashing afterward:** Across the remaining 23 turns (`77k -> 108k` tokens), the model needed zero `read_ref` page-ins (`0` page faults) and triggered no further flushes.

---

## 5. Real-world OMP performance

The benchmark covers 29 real OMP coding sessions recorded December 20–26, 2026, with 3,247 metered GPT requests and at least 20 requests per session. Across two retrieval scenarios, estimated input costs were **25.6–34.7% lower** with VCTX than with default OMP. Average prompt size fell from **95k to 47k tokens**.

**Methodology.** The benchmark replays the same recorded actions and answers offline for each strategy. The native OMP baseline uses a 231,500-token threshold. This comparison is not a live A/B trial and does not measure answer quality.

| Strategy | Estimated input cost | Savings vs baseline | Average prompt (tokens) | Peak prompt (tokens) | Native compactions |
|---|---:|---:|---:|---:|---:|
| Native OMP | $322.85 | — | 95k | 231k | 8 |
| Native, 100k threshold | $257.76 | 20.2% | 60k | 100k | 42 |
| Legacy, 4.3% refetched | $374.73 | −16.1% | 106k | 231k | 2 |
| pi-vctx, 4.3% refetched | $210.72 | 34.7% | 47k | 122k | 0 |
| pi-vctx, 28% refetched | $240.16 | 25.6% | 47k | 122k | 0 |

For the nine sessions with at least 100 requests, estimated savings were 38.4% at low retrieval and 29.4% at high retrieval. All nine cost less in both scenarios. The other 20 sessions showed estimated savings of 14.2% and 4.9% in aggregate, but 11 cost more at high retrieval.

**Pricing.** The cost model uses per-request prices, provider output counts, 3.96 characters per token and unchanged message prefixes to estimate input and cache-read costs. It prices cache reads at 5% of the input rate and limits prefix reuse on observed cold misses. Each simulated compaction costs 5,500 output tokens and leaves a 31k-token summary. Each hypothetical retrieval adds a cached prompt, 430 output tokens and 800 result tokens. The two retrieval rates are sensitivity assumptions, not measured bounds. Ordinary completion costs are excluded.

**Validation.** Replaying the engine indicated by each transcript's last checkpoint (native if absent), without extra hypothetical retrievals, yielded $331.41 vs $337.36 recorded input-side cost (−1.8%). The capsule subset was **13.6% low** and included only four sessions, one long. Aggregate agreement does not prove invoice savings, equivalent answers or equal task completion.

## 6. Reproducing Benchmarks

```bash
# Replay local OMP histories; the aggregate JSON excludes paths, IDs and text.
npm run bench:omp -- --report omp-replay.json

# Tier 1: offline replay on synthetic traces
npm run bench:tier1

# Tier 1: offline replay on anonymized real Pi sessions
node bench/tier1-replay.ts --sessions ~/.pi/agent/sessions --limit 6 --min-turns 15 --min-tokens 40000 --no-synthetic

# Tier 2: live paired compaction gauntlet (auto-detects model contextWindow)
VCTX_ENGINE=legacy node bench/tier2-live-ab.ts --provider commandcode --model z-ai/glm-5.3-flash --thinking low --task compaction-gauntlet --runs 1 --context-budget 40000 --keep-recent 10000
```
