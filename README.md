# pi-vctx

[![npm version](https://img.shields.io/npm/v/pi-vctx?style=flat-square&logo=npm&logoColor=white&color=CB3837)](https://www.npmjs.com/package/pi-vctx) [![Pi Catalog](https://img.shields.io/badge/Pi-Catalog-2563EB?style=flat-square)](https://pi.dev/packages/pi-vctx)

![pi-vctx: Virtual memory for AI agents. Peak warm cache hit rate of 99.1% across six session replays.](https://raw.githubusercontent.com/nethangabrielb/pi-vctx/main/pi-vctx.png)

Cache-safe Virtual Context Engine for `@earendil-works/pi-coding-agent` with a standalone, Pi-agnostic TypeScript core (`src/core/`).

`pi-vctx` treats the LLM context window like an OS virtual memory hierarchy governed by KV-prefix-cache economics:

- **Zero-LLM programmatic folding:** Evicts cold raw tool outputs (L3) behind compact, self-describing handles without slow, lossy LLM compaction pauses.

- **Monotonic batch eviction:** Preserves byte-for-byte prefix invariance between flushes and triggers a single batch flush only when break-even cache math (`R * c * B > (w - c) * S` for hosted APIs) or a fixed-KV high-water mark (for local models) justifies the one-time prefix recompute penalty.

- **Zero-config model adaptation:** Automatically derives effective context budget (`model.contextWindow - compaction.reserveTokens`), cache pricing (`c` and `w` from `model.cost`), adaptive batch size (`35%` of effective window, `[4k, 20k]`), token-bounded hot window (`max 8 turns` / `30%` of window, narrowing to `15%` with `min 2 turns` on forced ceiling/local flushes), and empirical `charsPerToken` density from live provider usage.

- **Lossless on-demand paging & fault pinning:** Eligible cold tool outputs are written lazily at fold time (post-redaction, never errors or hot/pinned payloads) with atomic `O_EXCL` `0o600` files inside `0o700` symlink-checked `<storageRoot>/<sessionId>/refs/` directories (defaulting to `~/.pi/agent/vctx`, or `$PI_CODING_AGENT_DIR/vctx`). Calling `read_ref(id)` (bounded per call with line pagination) or re-reading a paged-out file returns content at the conversation tail without mutating historical turns, and pins that `artifactKey` so active working sets never thrash. When `read_ref` is not in Pi's active tools (for example in a restricted subagent), folding is skipped so the model is never left with unreadable handles.

- **Turn-1 tool-boundary hygiene (HSA):** Converts silent empty outputs (`""`, `[]`, `{}`) from non-error search/lookup tools into explicit `EMPTY_RESULT` envelopes so short runs benefit immediately.

- **Live cache telemetry:** Each assistant response with positive prompt usage adds a `source: "provider"` row to `<storageRoot>/<sessionId>/metrics.jsonl`. Prompt tokens are uncached input plus cache reads and writes. The hit rate is cache reads divided by prompt tokens. Older rows without a source estimate prefix overlap instead; do not mix the two. Offline replay still uses own-cache LCP.

---

## Research Foundation

1. **Folio (`arXiv:2611.16627`, Nov 2026):** 3-tier L1/L2/L3 programmatic handle folding (median 613 ms vs. 101s LLM compaction, 92.0% cache hit rate, 58% normalized cost reduction).

2. **Context Has a Price (`arXiv:2611.22238`, Nov 2026):** Break-even batch eviction gate `R * c * B > (1 - c) * S` (generalized here to `(w - c) * S` for cache-write surcharges) and own-cache LCP accounting `H_t = min(P_t, LCP_t)`.

3. **Pichay (`arXiv:2603.09023`, Mar 2026):** OS-style demand paging with compact handles and fault-driven artifact pinning.

4. **UCSD Masking Study (`arXiv:2606.00408`, May 2026) & How Fast Do Agents Rot? (`arXiv:2609.01660`, Sep 2026):** Safety invariants protecting strong models (never fold errors, only fold raw L3 payloads, keep a hot recency window).

5. **Harness Sensitivity Audit / HSA (`arXiv:2612.06911`, Dec 2026):** Explicit empty-result status envelopes at the tool boundary.

---

## Architecture

```text
src/
├── index.ts          # Thin Pi ExtensionAPI adapter (hooks, read_ref tool, /vctx command)
└── core/             # Zero Pi imports (reusable in proxies or other harnesses)
    ├── types.ts      # Core types, checkpoints, metrics, and structural message contracts
    ├── store.ts      # L3 atomic disk store + normalized artifact keys + L2 manifest
    ├── hsa.ts        # Silent empty-result detector & structured envelope wrapper
    ├── gate.ts       # API break-even gate + local fixed-KV high-water gate + token estimator
    ├── meter.ts      # Own-cache LCP accounting + per-turn JSONL telemetry
    ├── engine.ts     # VirtualContextEngine (monotonic foldedMap, pinning, checkpoints)
    ├── checkpoint-log.ts # Saves engine state as one full checkpoint plus changes
    └── index.ts      # Standalone core barrel export
bench/
├── BENCHMARK.md      # Compiled Tier 1 & Tier 2 multi-model benchmark results
├── fixtures.ts       # Isolated benchmark repos with objective node:test verifiers
├── tier1-replay.ts   # Offline own-cache replay (synthetic & anonymized Pi sessions)
└── tier2-live-ab.ts  # Headless Pi live A/B runner (auto-detects model contextWindow)
```

---

## Configuration

`pi-vctx` works out of the box with zero configuration. Optional environment variables override auto-derived defaults:

| Variable | Default | Description |
| --- | --- | --- |
| `VCTX_HOT_WINDOW` | `8` (max `30%` of window) | Trailing assistant turns kept hot; bounded by `30%` of effective window (`15%` during forced ceiling/local flushes, always keeping at least `2` turns) |
| `VCTX_MIN_BATCH_TOKENS` | adaptive (`35%` of window, `[4000, 20000]`) | Minimum eligible cold tokens `B` before flushing |
| `VCTX_CONTEXT_WINDOW` | `model.contextWindow - compaction.reserveTokens` | Optional effective context budget cap (tokens); auto-derived from active model and Pi compaction settings when unset |
| `VCTX_CACHE_PRICE_RATIO` | model-derived (fallback `0.1`) | Prefix cache read price ratio `c` (API mode); auto-derived from `model.cost.cacheRead / model.cost.input` when unset (`w` also auto-derived from `model.cost.cacheWrite`) |
| `VCTX_ESTIMATED_REMAINING_TURNS` | `12` | Remaining turn horizon `R_est` (API mode) |
| `VCTX_HARD_CEILING` | `0.80` | Hard safety ceiling ratio of effective window (API mode; imminent overflow bypass at `0.95`) |
| `VCTX_LOCAL_HIGH_WATER` | `0.65` | High-water ratio of effective window (local fixed-KV mode; imminent overflow bypass at `0.95`) |
| `VCTX_ENGINE` | `1` | Set to `2` for the experimental engine, which archives whole old turns into append-only capsules instead of folding tool results. It has no pins. |
| `VCTX_MODE` | `auto` | Gate mode: `auto`, `api`, or `local` |
| `VCTX_READ_REF_MAX_BYTES` | `32768` | Maximum UTF-8 bytes returned per `read_ref` call before paginating (`0` disables cap) |
| `VCTX_STORAGE_ROOT` | `$PI_CODING_AGENT_DIR/vctx` (default `~/.pi/agent/vctx`; OMP defaults to its own agent dir) | Dedicated root directory for archived refs and metrics (`pi-vctx` enforces `0700` dirs and `0600` files). Existing sessions under `<cwd>/.pi/vctx/<sessionId>` resume automatically when no new store exists. Set `VCTX_STORAGE_ROOT=.pi/vctx` for project-local storage (and add `.pi/` to `.gitignore`). |
| `VCTX_RETENTION_DAYS` | `7` | On `session_start`, remove session directories under `VCTX_STORAGE_ROOT` older than this that hold no archived output (`0` disables). Archived output is always kept so old sessions can resume; delete a session's directory yourself to free the space. |
| `VCTX_HSA_EMPTY_WRAP` | `true` | Wrap silent empty non-error search results in explicit `EMPTY_RESULT` envelopes (`0`/`false` disables) |
| `VCTX_INTERCEPT_COMPACT` | `true` | Intercept auto-compaction via `session_before_compact` (`0`/`false` disables) |

In `auto` mode, local providers (`llama.cpp`, `ollama`, `vllm`, `sglang`, `lmstudio`, `basalt`, `localhost`, `127.0.0.1`, and zero-cost LAN/Tailscale endpoints such as `192.168.x.x`, `10.x.x.x`, `100.64.0.0/10`, `*.ts.net`) use the local fixed-KV high-water gate; hosted APIs (including paid corporate gateways on private IPs) use the break-even cache gate.

> **Extension load order (`session_before_compact`):** Pi short-circuits remaining `session_before_compact` handlers when an extension returns `{ cancel: true }`. If you also use pre-compaction side-effect extensions (such as `memory-flush`), load `pi-vctx` **before** them so cancelled compactions do not trigger redundant handoffs, or set `VCTX_INTERCEPT_COMPACT=0` to let the other extension control compaction.

---

## Commands & Tools in Pi

### Tool `read_ref`

`read_ref({ id: "obs_001", startLine?, endLine?, startByteOffset? })` retrieves paged-out L3 output from disk and pins its artifact key. A line longer than one page continues with the `startByteOffset` shown at the end of the page. Pass `id: "manifest"` to read the L2 event ledger.

### Command `/vctx`

- `/vctx` or `/vctx status`: show gate mode, effective window, `minBatch`, active pricing (`c`, `w`), provider cache hit rate, flush/fault counts, folded refs, and pinned artifacts.
- `/vctx manifest`: show the L2 event ledger.
- `/vctx flush`: run an immediate zero-LLM batch fold (respecting error, hot-window, and pin exemptions).
- `/vctx pins`: list currently pinned artifact keys.
- `/vctx unpin <artifactKey>`: unpin an artifact key so future flushes may evict new copies.

---

## Development & Benchmarks

```bash
npm run typecheck
npm test
npm run build
npm run bench:tier1
```

See [bench/BENCHMARK.md](bench/BENCHMARK.md) for the final verified Tier 1 (real long-horizon Pi session replay) and Tier 2 (live 1-to-1 paired compaction gauntlet across DeepSeek V4.1 Flash, GLM-5.3 Flash, and OpenAI Codex GPT-6.3 Astra) scorecards:

### Tier 1

*6 real 190-326 turn Pi sessions*

`-38.4%` to `-39.5%` billed tokens vs. vanilla at `c=0.10` (`-21.7%` at `c=0.02`, `-45.5%` vs. naive rolling), `97.4%-99.1%` warm cache hit rate, `1-3` flushes per session.

### Tier 2

*`40k`-capped paired compaction gauntlet, 3 models across 2 providers, zero `VCTX_*` overrides*

**0 LLM compactions (`0.0s`)** vs. vanilla's **5 compactions (`74.0s` stalled)**, cutting wall time **-45%** on `deepseek/deepseek-v4.1-flash` (`197.0s` PASS vs. `360.1s` TIMEOUT) and **-43%** on `z-ai/glm-5.3-flash` (`52.0s` vs. `91.0s`, near-identical cost), with zero-overhead parity on `openai-codex / gpt-6.3-astra` (`96.8%` provider cache hit vs. `96.7%` own-cache meter, `$0.11892` vs. `$0.12074`).

### Live Production Trace

*152-turn real application session on `gpt-6.3-astra` (`272k` window, default config)*

Stayed completely passive for 128 turns (`0` flushes), then fired **1 atomic batch flush** at turn 129 folding **80 cold tool results**, dropping actual provider input tokens from **254,493 to 77,243 (-69.6%)** with **0 LLM compactions**, **0 page faults**, and **0 additional flushes** across the remaining 23 turns.

---

## Installing in Pi

```bash
pi install npm:pi-vctx
```

To upgrade, use `pi update npm:pi-vctx`. Running `pi install` again stays on the minor version you first installed.

### When built-in compaction still runs

`pi-vctx` delays built-in compaction, but can't always replace it. By default it folds only tool results. Your messages, the model's messages and tool calls, and a short placeholder for each folded result all stay. In a very long session these can fill the window by themselves.

When too little can be folded, `pi-vctx` lets Pi's built-in compaction run and says so. If compaction is slow on your model, run `/compact` yourself at a convenient moment.

---

## Linking in Pi

To work from a checkout instead, link into Pi's global extensions directory so it auto-loads and supports `/reload`:

```bash
mkdir -p ~/.pi/agent/extensions
ln -sfn /path/to/pi-vctx ~/.pi/agent/extensions/pi-vctx
```

Or test ad hoc without linking:

```bash
pi -e /path/to/pi-vctx/src/index.ts
```

---

## Linking in OMP

Link this checkout into OMP's global extensions directory. A new OMP process loads the current TypeScript source directly; no build or package update is required. OMP 19.8.6's `/reload keep` refreshes context, not extension code.

```bash
mkdir -p ~/.omp/agent/extensions
ln -s "$PWD" ~/.omp/agent/extensions/pi-vctx
```

The OMP status line leads with estimated tokens saved. On wider terminals it also shows folded outputs, pins, and warm cache reuse when available. Reuse is token-weighted across the active branch, excluding the first response with reported prompt usage. Resuming restores totals without rewriting earlier metrics. Local mode omits reuse and pricing. Run `/vctx status` for the full breakdown.

Check `/vctx status` for the effective OMP threshold. Refs and metrics live under the active agent directory (normally `~/.omp/agent/vctx/`), not in each checkout. OMP keeps manual compaction, overflow retries and native fallback when folding cannot free enough space. Unless explicitly configured, speculative and idle compaction, superseded-read pruning and uneventful-result removal are off, and cache warming uses keepalive. These defaults apply in memory, not to your config file.

---

## Contributors

Thanks to everyone who has helped improve pi-vctx:

- [@drg407](https://github.com/drg407): security audits and archive hardening ([#1](https://github.com/nethangabrielb/pi-vctx/issues/1), [#3](https://github.com/nethangabrielb/pi-vctx/issues/3), [#7](https://github.com/nethangabrielb/pi-vctx/issues/7))
- [@aj3423](https://github.com/aj3423): reported the silent compaction fallback ([#8](https://github.com/nethangabrielb/pi-vctx/issues/8))
- [@ahmetipkin](https://github.com/ahmetipkin): much smaller session files through incremental checkpoints ([#6](https://github.com/nethangabrielb/pi-vctx/pull/6))
- [@kakkoyun](https://github.com/kakkoyun): private storage outside project folders and the `read_ref` guard ([#12](https://github.com/nethangabrielb/pi-vctx/pull/12))

---

## License

[MIT](./LICENSE) © 2026 nethangabrielb
