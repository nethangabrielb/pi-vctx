# VCTX — Virtual memory for coding agents

[![npm version](https://img.shields.io/npm/v/pi-vctx?style=flat-square&logo=npm&logoColor=white&color=CB3837)](https://www.npmjs.com/package/pi-vctx) [![Pi Catalog](https://img.shields.io/badge/Pi-Catalog-2563EB?style=flat-square)](https://pi.dev/packages/pi-vctx)

VCTX archives older turns locally without an extra model call. Retrieve the original output with `read_ref`. Available for [Pi](#installing-in-pi), [Oh My Pi](#installing-in-omp), and TypeScript through `pi-vctx/core`.

**Upgrading?** Pi and OMP use capsules automatically on the next plugin load, including resumed sessions. No switch or new session is required. Old tool-result checkpoints no longer control projection; existing archived files remain readable by ID. The first projection can change the cached prefix.

- **Append-only capsules:** pi-vctx replaces closed assistant turns and their tool results together, without a summarization call. User messages stay intact. Each capsule travels as a `read_ref` tool result, not a user instruction. Later flushes leave earlier capsules alone.

- **Cache-aware timing:** On hosted APIs, a flush pays off when `c × tokens saved × turns since flush / 2 ≥ (w − c) × rewritten tokens`. The plugin derives cache prices from the model. Safety limits and a local fixed-KV high-water mark handle context pressure.

- **On-demand retrieval:** Capsules keep small results and error excerpts visible. Use `read_ref` to bring archived code and output back into the recent conversation without rewriting history or pinning files. Pi skips new archives when the tool is unavailable.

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
apps/web/public/       # Static site and interactive context demo
packages/
├── pi-vctx/          # Pi entry point and npm distribution
├── runtime/          # Shared session hooks and tool registration
├── omp-vctx/         # OMP entry point, presentation and tool descriptions
└── core/             # Zero Pi imports (reusable in proxies or other harnesses)
    ├── types.ts      # Core types, checkpoints, metrics, and structural message contracts
    ├── store.ts      # L3 atomic disk store + normalized artifact keys + L2 manifest
    ├── hsa.ts        # Silent empty-result detector & structured envelope wrapper
    ├── gate.ts       # API break-even gate + local fixed-KV high-water gate + token estimator
    ├── meter.ts      # Own-cache LCP accounting + per-turn JSONL telemetry
    ├── generations.ts # Default engine: append-only capsules and retrieval
    ├── engine.ts      # Legacy tool-result folding and pinning
    ├── checkpoint-log.ts # Saves engine state as one full checkpoint plus changes
    └── index.ts      # Standalone core barrel export
bench/
├── BENCHMARK.md      # Real-world OMP performance and historical Pi benchmarks
├── omp-replay.ts     # Offline pricing of local OMP transcripts
├── fixtures.ts       # Isolated benchmark repos with objective node:test verifiers
├── tier1-replay.ts   # Offline own-cache replay (synthetic & anonymized Pi sessions)
└── tier2-live-ab.ts  # Headless Pi live A/B runner (auto-detects model contextWindow)
```

---

## Configuration

`pi-vctx` works out of the box with zero configuration. Optional environment variables override auto-derived defaults:

| Variable | Default | Description |
| --- | --- | --- |
| `VCTX_HOT_WINDOW` | `8` | Recent assistant turns to retain, bounded by 13% of the window with a two-turn minimum at default settings |
| `VCTX_MIN_BATCH_TOKENS` | adaptive (`35%` of window, `[4000, 20000]`) | Minimum savings for ceiling or local pressure flushes below 95% occupancy |
| `VCTX_CONTEXT_WINDOW` | `model.contextWindow - compaction.reserveTokens` | Optional effective context budget cap (tokens); auto-derived from active model and Pi compaction settings when unset |
| `VCTX_CACHE_PRICE_RATIO` | model-derived (fallback `0.1`) | Prefix cache read price ratio `c` (API mode); auto-derived from `model.cost.cacheRead / model.cost.input` when unset (`w` also auto-derived from `model.cost.cacheWrite`) |
| `VCTX_ESTIMATED_REMAINING_TURNS` | `12` | Legacy only: remaining turn horizon `R_est` (API mode) |
| `VCTX_HARD_CEILING` | `0.80` | Hard safety ceiling ratio of effective window (API mode; imminent overflow bypass at `0.95`) |
| `VCTX_LOCAL_HIGH_WATER` | `0.65` | High-water ratio of effective window (local fixed-KV mode; imminent overflow bypass at `0.95`) |
| `VCTX_ENGINE` | unset | Set to `legacy` only to restore the old tool-result folding and pinning behavior. |
| `VCTX_MODE` | `auto` | Gate mode: `auto`, `api`, or `local` |
| `VCTX_READ_REF_MAX_BYTES` | `32768` | Maximum UTF-8 bytes returned per `read_ref` call before paginating (`0` disables cap) |
| `VCTX_STORAGE_ROOT` | `$PI_CODING_AGENT_DIR/vctx` (default `~/.pi/agent/vctx`; OMP defaults to its own agent dir) | Dedicated root directory for archived refs and metrics (`pi-vctx` enforces `0700` dirs and `0600` files). Existing sessions under `<cwd>/.pi/vctx/<sessionId>` resume automatically when no new store exists. Set `VCTX_STORAGE_ROOT=.pi/vctx` for project-local storage (and add `.pi/` to `.gitignore`). |
| `VCTX_RETENTION_DAYS` | `7` | On `session_start`, VCTX removes session directories under `VCTX_STORAGE_ROOT` older than this many days only if they contain no archived output (`0` disables cleanup). VCTX retains archived output so old sessions can resume. To reclaim that space, delete the session directory manually. |
| `VCTX_HSA_EMPTY_WRAP` | `true` | Wrap silent empty non-error search results in explicit `EMPTY_RESULT` envelopes (`0`/`false` disables) |
| `VCTX_INTERCEPT_COMPACT` | `true` | Intercept auto-compaction via `session_before_compact` (`0`/`false` disables) |

In `auto` mode, local providers (`llama.cpp`, `ollama`, `vllm`, `sglang`, `lmstudio`, `basalt`, `localhost`, `127.0.0.1`, and zero-cost LAN/Tailscale endpoints such as `192.168.x.x`, `10.x.x.x`, `100.64.0.0/10`, `*.ts.net`) use the local fixed-KV high-water gate; hosted APIs (including paid corporate gateways on private IPs) use the break-even cache gate.

> **Extension load order (`session_before_compact`):** Pi skips the remaining `session_before_compact` handlers when an extension returns `{ cancel: true }`. Load `pi-vctx` **before** extensions that run tasks ahead of compaction (such as `memory-flush`) to avoid redundant handoffs when VCTX cancels compaction. Alternatively, set `VCTX_INTERCEPT_COMPACT=0` to let the other extension control compaction.

---

## Commands & Tools in Pi

### Tool `read_ref`

`read_ref({ id: "obs_001", startLine?, endLine?, startByteOffset? })` retrieves archived output from disk. Pass `gen_001` to inspect a capsule. A line longer than one page continues with the `startByteOffset` shown at the end of the page. Pass `id: "manifest"` to read the L2 event ledger.

### Command `/vctx`

- `/vctx` or `/vctx status`: show gate mode, effective window, `minBatch`, active pricing (`c`, `w`), provider cache hit rate, flush/fault counts, folded refs and legacy pins.
- `/vctx manifest`: show the L2 event ledger.
- `/vctx flush`: archive eligible closed turns immediately, keeping recent turns intact.
- Legacy only: `/vctx pins` lists pinned keys; `/vctx unpin <artifactKey>` releases one.

---

## Development & Benchmarks

Use Node.js 22.19+ and the pnpm version in `package.json`. The workspace root is private. `packages/pi-vctx` publishes `pi-vctx` and its `pi-vctx/core` export. OMP loads the native adapter from a tagged checkout without a separate Pi installation. The npm package also retains the OMP entry point for existing npm users.

```bash
pnpm install --frozen-lockfile
pnpm run typecheck
pnpm test
pnpm run pack:pi
pnpm run check:web
pnpm run check:release
pnpm run bench:tier1
pnpm run bench:omp --report omp-replay.json
```

**Website:** Serve `apps/web/public` directly (e.g. `python3 -m http.server 4173 --bind 127.0.0.1 --directory apps/web/public`). Use that directory as the static publish root for `vctx.nethangabrielb.dev`; no build command is required.

**Releases:** Set the same version in the root and both adapter manifests. After CI passes, tag the merged commit `vX.Y.Z`. Stable tags publish the verified `pi-vctx` tarball through npm trusted publishing (`nethangabrielb/vctx`, `release.yml`) and create the GitHub release. Prereleases skip npm and the stable catalog.

**Marketplace:** After both stable releases are public, run `pnpm run marketplace:promote` from the release checkout with GitHub CLI authenticated. Submit the updated `.omp-plugin/marketplace.json` through a PR. Until that PR merges, OMP installs the previous stable version.

### Real-world OMP performance

The benchmark covers 29 real OMP coding sessions with 3,247 metered GPT requests. In the offline comparison, average prompt size fell from **95k tokens with default OMP to 47k with VCTX**. Estimated input costs were **25.6–34.7% lower** with VCTX, depending on how often the agent retrieved archived output.

The comparison showed zero simulated native compactions with VCTX versus eight with native OMP. The legacy engine cost an estimated 16.1% more than native OMP. Short sessions can cost more, and the comparison does not measure answer quality. [Methodology and limitations](bench/BENCHMARK.md#5-real-world-omp-performance)

The following Pi results used the **legacy engine**, not capsules. [Historical scorecards](bench/BENCHMARK.md)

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

To upgrade, run `pi update npm:pi-vctx`. Running `pi install` again keeps the originally installed minor version.

### When built-in compaction still runs

`pi-vctx` delays built-in compaction but cannot always replace it. User messages, archived capsules and recent turns can eventually fill the window.

When folding cannot free enough space, `pi-vctx` reports the fallback and lets Pi run its built-in compaction. For models with slow compaction, run `/compact` during a pause in the session.

---

## Linking in Pi

To work from a checkout instead, link into Pi's global extensions directory so it auto-loads and supports `/reload`:

```bash
mkdir -p ~/.pi/agent/extensions
ln -sfn /path/to/vctx ~/.pi/agent/extensions/pi-vctx
```

Or test ad hoc without linking:

```bash
pi -e /path/to/vctx/packages/pi-vctx/index.ts
```

---

## Installing in OMP

Use one installation method. For an existing npm installation, continue updating with `omp plugin upgrade pi-vctx` or uninstall the npm copy before switching. Remove any manual extension link before installing from the marketplace.

```bash
omp plugin marketplace add nethangabrielb/vctx
omp plugin install omp-vctx@vctx
```

Restart OMP and run `/vctx status`. To update, refresh the catalog with `omp plugin marketplace update vctx`, then run `omp plugin upgrade omp-vctx@vctx` and restart OMP. Updating Pi does not update OMP.

## Linking in OMP

Link this checkout into OMP's global extensions directory. A new OMP process loads the current TypeScript source directly; no build or package update is required. OMP 19.8.6's `/reload keep` refreshes context, not extension code.

```bash
mkdir -p ~/.omp/agent/extensions
ln -s "$PWD" ~/.omp/agent/extensions/omp-vctx
```

The OMP status line leads with estimated tokens saved. On wider terminals it also shows folded outputs, pins, and warm cache reuse when available. Reuse is token-weighted across the active branch, excluding the first response with reported prompt usage. Resuming restores totals without rewriting earlier metrics. Local mode omits reuse and pricing. Run `/vctx status` for the full breakdown.

Check `/vctx status` for the effective OMP threshold. Refs and metrics live under the active agent directory (normally `~/.omp/agent/vctx/`), not in each checkout. OMP keeps manual compaction, overflow retries and native fallback when folding cannot free enough space. Unless explicitly configured, speculative and idle compaction, superseded-read pruning and uneventful-result removal are off, and cache warming uses keepalive. OMP applies these defaults in memory without changing the configuration file.

---

## Contributors

Thanks to everyone who has helped improve VCTX:

- [@drg407](https://github.com/drg407): security audits and archive hardening ([#1](https://github.com/nethangabrielb/vctx/issues/1), [#3](https://github.com/nethangabrielb/vctx/issues/3), [#7](https://github.com/nethangabrielb/vctx/issues/7))
- [@aj3423](https://github.com/aj3423): reported the silent compaction fallback ([#8](https://github.com/nethangabrielb/vctx/issues/8))
- [@ahmetipkin](https://github.com/ahmetipkin): much smaller session files through incremental checkpoints ([#6](https://github.com/nethangabrielb/vctx/pull/6))
- [@kakkoyun](https://github.com/kakkoyun): private storage outside project folders and the `read_ref` guard ([#12](https://github.com/nethangabrielb/vctx/pull/12))

---

## License

[MIT](./LICENSE) © 2026 nethangabrielb
