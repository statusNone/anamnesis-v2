# Anamnesis v2 — Content-Addressed KV Pointer Architecture

Zero-duplication, content-addressed KV pointer index and three-tier cache manager written in safe, zero-dependency Rust on top of standalone `fovea-kv`.

Instead of duplicating prose, source code, or chat transcripts into a shadow vector database, `anamnesis-v2` stores compact (`~1.3 KB/entry`) logical root-relative pointers (`LocalFile`, `GitBlob`, `StateDbTurn`, `EphemeralArtifact`), verifies live file coherency in `< 50 us` via Dir-FD `openat(O_NOFOLLOW)`, and wakes dormant pointers on demand directly into `fovea-kv` Band-1 KV slots (`SHARP` or `+1024` `BOKEH` `[compare]`).

## 4-Layer Architecture

```text
+-----------------------------------------------------------------------+
| 1. Agent Harness / Application                                        |
|    Ingests files, git blobs, session turns, and ephemeral captures;   |
|    queries hybrid retrieval and inspects gaze reinforcement.          |
+-----------------------------------------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
| 2. Anamnesis v2 (Pure Rust, zero crates.io dependencies)              |
|    - ANMP0002 compact pointer index (~1.3 KB/entry, zero raw text)    |
|    - Dir-FD RootPolicy (openat O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)   |
|    - < 50 us coherency + slice-preserving stale refresh (+1024 Bokeh) |
|    - Three-tier KV cache (TierPolicy: Hot / bounded Warm / Cold)      |
|    - EphemeralPolicy trial -> ANMC0001 PinnedClipping + WeakRef GC    |
|    - Optional Good-View JEPA projector + Lex-Gated Key A2 fusion      |
|    - Okapi BM25 + dense RRF and verified dynamic UTF-8 windows        |
+-----------------------------------------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
| 3. fovea-kv (ABI v1 shared library + safe Rust bindings)              |
|    Band-0 Sinks, Band-1 KV Pool (SHARP / BOKEH RoPE delta, CKVP0001), |
|    Band-2 Ring, live attention gaze mass, and W_sig extraction.       |
+-----------------------------------------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
| 4. llama.cpp (GGUF inference backend, CPU or GPU via n_gpu_layers)    |
+-----------------------------------------------------------------------+
```

## Quickstart

### Prerequisites

- Rust 1.75+ (`cargo`), system `libsqlite3`, and `git` (for `GitBlob` resolution).
- Standalone `fovea-kv` cloned as a sibling directory (`../fovea-kv/rust/fovea-kv`) with built `libfovea_kv.so` (placed in `build/libfovea_kv.so` or pointed to via `FOVEA_KV_LIB_DIR`).
- Local GGUF model files (e.g., `Qwen3-0.6B-Q8_0.gguf` and optionally `Qwen3-4B-Instruct-2507-Q6_K.gguf`).

### Building and Running Offline Tests

```sh
export FOVEA_KV_LIB_DIR=/path/to/fovea-kv/build
export LD_LIBRARY_PATH="${FOVEA_KV_LIB_DIR}:${LD_LIBRARY_PATH:-}"
export ANAMNESIS_TEST_MODEL_06B=/path/to/Qwen3-0.6B-Q8_0.gguf
export ANAMNESIS_TEST_MODEL_4B=/path/to/Qwen3-4B-Instruct-2507-Q6_K.gguf
# Optional legacy projector parity and conceptual retrieval
# export ANAMNESIS_TEST_JEPA_PATH=/path/to/jepa_wsig_domain_balanced.safetensors
# Optional compact Dense JEPA v2 CPU parity and 4B recall
# export ANAMNESIS_TEST_DENSE_JEPA_V2_PATH=/path/to/dense_jepa_v2.safetensors
# export ANAMNESIS_TEST_PARITY_NPZ=/path/to/rust_parity_vectors_100.npz

CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" \
  cargo test --offline -- --test-threads=1
```

All offline tests enforce `n_gpu_layers = 0` and verify `0` open `/dev/nvidia*` file descriptors.

## TierPolicy & GPU Pointer-First Mode

`EngineConfig` exposes both `n_gpu_layers: i32` (default `0`, CPU-safe) and `tier_policy: TierPolicy`:

- **Bounded 3-Tier Mode (`TierPolicy::bounded_warm(bytes)`):** `Tier-0 Hot <-> Tier-1 Warm (.ckvp) <-> Tier-2 Cold Pointer`. Useful on CPU-only deployments where re-encoding long pages is slower than reading verified `.ckvp` blobs from local SSD.
- **GPU Pointer-First Direct Mode (`TierPolicy::pointer_first_direct()`, `max_warm_bytes = 0`):** `Tier-0 Hot <-> Tier-2 Cold Pointer` directly with **zero `.ckvp` files ever written on disk**. On RTX 4050 class GPUs (`n_gpu_layers = 99`), live Tier-2 Cold re-encoding takes `116-135 ms` versus `563-677 ms` for Tier-1 Warm `.ckvp` disk load/save, making direct Tier-0 <-> Tier-2 strictly faster while using `0 B` of warm KV disk space.

```rust
use anamnesis_v2::{AnamnesisV2Engine, EngineConfig, TierPolicy};
use fovea_kv::Config as FoveaConfig;

let mut cfg = EngineConfig::cpu_default(FoveaConfig::new("model.gguf"), warm_dir);
cfg.n_gpu_layers = 99; // GPU offload (leave 0 for strict CPU-only mode)
cfg.tier_policy = TierPolicy::pointer_first_direct(); // max_warm_bytes = 0
let engine = AnamnesisV2Engine::open(cfg)?;
```

## Retrieval and optional projectors (v1.3.0)

With `EngineConfig::jepa_projector_path = None`, retrieval uses the raw layer-23 `W_sig` through the existing deterministic sparse projection to 512 FP16 values. Document centering and CSLS reduce hub bias, and Key A2 supplies lexical evidence. This default needs no trained weights.

Set `jepa_projector_path` to a regular file to enable a trained projector. `JepaProjector::load_from_path` automatically recognizes the following formats.

| Checkpoint | Computation | Stored eight-byte fingerprint |
| --- | --- | --- |
| Compact Dense JEPA v2 (`dense_swiglu_v2`, FP32 safetensors, 7.77 MiB) | LayerNorm over 2560 inputs, 128-wide SwiGLU plus linear skip, LayerNorm and L2 normalization over 512 outputs | First eight bytes of SHA-256 over the exact file |
| Good-View MLP (`ANMJ0001` or five-tensor safetensors) | RMSNorm, linear skip plus scaled GELU MLP, L2 normalization | Existing canonical architecture and weight fingerprint |

The loader rejects leaf symlinks, non-regular files, invalid shapes, non-finite weights and degenerate outputs. Safetensors must have unique keys and cover the payload exactly, without gaps or overlaps. Only the MLP supports `to_anmj_bytes`. In the legacy hybrid search, both trained paths apply lexical gating (`tau = 0.18`, `alpha = 0.80`). Mismatched projection spaces fall back to Key A2.

With both dense fixture variables set, run `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --offline --release --test dense_jepa live_dense_parity -- --nocapture` for timing and parity. The uncompressed NPZ should contain row-major FP32 `x_in` (100 × 2560) and `y_dense` (100 × 512) arrays. The test checks maximum absolute error ≤ 1e-5 and minimum cosine ≥ 0.999999.

### Okapi BM25 and reciprocal rank fusion

Existing `ANMP0002` v4 indexes work unchanged. The default hybrid APIs keep their previous IDF-weighted lexical cosine and dense scoring. Choose `search_rrf` explicitly for BM25 and rank fusion.

```rust
use anamnesis_v2::{Bm25Sidecar, RrfConfig};

// Optional full-term coverage. Omit these two lines to use stored Key A2.
let full = Bm25Sidecar::build(engine.index(), engine.policy())?;
engine.index().set_bm25_sidecar(Some(full))?;

let cfg = RrfConfig::default();
let hits = engine.search_rrf("Where is Thule?", true, cfg, 5)?;
let parts = engine.search_rrf_decomposed("Who is Kovrin? Where is Thule?", true, cfg, 5)?;
```

- `index.bm25_index()` lazily caches statistics for active records. Stale and tombstoned entries are excluded. Key A2 retains up to 32 hashes with actual saturating `u16` frequencies. Length is the sum of retained frequencies. Queries use all normalized terms, including repeats. The tokenizer lowercases ASCII alphanumerics and underscores, discards short tokens and applies the same stop list as ingestion.
- `Bm25Config` defaults to `k1 = 1.5` and `b = 0.75`. Each query occurrence contributes `ln(1 + (M - df + 0.5)/(df + 0.5)) × tf × (k1 + 1)/(tf + k1 × (1 - b + b × dl/avgdl))`. For direct lexical scores in active-record order use `index.bm25_index().scores(query, cfg.bm25)?`.
- RRF sums `weight / (k_rrf + rank)` with one-based ranks, `k_rrf = 60` and unit weights. Only compatible dense spaces and positive lexical matches earn rank credit. With zero matches the dense order wins. Ties use ascending pointer ID. In RRF results `hybrid_score` is the fused score and `key_a2_score` is raw BM25. Use `index.search_rrf(text, wsig, projector, cfg, top_k)` or `index.search_rrf_decomposed(parts, projector, cfg, top_k)` with precaptured signatures.
- The optional `ANMB0001` sidecar reads each verified source span once during construction. It stores document lengths, sorted 64-bit hashes, delta-coded posting ordinals and exact frequencies. No raw tokens, paths or prose are serialized. Hashed terms can still reveal vocabulary through guessing. Protect sidecars like the pointer index.
- Persist with `full.save_atomic_under_root(policy, root_id, rel_path)?` before attachment. Reload via `Bm25Sidecar::load_verified_under_root(policy, root_id, rel_path)?`. Directory-FD traversal rejects symlinks. CRC32 and SHA-256 detect corruption. Attachment checks a digest of the ordered live pointer IDs and source hashes. Changes to that corpus automatically restore stored-term scoring until you attach a rebuilt sidecar. Pass `None` to detach manually.

### Dynamic viewports

```rust
use anamnesis_v2::{ViewportAction, ViewportConfig};

let cfg = ViewportConfig::default();
let first = engine.materialize_viewport(pointer_id, query, cfg)?;
let wider = engine.adjust_viewport(&first.state, ViewportAction::Widen, cfg)?;
let next = engine.adjust_viewport(&wider.state, ViewportAction::PanRight, cfg)?;
let unique = engine.merge_or_dedup_viewports(&wider.state, &next.state, cfg)?;
```

Each local read opens a regular file under its registered root, checks the saved stat hint when present, hashes the indexed span and rechecks metadata on the same descriptor. Changes to the saved file identity, size or timestamp invalidate the view even if the original span is intact. Only the indexed span has a stored content digest. Missing, symlinked, stale and invalid UTF-8 sources fail closed.

The locator searches the span plus half the target width on each side. It scores IDF-weighted matches within 96 bytes of each token start and falls back to the span midpoint. Use `materialize_viewport_at(pointer_id, absolute_byte, cfg)` to supply an offset. The default center targets 1,400 bytes with sentence or newline snapping within 160 bytes. Widen grows to 3,200 bytes and pans move 700 bytes by default. The center cap is configurable from 4 to 65,536 bytes. Each optional flank defaults to 1,200 bytes and can be disabled with zero. Ranges are half-open and UTF-8 aligned.

Use `center_text` for SHARP and the adjoining left and right flanks for BOKEH. Materialization leaves the KV pool unchanged. For overlapping centers in one file the merge helper preserves the first center and extends toward the second up to the cap. Git blobs, database turns and ephemeral artifacts return the exact verified span without flanks or navigation.

### CPU retrieval check on the sealed 30-book corpus

The index contains 5,444 chunks with deterministic raw W_sig projections. Each of the 40 factual questions (20 A, 10 B, 10 S) used one CPU-captured Qwen3-4B-Instruct-2507-Q6_K signature shared across methods. The table counts questions with **every expected anchor pointer** in the first K hits, including both pointers for Part B. Part S counts top-one dynamic centers containing the gold anchor and all required answer groups in the correct book.

| Ranking | All @1 | All @2 | All @5 | All @10 | All @30 | Part S center |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.2 hybrid | 14 | 16 | 18 | 19 | 24 | 7/10 |
| Stored BM25 | 15 | 20 | 27 | 31 | 33 | 8/10 |
| Stored BM25 + equal RRF | 2 | 4 | 13 | 20 | 31 | 3/10 |
| Full BM25 | 20 | 30 | 35 | 37 | 38 | 10/10 |
| Full BM25 + equal RRF | 2 | 4 | 16 | 31 | 37 | 3/10 |

Full BM25 gave the best early factual precision here. Equal-weight RRF demoted strong lexical hits, even though its top-30 coverage improved over the legacy hybrid. For factual lookups, `RrfConfig { w_dense: 0.0, ..Default::default() }` selects lexical ranking when terms match. Given the expected Part S anchor pointer, the original fixed span contained both anchor and answer in 0/10 cases and the default dynamic center in 10/10.

A separate CPU check with the trained Stage 74 projector showed why zero lexical hits matter. The conceptual Landauer question with “memory” had no shared terms and retained the correct dense winner. With “memory state”, the lone match on “state” promoted an unrelated page to first under equal RRF. The existing gated hybrid retained the correct result on the original prompt. Keep that path for conceptual workloads with incidental lexical overlap.

The full sidecar occupied 1,209,000 bytes. In a release build, 120 warm top-30 searches per RRF mode measured 1.90/2.01 ms median/p95 for stored terms and 1.96/2.02 ms for full terms. These timings exclude signature capture and first-use cache construction. The initial legacy search including CSLS construction took 1.73 s. Fast-path coherency across 5,444 records measured 3.01/3.25 µs median/p95.

## Compound questions and abstention

`split_compound_query` recognizes numbered lists, multiple question marks ending separate questions, and semicolon clauses with distinct content and at least 20 characters each. It returns up to four parts. Ordinary questions return a single trimmed string.

```rust
use anamnesis_v2::{is_abstention_response, split_compound_query, MountMode};

let prompt = "Across two books in the library: (1) Who is Kovrin? (2) Where does Emma live?";
assert_eq!(split_compound_query(prompt), ["Who is Kovrin?", "Where does Emma live?"]);
let hits = engine.search_decomposed(prompt, true, 2)?;
let mounted = engine.recall_decomposed(prompt, true, 2, MountMode::Sharp, 0)?;
assert!(is_abstention_response("The provided text does not explicitly name the author."));
```

Use `search_decomposed` to inspect results or `recall_decomposed` to search and mount them. Passing `true` captures a separate signature for each part. A single query goes directly to `hybrid_retrieve`. Compound results alternate by rank and retain the first occurrence of each canonical `PointerId`. When two parts have distinct top hits, both appear in the first two results. The merge does not enforce a source quota.

For precomputed signatures, pass `&[(&str, Option<&[f32]>)]` to `engine.search_hybrid_decomposed(parts, top_k)` or `index.search_decomposed(parts, projector, top_k)`. An empty slice returns no hits. A missing signature uses the text sketch and lexical evidence where applicable.

`is_abstention_response` checks the final answer for whole-word phrases such as “not mentioned” and “doesn’t explicitly identify”. Standalone callers can pass the response directly to `Paginator::step_for_response` or `AnamnesisV2Engine::paginate_step_for_response`. The original boolean methods remain available for explicit seam signals, and the default pagination policy stays off.

## EphemeralArtifact Trial & PinnedClipping Lifecycle

`EphemeralPolicy` governs transient captures (web fetches, tool outputs, command traces):

1. **Trial Protection:** Newly ingested `EphemeralArtifact` pointers remain protected until `ephemeral_trial_steps` or `ephemeral_trial_ttl_ns` expires.
2. **Promotion to `PinnedClipping`:** Either automatic Ebbinghaus reinforcement (`access_count >= promote_min_accesses` and `peak_gaze_mass >= promote_min_gaze`) or explicit `pin_pointer()` promotes the capture into a content-addressed, immutable `ANMC0001` blob (`clippings/<sha256>.clip`) while keeping each capture's `(origin_uri, captured_at_ns)` in its own `PointerRecord`.
3. **Crash Safety & Refcount Hygiene:** Promotion verifies/syncs the `clippings` directory FD (including on clip-reuse retries) and commits the updated `ANMP0002` index BEFORE considering transient unlink. Shared transient files are reference-counted by canonical `(parent_dev, parent_ino, leaf_name)` so aliased or overlapping logical root IDs never unlink a file still referenced by another live capture.
4. **Operational Error Preservation:** Transient I/O failures (`EIO`, `EACCES`, `EMFILE`) during coherency checks, GC sweeps, or warm cache reopen propagate cleanly without tombstoning healthy pointers or deleting valid `.ckvp` files.

## Security & SQLite VFS Scope

- All regular-file reads, stats, atomic writes, and unlinks traverse registered logical roots step-by-step via Dir-FD anchored `openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` and `fstat S_ISREG`.
- `AnamnesisV2` pre-validates `state.db` via `openat(O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` + `fstat S_ISREG` before opening read-only with `file:/proc/self/fd/<fd>?immutable=1`. Because system SQLite's default VFS resolves `/proc/self/fd/<fd>` back to its canonical pathname when opening the database (and `-journal` side-files for writable `StateDb::open_or_create_under_root` fixtures), `state.db` — both read-only production stores and writable test fixtures — requires a stable, trusted directory.

## Pagination Primitives (`v1.1.0`)

`anamnesis-v2` provides clean, layer-owned pagination primitives while defaulting `EngineConfig::paginate_policy` to **`PaginatePolicy::Off`** so external orchestrators (such as `fovea-os`) never encounter hidden background pagination:

- **Deterministic Chunk-Chain Navigation (`PointerIndex`):**
  - `chunk_position(pointer_id) -> Option<ChunkPosition>` groups live records sharing the same logical source identity (`LocalFile`, `GitBlob`, `StateDbTurn`, or `EphemeralArtifact`), ordered deterministically by `(byte_start, byte_end, pointer_id)` (or `(turn_id, lead_in_k, pointer_id)`), and provides 1-based `display_one_based()`.
  - `adjacent_chunk(pointer_id, delta) -> Option<String>` steps safely along the chain with checked arithmetic, returning `None` at boundaries or on stale/tombstoned/missing pointers.
- **1-Indexed Paged Search (`PointerIndex::search_paged` & `AnamnesisV2Engine::search_paged`):**
  - Returns `PagedSearchResult { hits, page, page_size, total_hits, total_pages, has_more }` with bounded `page_size` (`1..=64`), deterministic total ordering, zero duplicate hits across pages, and panic-free empty results when `page > total_pages`.
- **Loop-Proof `Paginator` State Machine & `AnamnesisV2Engine::paginate_step`:**
  - Enforces hard visited-set deduplication, `max_hops` circuit breakers (`<= 16`), and non-finite `band1_gaze` sanitization (`NaN`/`Inf` safe).
  - Under `PaginatePolicy::Off`, `paginate_step` always returns `PaginateDecision::Stop(StopReason::Disabled)`.
  - Under `PaginatePolicy::Auto { max_hops, cold_gaze_threshold, prefer_adjacent_on_seam }`, standalone callers can wake and mount the next unvisited adjacent chunk or ranked hit directly from Cold Tier-2 into Band-1 KV.

## License

MIT — see [LICENSE](LICENSE).
