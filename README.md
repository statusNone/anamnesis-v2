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
# Optional: enable live Good-View JEPA weight parity & conceptual retrieval test
# export ANAMNESIS_TEST_JEPA_PATH=/path/to/jepa_wsig_domain_balanced.safetensors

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

## Optional Good-View JEPA Projector

- **Default (`jepa_projector_path: None`):** Uses a zero-training deterministic sparse Johnson-Lindenstrauss projection of `fovea-kv` `W_sig` into `512`-dim IEEE-754 FP16 (`1,024 B/entry`) paired with hashed lexical **Key A2** (`<= 32` term hashes).
- **Optional Good-View JEPA (`jepa_projector_path: Some(path)`):** Loads a trained `W_sig -> D=512` projector (`RMSNorm -> Linear + tanh(resid_scale) * MLP(GELU) -> L2Norm`) in either sealed `ANMJ0001` binary (header+payload IEEE CRC-32) or `.safetensors` format (strict JSON validation + exact non-overlapping contiguous tensor coverage) via `O_RDONLY | O_NONBLOCK | O_CLOEXEC` + `fstat S_ISREG` + bounded read + finite and non-degenerate weight validation. Every persisted record stores an 8-byte `projector_fp` fingerprint so enabling, disabling, or replacing a projector across reopen never mixes incompatible dense embedding spaces (incompatible records fall back cleanly to lexical Key A2). When loaded, `hybrid_retrieve` automatically switches to **Lex-Gated hybrid fusion (`tau = 0.16`, `alpha = 0.55`)** with Key A2 — preserving high-confidence lexical entity hits while lifting entity-free conceptual paraphrases.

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
