# Working on Anamnesis v2

This Rust library searches content-addressed pointers and mounts verified evidence into a running fovea-kv context. Keep prose in the source of record. ANMP0002 stores references and compact features. ANMB0001 stores hashed term statistics and posting lists.

## Where to change behavior

| Area | Files under `src/` |
| --- | --- |
| Public API, errors, hashing and model lifetime | `lib.rs`, `error.rs`, `hash.rs`, `research.rs`, `engine.rs`, `backend.rs`, `query.rs` |
| Pointer records, source resolution and index serialization | `pointer.rs`, `index.rs`, `wpk.rs`, `sqlite_store.rs` |
| Lexical statistics, dense sidecars, fusion, void and projection | `bm25.rs`, `bm25/sidecar.rs`, `dense.rs`, `semantic.rs`, `saturation.rs`, `jepa.rs`, `void.rs` |
| Pack routing, dynamic viewports, mount policy and revision lineage | `packs.rs`, `viewport.rs`, `temporal.rs`, `mount_policy.rs`, `optical_diff.rs` |
| Verified reads, tier transitions and collection | `posix_io.rs`, `coherency.rs`, `tiers.rs`, `gc.rs` |
| Pagination decisions and budgets | `paginate.rs` |
| Autobrane telemetry tap | `autobrane_tap.rs`, `autobrane_tap/socket.rs` |
| CLI binaries and demo | `bin/anamnesis.rs`, `bin/anamnesis_v2_demo.rs` |
| CLI modules (`src/bin/cli/`) | `backend_lib.rs`, `catalog.rs`, `config.rs`, `control.rs`, `ctl.rs`, `engine.rs`, `http.rs`, `json.rs`, `loom.rs`, `profile.rs`, `scratch.rs`, `setup.rs`, `tap.rs`, `toml.rs`, `ui.rs`, `update.rs` |

The only Rust dependency is the sibling path crate at `../fovea-kv/rust/fovea-kv` (from `https://github.com/statusNone/fovea-kv`). Keep crates.io dependencies at zero and Cargo.lock out of the tree. Preserve exhaustive public configuration literals. Return typed errors from production code. Keep `unwrap()`, `expect()` and `panic!()` out of production paths. Resolve untrusted paths through `RootPolicy` and dir-FD operations with `O_NOFOLLOW`. Verify source hashes before materializing changed spans.

## Research and integration

- Pass an existing `EngineConfig` and `ResearchOptions` to `AnamnesisV2Engine::open_with_research_options`. The engine's saturated searches inherit the mode. For an individual index search, pass `GateOptions::default().with_retrieval_mode(mode)` to `search_saturated_with_options`.
- `Bm25Hybrid` preserves the blind, saturated and sharp fusion regimes. `DenseOnly` ranks compatible dense vectors, including sub-anchors and realized aliases. `Bm25Only` scores positive term matches using Okapi BM25. `KeyA2Hybrid` combines compact lexical features and dense scores. Use `PackCatalog::mount_pack_with_mode` and `search_packs_with_mode` to run the same ablations across independent packs. Dense and Key A2 mounts can omit the BM25 sidecar.
- Set `WsigCapturePolicy.ingest` to `ChunkMean` for the original pooled page signature, `SubAnchors(1..=4)` for contiguous UTF-8 spans scored by MaxSim, or `None` for cold registration with a text sketch. Save a generated bank through `sub_anchor_sidecar()` when it must survive restart.
- Recall capture defaults to `Off`. For a mid-answer signature, use `OnEpistemicClick` at a gap-to-lock crossover or `OnEntropyDrop` with token entropy from your decoder. Terminal vectors can converge across unrelated answers (EOS hub collapse). Reserve `OnEos` for the negative control and `AtTokenOffset` for fixed-step comparisons. Feed the target pointer, measured entropy and signature to `capture_recall_step` with one `CaptureDecision` latch per answer.
- Resolve revisions with `TemporalLineage` and apply the returned `SupersessionPlan`. Use SHARP for current evidence and calibrated BOKEH or offstage placement for superseded pages. Chunkless dynamic viewports verify the referenced local span before extending across a chunk boundary. Carry both pack ID and pointer ID when mounting from a composable `PackCatalog`.
- Directory-FD coherency checks measured under 50 µs on the local shelf described in the README. Preserve the stat fast path and verified slow path. Leave `PaginatePolicy::Off` when an external tool loop owns pagination. Choose `PaginatePolicy::Auto` for silent engine-side pagination.

## Retrieval in v1.9.0

- Single-pack searches use the mounted `PointerIndex`. Across multiple packs, sum document frequencies and lengths across all mounts and fuse the selected rows once. Keep a query’s BM25 scores and coverage on the same sidecar snapshots. Use `GateOptions::rank_with_query` for external dense vectors. `PackSearchOptions` enables an additive card prior. Break ties by pack ID and pointer ID.
- `WpkBasis` reads and writes `ANMW0001` and projects centered inputs into unit vectors. `WpkPackCard` associates a spine with an FP16 or scaled INT8 centroid while preserving existing `PackCard` literals. `PackCatalog::route_wpk` can align a query with a supplied `ProcrustesMap` (`ANMX0001`) in either direction.
- Matrix files use little-endian scalars, a trailing IEEE CRC-32 over all preceding bytes, bounded regular-file reads, and atomic writes. For FP32, the Gram residual Frobenius norm must be at most 0.001. For FP16, check the decoded weights against both `0.0015 * sqrt(rows)` Frobenius error and 0.005 maximum entry error. Maps validate both Gram matrices.
- `EpistemicVoidSignal` combines lexical and dense peaks with the saturation gate’s channel disagreement. Index searches check rare query tokens against the winning document’s postings. Use a root policy for exact compound identifiers in verified source text. Pass raw isolated peaks to `from_scores` for the original benchmark formula. Higher void scores indicate weaker evidence. Calibrate the heuristic threshold on the target corpus.

## Pluggable backends in v1.8.0

Keep generic engine paths on the safe `FoveaBackend` trait. Use backend capabilities for temporal focus and test stale, dimmed and offstage paths with the in-memory mock. Keep C adapter ownership at the fovea-kv v2.3.0 FFI boundary. [Backend integration](docs/architecture.md#backend-integration)

## Verification

Build the sibling native library first. For live CPU tests, set the model variables in the [verification guide](docs/research-controls.md) and optional profiles in the [benchmark guide](docs/benchmarks.md) and use a CPU-only backend. Run from the repository root.

```sh
export FOVEA_KV_LIB_DIR="$(cd ../fovea-kv/build && pwd)"
export LD_LIBRARY_PATH="$FOVEA_KV_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RUSTFLAGS="-D warnings" CUDA_VISIBLE_DEVICES="" RUST_TEST_THREADS=1
cargo test --offline
if test -f ../fovea-os/Cargo.toml; then
    cargo test --offline --manifest-path ../fovea-os/Cargo.toml
fi
```

Cargo may generate a local lockfile during verification. Remove generated lockfiles before submitting.
