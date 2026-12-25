# Working on Anamnesis v2

This Rust library searches content-addressed pointers and mounts verified evidence into a running fovea-kv context. Keep prose in the source of record. ANMP0002 stores references and compact features. ANMB0001 stores hashed term statistics and posting lists.

## Where to change behavior

| Area | Files under `src/` |
| --- | --- |
| Public API, configuration and model lifetime | `lib.rs`, `research.rs`, `engine.rs` |
| Pointer records, source resolution and index serialization | `pointer.rs`, `index.rs` |
| Lexical statistics, dense sidecars, fusion and projection | `bm25.rs`, `dense.rs`, `saturation.rs`, `jepa.rs` |
| Pack routing, dynamic viewports and revision lineage | `packs.rs`, `viewport.rs`, `temporal.rs` |
| Verified reads, tier transitions and collection | `posix_io.rs`, `coherency.rs`, `tiers.rs`, `gc.rs` |
| Pagination decisions and budgets | `paginate.rs` |

The only Rust dependency is the sibling path crate at `../fovea-kv/rust/fovea-kv` (from `https://github.com/statusNone/fovea-kv`). Keep crates.io dependencies at zero and Cargo.lock out of the tree. Preserve exhaustive public configuration literals. Return typed errors from production code. Keep `unwrap()`, `expect()` and `panic!()` out of production paths. Resolve untrusted paths through `RootPolicy` and dir-FD operations with `O_NOFOLLOW`. Verify source hashes before materializing changed spans.

## Research and integration

- Pass an existing `EngineConfig` and `ResearchOptions` to `AnamnesisV2Engine::open_with_research_options`. The engine's saturated searches inherit the mode. For an individual index search, pass `GateOptions::default().with_retrieval_mode(mode)` to `search_saturated_with_options`.
- `Bm25Hybrid` preserves the blind, saturated and sharp fusion regimes. `DenseOnly` ranks compatible dense vectors, including sub-anchors and realized aliases. `Bm25Only` scores positive term matches using Okapi BM25. `KeyA2Hybrid` combines compact lexical features and dense scores. Use `PackCatalog::mount_pack_with_mode` and `search_packs_with_mode` to run the same ablations across independent packs. Dense and Key A2 mounts can omit the BM25 sidecar.
- Set `WsigCapturePolicy.ingest` to `ChunkMean` for the original pooled page signature, `SubAnchors(1..=4)` for contiguous UTF-8 spans scored by MaxSim, or `None` for cold registration with a text sketch. Save a generated bank through `sub_anchor_sidecar()` when it must survive restart.
- Recall capture defaults to `Off`. For a mid-answer signature, use `OnEpistemicClick` at a gap-to-lock crossover or `OnEntropyDrop` with token entropy from your decoder. Terminal vectors can converge across unrelated answers (EOS hub collapse). Reserve `OnEos` for the negative control and `AtTokenOffset` for fixed-step comparisons. Feed the target pointer, measured entropy and signature to `capture_recall_step` with one `CaptureDecision` latch per answer.
- Resolve revisions with `TemporalLineage` and apply the returned `SupersessionPlan`. Use SHARP for current evidence and calibrated BOKEH or offstage placement for superseded pages. Chunkless dynamic viewports verify the referenced local span before extending across a chunk boundary. Carry both pack ID and pointer ID when mounting from a composable `PackCatalog`.
- Directory-FD coherency checks measured under 50 µs on the local shelf described in the README. Preserve the stat fast path and verified slow path. Leave `PaginatePolicy::Off` when an external tool loop owns pagination. Choose `PaginatePolicy::Auto` for silent engine-side pagination.

## Verification

Build the sibling native library first. For live CPU tests, set the model and profile environment variables documented in the README and use a CPU-only backend. Run from the repository root.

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
