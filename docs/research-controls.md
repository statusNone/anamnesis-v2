# Research controls and verification

## Research Controls (`RetrievalMode` & `WsigCapturePolicy`)

Record the Band-1 page token count and the costs of retrieval, encoding, mounted prefill and generation separately. Band-1 tokens share the context budget and contribute attention FLOPs even when the Band-2 query contains no retrieved prose.

Research controls keep the existing engine and gate configuration literals. Choose the channels and capture points explicitly for an experiment.

```rust
use anamnesis_v2::*;

fn research_engine(config: EngineConfig) -> Result<AnamnesisEngine> {
    config.open_with_research_options(ResearchOptions {
        retrieval_mode: RetrievalMode::DenseOnly,
        wsig_capture: WsigCapturePolicy {
            ingest: IngestWsigMode::SubAnchors(2),
            recall: RecallWsigCapture::OnEpistemicClick {
                min_lock_delta: 0.2,
                min_gap_drop: 0.2,
            },
            layer_override: None,
        },
    })
}
```

Engine saturated searches inherit this mode. For one index query, pass `GateOptions::default().with_retrieval_mode(mode)` to `search_saturated_with_options(text, wsig, projector, options, k)`. For multiple packs, call `mount_pack_with_mode(spec, mode)` followed by `search_packs_with_mode(text, projected_jepa, wsig, projector, mode, k)`. A supplied projected signature takes precedence over raw W_sig. Legacy Key A2, RRF and pagination entry points retain their own scoring contracts.

| Mode | Evidence |
| --- | --- |
| `Bm25Hybrid` (default) | Existing BM25 and dense fusion, including the three-regime saturation gate |
| `DenseOnly` | Compatible dense signatures, MaxSim anchors and realized aliases |
| `Bm25Only` | Okapi BM25 over verified full-term statistics or the in-memory BM25 index |
| `KeyA2Hybrid` | Compact Key A2 features plus dense evidence |

Dense-only and Key A2 pack mounts can omit `terms.anmb`. The default capture policy uses `ChunkMean`, recall `Off` and the configured or calibrated signature layer. `SubAnchors(n)` measures one signature for each of 1–4 contiguous UTF-8 sub-spans. Chunks need at least `n` Unicode scalars. Save the generated ANMS0001 bank via `engine.sub_anchor_sidecar()`. Ingest `None` registers a cold pointer with a text sketch even when immediate encoding is requested. Set `layer_override: Some(layer)` to select a layer after profile loading.

A step-aware decoder calls `capture_recall_step` with the target pointer, previous and current samples, signature, timestamp and gaze mass. Initialize one `CaptureDecision::Pending` per answer. Provide measured entropy for alias metadata. `OnEpistemicClick` uses adjacent valid gap-to-lock readings, and `OnEntropyDrop` takes the first low-entropy token. `AtTokenOffset` uses a zero-based generation step. `OnEos` samples terminal states for a hub-collapse control. Batch generation alone supplies no per-token capture callback.

See the [contributor guide](../AGENTS.md) for integration and verification commands.

## Quickstart

### Prerequisites

- A current stable Rust toolchain (`cargo`), system `libsqlite3`, and `git` (for `GitBlob` resolution).
- Standalone [`fovea-kv`](https://github.com/statusNone/fovea-kv) cloned as a sibling directory (`../fovea-kv/rust/fovea-kv`) with built `libfovea_kv.so` (placed in `../fovea-kv/build/libfovea_kv.so` or pointed to via `FOVEA_KV_LIB_DIR`). `Cargo.toml` intentionally uses a sibling path dependency so builds resolve offline and link directly against your locally compiled `libfovea_kv.so`.
- Local GGUF model files (e.g., `Qwen3-0.6B-Q8_0.gguf` and optionally `Qwen3-4B-Instruct-2507-Q6_K.gguf`).

### Cloning and Building the Sibling Dependency

```sh
git clone https://github.com/statusNone/fovea-kv.git
git clone https://github.com/statusNone/anamnesis.git

# Build libfovea_kv.so first (see fovea-kv README for CMake / llama.cpp prerequisites)
cmake -S fovea-kv -B fovea-kv/build -DCMAKE_BUILD_TYPE=Release
cmake --build fovea-kv/build -j2

cd anamnesis
```

### Building and Running Offline Tests

```sh
export FOVEA_KV_LIB_DIR="$(cd ../fovea-kv/build && pwd)"
export LD_LIBRARY_PATH="${FOVEA_KV_LIB_DIR}:${LD_LIBRARY_PATH:-}"
export ANAMNESIS_TEST_MODEL_06B=/path/to/Qwen3-0.6B-Q8_0.gguf
export ANAMNESIS_TEST_MODEL_4B=/path/to/Qwen3-4B-Instruct-2507-Q6_K.gguf
# Optional legacy projector parity and conceptual retrieval
# export ANAMNESIS_TEST_JEPA_PATH=/path/to/jepa_wsig_domain_balanced.safetensors
# Optional compact Dense JEPA v2 CPU parity and 4B recall
# export ANAMNESIS_TEST_DENSE_JEPA_V2_PATH=/path/to/dense_jepa_v2.safetensors
# export ANAMNESIS_TEST_PARITY_NPZ=/path/to/rust_parity_vectors_100.npz
# Optional JEPA v3.1 MaxSim CPU replay (21,776 anchors)
# export ANAMNESIS_TEST_MAXSIM_DIR=/path/to/maxsim_v31_dir

CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" \
  cargo test --offline -- --test-threads=1
```

All offline tests enforce `n_gpu_layers = 0` and verify `0` open `/dev/nvidia*` file descriptors.

### Compact 256-D `JEPA v5` and Rosetta alignment maps

Alongside the legacy `ANAMNESIS_TEST_JEPA_PATH` / `ANAMNESIS_TEST_DENSE_JEPA_V2_PATH` / `ANAMNESIS_TEST_MAXSIM_DIR` fixtures above, `anamnesis-v2` ships `ANMW0001` (`WpkBasis`) and `ANMX0001` (`ProcrustesMap`, `128 KiB` FP16 matrix) codecs in [`src/wpk.rs`](../src/wpk.rs) for compact `256-D` projection and cross-species alignment (verified offline in `cargo test --offline --test wpk`). The `1.006 MiB` FP32 / `0.503 MiB` FP16 native `256-D` `JEPA v5` projector (`v5_mix_raw`) and experimental `ANJA0001` residual species adapters remain research checkpoints evaluated via the lab harnesses summarized in [benchmarks](benchmarks.md#native-256-d-jepa-v5-and-cross-species-alignment-ladder); `JepaProjector::load_from_path` continues to target the legacy `dense_swiglu_v2` and Good-View MLP formats.


## Present versus void

`PointerIndex::search_with_void` and `PackCatalog::search_packs_with_void` return hits and an `EpistemicVoidSignal` from the same search. The signal combines the BM25 peak divided by 12 with twice the positive dense peak, and subtracts 0.5 when the channels disagree. Negate presence to obtain the void score. A higher void score indicates weaker support. Indexed search subtracts up to two presence units according to the fraction of query identifiers missing from the leading document. It considers numeric and mixed codes, rare capitalized terms and long singleton words. The catalog also checks compound keys such as `SLIP-48219` and `v1.8.0` in the verified source span, since their punctuation is absent from posting lists. Use `PointerIndex::search_with_void_under_root` for that source check on a standalone index, or `with_identifier_text` when the caller already holds the verified text. A failed source verification propagates an error. Calibrate any decision threshold on the target corpus.

Query-aware searches use `GateOptions::default()` or
`SaturationGateConfig::query_aware()`, with a blind BM25 weight of zero.
For archived score rows, `SaturationGateConfig::default()` retains the
legacy weight of 0.15. Both fusion paths honor explicitly configured weights.

## Optical mount policy

Pass relevance-ranked search hits to `plan_and_mount` to replace the current Band-1 selection. The default policy mounts at most two foreground pages. Near duplicates move to calibrated RoPE bokeh, a supported NoPE dimmer, or offstage. `SwapMmr` considers the deeper ranked pool, balancing normalized relevance against the strongest overlap with the selected pages. `MountPlan::decisions` records the comparison pointer, Jaccard score, compatible projected cosine, action, focus and reason for each hit.

Use `RecallMountOptions` and `plan_and_mount_with_void` to retrieve by query. The search depth sets the candidate budget, including the verified spans checked for compound identifiers. `VoidGatePolicy::Off` is the default. With an advisory threshold, inspect `void_signal` and `threshold_crossed`. With an abstention threshold, `generate_with_mount_policy` returns the configured text and an empty generation result before calling the decoder. Supply the retrieval query separately from the chat-formatted generation prompt. Calibrate the threshold on grounded and missing queries from the target corpus.

Select `OpticalDiff` to mount one comparison page per twin pair. Registered revision lineage or an explicit earlier and updated pair in `revision_pairs` establishes the source order. Unordered twins get neutral provenance. For a known pair, `mount_optical_diff` accepts the earlier pointer first and the updated pointer second. `mount_diff_sandwich` also mounts the full updated page. Source spans are verified before diffing. `fell_back_to_summary` indicates bounded opening excerpts and unavailable edit counts.

### Paired mount and admission controls

Keep the ranked pointers, question and frozen decoder fixed across naive Dual-SHARP, DemoteOptical and OpticalDiff. Counterbalance which value belongs to the current revision. Record actual optical decisions, both versions of each strict answer, and mounted-page gaze. Check working-stream token occupancy against the prompt plus emitted tokens for every completed decode. A blocked query starts with an empty stream and emits zero tokens.

Compare Off and AbstainOnVoid on present identifiers and absent identifiers sharing the same site and schema. Report false abstentions separately from answer errors, and count exact abstentions from the Off arm too. Wall time includes retrieval, verification and page mounting. A difference between these arms can include changes to candidate ranking as well as the cost of decoding.
