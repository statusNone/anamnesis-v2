# Anamnesis v2 — Content-Addressed KV Pointer Architecture (v1.6.0)

Zero-duplication, content-addressed KV pointer index and three-tier cache manager written in Rust on top of standalone [`fovea-kv`](https://github.com/statusNone/fovea-kv), with no crates.io dependencies.

The `ANMP0002` index stores root-relative pointers. A cold read reopens the source, verifies its identity and reconstructs the passage around the match. Directory-FD coherency probes took **under 50 µs** on the tested local shelf. `PackCatalog` searches across independent packs. Lexical routing over 12 resident `PackCard` summaries took **0.812 µs median**, before document search.

## Research Controls (`RetrievalMode` & `WsigCapturePolicy`)

Version 1.6.0 keeps the existing engine and gate configuration literals. Choose the channels and capture points explicitly for an experiment.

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

See the [contributor guide](AGENTS.md) for integration and verification commands.

## Matched Band-2 Text RAG on 30 unabridged books

The local RTX 4050 exam used the same 45 questions for every system. The historical text RAG baseline used Qwen3-4B and inserted retrieved prose into Band 2. The Band-1 systems mounted verified viewports and could paginate to more evidence. Paired wins and losses count questions against that baseline. Input savings include every pagination attempt and use each model’s tokenizer.

| System | Correct | Band-2 tokens saved | Wins / losses vs text RAG | Exact two-sided McNemar p |
| --- | ---: | ---: | ---: | ---: |
| Matched Band-2 Text RAG | 16/45 | Baseline | — | — |
| Dory 2.0 4B, Pure Auto | **36/45** | **84.5%** | +20 / −0 | 1/524,288 |
| Dory 2.0 4B, Shot-1 | 35/45 | 89.7% | — | — |
| Qwen3-4B, Hybrid Auto + JEPA | **33/45** | **81.1%** | +17 / −0 | 1/65,536 |
| Qwen3-4B, Pure Auto | 32/45 | 81.3% | — | — |

Dory used `PaginatePolicy::Auto` without training or JEPA. It answered **34/35 (97.1%)** single-book, boundary-crossing and abstention questions, and **2/10** two-book questions. Both Qwen Auto arms answered the same 28/40 factual questions. The one-point difference came from how the rubric scored an abstention.

Cold pointers occupied about **1.5 kB each** on both shelves, with zero source prose duplicated in the index. Materializing the raw FP16 KV would take **29,826×** the pointer-index space on five books and **24,282×** on 30 books. Keep the original source files available for cold reads.

## B200 scale validation against raw full-context attention

Sparse CPU BM25 selected a source pointer and a Chunkless Dynamic Viewport reconstructed a short passage for Band 1. The B200 runs used zero training and zero JEPA. Context rotation placed a synthetic shipment reference in a 32K–256K haystack. The history test asked for the currently approved value after successive revisions.

| Band-1 model | Rotation, 32K–256K | Median prefill at 256K | Evolving histories | Latest revision | Abstention | Exact needle, 1M prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse-Glimmer-1.5-30B (SWA-2048) | **24/24 (100%)** | **28.8 ms** | 16/16 | 10/10 | 10/10 | **52.18 ms** |
| Llama-3.3-70B-Instruct (128K maximum) | **23/24 (95.8%)** | **65.8 ms** | 16/16 | 10/10 | 10/10 | **85.33 ms** |

Llama answered **12/12** mounted trials at 128K and 256K, where the framed raw prompts exceeded its context ceiling. At 64K, its median raw prefill was **131.5 s**, or **1,972×** the mounted prefill. On temporal supersession it improved from **0/10** closed-book to **10/10** mounted.

**One-million-token trial.** Glimmer and Llama each recovered the exact code on one shipment. The common baseline was Qwen4 raw at **1,101,135 ms** prefill and **98,864 MiB (96.5 GiB)** sampled peak VRAM. The raw-to-mounted prefill ratios were **21,102×** for Glimmer and **12,904×** for Llama. Glimmer peaked at **18,524 MiB (18.1 GiB)**, giving a **5.3×** raw-to-mounted VRAM ratio. These cross-model ratios exclude retrieval, page encoding and generation.

**What the comparison measures.** Replacing the haystack with a short BM25 viewport drives the prefill speedup over raw attention. The flagship suite had no matched Band-2 text RAG arm. The 30-book exam above supplies the matched-text system comparison. On the B200, `fovea-kv` kept retrieved prose out of Band 2 (`prompt_tokens=62` on Qwen4’s 1M Top-2 trial), achieved **0.0 SHARP logit error** on all three architectures and measured live per-token gaze. The runner recorded `offstage_superseded` when it excluded a stale revision.

**Where readout failed.** With a second, equally SHARP viewport, Llama fell from **23/24 to 9/24**. Reversed shipment codes in its answers are consistent with near-duplicate decoys crowding the target. On the Tier-2 Qwen4-35B-A3B DeltaNet hybrid, the main mounted arm scored **10/24** on rotation and **2/16** on histories. Short-snippet readout varied with provenance and prompt framing.

### Optional conceptual retrieval

CPU BM25 and dynamic viewports handle exact needles and symbols without a projector. The 90-book pack contained **20,470 pointers**. For entity-free queries, the optional layer-30 JEPA projector compares four sub-anchors per pointer with MaxSim. On 48 such queries, pure dense retrieval placed a gold pointer first **77.1%** of the time, versus **50.0%** for BM25. In a separate four-suite replay, lexical–dense fusion improved first hits from **136/189 to 150/189** and mean reciprocal rank from **0.815 to 0.868**.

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
|    - ANMP0002 compact pointer index (no source prose)                 |
|    - Dir-FD RootPolicy (openat O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)   |
|    - < 50 us coherency + slice-preserving stale refresh (RoPE Bokeh)  |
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
- Standalone [`fovea-kv`](https://github.com/statusNone/fovea-kv) cloned as a sibling directory (`../fovea-kv/rust/fovea-kv`) with built `libfovea_kv.so` (placed in `../fovea-kv/build/libfovea_kv.so` or pointed to via `FOVEA_KV_LIB_DIR`). `Cargo.toml` intentionally uses a sibling path dependency so builds stay offline with zero `Cargo.lock` and link directly against your locally compiled `libfovea_kv.so`.
- Local GGUF model files (e.g., `Qwen3-0.6B-Q8_0.gguf` and optionally `Qwen3-4B-Instruct-2507-Q6_K.gguf`).

### Cloning and Building the Sibling Dependency

```sh
git clone https://github.com/statusNone/fovea-kv.git
git clone https://github.com/statusNone/anamnesis-v2.git

# Build libfovea_kv.so first (see fovea-kv README for CMake / llama.cpp prerequisites)
cmake -S fovea-kv -B fovea-kv/build -DCMAKE_BUILD_TYPE=Release
cmake --build fovea-kv/build -j2

cd anamnesis-v2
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

## Calibration and revision-aware recall

Use the Rust binding and native library from `fovea-kv` v2.0.0. `EngineConfig::cpu_default` still starts with zero offloaded layers and no profile. Existing exhaustive Rust struct literals need two more fields, `profile_path: None` and `profile_strict_hash: true`. The `ANMP0002` v4 and `ANMB0001` layouts, dynamic viewports and `SearchHit` are unchanged.

```rust
use anamnesis_v2::{AnamnesisEngine, EngineConfig, Revision, fovea_kv::Config};

let mut cfg = EngineConfig::cpu_default(Config::new(model), warm_dir);
cfg.profile_path = Some(profile_path); // <gguf_sha256>.fovea.json
let mut engine = AnamnesisEngine::open(cfg)?;
engine.register_revision(old, Revision {
    lineage_id: "manual".into(), supersedes: None, captured_at_ns: 1,
})?;
engine.register_revision(new, Revision {
    lineage_id: "manual".into(), supersedes: Some(old), captured_at_ns: 2,
})?;
let (plan, outcomes) = engine.recall_with_supersession(&[old, new, old])?;
```

The v1.1 and v2.0 profile readers reject leaf symlinks and non-regular files. Strict mode verifies the GGUF hash before applying gaze and signature layers. `capture_layers()`, `bokeh_delta()` and `arch_info()` expose the settings and the model's global attention count, hybrid status and RoPE capabilities. Without calibration, RoPE recall defaults to a delta of 1,024.

`TemporalLineage` is in memory. Register each chain oldest first after opening an index. Each append must name its current tip, preventing cycles, forks and missing parents. Explicit edges determine succession even with clock skew. `revisions()` lists metadata by lineage, capture time and pointer ID. `resolve_supersession` plans without touching KV. Recall promotes the newest active revision to SHARP at zero delta, once per chain. It skips stale and tombstoned records. RoPE models mount older active revisions as BOKEH. NoPE models deactivate previously mounted older pages and return their IDs in `offstage_superseded` for pagination or comparison. Size the hot pool for the complete plan.

## Dense sidecars and ★ realized concepts

Both optional formats store numeric data only. They bind to the ordered live pointer IDs and source hashes and use a versioned header, CRC32 and trailing SHA-256. Use `save_atomic_under_root` and `load_verified_under_root` with a registered directory. The 64 MiB read limit applies to each file.

- **Sub-anchors** (`ANMS0001`). Call `SubAnchorSidecar::build(index, projector.fingerprint(), &rows, debias)` with one row per active pointer in index order. Each row contains one to four 512-dimensional vectors. The builder normalizes them and stores FP16 on disk. Install the result with `set_sub_anchors(Some(bank))`. Matching dense searches take the maximum dot product over each pointer's anchors. Optional centering and CSLS exclude sibling anchors from the neighborhood and subtract the penalty before taking the maximum. A corpus or projector mismatch falls back to ordinary ingest scoring.
- **Aliases** (`ANMR0001`). Call `engine.attach_realized_concept(id, &vector, captured_at_ns, peak_gaze_mass, entropy_nats)` with raw W_sig or an already projected 512-vector in the active space. A standalone index interprets 512-vectors in the record's space and accepts raw signatures for deterministic projections. Each pointer keeps up to four aliases ordered by descending gaze mass and then recency. A cosine above 0.98 counts as a duplicate. The return value indicates whether the store changed. The ingest vector stays intact.
- Use `realized_aliases(id)` or `iter_realized_pointers()` for the ★ filter. Save with `index.realized.save_atomic_under_root(policy, root, path, index)`. Restore with `RealizedConceptSidecar::load_verified_under_root(policy, root, path, index)` and `engine.set_realized_concepts(sidecar)`. Search takes the best compatible dense score. `hybrid_retrieve_detailed`, `search_rrf_detailed` and saturated hits expose `matched_realized_alias` alongside the original hit.

## Portable index packs

A `PackCatalog` mounts independent collections under local names. Each directory contains an ANMP0002 v4 pointer index, an ANMB0001 full-term sidecar and the source files. Each pack owns its BM25 document frequencies, dense centering and CSLS neighborhoods. A `PackPointerId` pairs the mount name with the original pointer ID, so repositories can share both a relative filename and a pointer ID.

```rust
use anamnesis_v2::{PackCatalog, PackSpec, ViewportConfig};

let mut catalog = PackCatalog::new();
catalog.mount_pack(PackSpec::new("code", "collections/code"))?;
catalog.mount_pack(PackSpec::new("docs", "collections/docs"))?;

let query = "retry configuration";
let routes = catalog.route_packs(query, None, 2)?;
let hits = catalog.search_packs(query, None, None, Some(&routes), 5)?;
if let Some(first) = hits.first() {
    let window = catalog.materialize_viewport(&first.id, query, None, ViewportConfig::default())?;
    println!("{}", window.center_text);
}
catalog.unmount_pack("docs");
```

`PackSpec::new` expects `pointers.anmp`, `terms.anmb` and the logical source root `workspace`. Set the relative paths and `source_root` to match the collection. Add an optional ANMS0001 bank with `sub_anchors = Some((path, projector.fingerprint()))` and an optional ANMR0001 bank with `aliases = Some(path)`. Mount IDs accept 1–128 ASCII letters, digits, underscores or hyphens. Mounting validates the files before publishing a card. Directory traversal uses anchored file descriptors and rejects symlinks. Active local sources must be regular files. A relocated span must pass its stored SHA-256 check before its metadata hint is rebound. Dynamic viewports verify local-file spans through the selected mount.

`pack(id)` and `mounted_packs()` expose each card's active count, tags, description, 64 highest-IDF term hashes and unit centroids by embedding space. Routing adds query-term coverage weighted by relative IDF to positive cosine in the matching space. Ties use the mount name. Supply raw signatures to `route_packs` for deterministic projection, or use `route_packs_with_projector` for a trained projector. Text alone uses the term cards.

`search_packs` accepts an explicit allowlist or `None` for all mounts. Within each pack it standardizes BM25 and, if a signature is supplied, debiased dense scores separately. Each reference distribution uses the 32 strongest positive scores, padded with zeros. Missing evidence and constant distributions contribute zero. The merged list uses the sum of channel z-scores, with ties resolved by qualified ID. The fixed reference depth gives an isolated lexical match the same normalized score on 10 and 500 documents despite different raw IDFs.

On a Ryzen 7 8845HS, a release build routed over 12 resident cards with 64 terms each. Across 301 calls, lexical routing took **0.812 µs median / 0.831 µs p95**. Lexical plus centroid routing with a dense 2,560-value signature took **43.952 µs / 48.611 µs**, including deterministic projection. These timings cover card lookup and ordering. In the unoptimized test build the corresponding medians were 30.557 µs and 529.586 µs. Trained projection and document search have separate costs. Reproduce with `cargo test --release --offline --test retrieval_viewport pack_card_routes -- --nocapture`.

## Saturation-aware retrieval

```rust
use anamnesis_v2::SaturationGateConfig;
let cfg = SaturationGateConfig::default();
let hits = engine.search_saturated(query, true, cfg, 5)?;
let parts = engine.search_saturated_decomposed(compound_query, true, cfg, 5)?;
```

Each result includes the hit and its originating subquery's `RetrievalRegime`. The gate uses raw Okapi scores to choose a pool, then min-max normalizes both channels within it. Exact ties use ascending pointer ID. A constant channel contributes zero.

| Regime | Default condition | Pool | BM25 weight |
| --- | --- | --- | ---: |
| Blind | peak below 8 | all active | 0.15, or 0 at zero peak |
| Saturated | peak at least 8 and third/first at least 0.80 | up to 32 positive BM25 leaders | 0.35 |
| Sharp | remaining high peaks | all active | 0.65 |

`GateOptions::rank`, `search_saturated_traced`, and `search_saturated_decomposed_traced` return each hit with its `GateTrace`. Pass `GateOptions::default()` to inspect the default ranking. For each channel, `z_bm25` and `z_jepa` measure (peak − mean) / population standard deviation over its 32 strongest nonzero eligible scores. Empty, singleton and constant pools return zero. The `bm25_sharp` and `dense_sharp` diagnostics require a positive peak at least two standard deviations above the mean and a top-two margin of at least one standard deviation. `channels_disagree` indicates distinct positive leaders within the regime's pool.

Continuous fusion is the default. To reserve both slots on eligible disagreements, pass `cfg.with_top2_diversity(true)` to the traced search, or set `GateOptions { diversify_top2_on_disagreement: true, ..Default::default() }`. In blind and saturated regimes with a sharp dense peak and two distinct positive leaders, this places both leaders first, ordered by their continuous fusion ranks. A compromise winner can therefore move out of Rank-1. The remaining hits retain their fusion order and scores. `top2_diversified` records whether the policy moved a leader into the first two slots.

### Gate replay results

Each cell gives Rank-1 hits / Top-2 hits / mean reciprocal rank of the first gold pointer. A missing gold pointer contributes zero. The v1.5 default reproduced the v1.4 first-gold rank on every archived query.

| Corpus | Queries | BM25 | v1.4 fusion and v1.5 default | v1.5 diversity enabled |
| --- | ---: | ---: | ---: | ---: |
| 30 books | 40 | 27 / 36 / .804245 | 27 / 33 / .782872 | 27 / 33 / .782872 |
| 5 books | 35 | 26 / 32 / .851190 | 29 / 32 / .890748 | 29 / 32 / .890748 |
| B1 | 66 | 59 / 63 / .935235 | 61 / 64 / .955051 | 61 / 64 / .955051 |
| B2 | 48 | 24 / 28 / .633423 | 33 / 41 / .800829 | 33 / 41 / .800829 |
| **Total** | **189** | **136 / 159 / .815298** | **150 / 170 / .867535** | **150 / 170 / .867535** |

The binary-selector ceiling on these rows is **149/189**. To compute it, credit a sharp query when its lexical leader is gold. In a saturated or blind query, credit it when either the lexical leader or the eligible dense leader is gold. The four ceilings are 27, 27, 60 and 35. This bound assumes the same regimes, candidate pools and tie ordering. Continuous fusion can select a gold pointer that leads neither channel.

The saved-signature CPU replay below used 24 queries per suite, including the archive’s replacement phrasing for the one S query originally classified as sharp. Concentration counts how many Rank-1 slots went to the two most frequent winners for that arm. The lexical arm uses the archived dense fallback at zero lexical peak.

| Suite | Method | Rank-1 | Top-2 | Concentration |
| --- | --- | ---: | ---: | ---: |
| S, saturated | BM25 | 19 | 20 | 2/24 |
| S | v1.4 fusion and v1.5 default | 15 | 23 | 11/24 |
| S | v1.5 diversity enabled | 14 | 22 | 12/24 |
| B, blind | BM25 | 2 | 3 | 20/24 |
| B | v1.4 fusion and v1.5 default | 0 | 5 | 24/24 |
| B | v1.5 diversity enabled | 0 | 3 | 24/24 |

Diversity lost one Top-2 hit on S and two on B. Both B gate modes selected the same two hubs at Rank-1 across all 24 queries. Within-query sharpness can coexist with repeated hub wins across queries.

### CPU replay with JEPA v3.1

Each cell counts queries with **any** gold target at rank 1 / within the first 5. This differs from the all-anchor v1.3.0 scoreboard below. Book searches used archived BM25 and four-anchor scores. B1 and B2 used per-vault BM25 and MaxSim from archived signature vectors. No parameters were fit on these suites.

| Suite | Queries | BM25 | MaxSim | Gate | Blind / saturated / sharp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 books | 40 | 27 / 38 | 7 / 22 | 27 / 36 | 0 / 4 / 36 |
| 5 books | 35 | 26 / 34 | 16 / 26 | 29 / 34 | 0 / 6 / 29 |
| B1, entity-bearing | 66 | 59 / 65 | 54 / 63 | 61 / 66 | 0 / 5 / 61 |
| B2, entity-free | 48 | 24 / 40 | 37 / 44 | 33 / 45 | 15 / 7 / 26 |

Across the 189 queries, the gate placed a gold target first 150 times, compared with 136 for BM25. It improved first-hit accuracy on three suites. On 30 books it tied BM25 at rank one and lost two top-five hits. Dense-only led B2 at rank one.

Set `ANAMNESIS_TEST_MAXSIM_DIR` to a directory containing `v31_maxsim_std.safetensors`, `rust_parity_vectors_100.npz` and `v31_winner_maxsim_30book_bank_f32.npz`. Run `cargo test --release --offline --test dense_jepa live_maxsim -- --nocapture`. The 600 projected vectors had maximum absolute error 5.22e-7 and minimum cosine above 0.99999999999. A prepared FP32 scan of 21,776 anchors reproduced all 40 ordered top-five lists in 6.41–6.47 ms median and 6.48–6.89 ms p95 per query across two runs, excluding projection and sorting. This parity check precedes optional FP16 storage.

For live recall tests, set `ANAMNESIS_TEST_PROFILE` alongside the small model, or pair `ANAMNESIS_TEST_MODEL_PARTIAL` and `ANAMNESIS_TEST_MODEL_NOPE` with their corresponding `ANAMNESIS_TEST_PROFILE_PARTIAL` and `ANAMNESIS_TEST_PROFILE_NOPE`. Each run needs a compatible native backend. With the 4B model, `ANAMNESIS_TEST_PROFILE_4B` and the MaxSim directory enabled, the layer-30 alias regression promoted the third-ranked pointer to first without changing the serialized ingest index.

For the separate gate regression, set `ANAMNESIS_TEST_SCORE_ROWS` to the exported binary rows and run `cargo test --release --offline --test replay -- --nocapture`. Each little-endian row starts with a suite byte (30, 5, 1 or 2) and a u32 candidate count. Each candidate contains a 16-byte pointer ID, f64 BM25 score, f32 dense score and one gold-membership byte. Vault rows use the original page ordinal as a big-endian 16-byte ID for stable ties.

## Retrieval and optional projectors

With `EngineConfig::jepa_projector_path = None`, retrieval uses the configured layer's raw `W_sig` through the existing deterministic sparse projection to 512 FP16 values. Document centering and CSLS reduce hub bias, and Key A2 supplies lexical evidence. This default needs no trained weights.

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

### Chunkless Dynamic Viewports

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

Applications can use **Two-Sided Sharpness** provenance framing to distinguish an exact fetch from an associative memory. The benchmark runner labeled mounted evidence with its pack and source. The caller controls the query framing and page labels.

Use `center_text` for SHARP and the adjoining left and right flanks for BOKEH. Materialization leaves the KV pool unchanged. For overlapping centers in one file the merge helper preserves the first center and extends toward the second up to the cap. Git blobs, database turns and ephemeral artifacts return the exact verified span without flanks or navigation.

### v1.3.0 CPU retrieval check on the sealed 30-book corpus

The index contains 5,444 chunks with deterministic raw W_sig projections. Each of the 40 factual questions (20 A, 10 B, 10 S) used one CPU-captured Qwen3-4B-Instruct-2507-Q6_K signature shared across methods. The table counts questions with **every expected anchor pointer** in the first K hits, including both pointers for Part B. Part S counts top-one dynamic centers containing the gold anchor and all required answer groups in the correct book.

| Ranking | All @1 | All @2 | All @5 | All @10 | All @30 | Part S center |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.2 hybrid | 14 | 16 | 18 | 19 | 24 | 7/10 |
| Stored BM25 | 15 | 20 | 27 | 31 | 33 | 8/10 |
| Stored BM25 + equal RRF | 2 | 4 | 13 | 20 | 31 | 3/10 |
| Full BM25 | 20 | 30 | 35 | 37 | 38 | 10/10 |
| Full BM25 + equal RRF | 2 | 4 | 16 | 31 | 37 | 3/10 |

Full BM25 gave the best early factual precision here. Equal-weight RRF demoted strong lexical hits, even though its top-30 coverage improved over the legacy hybrid. For factual lookups, `RrfConfig { w_dense: 0.0, ..Default::default() }` selects lexical ranking when terms match. Given the expected Part S anchor pointer, the original fixed span contained both anchor and answer in 0/10 cases and the default dynamic center in 10/10.

A separate CPU check with the trained Good-View projector showed why zero lexical hits matter. The conceptual Landauer question with “memory” had no shared terms and retained the correct dense winner. With “memory state”, the lone match on “state” promoted an unrelated page to first under equal RRF. The existing gated hybrid retained the correct result on the original prompt. Keep that path for conceptual workloads with incidental lexical overlap.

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
