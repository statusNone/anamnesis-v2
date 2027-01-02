# Architecture and file formats

<p align="center">
  <img src="architecture.svg" alt="Anamnesis v2 4-layer architecture over fovea-kv and stock llama.cpp" width="100%">
</p>

A Band-1 mount supplies encoded page tokens through shared KV cells. They count against the model context and consume attention FLOPs at every decode step. Reusing a page saves Band-2 prompt tokens and repeated prefill.

## On-disk formats

| Magic | Contents and validation |
| --- | --- |
| `ANMP0002` | Root-relative source spans, identities, compact retrieval features and tier metadata. The header binds the record count and payload length with CRC-32 and SHA-256. [Pointer codec](../src/index.rs) |
| `ANMB0001` | Ordered corpus digest, varint document lengths and sorted term hashes with delta-coded posting lists and term frequencies. CRC-32 and SHA-256 cover the body. [Posting-list codec](../src/bm25/sidecar.rs) |
| `ANMW0001` | Input/output dimensions and flags precede an optional FP32 centering mean and row-major FP16 or FP32 basis. The 256-D projected centroid payload is 256 B in scaled INT8 or 512 B in FP16. [Projection and card types](../src/wpk.rs) |
| `ANMX0001` | Dimension, precision and length-prefixed source and target spine IDs precede an orthogonal map. A 256×256 FP16 matrix occupies 128 KiB before headers and CRC. Both matrix formats use little-endian values and a trailing CRC-32. [Alignment codec](../src/wpk.rs) |
| `ANBK` | `0600` SQLite WAL pure routing atlas (`PRAGMA application_id = 0x414E_424B`, `user_version = 1`) holding DAG nodes/edges, content-addressed file and `.jsonl` session pointers, unit FP16 routing vectors, `ANMB0001` term blobs, and leaf cosine geometry (zero prose, zero KV tensors). [Pure routing atlas](../src/bank.rs) |

New whole-file local pointers follow edits to the full file. Older local records and explicit slices retain their original byte bounds. Re-ingest an old pointer with `range = None` to track whole-file length changes.

Across packs, `PackCatalog` rescales lexical peaks to a common pack-size IDF scale before fusing candidates. A learned Procrustes map can rotate a projected query into another model’s coordinate system for card routing. The map is specific to the two spines and layers.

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

Use the Rust binding and native library from `fovea-kv` v2.4.0. `EngineConfig::cpu_default` still starts with zero offloaded layers and no profile. Existing exhaustive Rust struct literals need two more fields, `profile_path: None` and `profile_strict_hash: true`. The ANMP reader preserves fixed byte bounds on legacy local-file records. Newly ingested whole files use a distinct source tag and pointer identity so refresh follows subsequent changes in file length.

In the interactive CLI (`anamnesis repl` / `serve`), indexing uses full-file multi-anchor `SubAnchor` banks (`LiveAnchorBank`, up to 12 mean-pooled 256-token anchors spanning start, interior, and tail). Raw hidden-state signatures first pass through stateless per-vector median/MAD `asinh` dampening when the vector has at least 16 dimensions and a single outlier dimension carries at least 25% of total L2 energy, preventing massive-activation sink neurons from dominating cosine similarity. `LiveAnchorBank` then applies asymmetric document-only centroid centering (`a_i - mu`, leaving short queries uncentered) and non-negative sibling-excluding CSLS hubness penalties (`max(0, 0.5 * (r_t - mean_r_t))`). When no explicit `FOVEA_KV_PROFILE` or `--wsig-layer` override is supplied, the CLI defaults `wsig_layer` to lower-spine semantic depth (`n_layer / 3`, e.g., `L9/28` on 0.6B/1.7B, `L12/36` on 4B). Initial dense candidate shortlisting uses `min(8, N)` candidates (zero Global BM25 root pick by default), followed by local viewport identifier verification and top-4 display. Pass `--hybrid-lexical` (or set `[retrieval] hybrid_lexical = true` in `config.toml`; default `false`) to explicitly opt in to dense+lexical candidate union before shortlisting.

When an indexed local file changes on disk, `/find`, interactive chat, and `serve` automatically detect `PointerStale`, re-verify strict `O_NOFOLLOW` / allowed-root / regular-file / size-cap invariants (still failing closed on deleted, symlink-escaped, or out-of-scope files), re-embed only the edited file, rebuild the pack's `LiveAnchorBank` and BM25 sidecar, evict stale Band-1 pages, emit a concise refresh notice, and re-run the lookup seamlessly. Ordinary consecutive chat turns reuse warm Band-1 pages in place when the system sink and selected viewport content are unchanged, evicting or re-encoding only replaced, invalidated, or newly selected pages.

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

`PackCatalog::search_packs` accepts an allowlist or searches all mounts with `None`. When one pack is selected, its `PointerIndex` ranks the hits directly. With multiple packs selected, the reference corpus includes all mounted packs. Its document count and token count are sums across the mounts. For each distinct query term, the catalog sums the lengths of its posting lists to obtain exact global document frequency. Okapi length normalization uses the corpus-wide mean document length. An allowlist limits candidates. Mount and unmount update references to immutable term tables, so no vocabulary merge or sidecar rewrite is needed.

For a card prior, pass `PackSearchOptions::pack_affinity_weight` to `search_packs_with_options`. Each hit receives its pack’s card affinity multiplied by that weight, which defaults to zero. The catalog sorts by descending score and breaks ties by ascending `(pack_id, pointer_id)`. The final score retains the field name `PackHit::z_score` for API compatibility.

On a Ryzen 7 8845HS, a release build routed over 12 resident cards with 64 terms each. Across 301 calls, lexical routing took **0.812 µs median / 0.831 µs p95**. Lexical plus centroid routing with a dense 2,560-value signature took **43.952 µs / 48.611 µs**, including deterministic projection. These timings cover card lookup and ordering. In the unoptimized test build the corresponding medians were 30.557 µs and 529.586 µs. Trained projection and document search have separate costs. Reproduce with `cargo test --release --offline --test retrieval_viewport pack_card_routes -- --nocapture`.

## Saturation-aware retrieval

```rust
use anamnesis_v2::SaturationGateConfig;
let cfg = SaturationGateConfig::default();
let hits = engine.search_saturated(query, true, cfg, 5)?;
let parts = engine.search_saturated_decomposed(compound_query, true, cfg, 5)?;
```

Each result includes the hit and its originating subquery's `RetrievalRegime`. Index and catalog searches measure the fraction of distinct query-term IDF found at the lexical leader, including unseen terms in the denominator at singleton weight. The leader needs at least one bit of matched term information for a coverage-based decision. The gate also checks whether the leader is among the eight highest positive compatible dense scores, counting ties conservatively. Exact fusion ties use ascending pointer ID.

| Regime | Default condition | Pool | BM25 weight |
| --- | --- | --- | ---: |
| Blind | peak below 8, or weak coverage without dense corroboration or strong multi-term support | all active | 0 |
| Saturated | peak at least 8, third/first at least 0.80, and either at least half the query information covered or dense corroboration | up to 32 positive BM25 leaders | 0.35 |
| Sharp | other supported peaks | all active | 0.65 |

Matched information equivalent to two singleton terms can support full-bank fusion even with low fractional coverage. A flat or unavailable dense channel falls back to lexical ranking. For external dense scores, pass `rank_with_query` the text, BM25 indexes and aligned candidate IDs and cosines. The score-only `rank` interface retains the historical peak-based calibration for archived rows without query terms.

`GateOptions::rank`, `search_saturated_traced`, and `search_saturated_decomposed_traced` return each hit with its `GateTrace`. Pass `GateOptions::default()` to inspect the default ranking. For each channel, `z_bm25` and `z_jepa` measure (peak − mean) / population standard deviation over up to 32 of its highest nonzero eligible scores. Empty, singleton and constant pools return zero. The `bm25_sharp` and `dense_sharp` diagnostics require a positive peak at least two standard deviations above the mean and a top-two margin of at least one standard deviation. `channels_disagree` indicates distinct positive leaders within the regime's pool.

Continuous fusion is the default. To reserve both slots on eligible disagreements, pass `cfg.with_top2_diversity(true)` to the traced search, or set `GateOptions { diversify_top2_on_disagreement: true, ..Default::default() }`. In blind and saturated regimes with a sharp dense peak and two distinct positive leaders, this places both leaders first, ordered by their continuous fusion ranks. A compromise winner can therefore move out of Rank-1. The remaining hits retain their fusion order and scores. `top2_diversified` records whether the policy moved a leader into the first two slots.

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

## Pure routing atlas (`anamnesis.bank`)

`anamnesis.bank` (`Bank` in [bank.rs](../src/bank.rs)) is a single-file `0600` SQLite WAL database (`PRAGMA application_id = 0x414E_424B` `"ANBK"`, `PRAGMA user_version = 1`, `PRAGMA foreign_keys = ON`, parent directory `0700` when newly created; `-wal`/`-shm` sidefiles tightened to `0600` on init and cleaned up on initialization failure). It stores strictly routing metadata and never raw documents, transcripts, or KV tensors.

- **Tables:** `meta` (`schema_version`, `routing_dim = 512`, `projector_fp`, timestamps), `banks` (`id`, `kind` in `'fs' | 'session' | 'group'`, `root_path`, `exclude_globs`, `centroid_f16`, `mu_cos`, `sigma_cos`, `p10_cos`, `doc_count`), `edges` (`parent_id`, `child_id`, `mode` in `'include' | 'exclude'`, `ord`), `pointers` (`rel_path`, `byte_start`, `byte_end`, `line_start`, `line_end`, `total_lines`, `mtime_ns`, `size_bytes`, `sha256_hex`, `vec_f16`, `doc_len_tokens`), and `term_blobs` (per-leaf serialized `ANMB0001` blobs).
- **Zero hot-path SQL:** Mounting a leaf decodes its pointers and `ANMB0001` blob into RAM once (`PackCatalog::mount_preloaded_pack`). Live completions perform zero SQL queries.
- **DAG resolution & ID hygiene:** `validate_bank_id` restricts node IDs to `1..=64` ASCII `[a-zA-Z0-9._-]` (never starting with `.` or `-`). `resolve_dag` traverses `include`/`exclude` edges in deterministic `(ord, child_id)` order, deduplicates leaves, and rejects cycles fail-closed on both write and read (even if the SQLite file is altered externally).
- **Read-only ingest & bounded relocation:** `fs` leaves enforce `O_NOFOLLOW` regular-file caps (`BANK_MAX_FILE_CAP = 1 MiB`); `session` `.jsonl` leaves cap reads at `BANK_MAX_SESSION_CAP = 64 MiB`. When a previously indexed whole-file `fs` pointer goes missing, `find_relocated_file_in_scope` scans the leaf root (skipping dotfiles, `target`, `node_modules`, `__pycache__`, symlinks, and `exclude_globs`) up to `BANK_RELOCATE_MAX_ENTRIES = 2048` entries and rebinds strictly on a unique `(size, sha256)` match (discarding tentative matches if the entry budget is exhausted or duplicated).
- **Zero-training placement (`bank place`):** `place_content` / `place_file` projects input via `text_to_jepa512_sketch` and scores each populated leaf using `centroid_cos`, `max_ptr_cos`, `bm25_overlap`, and empirical cosine distribution (`p10_cos`, `mu_cos`, `sigma_cos`). For established leaves (`doc_count >= 3`), `z_score = (centroid_cos - mu_cos) / sigma_cos.max(1e-4)` classifies `strong` (`centroid_cos >= p10_cos && z >= -0.5 && centroid_cos > 0.08`), `moderate`, or `out_of_distribution`. Newborn leaves (`doc_count < 3`) avoid degenerate `sigma_cos` division (`z_score = None`) and compare `max_ptr_cos` against the corpus median and absolute cutoffs (`0.45` / `0.25` single-leaf; multi-leaf `strong` requires `max(corpus_median, 0.45)` — checking `max(corpus_median, 0.28)` and `>= 0.45` — and `moderate` requires `max(corpus_median, 0.18)`).
- **CLI, selectors & TOML:** `anamnesis bank` provides `add`, `add-session`, `group`, `remove`, `sync`, `tree`, `place`, and `export` (all accepting `--bank-file <path>`). Default location is `$XDG_DATA_HOME/anamnesis/anamnesis.bank` (or `~/.local/share/anamnesis/anamnesis.bank`), overridable via `--bank-file` or `[bank].file` in `config.toml`; `[bank].default` is validated and preserved by config/setup, **not** auto-mounted at startup. Startup mounts only explicit `--bank <selector>` arguments, resolving `<file>.bank[#<node>]`, legacy pack directories containing `pointers.anmp`, or node IDs inside the configured/default `.bank`. `anamnesis repl --session <name>` appends turns to `sessions/<name>.jsonl` and syncs the session leaf. Persistent `anamnesis ctl ingest <path> [--bank <name>]` and `ctl index <dir> [--bank <name>]` require `--bank-file`, `[bank].file`, or an explicit `<file>.bank[#<node>]` selector (a bare-node `--bank <node>` without a configured bank file leaves the write target unset and ingests into ephemeral RAM only); when persistent, SQLite saves routing pointers and cosine geometry inputs while the placement recommendation (excluding the newly ingested leaf) is computed and returned in JSON. `--temp` always forces ephemeral RAM ingest with zero writes to `.bank`.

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
- **3-Hop Cross-Session Direct-Answer Band-1 Pagination:**
  - `DirectPagingConfig` defaults to `max_hops = 3`, `min_z = 0.0`, `header_style = ViewportHeaderStyle::CalmCloseness`, and `dedupe_by_session = true` (CLI `[pagination].enabled` defaults to `false` for backwards compatibility).
  - `compute_z_scores` computes corpus-relative population z-scores using `f64` accumulators (returning `0.0` on non-finite, constant, or empty banks).
  - `select_direct_candidates` filters out `!z.is_finite() || z <= min_z`, sorts deterministically by descending `(z_score, score)` (sanitizing non-finite `score` to `NEG_INFINITY`), deduplicates by non-empty `session_id` (where `session_id_for_record` keys `StateDbTurn` as `{pack_id}:{db_rel_path}:turn:{turn_id}` so distinct turns never collapse, `LocalFile`/`GitBlob` as `{pack_id}:{rel_path}`, and `EphemeralArtifact` by `origin_uri` or `rel_path`), and clamps/caps at `max_hops.min(HARD_MAX_PAGINATE_HOPS)`.
  - `format_viewport_header` / `format_framed_viewport` emit calm lowercase headers (`[excerpt {k}/{total} | {date} | match: strong|moderate|tentative (+{z:.1}σ)]` or `[excerpt {k}/{total} | {date}]`), omitting ` | {date}` when absent and normalizing `|z| < 0.05` to `+0.0σ`. `format_viewport_header_with_lines` / `format_framed_viewport_with_lines` insert `lines A-B of N` (or singular `line A of N`) computed by `compute_line_span`, preserving the original header byte-for-byte when `line_span` is `None`.
  - `ViewportTabSet` maintains bounded LRU-evicted `TabCursor` bookmarks (`max_tabs = 32`, `max_history = 64`) with zero VRAM overhead for inactive tabs. It supports `open_or_focus` / `focus_tab`, `switch_tab` / `focus_existing` (restoring the saved bookmark without resetting to byte `0`), `pan_up` / `pan_down` (half-window default overlap, boundary clamped, paired with `snap_span_to_utf8_boundaries`), `back_tab`, and `close_tab`. In the CLI, `Engine` records winning direct-paging hops and `/mount` pins into `tabs`, exposes `/tabs`, `/up`, `/down`, `/tab <index|session>`, and `/back` in the REPL, and reports `active_tab`, `tab_count`, and `tabs` in `GET /v1/anamnesis/status`.
  - `run_direct_paging` mounts Hop `1` fresh and Hops `2..K` as swaps, stops on the first non-refusal answer, advances only on strict full-answer abstention phrasings (`is_refusal_answer`, Unicode whitespace-safe: `"unknown"`, `"not present"`, `"not mentioned"`, `"not provided"`, `"not found"`, `"not stated"`, `"not specified"`, `"not available"`, `"n/a"`, `"no information"`, `"cannot determine"`, `"doesn't mention"`, `"does not contain"`, and close short variants; bare `"none"` is intentionally excluded so factual `"None"` / `Option::None` answers remain valid), reports `abstained: true` strictly for the `0`-mount silence guard (`abstained: false, answered: false` when all `K` hops ran and refused), and propagates backend errors fail-closed. In the CLI (`repl`, `POST /v1/chat/completions`, and single-choice Loom `POST /v1/completions` with `n == 1`; `n > 1` falls back to single-shot `mount_gated`), direct-paging mounts the calm framed viewport directly without an `[ANAMNESIS_PAGE` wrapper, conditions Band-0 once with `"If the mounted excerpt does not contain the answer, reply strictly UNKNOWN."` (newline-terminated on raw `/v1/completions`), and reports cumulative `usage` tokens across all executed hops.
  - **Single-document delegation, `65,536`-candidate cap & mixed-space guards:** Single-document active banks have undefined population variance (`z = 0.0`), so `should_delegate_single_doc` delegates them to standard positive lexical/void gating. Direct-paging retrieval and z-score pooling cap the active-bank sample at `65,536` candidates (`bank_limit = total.min(65536)`), so above `65,536` active documents z-scores describe that bounded sample. Across multiple packs with projector mismatch, lexical fallback zero-pads `bank_scores` up to `bank_limit` (`<= 65,536`) and sets `use_z_score_field = true` so a single matching hit retains a positive z-score instead of delegating to `DenseOnly`. When active packs mix incomparable vector spaces (such as a bank's `TextSketch512` alongside an ephemeral `--temp` `WsigProjected512`), direct-paging skips cross-space dense comparison and ranks strictly on shared catalog-wide `Bm25Only` (or `KeyA2Hybrid`) postings.

## Backend integration

Anamnesis v1.8.0 parameterizes the engine over `FoveaBackend`. Its default
type is the RAII `LlamaFoveaBackend` driver. Use `with_backend(config, backend)`
for a safe Rust implementation. A C11 plugin can construct a `CBackendAdapter`
with the unsafe `with_backend` binding to fovea-kv v2.4.0. The constructor's
caller is responsible for callback lifetimes and ownership. Pointer indexing,
SatGate, source verification and tier accounting use the same engine methods
for both constructors.

Temporal supersession selects the calibrated rotary offset when available.
Otherwise it uses native `OpticalFocus::NopeDimmer(1.0)` for history when
supported, and offstage placement elsewhere. The existing plan's `bokeh`
list identifies optically defocused revisions. A fresh page mounts SHARP.
After a file edit, `refresh_if_stale(id, true)` can retain an already encoded
old image for comparison while verifying and encoding the replacement slice.

For the [CPU integration test](../tests/backend_live.rs), build the sibling
fovea-kv project with `BUILD_TESTING=ON`. Point `FOVEA_KV_LIB_DIR` at its build
directory and include that directory in the runtime library search path. Set
`FOVEA_DORY_LIB` and `FOVEA_DORY_GGUF` to the CPU library and model, then run
`CUDA_VISIBLE_DEVICES="" cargo test --offline --test backend_live -- --nocapture`.

With a Dory 2.0 4B Q6_K CPU model, the file test returned `Unknown` closed-book,
`Wave` after retrieval and `Steel` after the source edit. The Dir-FD check
classified the edited span as stale in 45.1 microseconds in that run.

## Mount policy and evidence gating

`plan_and_mount` accepts ranked pointers. It reads and verifies their source spans and compares normalized lexical term sets. Compatible projected vectors can supply additional evidence of overlap. By default Jaccard of at least 0.8 qualifies, as does cosine of at least 0.94 with Jaccard of at least 0.55. DemoteOptical retains the first selected foreground candidate. Call `resolve_supersession` on registered revision chains upstream to put the current revision first.

OpticalDiff substitutes one SHARP comparison page for both documents. Registered revision edges or explicit revision pairs establish which source is earlier. Without those, the renderer uses neutral first/second labels. The renderer bounds its edit search and records when it falls back to source openings. Diff pages share the hot-page budget. Eviction and source invalidation release their slots, including a hash mismatch detected during cold re-encoding.

`generate_with_mount_policy` evaluates AbstainOnVoid before it starts the token stream. The blocking branch clears mounted evidence and returns the configured answer with no generation object. Advisory retains the signal and generates. Off uses the ordinary search path. For compound identifiers the gate can verify the candidate text and reorder the retrieved hits.
