# Benchmark conditions and results

## Query-aware retrieval in v1.9.0

The CPU replay reused the same queries, gold document ordinals and dense vectors across three scorers. The reference scorer used a lexical z-score and top-two gap, then reciprocal-rank fusion. The Rust columns used each release’s BM25 and saturation code. Middle-Out kept the same centroid shell traversal for all three columns. Dory used 256-dimensional INT8 document vectors from layer 26, pass three.

| Measurement | Reference | Rust 1.8.0 | Rust 1.9.0 |
| --- | ---: | ---: | ---: |
| Standard, 178 queries, BM25 MRR | .698899 | .698899 | .721664 |
| Standard, Dory SatGate MRR | .717592 | .759293 | .770284 |
| Standard, Dory Middle-Out MRR | .736757 | .770663 | .768981 |
| Conceptual, 60 queries, Dory SatGate MRR | .020540 | .001672 | .193748 |
| Conceptual, Dory Middle-Out MRR | .020540 | .001672 | .193748 |
| Conceptual, BGE-large SatGate MRR | .015931 | .001780 | .241816 |
| Inventory, 24 queries, BM25 recall at two | 0/24 | 0/24 | 24/24 |
| Inventory, Dory Middle-Out recall at two | 1/24 | 24/24 | 24/24 |
| Inventory, 24 present and 24 absent, void signal AUROC | .498264 | .498264 | 1.000000 |
| Inventory, void signal plus dense distance AUROC | .536458 | .550347 | 1.000000 |
| Out-of-domain, 64 present and 11 absent, Qwen void signal AUROC | .970170 | .995739 | .988636 |

The conceptual set contains 51 distinct target chunks among 16,050 candidates. Its Dory dense-only MRR was .201133, and BGE-large dense-only MRR was .264505. On the separate 189-query archive, Rust 1.8.0 found 150 gold results at rank one (.867535 MRR). Rust 1.9.0 with the original queries and term banks found 151 (.870666 MRR). Replaying just the archived scalar rows retains the 150-hit result. A separate search through mounted `PackCatalog` files measured .721662 BM25 MRR on the standard queries and 24/24 inventory recall at two. The replay used document ordinals to break ties, and the catalog used pack and pointer IDs. These are retrieval and evidence measurements on fixed suites.

On the same frozen score rows, v1.9.1 retained standard Dory SatGate MRR of .770284 and conceptual MRR of .193748 for Dory and .241816 for BGE-large. Inventory retained 24/24 recall at two and 1.000000 void AUROC. The Midas void AUROC rose from .988636 to 1.000000 on 64 present queries and 11 negatives. The 189-query scalar replay retained 150 top-one hits and .867535443 MRR using the legacy blind lexical weight of .15. Query-aware fusion defaults to zero blind lexical weight.

## CPU demo timing

On a Ryzen 7 8845HS, the Qwen3-0.6B-Q8_0 demo took **24.215 s** from shell launch to exit, including fresh native and Rust release builds, strict model hashing and CPU calibration. The GGUF and toolchain were already installed. Six inference threads ran with `ngl=0` and zero open NVIDIA device descriptors.

| Observation | Measured value |
| --- | --- |
| Calibration | Gaze L26, signature L23, BOKEH +256, SHARP parity error 0.000000 |
| Same question, closed book → SHARP → revised | `UNKNOWN` → `FALCON-5521` → `RAVENS-7310` |
| Retrieved excerpt in Band 2 | 0 tokens (21 if pasted as raw text) |
| Band-1 attention mass, closed book → SHARP | 0 → 0.435981 |
| Stale revision check | 16.23 µs |
| Void score, present → off-corpus | −1.9243 → −0.0565 |

## Matched Band-2 Text RAG on 30 unabridged books

<p align="center">
  <img src="benchmarks.svg" alt="Anamnesis v2 verified 30-book RTX 4050 and B200 scale benchmark summary" width="100%">
</p>

The local RTX 4050 exam used the same 45 questions for every system. The historical text RAG baseline used Qwen3-4B and inserted retrieved prose into Band 2. The Band-1 systems mounted verified viewports and could paginate to more evidence. Paired wins and losses count questions against that baseline. Input savings include every pagination attempt and use each model’s tokenizer.

| System | Correct | Band-2 tokens saved | Wins / losses vs text RAG | Exact two-sided McNemar p |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B, single-shot Band-2 text RAG | 16/45 | Baseline | — | — |
| Qwen3-4B, Pure Off (single shot) | 31/45 | — | — | — |
| Dory 2.0 4B, Shot-1 | 35/45 | 89.7% | — | — |
| Dory 2.0 4B, Pure Auto | **36/45** | **84.5%** | +20 / −0 | 1/524,288 |
| Qwen3-4B, Hybrid Auto + JEPA | **33/45** | **81.1%** | +17 / −0 | 1/65,536 |
| Qwen3-4B, Pure Auto | 32/45 | 81.3% | — | — |

The 33/45 and 36/45 Auto rows allowed multi-hop pagination. The exam had no paginated Band-2 text RAG baseline. Dory used `PaginatePolicy::Auto` without training or JEPA. It answered **34/35 (97.1%)** single-book, boundary-crossing and abstention questions, and **2/10** two-book questions. Both Qwen Auto arms answered the same 28/40 factual questions. The one-point difference came from how the rubric scored an abstention.

Cold pointers occupied about **1.5 kB each** on both shelves, with zero source prose duplicated in the index. Materializing the raw FP16 KV would take **29,826×** the pointer-index space on five books and **24,282×** on 30 books. Keep the original source files available for cold reads.

## B200 scale validation against raw full-context attention

Sparse CPU BM25 selected a source pointer and a Chunkless Dynamic Viewport reconstructed a short passage for Band 1. The B200 runs used zero training and zero JEPA. Context rotation placed a synthetic shipment reference in a 32K–256K haystack. The history test asked for the currently approved value after successive revisions.

| Band-1 model | Rotation, 32K–256K | Median prefill at 256K | Evolving histories | Latest revision | Abstention | Exact needle, 1M prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse-Glimmer-1.5-30B (SWA-2048) | **24/24 (100%)** | **28.8 ms** | 16/16 | 10/10 | 10/10 | **52.18 ms** |
| Llama-3.3-70B-Instruct (128K maximum) | **23/24 (95.8%)** | **65.8 ms** | 16/16 | 10/10 | 10/10 | **85.33 ms** |

Llama answered **12/12** mounted trials at 128K and 256K, where the framed raw prompts exceeded its context ceiling. At 64K, its median raw prefill was **131.5 s**, or **1,972×** the mounted prefill. On temporal supersession it improved from **0/10** closed-book to **10/10** mounted.

**One-million-token trial.** Mounted times cover prefill of the BM25-selected viewport. Glimmer and Llama each recovered the exact code on one shipment. The common baseline was Qwen4 raw at **1,101,135 ms** prefill and **98,864 MiB (96.5 GiB)** sampled peak VRAM. The raw-to-mounted prefill ratios were **21,102×** for Glimmer and **12,904×** for Llama. Glimmer peaked at **18,524 MiB (18.1 GiB)**, giving a **5.3×** raw-to-mounted VRAM ratio. These cross-model ratios exclude retrieval, page encoding and generation.

**What the comparison measures.** Replacing the haystack with a short BM25 viewport drives the prefill speedup over raw attention. The flagship suite had no matched Band-2 text RAG arm. The 30-book exam above supplies the matched-text system comparison. On the B200, `fovea-kv` kept retrieved prose out of Band 2 (`prompt_tokens=62` on Qwen4’s 1M Top-2 trial), achieved **0.0 SHARP logit error** on all three architectures and measured live per-token gaze. The runner recorded `offstage_superseded` when it excluded a stale revision.

**Calibration limits.** Gemma-2-2B-it selected L1, the first global layer, with a margin of 0.004. Twelve of thirteen global layers scored zero on the calibration probes.

**Where readout failed.** With a second, equally SHARP viewport, Llama fell from **23/24 to 9/24**. Reversed shipment codes in its answers are consistent with near-duplicate decoys crowding the target. On the Tier-2 Qwen4-35B-A3B DeltaNet hybrid, the main mounted arm scored **10/24** on rotation and **2/16** on histories. Short-snippet readout varied with provenance and prompt framing.

### Optional conceptual retrieval

CPU BM25 and dynamic viewports handle exact needles and symbols without a projector. The 90-book pack contained **20,470 pointers**. For entity-free queries, the optional layer-30 JEPA projector compares four sub-anchors per pointer with MaxSim. On 48 such queries, pure dense retrieval placed a gold pointer first **77.1%** of the time, versus **50.0%** for BM25. In a separate four-suite replay, lexical–dense fusion improved first hits from **136/189 to 150/189** and mean reciprocal rank from **0.815 to 0.868**.

## Cross-model search and revision tracking

- A 256×256 FP16 orthogonal map from Qwen3-4B L30 to Dory 2.0 4B L43 placed 1,998 of 2,000 held-out concepts first and all 2,000 in the top five.
- Across 46 packs with 16,050 chunks, the zero-training SatGate peak/disagreement signal scored 0.9702 AUROC on Qwen3-4B L30 and 0.9389 on Dory L43. Only 11 off-corpus queries served as negatives against 64 present queries, limiting the precision of the Midas AUROC estimate.
- Across 24 revision chains, Qwen3-4B improved from 18/24 latest-value answers with flat SHARP placement to 24/24 with supersession. Dory improved from 10/24 to 24/24 with superseded pages offstage. [Driver results](https://github.com/statusNone/fovea-kv#optical-isolation-and-temporal-supersession)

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

## Mount policy on a local RTX 4050 Laptop GPU

A release-mode harness linked this library to fovea-kv 2.3.1. Frozen Qwen3-4B-Instruct-2507 Q6_K used greedy decoding, 99 GPU layers, no adapters (scale 0.0) and gaze at layer 24. All 276 original trials and 96 follow-up control trials used synthetic records. All 372 had zero Band-2 excerpt tokens. The longest tokenized gold was five tokens and the generation cap was 37. Three original generations reached the cap. Scoring required full-answer equality after trimming outer whitespace. Peak sampled device use was 3,785 MiB and peak temperature was 68.45 °C.

| Exact answers | Dual-SHARP | DemoteOptical | OpticalDiff |
| --- | --- | --- | --- |
| Current value | 17/24 | 22/24 | 24/24 |
| Earlier → updated value | 0/24 | 0/24 | 19/24 |
| Distinct cross-document comparison | 12/12 | 12/12 | 12/12 |

The twin comparison measures automatic near-duplicate demotion and optical-diff handling conditional on latest-first, known-recency ranking. TemporalLineage ordered the chain upstream. Twelve scenarios each swapped old and new value identities. Against Dual-SHARP, the exact two-sided McNemar p-values on these 24 observations were 1/16 and 1 for demotion (current value and delta), and 1/64 and 1/262144 for the diff. The swaps reuse scenarios. Myers rendering took 3/6/38 µs minimum/median/maximum across 48 diffs. Scheduler replay on prepared candidates took 1.913/4.995/40.135 µs. Both policy arms kept 12/12 distinct pairs Dual-SHARP. Jaccard was 0–0.02173913 while raw vector cosine was 0.9570302–0.9631076. The minimum Jaccard requirement prevented a cosine-only false positive.

| Inventory retrieval input | Off present | Gated present | Off absent abstentions | Gated absent abstentions | Void AUROC |
| --- | --- | --- | --- | --- | --- |
| Full question with decoder-format instructions | 21/24 | 0/24 | 24/24 | 24/24 | 187/192 |
| Site, field and identifier alone | 20/24 | 13/24 | 24/24 | 24/24 | 1 |

The fixed zero threshold blocked all present queries in the original arm. Decoder instructions such as “Reply” and “UNKNOWN” introduce spurious identifier evidence requirements. The separate control preserved the decoder prompts and removed format instructions from retrieval. Its gate admitted all 13 correctly retrieved present records. The other 11 queries had a different candidate at depth one. Perfect score ordering on this small control did not yield a calibrated decision boundary. The present-answer McNemar p-values against Off were 1/1048576 and 5/128 respectively. Both absent comparisons had p = 1. Each gated cohort saved 24 emitted tokens on absent queries, with zero tokens generated on blocked queries. Absent-query wall time summed to 2,274,247 versus 925 µs originally and 2,276,857 versus 4,448 µs in the control. Timing includes retrieval, verification, mounting and any decode. No thresholds were tuned on the results.

Exchanging the two value swaps jointly within each of the 12 settings gives a scenario-level two-sided p-value of 1/2048 for delta accuracy when comparing OpticalDiff to either other arm. The current-value scenario-level tests agree with the row-level tests. In each inventory cohort the two arms retrieved different depth-one winners on 12/24 present queries. All eight clean-control losses and the one gain occurred on those changed winners. The other 12 pairs were correct in both arms. Off ran first for every present query and second for every absent query. These timings and accuracy differences describe the complete pipelines under that order.
