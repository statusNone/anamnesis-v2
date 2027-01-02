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

**One-million-token corpus trial.** Here **1M is the searchable corpus size plus selected-passage reading time — not raw 1M-token full-context prefill**. Mounted times cover prefill of the BM25-selected viewport. Glimmer and Llama each recovered the exact code on one shipment. The common baseline was Qwen4 raw at **1,101,135 ms** prefill and **98,864 MiB (96.5 GiB)** sampled peak VRAM. The raw-to-mounted prefill ratios were **21,102×** for Glimmer and **12,904×** for Llama. Glimmer peaked at **18,524 MiB (18.1 GiB)**, giving a **5.3×** raw-to-mounted VRAM ratio. These cross-model ratios exclude retrieval, page encoding and generation.

**What the comparison measures.** Replacing the haystack with a short BM25 viewport drives the prefill speedup over raw attention. The B200 flagship suite itself had no matched Band-2 text RAG arm. The 30-book RTX 4050 exam above supplies the single-shot text baseline, and the [A100 `Qwen3-32B` proof](#a100-flagship-launch-proof-qwen3-32b-fovea-kv-v232) below adds the matched Band-2 Text-RAG comparison (`37/45` vs `39/45` Oracle and `28/45` Dynamic Viewport + Direct Paging). On the B200, `fovea-kv` kept retrieved prose out of Band 2 (`prompt_tokens=62` on Qwen4’s 1M Top-2 trial), achieved **0.0 SHARP logit error** on all three architectures and measured live per-token gaze. The runner recorded `offstage_superseded` when it excluded a stale revision.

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

## A100 flagship launch proof (`Qwen3-32B`, `fovea-kv v2.3.2`)

Sealed live run on `NVIDIA A100-SXM4-40GB` (`sm_80`, `7.1300 / 18.00 CU`) validating `fovea-kv v2.3.2` (`1def6d8`), `anamnesis v1.11.0` (`e89a757`), and `fovea-os` (`825ab21`) with `enable_thinking=False` and sequential model loading (`qwen3_32b`, `occ_4b`). Gate 0.5 passed on `8` items (Band-0 sink `29` tokens): closed-book `0/8 (0.0%)`, Oracle `8/8 (100.0%)`, refusal `0/8 (0.0%)`. Total Band-2 excerpt leaks across all proofs: `0`.

### Matched Band-2 Text-RAG on 30 books (`N=45`)

`library-30book-gauntlet` (`30` books, `4,856` chunks, max RAG prompt `1,334` tokens). `matched_band2_text_rag`, `band1_fixed_page`, and `band1_dynamic_viewport_direct_paging` shared the same question and **BM25 top-3 starting pool** (conditional reading/paging comparison); `band1_oracle` independently selected gold books and anchors. The separate `90-Book` shelf was catalog-verified only (`0` QA items).

| Arm | Mode | Passed | Accuracy | Wilson 95% CI | Median Prompt Toks | Median Band-1 Toks | Median Latency (ms) | Leaks |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `closed_book` | Baseline (no retrieval) | 4/45 | 8.9% | [3.5%, 20.7%] | 62 | 0 | 1,382.018 | 0 |
| `band1_fixed_page` | Automatic (BM25 top-3 pool) | 21/45 | 46.7% | [32.9%, 60.9%] | 62 | 298 | 1,339.13 | 0 |
| `band1_dynamic_viewport_direct_paging` | Automatic (BM25 top-3 pool) | 28/45 | 62.2% | [47.6%, 74.9%] | 69 | 919 | 1,049.675 | 0 |
| `matched_band2_text_rag` | Matched Band-2 Text-RAG (shared BM25 top-3 pool, full text) | 37/45 | 82.2% | [68.7%, 90.7%] | 968 | 0 | 1,599.428 | 0 |
| `band1_oracle` | Oracle (known gold target) | **39/45** | **86.7%** | [73.8%, 93.7%] | **62** | 887 | **1,056.081** | 0 |

Comparing **Oracle vs Automatic** cleanly: `band1_oracle` (known gold book and anchor) beat `matched_band2_text_rag` (`39/45` vs `37/45`) with **15.6× fewer Band-2 prompt tokens** (`968 / 62`) and **1.51× lower median latency** (`1,599.428 / 1,056.081 ms`), whereas on the automatic shared BM25 top-3 pool, `band1_dynamic_viewport_direct_paging` (`28/45`) beat `band1_fixed_page` (`21/45`, McNemar `b=8, c=1, p=0.03906`) while trailing `matched_band2_text_rag` (`37/45`, `b=0, c=9, p=0.003906`).

### `OpticalDiff`, Auto Flash Attention, and `FoveaOS` 2-hop

| Evaluation | Result |
| --- | --- |
| `OpticalDiff` vs Dual-SHARP (`12` twin pairs, `0` leaks) | `optical_diff_viewport` **11/12 (91.7%, 0.0% stale)**, `single_sharp_latest` `10/12 (83.3%, 0.0% stale)`, `dual_sharp_crowded` `7/12 (58.3%, 33.3% stale)`; delta `0.0%` all arms; McNemar `b=5, c=1, p=0.2188` |
| Auto Flash Attention `qwen3_32b` (`4K / 16K / 32K`, `taps=OFF` vs `ON`) | Mean prefill speedup **1.787×** (`1.280× / 1.759× / 2.323×`; `1,231.0` vs `529.96 tok/s` at `32K`), mean decode speedup **1.425×** (`1.094× / 1.401× / 1.779×`; `32.11` vs `18.05 tok/s` at `32K`), argmax `3/3` |
| Auto Flash Attention `qwen3_14b` (`4K / 16K / 32K`, `taps=OFF` vs `ON`) | Mean prefill speedup **1.522×** (`1.208× / 1.512× / 1.846×`), mean decode speedup **1.249×** (`1.066× / 1.238× / 1.443×`), argmax `2/3` |
| `FoveaOS` `<tool_call>` Hop-2 (`8` tasks) | `qwen3_32b` **7/8 (87.5%)**, Wilson `[52.9%, 97.8%]`, Hop-1 `8/8`, Hop-2 `8/8`, `0` spoiler / Band-2 leaks; `occ_4b` **0/8 (0.0%)** (re-emitted `search_memory` on `8/8` final turns while `<tools>` remained in Band-0) |

**Cross-kernel parity disclosure.** On all `6/6` Flash Attention vs non-flash softmax rows (`4K–32K` across `qwen3_32b` and `qwen3_14b`), max absolute logit error exceeded the strict `0.001` tolerance (`0.184192–1.750164` on `32B`, `0.560877–2.906292` on `14B`; `5/6` argmax matches, cosine `0.989515–0.999894`, conservation error `1.43e-07` / `1.65e-07`). Proof 3 timings use repeated tokens and are separate from Proof 1 QA.

## Dory 2.0 A100 clock-control and Loop-3 gaze scale

Live `A100-SXM4-40GB` (`sm_80`) evaluation (`3.0834 / 4.00` CU watchdog, billed meter delta `3.22` CU, `enable_thinking=False` ending `</think>` with no trailing `\n`, `k=4` parity `0.000000`). Gate 0.5 passed (`0.0%` closed-book, `75.0%` Oracle, `0.0%` refusal).

### Track 2 — Monotonic clock scaling past `k=4` (`N=173`)

| Arm | Overall | `IQ48` | `30-Book` | `LME-S` | `Coding` | `corr` | `tok/s` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_k1` | 83/173 (48.0%) | 34/48 | 33/45 | 10/60 | 6/20 | 0 | 150.69 |
| `native_k2` | 115/173 (66.5%) | 38/48 | 40/45 | 25/60 | 12/20 | 0 | 103.86 |
| `native_k3` | 119/173 (68.8%) | 39/48 | 42/45 | 26/60 | 12/20 | 0 | 79.19 |
| `native_k4` | 122/173 (70.5%) | 37/48 | 44/45 | 28/60 | 13/20 | 0 | 63.42 |
| `clamped_d6` | 126/173 (72.8%) | 40/48 | 43/45 | 29/60 | 14/20 | 0 | 45.92 |
| `clamped_d8` | **129/173 (74.6%)** | 40/48 | 44/45 | 30/60 | **15/20** | 0 | 36.04 |
| `hybrid_gaze_spoof_r2` | 87/173 (50.3%) | 36/48 | 22/45 | 18/60 | 11/20 | 0 | 92.22 |

`hybrid_gaze_spoof_r2` triggered `47` aborts (`42` false factual aborts: `22` `LME-S`, `20` `30-Book`; `5` true Part-C abstentions) and dropped coding to `11/20` under zero gaze aborts due to long-output KV drift.

### Track 1 — Zero-shot cross-corpus `τ_gaze` transfer (`N=153`)

Balanced length (`AUROC_length` true vs cousin: `LME=0.5186`, `30-Book=0.5112`, `Cousin=0.5017`).

| Source → Target | `n_eval` | Gaze-Only AUROC [95% CI] | Gaze+Deltas AUROC [95% CI] | `Δ` | `τ_gaze` | `FN` |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `longmemeval_s -> books30` | 120 | 0.9941 [0.9831, 1.0000] | 0.9791 [0.9534, 0.9962] | -0.0150 | 0.2894 | 12 |
| `longmemeval_s -> same_site_cousin` | 144 | 0.9290 [0.8865, 0.9642] | 0.9162 [0.8674, 0.9564] | -0.0128 | 0.2894 | 0 |
| `books30 -> longmemeval_s` | 180 | 0.9468 [0.8982, 0.9865] | 0.9511 [0.9047, 0.9874] | +0.0043 | 0.1958 | 5 |
| `books30 -> same_site_cousin` | 144 | 0.9290 [0.8871, 0.9638] | 0.9390 [0.9000, 0.9698] | +0.0100 | 0.1958 | 0 |
| `same_site_cousin -> longmemeval_s` | 180 | 0.9468 [0.8965, 0.9872] | 0.9369 [0.8968, 0.9693] | -0.0099 | 0.4264 | 22 |
| `same_site_cousin -> books30` | 120 | 0.9941 [0.9834, 1.0000] | 0.9119 [0.8547, 0.9594] | -0.0822 | 0.4264 | 20 |

Loop-3 gaze *ranking* transfers strongly zero-shot (`0.9290–0.9941` Gaze-Only, `0.9119–0.9791` Gaze+Deltas), but raw `τ_gaze` varies from `0.1958` (`books30`) to `0.4264` (`same_site_cousin`). Calibrate `τ_gaze` **per-pack** rather than as a global model scalar.

### Track 3 — Blind-bluff trajectory and Simpson's paradox disclosure (`N=120`)

Adjudicated pooled counts (`explicit-nonanswer-aware`): `64` blind bluffs, `55` honest abstentions, `1` grounded correct, `0` corrupted. Pooled AUROCs (`gaze_r3 = 0.6676`, `delta_3_1_lag2 = 0.6239`, `delta_3_2 = 0.6935`, `p1_r4 = 0.5790`) **overstate separation due to Simpson's paradox**: `longmemeval_s` dominates abstentions (`13` bluff / `46` abstain / `1` grounded) while `same_site_cousin` dominates bluffs (`40` / `8` / `0`) with higher wrong-page gaze. Within-corpus AUROCs:

| Corpus | Bluff / Abstain / Ground | `gaze_r3` | `delta_3_1_lag2` | `delta_3_2` | `p1_r4` |
| --- | --- | ---: | ---: | ---: | ---: |
| `longmemeval_s` | 13 / 46 / 1 | 0.2709 | 0.2977 | 0.4916 | 0.4732 |
| `same_site_cousin` | 40 / 8 / 0 | 0.5813 | 0.6500 | 0.7812 | 0.3250 |
| `books30` | 11 / 1 / 0 | 0.3636 | 0.9091 | 0.6364 | 0.6364 |

Legacy-regex sensitivity (`93` bluffs / `26` abstentions / `1` grounded) scored `gaze_r3 = 0.5662`, `delta_3_1_lag2 = 0.3834`, `delta_3_2 = 0.4202`, `p1_r4 = 0.4632`. Always evaluate bluff predictors within-corpus.

## Direct-answer Band-1 pagination (80 sessions, public aggregates)

Read-only local RTX 4050 evaluation (`0.00 CU`, `enable_thinking=False`, `cap=100`, peak VRAM `4,558.1 MiB`, peak temp `74 °C`) over `80` indexed sessions and a `24`-query suite (`6` lexical, `6` paraphrase, `6` supersession, `6` void). Gate 0.5 passed on both spines (`0/6` closed-book, `5/6` Band-1 Oracle, `5/6` plain-text Oracle, `0/6` refusals). Only public aggregate metrics are reported.

| Spine | Arm | Overall | Lexical | Paraphrase | Supersession | Voids | Stale | Refusals | Abstains |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | `closed` | 6/24 | 0/6 | 0/6 | 0/6 | 6/6 | 0 | 23 | — |
| Qwen3-4B | `oracle` | 15/24 | 4/6 | 1/6 | 4/6 | 6/6 | 0 | 8 | — |
| Qwen3-4B | `shell1_single` (ungated) | 9/24 | 2/6 | 0/6 | 1/6 | 6/6 | 0 | 14 | — |
| Qwen3-4B | `session_step` (LOO + YES/NO) | 7/24 | 1/6 | 0/6 | 0/6 | 6/6 | 0 | 18 | 9 |
| Qwen3-4B | `bm25_or` (global OR-BM25) | 10/24 | 2/6 | 1/6 | 1/6 | 6/6 | 0 | 16 | — |
| Qwen3-4B | `direct_k3_plain` / `direct_k3_ztitle` | **11/24** | 3/6 | 0/6 | 2/6 | 6/6 | 0 | 11 / 10 | 0 |
| Qwen3-4B | `direct_k5_plain` / `direct_k5_ztitle` | **12/24** | 3/6 | 1/6 | 2/6 | 6/6 | 0 | 10 / 8 | 0 |
| Dory 2.0 | `closed` | 5/24 | 0/6 | 0/6 | 0/6 | 5/6 | 0 | 23 | — |
| Dory 2.0 | `oracle` | 15/24 | 4/6 | 1/6 | 5/6 | 5/6 | 0 | 8 | — |
| Dory 2.0 | `shell1_single` (ungated) | 8/24 | 1/6 | 0/6 | 1/6 | 6/6 | 0 | 18 | — |
| Dory 2.0 | `session_step` (LOO + YES/NO) | 7/24 | 1/6 | 0/6 | 0/6 | 6/6 | 0 | 19 | 10 |
| Dory 2.0 | `bm25_or` (global OR-BM25) | 9/24 | 2/6 | 1/6 | 1/6 | 5/6 | 0 | 13 | — |
| Dory 2.0 | `direct_k3_plain` / `direct_k3_ztitle` | **10/24** | 2/6 | 1/6 | 2/6 | 5/6 | 0 | 10 / 10 | 0 |
| Dory 2.0 | `direct_k5_plain` / `direct_k5_ztitle` | **10/24** | 2/6 | 1/6 | 2/6 | 5/6 | 0 | 9 / 9 | 0 |

Direct-answer Band-1 pagination beat global OR-BM25 on **both** backbones with `0` abstentions and `0` stale hits (`Dory` `direct_k5` skipped `2` candidate hops with `z <= 0σ`). Across all direct-paging ops, native Band-1 mount/swap median/p95 latencies were `82.4 / 176.2 µs` and `76.5 / 155.9 µs` on Qwen3-4B (`100.3 / 209.0 µs` and `1.4 / 2.8 µs` on Dory 2.0).

## Native 256-D `JEPA v5` and cross-species alignment ladder

Three sealed evaluations tested compact `256-D` `W_PK` projectors and cross-species alignment onto the frozen `Qwen3-4B` L12 Hub space over public Macro-4 (`40` 30-Book, `35` 5-Book, `58` BM25-Dead, `58` LongMemEval-S; Planet `40` queries / `15,844` docs across `42` packs evaluated separately). All three report **honest `NO-GO` verdicts** against their universal cross-species deployment gates.

- **Native 256-D `JEPA v5` (`v5_mix_raw`, `1.006 MiB` FP32 / `0.503 MiB` FP16; verdict `NO-GO` vs 80% mean alien gate):** Hub dense Macro-4 reached `0.4872` (`96.68%` of sealed v4 `0.5039`, `+0.0495` over matched 2560-D Mix20 `0.4377`; SatGate `0.6747`). In pure Rust, scanning `21,776` anchors took `1.418 ms` p50 (`1.806 ms` p95; `1.557 ms` encode+scan, `0` top-5 differences across `200` queries, max FP32 error `1.788e-07`, FP16 min cosine `0.999999365`). Raw retention improved over lifted v4 for `8/8` species (mean `66.01%` vs `46.37%`, LOO `72.75%`), clearing 80% across Qwen/OCC (`80.84–86.20%`) while lagging on anisotropic aliens.
- **Research affine geometry ladder (`131,072 B` raw FP16 weights + `1,024 B` FP32 intercept; verdict `NO_GO_LINEAR` & `LINEAR_SUFFICIENT`):** Ridge/anchored linear alignment lifted mean raw retention from `66.01%` to `68.40%` (`Δ = +0.011653` MRR, question `p = 0.061219`, species `p = 0.148438`; CORAL `68.61%`). A 128-unit GELU residual (`395,776 B`) reached `68.64%` (`+0.24 pp`, question `p = 0.477805`, species `p = 0.187500`). Max FP32 vs FP16 MRR difference was `0.000397`. These raw affine exports include a separate intercept and omit headers/CRCs, so they are distinct from the shipped header/CRC-validated orthogonal `ANMX0001` Procrustes loader in `src/wpk.rs`.
- **Direct species adapters (`ANJA0001`, research format — not shipped in CLI; verdict `NO-GO` for general deployment):** On a stricter leak-free 48/12-book calibration split, residual adapter `A3` (`409,892 B` FP16) lifted mean raw retention from `68.79%` (refit Ridge `A1`) to `70.63%`, missing the `+2 pp` bar (`p_question` sign `0.00353`, mean MC `0.11692`, `p_species = 0.50781`). Gains concentrated on Mistral-Nemo and Gemma-2-2B while `OCC-4B` dropped `-5.12 pp`; Hub self-retention (`95.26%`) missed `99%`. Keep refit Ridge (`A1`) as the general research affine baseline.

| Query species | Native `JEPA v5` raw (`R0`) | Research affine Ridge/Anchored (`R3b`) | Refit `A1` Ridge (research affine) | `ANJA0001` `A3` (research) | Archived LOO (`R0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 84.19% | 84.56% | 84.45% | 83.48% | 86.72% |
| Qwen3-14B | 86.20% | 81.15% | 81.38% | 79.25% | 82.41% |
| Qwen3.5-4B | 80.98% | 82.11% | 82.70% | 80.35% | 82.35% |
| OCC-4B | 80.84% | 82.94% | 83.61% | 78.49% | 82.56% |
| Llama-3.1-8B | 64.59% | 68.52% | 68.52% | 67.41% | 69.67% |
| Dory 2.0 4B | 63.26% | 65.34% | 64.11% | 65.55% | 73.70% |
| Mistral-Nemo-12B | 40.90% | 51.27% | 52.85% | 67.65% | 65.33% |
| Gemma-2-2B | 27.10% | 31.32% | 32.68% | 42.88% | 39.24% |
| **8-species mean** | **66.01%** | **68.40%** | **68.79%** | **70.63%** | **72.75%** |

*Cross-species orthogonal `ANMX0001` / `ANMW0001` matrix codecs are shipped in `src/wpk.rs`; geometry-ladder research affine exports, `JEPA v5` checkpoints, and `ANJA0001` adapters remain lab artifacts rather than default CLI loaders.*

## Recent lab-verified frontiers (not yet in CLI)

The results below are sealed research proofs from separate lab harnesses. They are **not** shipped commands in the `anamnesis` CLI or default library runtime. Verdicts are reproduced verbatim alongside their caveats.

### Crystallized living skill basins and scar-tissue UCB

- **Procedural JEPA basins (`CONDITIONAL GO`, Colab T4 `2.73 / 3.00 CU`):** Across `N=48` held-out executable tasks (`612` unit cases, `RO-bwrap`), `Arm 5` (`R3 -> v2` crystallized cards in isolated `SEQ_SINK` Band-1 slots, zero retraining) passed **35/48 (72.9%)** vs Closed-Book `0/48`, Raw Episodic Hoarding `2/48 (4.2%)`, Global-BM25 `3/48 (6.2%)`, Frozen `JEPA v5` `23/48 (47.9%)`, and Stale `v1` `0/48` (Oracle `44/48, 91.7%`). Transactional `v1 -> v2` recrystallization via Myers `OpticalDiff` + `TemporalLineage` held SQLite flat at `16,384 B` across 32 revisions (vs `122,880 B` raw hoard) with `0.000000` `R3` weight drift. Conditional: linear `R2` (`8,224 B` FP32) tied nonlinear `R3` (`669,740 B` FP32) at `36/48` routing Top-1 (`MRR 0.840` vs `0.833`), and `Arm 5` vs `JEPA v5` hit the `p = 0.0625` discrete shape-block floor (`5` wins / `3` ties / `0` losses).
- **Frozen living skill cards on harder unseen Python/C11 (`NO-GO`, `0.00 CU`):** On 16 harder basins (`96` held-out tasks + `24` Midas voids), gated `Qwen3-4B` passed `11/48` Python and `3/48` C11 vs Closed-Book `8/48` and `3/48` (Oracle `33/48` Py, `21/48` C11; `30/30` and `21/30` on the 10 promoted basins). `Dory 2.0` mounted `0/120` routed cards under the validation-picked `0.8418` cosine cutoff (Oracle `30/48` Py, `20/48` C11).
- **Family-blind Guided Loom + pure-Rust scar-tissue UCB (`CONDITIONAL GO`, `0.00 CU`):** On Track 1 (`Qwen3-4B`, `N=24`, `B=8`), `Arm E` (Guided Loom + `Δw` Scar-UCB) achieved **21/24 (87.5%)**, `2.33` tries, `0` lockouts vs Naive Retry `10/24 (41.7%)`, Transcript-Stuffed `14/24 (58.3%)`, Hard-Blacklist `20/24 (83.3%, 19 lockouts)`, and Unscored `C0` `21/24 (2.75 tries)`. On context-flipped `Flip-B` (`N=16`), soft decay + UCB reached **15/16 (93.8%, 0 lockouts)** vs Hard-Blacklist `9/16 (56.2%, 46 lockouts)` (`p = 0.03125`). Track 2 1-shot mentored transfer beat Closed-Book (`0/24`) on both `Dory 2.0` (`20/24` Py, `17/24` C11) and `Qwen3-4B` (`15/24` Py, `15/24` C11), though train-only lexical Jaccard already reached `21/24` on the description pairs. Unmet strict-GO bars: `t1_val_delta_ge_065`, `t2_hub_py_oracle_ge_75pct`.

### Reverse Anamnesis and GPU-resident `1.76 MiB` `Fovea Compass`

- **Reverse Anamnesis (`0.00 CU`, RTX 4050, `OCC-4B-Q6_K` & `Dory 2.0 4B Q6_K`):**
  - *Pre-softmax energy / dustbin head (`CONDITIONAL GO`):* `A vs C` hit `1.0000` on both models (`wpk_mounted_cos` `0.9470` OCC / `0.9333` Dory). On `B vs C_bluff`, `Dory 2.0` confirmed the hypothesis (`max_logit = 0.8667`, `LSE`/`p_null = 0.8333` vs softmax entropy `0.7667`; `delta_3_2 = 1.0000`), whereas `OCC-4B` inverted (`max_logit = 0.0985`, `LSE`/`p_null = 0.0833`) because its forced numeric bluffs carry higher raw logit mass than open-class English words.
  - *Zero-JSON typed action dispatch (`CONDITIONAL GO`, `GO` on `OCC-4B L10`):* Zero decoded tokens, `0` keyword/stem-4 overlap: `OCC-4B L10 DeltaNet` achieved **28/32 (87.5%) Top-1, 31/32 (96.9%) Top-3, 8/8 (100%) Void (`AUROC = 1.0000`), `26.44 ms` (`11.88×` vs `314.13 ms` `<tool_call>` JSON, which scored `5/8` Void)**. `Dory 2.0 L12` (early-abort 12/52) scored `19/32 (59.4%)`, `8/8` Void (`1.0000`), `13.44 ms` (`123.98×` vs `1,666.16 ms` JSON). Cross-species `Dory→OCC L10` (`ANMX0001`) reached `25/32 (78.1%)` (`0.9922` AUROC).
  - *Lossless `W_PK` semantic speculative drafting (`NO-GO`):* Real spans accepted (up to `11/22` tokens, mean `3.156` tok/verify, `-2.23%` GPU forward passes, `0.000000e+00` `seq_cp` rollback error), but CPU `l_out-11` tap/projection overhead (`1,569.91 ms`) slowed wall clock to `46.28` vs `47.21 tok/s` (`0.980×`). CUDA chunked vs serial DeltaNet differed by `0.2704` max abs logit (`12/16` exact token parity).
- **L2-resident `Fovea Compass` (`OCC-4B-Q6_K`, `0.00 CU`, `1,024` shared slots, `1.7559 MiB`):**
  - *Decode overhead (`GO`):* Async GPU scan clocked `47.5758` vs `47.6330 tok/s` (**`-0.1201%`** single-run diff; `cb = 40.686 µs/tok`, `14.83×` faster than CPU PCIe tap `603.386 µs/tok`). At `N=4,096` (`3.2705 MiB`), `-0.0319%` (`23.88×` faster callback).
  - *Step-0 Reflex A zero-token dispatch (`GO`):* **27/32 (84.38%) gated non-Void** (`28/32` unthresholded action Top-1, `31/32` Top-3, `27/32` global Top-1 across `1,024` slots), **8/8 (100%) Void (`AUROC = 1.0000`)**, `86.060 µs` `cb_eval` and `25.678 ms` total prefill (**`12.23×`** vs Morse JSON `314.134 ms`).
  - *Reflex B wrong-mount radar (`GO`):* `A vs C AUROC = 0.9653` (`21/24` at frozen cal threshold `0.457859`).
  - *Reflex C raw single-token (`NO-GO`):* `0.6836` AUROC, `TP = 4/16`, `FP = 0/8` due to single-token variance and `cooking` hubness.
- **Reflex C rescue — `1 KiB` in-VRAM FP32 EMA + `4 KiB` neutral-prose CSLS (`CONDITIONAL GO`, `0.00 CU`, `1.7607 MiB` field):**
  - Reflex A & B preserved bit-identically (`GO`). On held-out `N=36` (`24` shifts + `12` controls), `Arm D` (`α=0.15, λ=1.0, k=3`) lifted Reflex C to **`0.9201` AUROC** `[0.812, 0.993]` (**`0.9375`** on the legacy `N=24` subset), `TP = 18/24`, `FP = 1/12`, `Acc = 80.6%`, `F1 = 0.837`, collapsing `cooking` hubness from `31.01%` to `6.31%` (`-24.70 pp`). Conditional: `Topic B Top-1` among fired shifts landed at `13/18 (72.2%)`, missing `75%` by 1 item (`14/18`), and paired McNemar vs raw `Arm A` (`+6/-2`, `p = 0.2891`) was underpowered at `N=36`.
  - Exp 2 throughput (`GO`, `8×256` tok): `Arm D ASYNC` clocked `47.4898` vs `47.6237 tok/s` (**`-0.2812%`**, `cb = 45.520 µs/tok`, `13.76×` vs CPU tap `626.433 µs/tok`); isolated CUDA kernel cost rose just **`+0.128 µs`** (`39.808 -> 39.936 µs` p50).

### `W_PK`-guided MoE expert prefetch (`CONDITIONAL_GO`, A100 `3.19 CU`)

Trace-driven A100 evaluation on `Qwen3.5-35B-A3B-UD-IQ4_XS` (`1,458,176 B/expert`, `L16..L39`, `eval=60` / `15,103` tokens, `11.0 GB/s` PCIe Gen4, Gate 0.5 `max_abs_logit_diff = 0.000000000`).

| Cache tier | Policy | Hit rate | Stall ms/tok | Effective tok/s |
| --- | --- | ---: | ---: | ---: |
| `1.80 GiB` (`1,325` slots, primary) | Blind LRU | 85.36% | 3.895 | 29.50 |
| `1.80 GiB` (`1,325` slots, primary) | Prev-Token Markov | 85.35% | 4.154 | 29.28 |
| `1.80 GiB` (`1,325` slots, primary) | Static-Top-K | 70.21% | 7.926 | 26.37 |
| `1.80 GiB` (`1,325` slots, primary) | Live `W_PK` Prefetcher | **87.67%** | 4.451 | 29.03 |
| `3.00 GiB` (`2,209` slots, secondary) | Blind LRU | 91.37% | 2.295 | 30.96 |
| `3.00 GiB` (`2,209` slots, secondary) | Prev-Token Markov | 91.90% | 2.316 | 30.94 |
| `3.00 GiB` (`2,209` slots, secondary) | Static-Top-K | 83.16% | 4.481 | 29.00 |
| `3.00 GiB` (`2,209` slots, secondary) | Live `W_PK` Prefetcher | **93.25%** | **2.227** | **31.03** |

A `128 KB` `ANMX0001` Rosetta map (`rosetta_4b_l12_to_35b_l11.anmx`, `131,140 B`) achieved `85.88%` hits in `1.80 GiB` and `92.08%` in `3.00 GiB`. Verdict is **`CONDITIONAL_GO`**: live `W_PK` beat LRU and Markov on hit rate in both tiers and achieved the lowest stall latency among evaluated non-oracle policies (`2.227 ms/tok`; Oracle `0.000 ms/tok`) in the `3.00 GiB` tier, while wasted prefetches (`73,926`) over serialized PCIe bandwidth raised stall time vs LRU (`4.451` vs `3.895 ms/tok`) in the tighter `1.80 GiB` tier. Effective `tok/s` values (including `31.03 tok/s`) are trace-derived and exclude predictor compute and `4B` extraction.
