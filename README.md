<p align="center">
  <img src="docs/hero.svg" alt="anamnesis-v2 — Content-Addressed KV Pointer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/statusNone/anamnesis-v2/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/release-v1.10.0-F59E0B?style=flat-square&labelColor=0F172A" alt="Release v1.10.0"></a>
  <img src="https://img.shields.io/badge/rust-0%20crates.io%20deps-34D399?style=flat-square&labelColor=0F172A" alt="Pure Rust, 0 crates.io dependencies">
  <a href="https://github.com/statusNone/fovea-kv"><img src="https://img.shields.io/badge/driver-fovea--kv%20v2.3.2-38BDF8?style=flat-square&labelColor=0F172A" alt="Requires fovea-kv v2.3.2"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748B?style=flat-square&labelColor=0F172A" alt="MIT License"></a>
</p>

# Anamnesis v2

Give a running language model memory it can read directly through attention. Anamnesis finds a pointer, checks that the source is current, and mounts its verified passage. Retrieved prose uses **zero Band-2 working-stream tokens**. Each Band-1 page still needs encoding, occupies KV cells inside `n_ctx` and consumes attention FLOPs during generation.

Version 1.10.0 can dim a near-duplicate page, mount an ordered Myers diff, or abstain before decoding when verified evidence falls below a configured threshold. Pass candidates in latest-first order when recency matters. [Mount policy and evidence gating](docs/architecture.md#mount-policy-and-evidence-gating)

The engine accepts an owned `FoveaBackend` through `AnamnesisV2Engine::with_backend`. Stock llama.cpp remains the default. A backend with native NoPE dimming can keep an older revision visible at beta 1 while mounting fresh evidence at beta 0. [Backend integration](docs/architecture.md#backend-integration)

## Two-minute CPU demo

On Linux, start with Rust, Python 3, CMake, a C++20 compiler, pkg-config, SQLite, OpenSSL, Jansson and a shared llama.cpp installation with its development headers. NVIDIA hosts also need bubblewrap for device isolation. The two-minute run assumes local weights and installed prerequisites.

```sh
git clone https://github.com/statusNone/fovea-kv.git
git clone https://github.com/statusNone/anamnesis-v2.git
cd anamnesis-v2
export FOVEA_MODEL_PATH=/path/to/Qwen3-0.6B-Q8_0.gguf
./scripts/demo_cpu.sh
```

Watch the same question go from `UNKNOWN` to an exact deployment code, then to its replacement after a file edit. The demo checks both answers and reports page gaze, stale-check time and present/void scores. Use `./scripts/demo_cpu.sh --download` to cache the official GGUF, or add `--interactive` as the first flag to try your own retrieval queries. The first download depends on network speed. [Demo source](examples/turnkey_demo.rs) · [Runner](scripts/demo_cpu.sh)

## Four layers

1. **Foveated attention.** With fovea-kv v2.3.2, SHARP places current evidence at Δ=0 and BOKEH moves history to a calibrated +Δ*. Gaze measures attention to each page. Supported hybrids can restore warm pages from `CKVP0002` without training.
2. **Pointer memory.** `ANMP0002` and `ANMB0001` keep source spans and postings. Pointers averaged ~1.5 kB/chunk, about 24,000–29,800× smaller than FP16 KV. Local coherency checks took <50 µs. Dynamic viewports cross chunk boundaries. Supersession keeps the latest revision SHARP and moves history to BOKEH or offstage.
3. **Multi-world search.** `PackCatalog` shares document frequencies and average document length across mounts. A 256-D `W_PK` basis projects PackCards to 256 B INT8 or 512 B FP16 centroids. A 128 KiB orthogonal map aligns two model spaces. [Architecture and formats](docs/architecture.md)
4. **Epistemic void.** SatGate scores evidence for presence and absence in one search, using lexical and dense peaks and channel disagreement. It requires zero training. [Research controls](docs/research-controls.md)

## Headline measurements

| Evaluation | Result |
| --- | --- |
| 30 books, same 45 questions | Dory 2.0 **36/45**, Qwen3-4B **33/45**, single-shot Qwen3-4B text RAG **16/45**. The two Auto systems could paginate |
| B200, one needle in 1M tokens | Mounted prefill **52.18 ms** Glimmer, **85.33 ms** Llama. BM25 + viewport shortened the input. Timing excludes retrieval, page encoding and generation. |
| Latest value across 24 revision chains | **24/24** on Qwen3-4B and Dory |
| Procrustes, 2,000 unseen concepts, Qwen3-4B → Dory 2.0 4B | **99.9%** top one, **100%** top five |
| Off-corpus void, 46 packs / 16,050 chunks | **0.970 AUROC**, Qwen3-4B, 64 present and 11 absent queries |

[Extended results and benchmark conditions](docs/benchmarks.md)

## Open physics frontiers

Two equally SHARP near-duplicate pages can crowd out the answer. On Llama, adding a second viewport dropped rotation recall from 23/24 to 9/24. On the Qwen3-4B twin benchmark, a latest-first optical diff recovered 24/24 current values and 19/24 exact deltas. Generalization beyond known revision order remains open. Static void thresholds need calibration against retrieval depth and the actual lookup text. Even with cleaned lookup text and AUROC 1, a fixed cutoff blocked 11 of 24 present queries. [Mount and gate measurements](docs/benchmarks.md#mount-policy-on-a-local-rtx-4050-laptop-gpu) Query-blind token-level key pruning can discard the very key a later question needs, collapsing exact recall even when the page survives.

[Contributor guide](AGENTS.md) · [MIT license](LICENSE)
