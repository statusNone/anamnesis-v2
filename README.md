<p align="center">
  <img src="docs/social-preview.png" alt="anamnesis — Content-Addressed KV Pointer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/statusNone/anamnesis/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/release-v1.12.0-F59E0B?style=flat-square&labelColor=0F172A" alt="Release v1.12.0"></a>
  <img src="https://img.shields.io/badge/rust-0%20crates.io%20deps-34D399?style=flat-square&labelColor=0F172A" alt="Pure Rust, 0 crates.io dependencies">
  <a href="https://github.com/statusNone/fovea-kv"><img src="https://img.shields.io/badge/driver-fovea--kv%20v2.3.2-38BDF8?style=flat-square&labelColor=0F172A" alt="Requires fovea-kv v2.3.2"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748B?style=flat-square&labelColor=0F172A" alt="MIT License"></a>
</p>

# Anamnesis v2

Give a running language model memory it can read directly through attention. Anamnesis finds a pointer, checks that the source is current, and mounts its verified passage. Retrieved prose uses **zero Band-2 working-stream tokens**. Each Band-1 page still needs encoding, occupies KV cells inside `n_ctx` and consumes attention FLOPs during generation.

The mount policy can dim a near-duplicate page, mount an ordered Myers diff, or abstain before decoding when verified evidence falls below a configured threshold. Pass candidates in latest-first order when recency matters. [Mount policy and evidence gating](docs/architecture.md#mount-policy-and-evidence-gating)

The engine accepts an owned `FoveaBackend` through `AnamnesisV2Engine::with_backend`. Stock llama.cpp remains the default. A backend with native NoPE dimming can keep an older revision visible at beta 1 while mounting fresh evidence at beta 0. [Backend integration](docs/architecture.md#backend-integration)

## Quick install

From a Linux checkout, run `./install.sh` with Rust, CMake, a C++20 compiler, pkg-config, SQLite, OpenSSL, Jansson and shared llama.cpp/ggml development files installed. The installer selects CUDA when NVIDIA devices are visible and `nvcc` is available, and CPU otherwise. It uses a sibling fovea-kv checkout or fetches v2.3.2. It builds the Rust binary offline with zero crates.io dependencies, installs under `~/.local` and links the binary to its sibling library with a `$ORIGIN/../lib` RUNPATH. To fetch a SHA-256-pinned GGUF during installation, use `./install.sh --download-model` (Qwen3-0.6B) or `./install.sh --download-model qwen3-4b`.

With `~/.local/bin` on your PATH, select your model directories and default GGUF, then start a session.

```sh
anamnesis setup
anamnesis models
anamnesis repl
```

Setup saves your choices in `~/.config/anamnesis/config.toml` by default. Use `anamnesis models --paths` for canonical paths or `--model` on `repl` and `serve` to override the default by name or path. CPU calibration profiles are cached per model. After a Git checkout install, `anamnesis update --check` compares the installed revision with local HEAD. Add `--pull` to check upstream too. Run `anamnesis update --pull` to fast-forward and install, or `anamnesis update --force` to rebuild the current revision.

## Interactive memory

`anamnesis repl` mounts verified passages in native Band-1 optical memory with **zero Band-2 excerpt tokens**. It evicts `<think>` blocks from assistant history and selects the assistant prefix from supported patterns in the GGUF’s `tokenizer.chat_template`. After each turn the telemetry bar shows page focus, mount time, void score, tokens per second and Band-2 tokens saved.

| In the REPL | Action |
| --- | --- |
| `/ingest <path>`, `/index <dir>`, `/packs`, `/find <query>` | Index a file or directory, list mounted packs, then inspect matching viewports. |
| `/mount <file-or-query>`, `/unmount` | Pin a page for subsequent turns or release it. |
| `/tabs`, `/up`, `/down`, `/tab <index\|session>`, `/back` | List bookmarked viewport tabs, pan the active tab up or down by half a window (UTF-8 aligned), switch to a saved bookmark, or jump back. |
| `/status`, `/models`, `/model <name-or-path>`, `/setup` | Inspect session state, list available models, switch models or reopen setup. |
| `/system [text]`, `/save <path>`, `/clear` | Read or set the system prompt, save the transcript as Markdown or clear conversation history. |
| `/python [on\|off]`, `/tap [on [socket] \| off \| <socket>]` | Show or toggle the offline Python scratchpad or Autobrane telemetry tap. |
| `/help`, `/quit`, `/exit` | Print the command summary or exit the REPL. |

Start with `anamnesis repl --python` to enable the offline Python scratchpad. Execution requires the bubblewrap (`bwrap`) sandbox and fails closed if it cannot start.

### Opt-in 3-hop direct-answer Band-1 pagination

To enable cross-session direct-answer Band-1 pagination in `repl` or `serve`, add `[pagination]` to `config.toml` (defaults to `enabled = false` for backwards compatibility) or pass `--direct-paging` to enable it (override with `--no-direct-paging`; pass `--max-hops <n>` to override the hop budget):

```toml
[pagination]
enabled = true
max_hops = 3
header_style = "calm_closeness" # or "plain"
min_z = 0.0
```

Each turn deduplicates ranked candidates by session or document, computes corpus-relative `z-scores` against the active gate-filtered bank (capped at `65,536` candidates; falling back to lexical ranking on projector mismatch or mixed vector spaces), skips candidates at or below `min_z`, and mounts Hop `1` fresh with Hops `2..max_hops` as clean Band-1 swaps framed with calm lowercase spatial headers (`[excerpt k/total | date | lines a-b of n | match: strong|moderate|tentative (+zσ)]`). Band-0 is conditioned once to reply strictly `UNKNOWN` when the mounted excerpt lacks the answer, stopping on the first non-refusal response. Winning hops and `/mount` pins are bookmarked in `ViewportTabSet` for `/tabs`, `/up`, `/down`, `/tab`, and `/back` (also exposed in `/v1/anamnesis/status`). Works in `repl`, `POST /v1/chat/completions`, and single-choice Loom `POST /v1/completions` (`n == 1`). [Pagination details and invariants](docs/architecture.md#pagination-primitives-v110)

## Server and control client

Run `anamnesis serve` and point an OpenAI-compatible chat client at `http://127.0.0.1:8080/v1`. Use `GET /health` for readiness and `GET /v1/models` for the loaded model. `POST /v1/chat/completions` returns JSON or streams SSE with `"stream": true`. With caller-supplied tools, recognized `<tool_call>` output is returned as OpenAI-style `tool_calls` for the client to execute.

With the server running from the checkout, use the zero-dependency client from a second shell, for example `anamnesis ctl ingest README.md` followed by `anamnesis ctl --json status`. The Option A REST controls share the prefix `/v1/anamnesis/`. Use GET for `status`, `packs` and `models`. Use POST for `ingest`, `index`, `find`, `mount`, `unmount`, `model`, `system`, `python`, `tap` and (when Loom is enabled) `gate`. Send nonempty POST bodies as JSON. Control routes require a loopback listener and loopback Host by default to guard against DNS rebinding. A non-loopback bind returns 403 on control routes unless started with `--allow-remote-control`. Requests carrying an Origin header or a Sec-Fetch-Site value other than `none` are rejected to guard against CSRF.

### Opt-in Loom mode

Loom mode defaults to `loom = false`, keeping non-Loom behavior unchanged unless you explicitly opt in with `anamnesis serve --loom` or `loom = true` in `config.toml` (override with `--no-loom`). In Loom mode:

- **Named gate aliases:** define `[gates.<name>]` tables in `config.toml` with optional `recall` (`"auto"`, `"manual"`, or `"off"`), `allow`, `deny`, `mounts`, and `trace`. `GET /v1/models` advertises the built-in `<model>@off` alias alongside each `<model>@<gate>`.
- **Raw completions:** `POST /v1/completions` serves unwrapped prompt completions supporting `logprobs`, `stop`, `n`, `echo`, `stream`, and per-request `anamnesis` gating/tracing (`trace: true`). On sink-sensitive spines (NoPE, dimmer-capable backends, hybrid, or SWA), mounting Band-1 pages shares a minimal neutral position-0 sink between Band-1 and Band-2 to prevent `prefix_len = 0` sink collisions; zero-mount completions remain completely unwrapped.
- **Gate dry-run:** `POST /v1/anamnesis/gate` (accepts `{}` or an empty POST body) previews permitted pages, blocked counts, and valid/blocked manual mounts without modifying pool state. From the CLI, run:

```sh
anamnesis ctl gate --model Qwen3-0.6B-Q8_0@alpha_only --recall manual --allow alpha/ --deny secret.txt --mount alpha:doc.txt:sharp
```

### Dynamic bare-metal backend plugins (`--backend-lib`)

To run a custom bare-metal `fovea_kv_backend_v1_t` `.so` engine without modifying `anamnesis`, pass local-only flags to `repl` or `serve` (or configure the matching top-level keys in `config.toml`; remote HTTP APIs never accept `backend_lib`):

- CLI flags: `--backend-lib <path.so>`, `--backend-symbol <sym>` (default `anamnesis_backend_open_v1`), `--loops <1..=64>` (requires `FOVEA_KV_CAP_ELASTIC_LOOPS`).
- `config.toml` keys: `backend_lib`, `backend_symbol`, `backend_loops` (all preserved across `anamnesis setup`; active path shown in `anamnesis models` footer, REPL banner, `GET /health`, and `GET /v1/anamnesis/status`).
- Plugin ABI (C11, opened with `O_NOFOLLOW | O_CLOEXEC` and mapped via `/proc/self/fd/<fd>` with `RTLD_NOW | RTLD_LOCAL` after rejecting non-regular files, world-writable `.so` files, control characters, and non-identifier symbols; plugin dependencies should use absolute `RPATH` or standard loader paths rather than `$ORIGIN`):

```c
typedef int32_t (*anamnesis_backend_open_v1_fn)(
    const char *model_path,
    const fovea_kv_config_t *cfg,
    fovea_kv_backend_v1_t *out_vtable,
    void **out_ctx,
    char *err_buf,
    size_t err_cap);
```

Return `0` (`FOVEA_KV_OK`) with a populated `fovea_kv_backend_v1_t` (`struct_size`, `abi_version = FOVEA_KV_BACKEND_ABI_V1`, `capabilities` including `FOVEA_KV_CAP_PAGE_TABLE`, non-empty `name`, mandatory callbacks `describe`, `tokenize`, `detokenize`, `encode`, `release_page`, `page_bytes`, `mount`, `unmount`, `clear`, `reset`, `forward`, `sample`, and capability-matched optional callbacks for `FOVEA_KV_CAP_GAZE`, `FOVEA_KV_CAP_WSIG_TAP`, `FOVEA_KV_CAP_EARLY_ABORT`, `FOVEA_KV_CAP_CKVP_WARM`). Capability flags such as `FOVEA_KV_CAP_NOPE_DIMMER`, `FOVEA_KV_CAP_ROPE_BOKEH`, and `FOVEA_KV_CAP_ELASTIC_LOOPS` automatically govern `--nope`, Loom `:bokeh`/`beta` mounts, and `--loops`. `fovea-kv` callback backends currently require greedy sampling (`--temp 0` / `"temperature": 0`); non-greedy `temperature > 1e-6` is rejected fail-closed at startup and pre-flight (`HTTP 400`). `Engine` drops `FoveaKv` (`vtable.destroy`) before `dlclose`.

## Autobrane telemetry

The Linux Unified Binary Telemetry Tap v1 subscriber reads one frame per `AF_UNIX SOCK_SEQPACKET` packet. The router can use live `IXPK` frames containing `W_PK` vectors to rank mounted packs. In the other direction, `AutobraneTapPublisher` sends non-blocking `AF_UNIX SOCK_DGRAM` telemetry to MLTQ/Autobrane Studio. Both paths use zero crates.io dependencies. Run the example from the checkout with the native library on the build and runtime search paths. [Tap implementation](src/autobrane_tap.rs) · [Runnable example](examples/autobrane_tap_demo.rs)

```sh
cargo run --offline --example autobrane_tap_demo -- --self-test
cargo run --offline --example autobrane_tap_demo -- --emit-studio
```

## Two-minute CPU demo

On Linux, start with Rust, Python 3, CMake, a C++20 compiler, pkg-config, SQLite, OpenSSL, Jansson and a shared llama.cpp installation with its development headers. NVIDIA hosts also need bubblewrap for device isolation. The two-minute run assumes local weights and installed prerequisites.

```sh
git clone https://github.com/statusNone/fovea-kv.git
git clone https://github.com/statusNone/anamnesis.git
cd anamnesis
export FOVEA_MODEL_PATH=/path/to/Qwen3-0.6B-Q8_0.gguf
./scripts/demo_cpu.sh
```

Watch the same question go from `UNKNOWN` to an exact deployment code, then to its replacement after a file edit. The demo checks both answers and reports page gaze, stale-check time and present/void scores. Use `./scripts/demo_cpu.sh --download` to cache the official GGUF, or add `--interactive` as the first flag to try your own retrieval queries. The first download depends on network speed. [Demo source](examples/turnkey_demo.rs) · [Runner](scripts/demo_cpu.sh)

## Four layers

1. **Foveated attention.** With fovea-kv v2.4.0, SHARP places current evidence at Δ=0 and BOKEH moves history to a calibrated +Δ*. Gaze measures attention to each page. Ordinary chat turns reuse warm Band-1 pages across consecutive turns, re-encoding only replaced, invalidated, or newly selected pages. Supported hybrids can restore warm pages from `CKVP0002` without training.
2. **Pointer memory.** `ANMP0002` and `ANMB0001` keep source spans and postings. Pointers averaged ~1.5 kB/chunk, about 24,000–29,800× smaller than FP16 KV. Local coherency checks took <50 µs. Dynamic viewports cross chunk boundaries. Supersession keeps the latest revision SHARP and moves history to BOKEH or offstage.
3. **Multi-world search.** `PackCatalog` shares document frequencies and average document length across mounts. A 256-D `W_PK` basis projects PackCards to 256 B INT8 or 512 B FP16 centroids. A 128 KiB orthogonal map aligns two model spaces. [Architecture and formats](docs/architecture.md)
4. **Epistemic void.** SatGate scores evidence for presence and absence in one search, using lexical and dense peaks and channel disagreement. It requires zero training. [Research controls](docs/research-controls.md)

## Headline measurements

| Evaluation | Result |
| --- | --- |
| A100, `Qwen3-32B`, 30 books (`N=45`) | **Oracle vs Automatic:** Band-1 Oracle (known gold target) **39/45 (86.7%) @ 62 tok / 1,056 ms** vs Matched Band-2 Text-RAG Oracle (BM25 top-3 pool) **37/45 (82.2%) @ 968 tok / 1,599 ms**; Automatic Band-1 Dynamic Paging (shared BM25 top-3 pool) **28/45 (62.2%) @ 69 tok / 1,050 ms** vs Fixed-Page **21/45 (46.7%) @ 62 tok / 1,339 ms** (`p = 0.0391`) |
| A100, `Qwen3-32B`, `OpticalDiff` (12 twin pairs) | **11/12 (91.7%, 0% stale)** vs Dual-SHARP **7/12 (58.3%, 33.3% stale)** (`p = 0.2188`; single SHARP latest `10/12`) |
| A100, `Qwen3-32B`, `FoveaOS` 2-hop `<tool_call>` | **7/8 (87.5%)**, `8/8` hop-1 & hop-2, **0** spoiler / Band-2 leaks (`OCC-4B` `0/8` while `<tools>` stayed in Band-0) |
| 30 books, RTX 4050 exam (`N=45`) | Dory 2.0 **36/45**, Qwen3-4B **33/45**, single-shot Qwen3-4B text RAG **16/45** (Auto systems could paginate) |
| Direct-answer Band-1 pagination (80 sessions, `N=24`) | Beats Global BM25-OR on Qwen3-4B (**12/24** vs **10/24**) and Dory 2.0 (**10/24** vs **9/24**), **0** abstains |
| B200, one needle in 1M-token corpus search | Mounted prefill **52.18 ms** Glimmer, **85.33 ms** Llama (**1M is corpus search size + selected-passage reading time, not raw 1M prefill**; excludes retrieval, page encoding, and generation) |
| Latest value across 24 revision chains | **24/24** on Qwen3-4B and Dory (Qwen3-4B twin delta **19/24**) |
| Procrustes, 2,000 unseen concepts, Qwen3-4B → Dory 2.0 4B | **99.9%** top one, **100%** top five |
| Off-corpus void, 46 packs / 16,050 chunks | **0.970 AUROC**, Qwen3-4B, 64 present and 11 absent queries |

[Extended results, lab-verified frontiers, and benchmark conditions](docs/benchmarks.md)

## Pure routing atlas (`anamnesis.bank`)

`anamnesis.bank` is a `0600` SQLite WAL pure routing atlas (`application_id = "ANBK"`, `user_version = 1`) storing only DAG topology (`banks`/`edges`), content-addressed file and `.jsonl` session pointers, unit FP16 routing vectors, `ANMB0001` BM25 term blobs, and per-leaf empirical cosine geometry (`centroid`, `mu`, `sigma`, `p10`) — **0 prose, 0 KV tensors, and 0 hot-path SQL during live completions**. `include`/`exclude` edges enforce fail-closed cycle rejection on write and read with deterministic leaf deduplication. File reads use `O_NOFOLLOW` with bounded in-scope `(size, sha256)` relocation (up to 2,048 entries), and `bank place` scores candidate files or text zero-training against leaf geometry.

```sh
anamnesis bank add obsidian ~/notes --exclude-glob "*.tmp"
anamnesis bank add-session core-chat
anamnesis bank group work --include obsidian,core-chat
anamnesis bank sync
anamnesis bank tree
anamnesis bank place --text "router topology notes" --json
anamnesis bank export
anamnesis repl --bank work --session core-chat
```

All bank subcommands accept `--bank-file <path>` (`add`, `add-session`, `group`, `remove`, `sync`, `tree`, `place`, `export`). Configure `[bank]` in `config.toml` with `file = "..."` (used by bare-node selectors and persistent `ctl` ingest) and optional `default = "..."` (parsed and preserved in config, **not** auto-mounted at startup); mount explicitly with `--bank <node|file.bank[#node]>` (legacy `--pack <path>` remains supported). Persistent `anamnesis ctl ingest <path> [--bank <name>]` and `ctl index <dir> [--bank <name>]` require `--bank-file`, `[bank].file`, or an explicit `<file>.bank[#<node>]` selector — a bare-node `--bank <node>` without a configured bank file ingests into ephemeral RAM only. When persistent, SQLite stores routing pointers and geometry inputs without copying user files, while the per-request placement recommendation is computed and returned in JSON; pass `--temp` to force ephemeral RAM ingest with zero writes to `.bank`. [Atlas schema and invariants](docs/architecture.md#pure-routing-atlas-anamnesisbank)

## Open physics frontiers

Two equally SHARP near-duplicate pages can crowd out the answer. On Llama, adding a second viewport dropped rotation recall from 23/24 to 9/24. On the Qwen3-4B twin benchmark, a latest-first optical diff recovered 24/24 current values and 19/24 exact deltas. Generalization beyond known revision order remains open. Static void thresholds need calibration against retrieval depth and the actual lookup text. Even with cleaned lookup text and AUROC 1, a fixed cutoff blocked 11 of 24 present queries. [Mount and gate measurements](docs/benchmarks.md#mount-policy-on-a-local-rtx-4050-laptop-gpu) Query-blind token-level key pruning can discard the very key a later question needs, collapsing exact recall even when the page survives.

[Contributor guide](AGENTS.md) · [MIT license](LICENSE)
