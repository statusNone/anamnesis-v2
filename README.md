<p align="center">
  <img src="docs/social-preview.png" alt="anamnesis — Content-Addressed KV Pointer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/statusNone/anamnesis/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/release-v1.11.0-F59E0B?style=flat-square&labelColor=0F172A" alt="Release v1.11.0"></a>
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

To enable Item `#368`/`#369`'s cross-session (`S1 -> S2 -> S3`) direct-answer Band-1 pagination in `repl` or `serve`, add `[pagination]` to `config.toml` (defaults to `enabled = false` for backwards compatibility) or pass `--direct-paging` (override with `--no-direct-paging` or `--max-hops <n>`):

```toml
[pagination]
enabled = true
max_hops = 3
header_style = "calm_closeness" # or "plain"
min_z = 0.0
```

Each turn deduplicates ranked candidates by session/document ID (keeping each session's top Chunkless Dynamic Viewport; `StateDbTurn` includes `turn_id`), computes corpus-relative `z-scores` against the active (gate-filtered) bank (falling back to BM25/KeyA2 on projector mismatch, zero-padding sparse multi-pack lexical banks, and delegating single-document banks to standard lexical/void gating), skips any candidate with `!z.is_finite() || z <= min_z` (`abstained = true`, `0` mounts when none pass; exhausted all-refused hops report `answered = false, abstained = false`), mounts Hop `1` fresh and Hops `2..max_hops` as clean Band-1 swaps framed directly with calm lowercase spatial headers `[excerpt {k}/{total} | {date} | lines {a}-{b} of {n} | match: strong|moderate|tentative (...)]` (using `line {a} of {n}` for single-line spans, omitting ` | {date}` or line span when absent, zero `[ANAMNESIS_PAGE` wrapper), conditions Band-0 once with `"If the mounted excerpt does not contain the answer, reply strictly UNKNOWN."` (newline-terminated on raw `/v1/completions`), and stops on the first non-refusal answer. Winning hops and `/mount` pins record bookmarks in `ViewportTabSet` (exposed in `/v1/anamnesis/status` as `active_tab`, `tab_count`, and `tabs`, and navigated in the REPL with `/tabs`, `/up`, `/down`, `/tab`, and `/back`). Works in `repl`, `POST /v1/chat/completions`, and single-choice Loom `POST /v1/completions` (`n == 1`; `n > 1` falls back cleanly to single-shot `mount_gated`). Cumulative `usage` reports tokens across all executed hops.

## Server and control client

Run `anamnesis serve` and point an OpenAI-compatible chat client at `http://127.0.0.1:8080/v1`. Use `GET /health` for readiness and `GET /v1/models` for the loaded model. `POST /v1/chat/completions` returns JSON or streams SSE with `"stream": true`. With caller-supplied tools, recognized `<tool_call>` output is returned as OpenAI-style `tool_calls` for the client to execute.

With the server running from the checkout, use the zero-dependency client from a second shell, for example `anamnesis ctl ingest README.md` followed by `anamnesis ctl --json status`. The Option A REST controls share the prefix `/v1/anamnesis/`. Use GET for `status`, `packs` and `models`. Use POST for `ingest`, `index`, `find`, `mount`, `unmount`, `model`, `system`, `python`, `tap` and (when Loom is enabled) `gate`. Send nonempty POST bodies as JSON. Control routes require a loopback listener and loopback Host by default to guard against DNS rebinding. A non-loopback bind returns 403 on control routes unless started with `--allow-remote-control`. Requests carrying an Origin header or a Sec-Fetch-Site value other than `none` are rejected to guard against CSRF.

### Opt-in Loom mode

Loom mode defaults to `loom = false`, keeping v1.11.0 behavior unchanged unless you explicitly opt in with `anamnesis serve --loom` or `loom = true` in `config.toml` (override with `--no-loom`). In Loom mode:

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

## Pure routing atlas (`anamnesis.bank`)

`anamnesis.bank` is a `0600` SQLite WAL routing atlas (`application_id = "ANBK"`) that stores only DAG structure, content-addressed file/session pointers, unit FP16 routing vectors, `ANMB0001` BM25 term blobs, and per-leaf empirical cosine geometry — never raw documents, transcripts, or KV tensors.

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

Configure defaults in `config.toml` under `[bank]` (`file = "..."`, `default = "..."`), or mount any node directly with `--bank <file.bank>#<node>` (while `--pack <path>` remains supported). When a bank is active, `anamnesis ctl ingest <path> [--bank <name>]` persists routing pointers and placement metadata into `.bank` without copying user files; pass `--temp` to mount strictly in ephemeral RAM with zero writes to `.bank`.

## Open physics frontiers

Two equally SHARP near-duplicate pages can crowd out the answer. On Llama, adding a second viewport dropped rotation recall from 23/24 to 9/24. On the Qwen3-4B twin benchmark, a latest-first optical diff recovered 24/24 current values and 19/24 exact deltas. Generalization beyond known revision order remains open. Static void thresholds need calibration against retrieval depth and the actual lookup text. Even with cleaned lookup text and AUROC 1, a fixed cutoff blocked 11 of 24 present queries. [Mount and gate measurements](docs/benchmarks.md#mount-policy-on-a-local-rtx-4050-laptop-gpu) Query-blind token-level key pruning can discard the very key a later question needs, collapsing exact recall even when the page survives.

[Contributor guide](AGENTS.md) · [MIT license](LICENSE)
