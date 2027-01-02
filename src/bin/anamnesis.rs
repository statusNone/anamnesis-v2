// SPDX-License-Identifier: MIT
#[path = "cli/backend_lib.rs"]
mod backend_lib;
#[path = "cli/bank_cmd.rs"]
mod bank_cmd;
#[path = "cli/catalog.rs"]
mod catalog;
#[path = "cli/compass.rs"]
mod compass;
#[path = "cli/config.rs"]
mod config;
#[path = "cli/control.rs"]
mod control;
#[path = "cli/ctl.rs"]
mod ctl;
#[path = "cli/engine.rs"]
mod engine;
#[path = "cli/http.rs"]
mod http;
#[path = "cli/json.rs"]
mod json;
#[path = "cli/loom.rs"]
mod loom;
#[path = "cli/scratch.rs"]
mod scratch;
#[path = "cli/setup.rs"]
mod setup;
#[path = "cli/tap.rs"]
mod tap;
#[path = "cli/toml.rs"]
mod toml;
#[path = "cli/ui.rs"]
mod ui;
#[path = "cli/update.rs"]
mod update;
use anamnesis_v2::autobrane_tap::DEFAULT_TAP_DGRAM_SOCKET;
use engine::{Engine, Messages};
use std::{
    env,
    io::{self, BufRead, IsTerminal, Write},
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const HELP: &str = "anamnesis setup [--config <path>] [--rosetta] [--model <path-or-name>] [--models-dir <dir>] [--ngl <n>] [--anchors-max <n>] [--backend-lib <so>] [--no-color]  Guide configuration or calibrate Rosetta passport
anamnesis ctl [--url http://host:port] [--json] [--no-color] <command> [--] [arguments]
  status | packs | models | find <query> | ingest <path> [--bank <name>] [--temp] | index <dir> [--bank <name>] [--temp]
  mount <target> | unmount | tap on|off [socket] | python on|off | system <prompt> | model <name>
  gate [--model <m>] [--recall <mode>] [--allow <p>] [--deny <p>] [--mount <s>]
anamnesis models [--config <path>] [--no-color] [--paths]
anamnesis bank <add|add-session|group|remove|sync|tree|inspect|basins|bridges|place|export> [options]
anamnesis update [--check] [--pull] [--force] [--backend auto|cuda|cpu]
anamnesis repl|serve [--model <path-or-name>] [options]
  -m, --model <name>  GGUF path or model name (defaults to default_model)
  --paths             Print one canonical path per line (models)
  --config <path>     Read config from this TOML file
  --index <dir>       Index a source directory (repeatable)
  --pack <path>       Mount a pointer index (repeatable)
  --bank <selector>   Mount a bank node, .bank[#node], or legacy pack dir (repeatable)
  --bank-file <path>  Override anamnesis.bank file path
  --strict            Disable wide-net 1-hop bank bridge widening (tight isolation)
  --log-states        Append zero-prose numeric state telemetry (0600 JSONL)
  --rosetta           Opt in to verified cross-model Rosetta passport + JEPA v5 (default off)
  --no-jepa           Disable automatic JEPA v5 projector loading
  --no-rosetta        Disable Rosetta passport loading (overrides [retrieval].rosetta)
  --force-jepa        Enable JEPA v5 even without a verified Rosetta passport (ablation/debug)
  --force-rosetta     Load an unverified Rosetta passport (ablation/debug)
  --session <name>    Append REPL turns to ~/.local/share/anamnesis/sessions/<name>.jsonl & sync bank
  --python            Enable offline bubblewrap Python (caller-supplied tools use passthrough)
  --tap [socket]      Publish Autobrane telemetry
  --threads <n>       CPU threads (default 4)
  --ctx <n>           Context capacity (default 4096)
  --max-tokens <n>    Generated tokens per turn (default 128)
  --temp <f>          Sampling temperature (default 0)
  --top-p <f>         Nucleus probability (default 1)
  --nope              Require NoPE optical dimming
  --backend-lib <so>  Load bare-metal fovea_kv_backend_v1 plugin (local-only)
  --backend-symbol <s> Open symbol in --backend-lib (default anamnesis_backend_open_v1)
  --loops <k>         Elastic loop depth 1..=64 (requires FOVEA_KV_CAP_ELASTIC_LOOPS)
  --system <text>     Set system instruction
  --no-color          Disable terminal color
  --bind <host:port>  Listen address for serve (default 127.0.0.1:8080)
  --allow-remote-control  Enable serve controls on a non-loopback listener
  --loom              Enable stateless Loom mode (/v1/completions, gates, aliases)
  --no-loom           Disable Loom mode (overrides loom = true in config.toml)
  --direct-paging     Enable 3-hop cross-session direct-answer Band-1 pagination (chat/REPL & /v1/completions n=1)
  --no-direct-paging  Disable direct-answer pagination (overrides [pagination].enabled)
  --max-hops <n>      Override [pagination].max_hops (1..=16, default 3)
  --hybrid-lexical    Enable dense+lexical candidate union before shortlisting (default on)
  --no-hybrid-lexical Force pure model-driven candidate selection (overrides [retrieval].hybrid_lexical)
  --wsig-layer <n>    Override signature tap layer depth (default ~33% lower spine without explicit profile)
  --help, --version
CPU calibration profiles are cached. Set FOVEA_KV_PROFILE to select an explicit profile.";
const COMMANDS: &str = "◈ anamnesis · commands
  Memory     /ingest <path>   /index <dir>   /packs   /find <query>
  Focus      /mount <file-or-query>   /unmount
  Tabs       /tabs   /up   /down   /tab <index|session>   /back
  Model      /models   /model <name-or-path>   /setup
  Session    /status   /system [text]   /python [on|off]   /tap [on [socket] | off | <socket>]
  History    /save <path>   /clear   /help   /quit   /exit";
#[derive(Clone)]
struct Options {
    model: String,
    index: Vec<PathBuf>,
    profiles_dir: PathBuf,
    packs: Vec<String>,
    banks: Vec<String>,
    bank_file: Option<PathBuf>,
    session: Option<String>,
    python: bool,
    tap: Option<String>,
    threads: i32,
    ctx: u32,
    max_tokens: u32,
    temp: f32,
    top_p: f32,
    nope: bool,
    backend_lib: Option<String>,
    backend_symbol: Option<String>,
    loops: Option<u32>,
    system: String,
    no_color: bool,
    bind: String,
    allow_remote: bool,
    loom: bool,
    direct_paging: bool,
    direct_paging_cfg: anamnesis_v2::DirectPagingConfig,
    hybrid_lexical: bool,
    wsig_layer: Option<u32>,
    wsig_layer_pinned: bool,
    bank_strict: bool,
    log_states: bool,
    telemetry_path: Option<PathBuf>,
    no_jepa: bool,
    rosetta: bool,
    no_rosetta: bool,
    force_jepa: bool,
    force_rosetta: bool,
}
pub(crate) fn resolve_model_for_backend(
    config: &config::Config,
    cli: Option<&str>,
    has_backend_lib: bool,
) -> Result<String> {
    if !has_backend_lib {
        return config
            .resolve(cli)
            .and_then(|p| {
                p.into_os_string()
                    .into_string()
                    .map_err(|_| "model path requires UTF-8".into())
            });
    }
    if let Ok(p) = config.resolve(cli) {
        return p
            .into_os_string()
            .into_string()
            .map_err(|_| "model path requires UTF-8".into());
    }
    let raw = cli
        .or(config.default_model.as_deref())
        .ok_or_else(|| {
            format!(
                "pass --model <path-or-name> or set default_model in {}",
                ui::safe(&config.path.to_string_lossy())
            )
        })?;
    if raw.trim().is_empty() || raw.chars().any(char::is_control) {
        return Err("invalid model path".into());
    }
    if raw.starts_with('~') {
        let expanded = config::expand(raw)?;
        if let Ok(canon) = std::fs::canonicalize(&expanded) {
            return canon
                .into_os_string()
                .into_string()
                .map_err(|_| "model path requires UTF-8".into());
        }
        return expanded
            .into_os_string()
            .into_string()
            .map_err(|_| "model path requires UTF-8".into());
    }
    if let Ok(canon) = std::fs::canonicalize(raw) {
        return canon
            .into_os_string()
            .into_string()
            .map_err(|_| "model path requires UTF-8".into());
    }
    Ok(raw.to_owned())
}
fn run() -> Result<()> {
    let mut args = env::args().skip(1).peekable();
    let cmd = args.next().unwrap_or_else(|| "--help".into());
    match cmd.as_str() {
        "--help" | "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        "--version" | "-V" => {
            let sha = env!("ANAMNESIS_BUILD_SHA");
            let version = env!("CARGO_PKG_VERSION");
            if sha.is_empty() {
                println!("anamnesis {version}");
            } else {
                println!("anamnesis {version} ({sha})");
            }
            return Ok(());
        }
        "ctl" => return ctl::run(args),
        "bank" => return bank_cmd::run(args),
        "update" => return update::run(args),
        "repl" | "serve" | "models" | "setup" => {}
        _ => return Err(format!("unknown subcommand {cmd} (see --help)").into()),
    }
    let mut config_path = None;
    let mut paths = false;
    let mut model = None;
    let mut loom_override = None;
    let mut direct_paging_override = None;
    let mut max_hops_override = None;
    let mut hybrid_lexical_override = None;
    let mut wsig_layer_override = None;
    let mut bank_strict_override = None;
    let mut log_states_override = None;
    let mut no_jepa = false;
    let mut rosetta_override: Option<bool> = None;
    let mut no_rosetta = false;
    let mut force_jepa = false;
    let mut force_rosetta = false;
    let mut setup_rosetta = false;
    let mut setup_ngl: Option<i32> = None;
    let mut setup_models_dir: Option<PathBuf> = None;
    let mut setup_anchors_max: Option<usize> = None;
    let mut backend_lib_override = None;
    let mut backend_symbol_override = None;
    let mut loops_override = None;
    let mut bank_file_override = None;
    let mut o = Options {
        model: String::new(),
        index: Vec::new(),
        profiles_dir: PathBuf::new(),
        packs: Vec::new(),
        banks: Vec::new(),
        bank_file: None,
        session: None,
        python: false,
        tap: None,
        threads: 4,
        ctx: 4096,
        max_tokens: 128,
        temp: 0.,
        top_p: 1.,
        nope: false,
        backend_lib: None,
        backend_symbol: None,
        loops: None,
        system: "Answer from the current record when available.".into(),
        no_color: false,
        allow_remote: false,
        bind: "127.0.0.1:8080".into(),
        loom: false,
        direct_paging: false,
        direct_paging_cfg: anamnesis_v2::DirectPagingConfig::default(),
        hybrid_lexical: true,
        wsig_layer: None,
        wsig_layer_pinned: false,
        bank_strict: false,
        log_states: false,
        telemetry_path: None,
        no_jepa: false,
        rosetta: false,
        no_rosetta: false,
        force_jepa: false,
        force_rosetta: false,
    };
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--config" => config_path = Some(value()?),
            "--no-color" => o.no_color = true,
            "--rosetta" if cmd == "setup" => setup_rosetta = true,
            "--ngl" if cmd == "setup" => setup_ngl = Some(parse_ngl_value(&value()?)?),
            "--models-dir" if cmd == "setup" => setup_models_dir = Some(config::expand(&value()?)?),
            "--anchors-max" if cmd == "setup" => setup_anchors_max = Some(value()?.parse::<usize>()?),
            "--model" | "-m" if cmd == "setup" => model = Some(value()?),
            "--backend-lib" if cmd == "setup" => backend_lib_override = Some(value()?),
            "--backend-symbol" if cmd == "setup" => backend_symbol_override = Some(value()?),
            "--threads" if cmd == "setup" => o.threads = value()?.parse()?,
            "--wsig-layer" if cmd == "setup" => wsig_layer_override = Some(value()?.parse::<u32>()?),
            _ if cmd == "setup" => return Err(format!("unknown setup option {arg}").into()),
            "--paths" if cmd == "models" => paths = true,
            _ if cmd == "models" => return Err(format!("unknown models option {arg}").into()),
            "--model" | "-m" => model = Some(value()?),
            "--index" => o.index.push(value()?.into()),
            "--pack" => o.packs.push(value()?),
            "--bank" => o.banks.push(value()?),
            "--bank-file" => bank_file_override = Some(config::expand(&value()?)?),
            "--session" if cmd == "repl" => {
                let name = value()?;
                anamnesis_v2::validate_bank_id(&name)?;
                o.session = Some(name);
            }
            "--threads" => o.threads = value()?.parse()?,
            "--ctx" => o.ctx = value()?.parse()?,
            "--max-tokens" => o.max_tokens = value()?.parse()?,
            "--temp" => o.temp = value()?.parse()?,
            "--top-p" => o.top_p = value()?.parse()?,
            "--system" => o.system = value()?,
            "--allow-remote-control" if cmd == "serve" => o.allow_remote = true,
            "--loom" if cmd == "serve" => loom_override = Some(true),
            "--no-loom" if cmd == "serve" => loom_override = Some(false),
            "--direct-paging" => direct_paging_override = Some(true),
            "--no-direct-paging" => direct_paging_override = Some(false),
            "--max-hops" => max_hops_override = Some(value()?.parse::<usize>()?),
            "--hybrid-lexical" => hybrid_lexical_override = Some(true),
            "--no-hybrid-lexical" => hybrid_lexical_override = Some(false),
            "--wsig-layer" => wsig_layer_override = Some(value()?.parse::<u32>()?),
            "--strict" => bank_strict_override = Some(true),
            "--log-states" => log_states_override = Some(true),
            "--no-jepa" => no_jepa = true,
            "--rosetta" => apply_rosetta_flag(true, &mut rosetta_override, &mut no_rosetta),
            "--no-rosetta" => apply_rosetta_flag(false, &mut rosetta_override, &mut no_rosetta),
            "--force-jepa" => force_jepa = true,
            "--force-rosetta" => force_rosetta = true,
            "--bind" if cmd == "serve" => o.bind = value()?,
            "--python" => o.python = true,
            "--nope" => o.nope = true,
            "--backend-lib" => backend_lib_override = Some(value()?),
            "--backend-symbol" => backend_symbol_override = Some(value()?),
            "--loops" => loops_override = Some(value()?.parse::<u32>()?),
            "--tap" => {
                o.tap = Some(
                    args.next_if(|s| !s.starts_with('-'))
                        .unwrap_or_else(|| DEFAULT_TAP_DGRAM_SOCKET.into()),
                )
            }
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if cmd == "setup" {
        let cfg = config::Config::load_for(config_path.as_deref(), false)?;
        if setup_rosetta {
            let blib = backend_lib_override.or_else(|| cfg.backend_lib.clone());
            let bsym = backend_symbol_override.or_else(|| cfg.backend_symbol.clone());
            if let Some(lib) = blib.as_deref() {
                backend_lib::validate_lib_path_syntax(lib)?;
            }
            if let Some(sym) = bsym.as_deref() {
                backend_lib::validate_symbol(sym)?;
            }
            let model_str = resolve_model_for_backend(&cfg, model.as_deref(), blib.is_some())?;
            let models_dir = match setup_models_dir {
                Some(d) => d,
                None => anamnesis_v2::default_models_dir()?,
            };
            let setup_opts = build_setup_options(
                o.threads,
                setup_ngl,
                wsig_layer_override,
                cfg.wsig_layer_pinned || wsig_layer_override.is_some(),
                setup_anchors_max,
            );
            let (out_path, r) = setup::calibrate_rosetta(
                Path::new(&model_str),
                blib.as_deref(),
                bsym.as_deref(),
                &models_dir,
                Some(&cfg.profiles_dir),
                &setup_opts,
            )?;
            println!(
                "✓ calibrated Rosetta passport {} (n_fit={}, n_val={}, lambda={}, eff_rank={}, span={:.3}, top1={:.3}, margin={:.3}, mean_cos={:.4}, verified={})",
                ui::path(&out_path),
                r.n_fit,
                r.n_val,
                r.lambda,
                r.effective_rank,
                r.val_span_energy,
                r.val_top1,
                r.val_margin,
                r.val_mean_cos,
                r.verified,
            );
            if !r.verified {
                eprintln!(
                    "[rosetta] warning: passport failed held-out verification gate; runtime will auto-disable ANMX and JEPA v5 (use --force-rosetta/--force-jepa only for ablations)"
                );
            }
            return Ok(());
        }
        setup::walk(cfg, &mut io::stdin().lock().lines(), o.no_color)?;
        return Ok(());
    }
    let mut config = config::Config::load(config_path.as_deref())?;
    if cmd == "models" {
        let color = ui::color(o.no_color);
        return config.list(paths, color);
    }
    o.backend_lib = backend_lib_override.or_else(|| config.backend_lib.clone());
    o.bank_file = bank_file_override.or_else(|| config.bank_file.clone());
    o.backend_symbol = backend_symbol_override.or_else(|| config.backend_symbol.clone());
    o.loops = loops_override.or(config.backend_loops);
    if let Some(lib) = o.backend_lib.as_deref() {
        backend_lib::validate_lib_path_syntax(lib)?;
    }
    if let Some(sym) = o.backend_symbol.as_deref() {
        backend_lib::validate_symbol(sym)?;
    }
    if let Some(k) = o.loops {
        backend_lib::validate_loops(k)?;
    }
    o.model = resolve_model_for_backend(&config, model.as_deref(), o.backend_lib.is_some())?;
    o.profiles_dir = config.profiles_dir.clone();
    o.loom = cmd == "serve" && loom_override.unwrap_or(config.loom);
    o.direct_paging = direct_paging_override.unwrap_or(config.pagination_enabled);
    o.direct_paging_cfg = config.pagination;
    o.hybrid_lexical = hybrid_lexical_override.unwrap_or(config.hybrid_lexical);
    o.wsig_layer = wsig_layer_override;
    o.wsig_layer_pinned = config.wsig_layer_pinned || wsig_layer_override.is_some();
    o.bank_strict = bank_strict_override.unwrap_or(config.bank_strict);
    o.log_states = log_states_override.unwrap_or(config.log_states);
    o.telemetry_path = config.telemetry_path.clone();
    o.no_jepa = no_jepa;
    o.rosetta = rosetta_override.unwrap_or(config.rosetta);
    o.no_rosetta = no_rosetta;
    o.force_jepa = force_jepa;
    o.force_rosetta = force_rosetta;
    if let Some(hops) = max_hops_override {
        o.direct_paging_cfg.max_hops = hops;
    }
    o.direct_paging_cfg.validate()?;
    if o.index.is_empty() {
        o.index = config.default_index_dirs.clone();
    }
    if o.threads <= 0
        || !(512..=1_048_576).contains(&o.ctx)
        || o.max_tokens == 0
        || o.max_tokens > o.ctx
        || !o.temp.is_finite()
        || o.temp < 0.
        || !(o.top_p > 0. && o.top_p <= 1.)
    {
        return Err("invalid generation or context options".into());
    }
    if o.python {
        scratch::python("pass")?;
    }
    let mut engine = Engine::open(o)?;
    if cmd == "serve" {
        http::serve(&mut engine, &config)
    } else {
        repl(&mut engine, &mut config)
    }
}
fn tap_args(arg: &str) -> Result<Vec<String>> {
    match arg.split_once(char::is_whitespace) {
        Some(("on", path)) if !path.trim().is_empty() => Ok(vec!["on".into(), path.trim().into()]),
        Some(_) => Err("usage: /tap [on [socket] | off | <socket>]".into()),
        None if matches!(arg, "on" | "off") => Ok(vec![arg.into()]),
        None => Ok(vec!["on".into(), arg.into()]),
    }
}
fn repl(e: &mut Engine, config: &mut config::Config) -> Result<()> {
    let mut history = Messages::new();
    let mut conversation_start = 0;
    let session_sink = if let Some(sess_name) = e.opts.session.clone() {
        let bank_path = match e.opts.bank_file.as_deref() {
            Some(p) => p.to_path_buf(),
            None => anamnesis_v2::default_bank_path()?,
        };
        let bank = anamnesis_v2::Bank::open_or_create(&bank_path)?;
        // Reuse an existing session leaf's configured log path instead of rebinding it to default (M12).
        let log_path = match bank.get_node(&sess_name)? {
            Some(existing) if existing.kind == anamnesis_v2::BankKind::Session => {
                match existing.root_path {
                    Some(p) => p,
                    None => anamnesis_v2::default_sessions_dir()?.join(format!("{sess_name}.jsonl")),
                }
            }
            _ => anamnesis_v2::default_sessions_dir()?.join(format!("{sess_name}.jsonl")),
        };
        bank.add_session_leaf(&sess_name, &log_path)?;
        Some((bank, sess_name))
    } else {
        None
    };
    let tty = io::stdin().is_terminal();
    let color = ui::color(e.opts.no_color);
    let stderr_color = ui::terminal_color(e.opts.no_color, io::stderr().is_terminal());
    if tty && io::stdout().is_terminal() {
        let stem = Path::new(&e.opts.model)
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let name = ui::accent("◈ anamnesis", color);
        let version = env!("CARGO_PKG_VERSION");
        let build = env!("ANAMNESIS_BUILD_SHA");
        let model = ui::safe(&stem);
        if build.is_empty() {
            println!("{name} {version} · {model}");
        } else {
            println!("{name} {version} ({build}) · {model}");
        }
        let caps = backend_lib::caps_labels(e.kv.backend_caps());
        let caps_text = if caps.is_empty() {
            "none".to_owned()
        } else {
            caps.join(", ")
        };
        let lib_note = e
            .backend_lib_display()
            .map(|p| format!(" ({})", ui::path(Path::new(p))))
            .unwrap_or_default();
        println!(
            "  backend {} [{caps_text}]{lib_note}",
            ui::safe(&e.kv.backend_name())
        );
        println!(
            "  band-1 ready · {} docs ({} packs) · ctx {} · python {} · tap {}",
            e.lib.count(),
            e.lib.catalog.mounted_packs().count(),
            e.opts.ctx,
            if e.opts.python { "on" } else { "off" },
            if e.tap.is_some() { "on" } else { "off" }
        );
        println!("  /help commands · /setup configure · /quit exit");
    }
    let mut lines = io::stdin().lock().lines();
    loop {
        if tty {
            eprint!("> ");
            io::stderr().flush()?;
        }
        let Some(line) = lines.next().transpose()? else {
            break;
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (cmd, arg) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let arg = arg.trim();
        let action = (|| -> Result<()> {
            match cmd {
                "/help" => println!("{COMMANDS}"),
                "/setup" => {
                    let config_path = config.path.to_str().ok_or("config path needs UTF-8")?;
                    let current = config::Config::load_for(Some(config_path), false)?;
                    if let Some(c) = setup::walk(current, &mut lines, e.opts.no_color)? {
                        *config = c;
                    }
                }
                "/models" => config.list(false, color)?,
                "/save" => {
                    let path = config::expand(arg)?;
                    let mut data = String::new();
                    for (role, msg) in &history {
                        let name = if role == "user" { "User" } else { "Assistant" };
                        data.push_str(&format!("## {name}\n\n{msg}\n\n"));
                    }
                    setup::atomic_write(&path, &data)?;
                    println!("✓ saved {}", ui::path(&path));
                }
                "/clear" => {
                    e.kv.stream_reset()?;
                    e.clear_pool()?;
                    e.lib.pin = None;
                    e.clear_tabs();
                    history.clear();
                    conversation_start = 0;
                    println!("cleared /clear");
                }
                "/tabs" => {
                    let tabs = e.tabs.tabs();
                    if tabs.is_empty() {
                        println!("○ no open tabs");
                    } else {
                        let active_id = e.tabs.active().map(|t| t.session_id.as_str());
                        for (idx, t) in tabs.iter().enumerate() {
                            let mark = if active_id == Some(t.session_id.as_str()) {
                                "●"
                            } else {
                                "○"
                            };
                            let span = t
                                .line_span
                                .map(|s| s.format_label())
                                .unwrap_or_else(|| {
                                    format!("bytes {}-{} of {}", t.byte_start, t.byte_end, t.doc_len)
                                });
                            let name = t.label.as_deref().unwrap_or(&t.session_id);
                            println!(
                                "  {mark} [{}] {}  ·  {}  ·  [{}..{}/{}]",
                                idx + 1,
                                ui::safe(name),
                                span,
                                t.byte_start,
                                t.byte_end,
                                t.doc_len
                            );
                        }
                    }
                }
                "/up" | "/down" => {
                    let dir = if cmd == "/up" { -1 } else { 1 };
                    let step = if arg.is_empty() {
                        None
                    } else {
                        let parsed = arg.parse::<usize>()?;
                        if parsed == 0 {
                            return Err("step must be > 0".into());
                        }
                        Some(parsed)
                    };
                    match e.pan_active_tab(dir, step)? {
                        Some(t) => {
                            let span = t
                                .line_span
                                .map(|s| s.format_label())
                                .unwrap_or_else(|| {
                                    format!("bytes {}-{} of {}", t.byte_start, t.byte_end, t.doc_len)
                                });
                            let name = t.label.as_deref().unwrap_or(&t.session_id);
                            println!(
                                "● SHARP {}  ·  {}  ·  [{}..{}/{}]",
                                ui::safe(name),
                                span,
                                t.byte_start,
                                t.byte_end,
                                t.doc_len
                            );
                        }
                        None if e.tabs.active().is_none() => println!("○ no active tab"),
                        None if cmd == "/up" => println!("○ already at top of document"),
                        None => println!("○ already at end of document"),
                    }
                }
                "/tab" => {
                    let t = e.focus_tab_by_selector(arg)?;
                    let span = t
                        .line_span
                        .map(|s| s.format_label())
                        .unwrap_or_else(|| {
                            format!("bytes {}-{} of {}", t.byte_start, t.byte_end, t.doc_len)
                        });
                    let name = t.label.as_deref().unwrap_or(&t.session_id);
                    println!(
                        "● SHARP {}  ·  {}  ·  [{}..{}/{}]",
                        ui::safe(name),
                        span,
                        t.byte_start,
                        t.byte_end,
                        t.doc_len
                    );
                }
                "/back" => match e.back_to_previous_tab()? {
                    Some(t) => {
                        let span = t
                            .line_span
                            .map(|s| s.format_label())
                            .unwrap_or_else(|| {
                                format!("bytes {}-{} of {}", t.byte_start, t.byte_end, t.doc_len)
                            });
                        let name = t.label.as_deref().unwrap_or(&t.session_id);
                        println!(
                            "● SHARP {}  ·  {}  ·  [{}..{}/{}]",
                            ui::safe(name),
                            span,
                            t.byte_start,
                            t.byte_end,
                            t.doc_len
                        );
                    }
                    None => println!("○ no previous tab in history"),
                },
                "/system" if arg.is_empty() => println!("{}", ui::safe(&e.opts.system)),
                "/python" if arg.is_empty() => println!("python={}", e.opts.python),
                "/tap" if arg.is_empty() => println!("tap={}", e.tap.is_some()),
                _ if cmd.strip_prefix('/').and_then(control::method).is_some() => {
                    let name = &cmd[1..];
                    let args = if name == "tap" {
                        tap_args(arg)?
                    } else if arg.is_empty() {
                        vec![]
                    } else {
                        vec![arg.into()]
                    };
                    let value = control::execute(e, config, name, &ctl::payload(name, &args)?)?;
                    if name == "model" {
                        conversation_start = history.len();
                    }
                    ui::display(name, &value, color);
                }
                "/quit" | "/exit" => {}
                _ if cmd.starts_with('/') => return Err("unknown slash command (see /help)".into()),
                _ => {
                    history.push(("user".into(), line.into()));
                    let response = e.turn(
                        &history[conversation_start..],
                        None,
                        e.opts.max_tokens,
                        |s| {
                            let mut stdout = io::stdout().lock();
                            stdout.write_all(s.as_bytes())?;
                            stdout.flush()?;
                            Ok(())
                        },
                    );
                    let a = match response {
                        Ok(a) => a,
                        Err(err) => {
                            history.pop();
                            return Err(err);
                        }
                    };
                    println!();
                    let assistant_clean = scratch::strip_think(&a.text);
                    history.push(("assistant".into(), assistant_clean.clone()));
                    if let Some((bank, sess_name)) = &session_sink {
                        let ts = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs() as i64)
                            .unwrap_or(0);
                        if let Err(err) = bank.append_session_turn(sess_name, "user", line, ts) {
                            eprintln!("warning: session log user turn failed: {}", ui::safe(&err.to_string()));
                        }
                        if let Err(err) =
                            bank.append_session_turn(sess_name, "assistant", &assistant_clean, ts)
                        {
                            eprintln!(
                                "warning: session log assistant turn failed: {}",
                                ui::safe(&err.to_string())
                            );
                        }
                    }
                    let focus = if let Some(p) = &a.paging {
                        if p.abstained {
                            "○ abstained (0 hops)".to_owned()
                        } else if !p.answered {
                            format!(
                                "○ refused ({} hop{})",
                                p.hops.len(),
                                if p.hops.len() == 1 { "" } else { "s" }
                            )
                        } else {
                            a.mount
                                .pages
                                .iter()
                                .map(|page| {
                                    let (doc, mode) = page.rsplit_once('@').unwrap_or((page, "SHARP"));
                                    format!("● {mode} {}", ui::safe(doc))
                                })
                                .collect::<Vec<_>>()
                                .join("  ")
                        }
                    } else if a.mount.skipped {
                        "○ closed-book".to_owned()
                    } else {
                        a.mount
                            .pages
                            .iter()
                            .map(|page| {
                                let (doc, mode) = page.rsplit_once('@').unwrap_or((page, "SHARP"));
                                format!(
                                    "{} {mode} {}",
                                    if mode == "SHARP" { "●" } else { "◐" },
                                    ui::safe(doc)
                                )
                            })
                            .collect::<Vec<_>>()
                            .join("  ")
                    };
                    let hop_note = a
                        .paging
                        .as_ref()
                        .map(|p| format!("  ·  hops {}/{}", p.hops.len(), p.max_hops))
                        .unwrap_or_default();
                    let warm_note = if a.mount.reused > 0 {
                        format!("  ·  warm={}", a.mount.reused)
                    } else {
                        String::new()
                    };
                    let refresh_note = if !a.mount.refreshed.is_empty() {
                        format!(
                            "  ·  refreshed={}",
                            a.mount
                                .refreshed
                                .iter()
                                .map(|s| ui::safe(s))
                                .collect::<Vec<_>>()
                                .join(",")
                        )
                    } else {
                        String::new()
                    };
                    let bar = format!(
                        "[band1] {focus}{hop_note}{warm_note}{refresh_note}  ·  {} µs  ·  void {:.3}  ·  {:.1} tok/s  ·  saved={}t",
                        a.mount.us, a.mount.void, a.speed, a.mount.saved
                    );
                    if stderr_color {
                        eprintln!("\x1b[36m{bar}\x1b[0m");
                    } else {
                        eprintln!("{bar}");
                    }
                    if let Some(t) = &e.tap {
                        eprintln!("[tap] sent={} dropped={}", t.sent, t.dropped);
                    }
                }
            }
            Ok(())
        })();
        if let Err(err) = action {
            eprintln!("error: {}", ui::safe(&err.to_string()));
        }
        if matches!(cmd, "/quit" | "/exit") {
            break;
        }
    }
    Ok(())
}
fn apply_rosetta_flag(enable: bool, rosetta_override: &mut Option<bool>, no_rosetta: &mut bool) {
    *rosetta_override = Some(enable);
    *no_rosetta = !enable;
}

fn parse_ngl_value(raw: &str) -> Result<i32> {
    let n = raw.parse::<i32>().map_err(|_| format!("invalid --ngl value {raw:?}"))?;
    if n < -1 {
        return Err(format!("--ngl must be >= -1, got {n}").into());
    }
    Ok(n)
}

fn build_setup_options(
    threads: i32,
    ngl_override: Option<i32>,
    wsig_layer: Option<u32>,
    wsig_layer_pinned: bool,
    anchors_max: Option<usize>,
) -> setup::SetupOptions {
    setup::SetupOptions {
        threads,
        ngl: ngl_override.unwrap_or_else(setup::default_ngl),
        wsig_layer,
        wsig_layer_pinned,
        anchors_max,
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("anamnesis: {}", ui::safe(&e.to_string()));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tap_arguments() -> Result<()> {
        assert_eq!(tap_args("on")?, ["on"]);
        assert_eq!(tap_args("off")?, ["off"]);
        assert_eq!(tap_args("on\t  /tmp/a b")?, ["on", "/tmp/a b"]);
        assert_eq!(tap_args("~/tap.sock")?, ["on", "~/tap.sock"]);
        for invalid in ["off ~/tap.sock", "a b"] {
            assert!(tap_args(invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn setup_ngl_parsing_and_plumbing() -> Result<()> {
        let parse_cli = |extra: &[&str]| -> Result<setup::SetupOptions> {
            let mut it = extra.iter().map(|s| (*s).to_owned());
            let mut ngl = None;
            let mut threads = 4i32;
            let mut rosetta = false;
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--rosetta" => rosetta = true,
                    "--ngl" => {
                        let v = it.next().ok_or("missing value for --ngl")?;
                        ngl = Some(parse_ngl_value(&v)?);
                    }
                    "--threads" => {
                        let v = it.next().ok_or("missing value for --threads")?;
                        threads = v.parse()?;
                    }
                    _ => return Err(format!("unexpected {arg}").into()),
                }
            }
            assert!(rosetta);
            Ok(build_setup_options(threads, ngl, None, false, None))
        };
        assert_eq!(parse_cli(&["--rosetta", "--ngl", "0"])?.ngl, 0);
        assert_eq!(parse_cli(&["--rosetta", "--ngl", "99"])?.ngl, 99);
        assert_eq!(parse_cli(&["--rosetta", "--ngl", "-1"])?.ngl, -1);
        assert!(parse_cli(&["--rosetta", "--ngl", "-2"]).is_err());
        assert_eq!(parse_cli(&["--rosetta"])?.ngl, setup::default_ngl());
        Ok(())
    }

    #[test]
    fn rosetta_flags_follow_last_flag_wins() {
        let (mut ov, mut no_r) = (None, false);
        apply_rosetta_flag(false, &mut ov, &mut no_r);
        apply_rosetta_flag(true, &mut ov, &mut no_r);
        assert_eq!((ov, no_r), (Some(true), false));
    }
}
