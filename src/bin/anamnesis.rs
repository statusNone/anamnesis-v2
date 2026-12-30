// SPDX-License-Identifier: MIT
#[path = "cli/catalog.rs"]
mod catalog;
#[path = "cli/config.rs"]
mod config;
#[path = "cli/engine.rs"]
mod engine;
#[path = "cli/http.rs"]
mod http;
#[path = "cli/json.rs"]
mod json;
#[path = "cli/scratch.rs"]
mod scratch;
#[path = "cli/tap.rs"]
mod tap;
#[path = "cli/toml.rs"]
mod toml;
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
const HELP: &str = "anamnesis models [--config <path>] [--no-color] [--paths]
anamnesis update [--check] [--pull] [--force] [--backend auto|cuda|cpu]
anamnesis repl|serve [--model <path-or-name>] [options]
  -m, --model <name>  GGUF path or model name (defaults to default_model)
  --paths             Print one canonical path per line (models)
  --config <path>     Read config from this TOML file
  --index <dir>       Index a source directory (repeatable)
  --pack <path>       Mount a pointer index (repeatable)
  --python            Enable offline bubblewrap Python (caller-supplied tools use passthrough)
  --tap [socket]      Publish Autobrane telemetry
  --threads <n>       CPU threads (default 4)
  --ctx <n>           Context capacity (default 4096)
  --max-tokens <n>    Generated tokens per turn (default 128)
  --temp <f>          Sampling temperature (default 0)
  --top-p <f>         Nucleus probability (default 1)
  --nope              Require NoPE optical dimming
  --system <text>     Set system instruction
  --no-color          Disable terminal color
  --bind <host:port>  Listen address for serve (default 127.0.0.1:8080)
  --help, --version
CPU calibration profiles are cached. Set FOVEA_KV_PROFILE to select an explicit profile.";
const COMMANDS:&str="/help  /index <dir>  /packs  /mount <file-or-query>  /unmount  /clear  /tap [on|off|path]  /quit  /exit";
struct Options {
    model: String,
    index: Vec<PathBuf>,
    profiles_dir: PathBuf,
    packs: Vec<String>,
    python: bool,
    tap: Option<String>,
    threads: i32,
    ctx: u32,
    max_tokens: u32,
    temp: f32,
    top_p: f32,
    nope: bool,
    system: String,
    no_color: bool,
    bind: String,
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
        "update" => return update::run(args),
        "repl" | "serve" | "models" => {}
        _ => return Err(format!("unknown subcommand {cmd} (see --help)").into()),
    }
    let mut config_path = None;
    let mut paths = false;
    let mut model = None;
    let mut o = Options {
        model: String::new(),
        index: Vec::new(),
        profiles_dir: PathBuf::new(),
        packs: Vec::new(),
        python: false,
        tap: None,
        threads: 4,
        ctx: 4096,
        max_tokens: 128,
        temp: 0.,
        top_p: 1.,
        nope: false,
        system: "Answer from the current record when available.".into(),
        no_color: false,
        bind: "127.0.0.1:8080".into(),
    };
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--config" => config_path = Some(value()?),
            "--no-color" => o.no_color = true,
            "--paths" if cmd == "models" => paths = true,
            _ if cmd == "models" => return Err(format!("unknown models option {arg}").into()),
            "--model" | "-m" => model = Some(value()?),
            "--index" => o.index.push(value()?.into()),
            "--pack" => o.packs.push(value()?),
            "--threads" => o.threads = value()?.parse()?,
            "--ctx" => o.ctx = value()?.parse()?,
            "--max-tokens" => o.max_tokens = value()?.parse()?,
            "--temp" => o.temp = value()?.parse()?,
            "--top-p" => o.top_p = value()?.parse()?,
            "--system" => o.system = value()?,
            "--bind" if cmd == "serve" => o.bind = value()?,
            "--python" => o.python = true,
            "--nope" => o.nope = true,
            "--tap" => {
                o.tap = Some(
                    args.next_if(|s| !s.starts_with('-'))
                        .unwrap_or_else(|| DEFAULT_TAP_DGRAM_SOCKET.into()),
                )
            }
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    let config = config::Config::load(config_path.as_deref())?;
    if cmd == "models" {
        let color = io::stdout().is_terminal()
            && !o.no_color
            && env::var_os("NO_COLOR").is_none_or(|value| value.is_empty());
        return config.list(paths, color);
    }
    o.model = config
        .resolve(model.as_deref())?
        .into_os_string()
        .into_string()
        .map_err(|_| "model path requires UTF-8")?;
    o.profiles_dir = config.profiles_dir;
    if o.index.is_empty() {
        o.index = config.default_index_dirs;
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
        http::serve(&mut engine)
    } else {
        repl(&mut engine)
    }
}
fn repl(e: &mut Engine) -> Result<()> {
    let mut history = Messages::new();
    let tty = io::stdin().is_terminal();
    let color = !e.opts.no_color && io::stderr().is_terminal() && io::stdout().is_terminal();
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
                "/index" => {
                    if arg.is_empty() {
                        return Err("usage: /index <dir>".into());
                    }
                    e.lib.index(&mut e.kv, Path::new(arg))?;
                    println!("indexed_docs={}", e.lib.count());
                }
                "/packs" => {
                    for p in e.lib.catalog.mounted_packs() {
                        println!("{} docs={}", p.id(), p.index().len());
                    }
                }
                "/mount" => {
                    e.lib.pin(&mut e.kv, arg)?;
                    println!("pinned {arg}");
                }
                "/clear" | "/unmount" => {
                    e.kv.stream_reset()?;
                    e.kv.pool_clear()?;
                    e.lib.pin = None;
                    if cmd == "/clear" {
                        history.clear();
                    }
                    println!("cleared {cmd}");
                }
                "/tap" => {
                    match arg {
                        "" => {}
                        "off" => e.tap = None,
                        path => {
                            e.tap = Some(tap::Tap::new(
                                if path == "on" {
                                    DEFAULT_TAP_DGRAM_SOCKET
                                } else {
                                    path
                                },
                                &e.opts.model,
                                e.kv.model_info()?,
                            )?);
                        }
                    }
                    println!("tap={}", e.tap.is_some());
                }
                "/quit" | "/exit" => {}
                _ if cmd.starts_with('/') => return Err("unknown slash command (see /help)".into()),
                _ => {
                    history.push(("user".into(), line.into()));
                    let response = e.turn(&history, None, e.opts.max_tokens, |s| {
                        let mut stdout = io::stdout().lock();
                        stdout.write_all(s.as_bytes())?;
                        stdout.flush()?;
                        Ok(())
                    });
                    let a = match response {
                        Ok(a) => a,
                        Err(err) => {
                            history.pop();
                            return Err(err);
                        }
                    };
                    println!();
                    history.push(("assistant".into(), scratch::strip_think(&a.text)));
                    let bar = format!(
                        "[band1] mounted=[{}] mount={}us void={:.3} skipped={} tok/s={:.1} saved={}t",
                        a.mount.pages.join(", "), a.mount.us, a.mount.void,
                        a.mount.skipped, a.speed, a.mount.saved
                    );
                    if color {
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
            eprintln!("error: {err}");
        }
        if matches!(cmd, "/quit" | "/exit") {
            break;
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("anamnesis: {e}");
        std::process::exit(1);
    }
}
