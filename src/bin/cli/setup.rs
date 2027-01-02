use super::{
    config::{expand, Config},
    ui, Result,
};
use std::{
    fs::{self, OpenOptions},
    io::{self, IsTerminal, Write},
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub fn atomic_write(path: &Path, data: &str) -> Result<()> {
    fn check(path: &Path) -> Result<()> {
        match fs::metadata(path) {
            Ok(m) if !m.is_file() => Err("destination must be a regular file".into()),
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }
    check(path)?;
    let parent = path.parent().ok_or("missing parent")?;
    fs::create_dir_all(parent)?;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let (tmp, mut f) = loop {
        let p = parent.join(format!(
            ".anamnesis-{}-{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&p)
        {
            Ok(f) => break (p, f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let res = (|| -> Result<()> {
        f.write_all(data.as_bytes())?;
        f.set_permissions(fs::Permissions::from_mode(0o644))?;
        f.sync_all()?;
        check(path)?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(tmp);
    }
    res
}
fn quoted(s: &str) -> Result<String> {
    if s.chars().any(|c| c.is_control() && c != '\t') {
        return Err("control character in configuration".into());
    }
    Ok(format!(
        "\"{}\"",
        s.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\t', "\\t")
    ))
}
fn path_str(p: &Path) -> Result<&str> {
    p.to_str().ok_or_else(|| "path needs UTF-8".into())
}
fn array(paths: &[PathBuf]) -> Result<String> {
    let values = paths
        .iter()
        .map(|p| quoted(path_str(p)?))
        .collect::<Result<Vec<_>>>()?;
    Ok(format!("[{}]", values.join(", ")))
}
fn directories(value: &str) -> Result<Vec<PathBuf>> {
    if value == "[]" {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .map(|s| {
            let p = expand(s.trim())?;
            if !p.is_dir() {
                return Err(format!("expected directory: {}", p.display()).into());
            }
            Ok(p)
        })
        .collect()
}
pub fn walk(
    mut c: Config,
    lines: &mut impl Iterator<Item = io::Result<String>>,
    no_color: bool,
) -> Result<Option<Config>> {
    let color = ui::color(no_color);
    let step = |n, label: &str, help: &str| {
        println!(
            "\n{}\n  {}",
            ui::accent(&format!("Step {n}/4 · {label}"), color),
            help
        );
    };
    let mut prompt = |label: &str| -> Result<Option<String>> {
        print!("{label} > ");
        io::stdout().flush()?;
        let line = lines.next().transpose()?;
        if !io::stdin().is_terminal() {
            println!();
        }
        if line
            .as_ref()
            .is_some_and(|s| s.chars().any(char::is_control))
        {
            return Err("control character in input".into());
        }
        Ok(line.map(|s| s.trim().to_string()))
    };
    println!("{}", ui::accent("◈ anamnesis setup", color));
    step(1,"Model Folders","Anamnesis discovers GGUF models in these folders. Enter keeps them, +directory adds one, or enter a comma-separated list.");
    let Some(v) = prompt(&array(&c.model_dirs)?)? else {
        return Ok(None);
    };
    if let Some(add) = v.strip_prefix('+') {
        c.model_dirs.extend(directories(add)?);
    } else if !v.is_empty() {
        c.model_dirs = directories(&v)?;
    }
    let models = c.discover();
    println!("  {} .gguf files found", models.len());
    step(
        2,
        "Default Model",
        "Choose a number, model name or path. Enter keeps the current model. Type none to clear.",
    );
    let width = models
        .iter()
        .map(|m| ui::safe(&m.stem).chars().count())
        .max()
        .unwrap_or(0);
    for (i, m) in models.iter().enumerate() {
        println!(
            "  {:>2}) {:width$}  ({:.2} GiB)",
            i + 1,
            ui::safe(&m.stem),
            m.bytes as f64 / 1073741824.0
        );
    }
    let Some(v) = prompt(&ui::safe(c.default_model.as_deref().unwrap_or("none")))? else {
        return Ok(None);
    };
    if v.eq_ignore_ascii_case("none") {
        c.default_model = None;
    } else if !v.is_empty() {
        let name = if v.bytes().all(|c| c.is_ascii_digit()) {
            let m = v
                .parse::<usize>()?
                .checked_sub(1)
                .and_then(|i| models.get(i))
                .ok_or("model number out of range")?;
            path_str(&m.path)?.to_owned()
        } else {
            c.resolve(Some(&v))?;
            v
        };
        c.default_model = Some(name);
    }
    step(
        3,
        "Calibration Cache",
        "fovea-kv saves Band-1 RoPE/Bokeh calibration once per model here for fast startup.",
    );
    let Some(v) = prompt(&ui::path(&c.profiles_dir))? else {
        return Ok(None);
    };
    if !v.is_empty() {
        c.profiles_dir = expand(&v)?;
    }
    step(4,"Auto-Index Folders","When --index is omitted these folders supply Band-1 memory. Enter keeps them, [] clears them.");
    let Some(v) = prompt(&array(&c.default_index_dirs)?)? else {
        return Ok(None);
    };
    if !v.is_empty() {
        c.default_index_dirs = directories(&v)?;
    }
    let model = c
        .default_model
        .as_deref()
        .map(quoted)
        .transpose()?
        .map(|v| format!("default_model = {v}"))
        .unwrap_or_else(|| "# default_model is unset".into());
    let models = array(&c.model_dirs)?;
    let profiles = quoted(path_str(&c.profiles_dir)?)?;
    let indexes = array(&c.default_index_dirs)?;
    let mut extra = String::new();
    if c.wsig_layer_pinned {
        extra.push_str("\n# Pin explicit wsig_layer depth across v1.14 migrations\nwsig_layer_pinned = true\n");
    }
    if c.loom {
        extra.push_str("\n# Stateless Loom mode (/v1/completions, gates, aliases)\nloom = true\n");
    } else {
        extra.push_str("\n# Stateless Loom mode (/v1/completions, gates, aliases)\n# loom = false\n");
    }
    if c.backend_lib.is_some() || c.backend_symbol.is_some() || c.backend_loops.is_some() {
        extra.push_str("\n# Dynamic bare-metal backend plugin (local-only)\n");
        if let Some(lib) = c.backend_lib.as_deref() {
            extra.push_str(&format!("backend_lib = {}\n", quoted(lib)?));
        }
        if let Some(sym) = c.backend_symbol.as_deref() {
            extra.push_str(&format!("backend_symbol = {}\n", quoted(sym)?));
        }
        if let Some(k) = c.backend_loops {
            extra.push_str(&format!("backend_loops = {k}\n"));
        }
    }
    format_retrieval_section(&mut extra, c.hybrid_lexical, c.rosetta);
    if c.pagination_explicit {
        extra.push_str("\n# 3-hop cross-session direct-answer Band-1 pagination\n[pagination]\n");
        extra.push_str(&format!("enabled = {}\n", c.pagination_enabled));
        extra.push_str(&format!("max_hops = {}\n", c.pagination.max_hops));
        extra.push_str(&format!(
            "header_style = {}\n",
            quoted(c.pagination.header_style.as_str())?
        ));
        extra.push_str(&format!(
            "min_z = {}\n",
            if c.pagination.min_z == 0.0 {
                0.0
            } else {
                c.pagination.min_z
            }
        ));
    }
    if c.bank_file.is_some() || c.bank_default.is_some() || c.bank_strict {
        extra.push_str("\n# Pure routing atlas (anamnesis.bank)\n[bank]\n");
        if let Some(file) = c.bank_file.as_deref() {
            extra.push_str(&format!("file = {}\n", quoted(path_str(file)?)?));
        }
        if let Some(default) = c.bank_default.as_deref() {
            extra.push_str(&format!("default = {}\n", quoted(default)?));
        }
        if c.bank_strict {
            extra.push_str("strict = true\n");
        }
    }
    if c.log_states || c.telemetry_path.is_some() {
        extra.push_str("\n# Zero-prose numeric state read telemetry (0600 JSONL)\n[telemetry]\n");
        extra.push_str(&format!("log_states = {}\n", c.log_states));
        if let Some(p) = c.telemetry_path.as_deref() {
            extra.push_str(&format!("path = {}\n", quoted(path_str(p)?)?));
        }
    }
    for (name, gate) in &c.gates {
        extra.push_str(&format!("\n[gates.{name}]\n"));
        if let Some(recall) = &gate.recall {
            extra.push_str(&format!("recall = {}\n", quoted(recall)?));
        }
        if let Some(allow) = &gate.allow {
            let items = allow
                .iter()
                .map(|s| quoted(s))
                .collect::<Result<Vec<_>>>()?;
            extra.push_str(&format!("allow = [{}]\n", items.join(", ")));
        }
        if let Some(deny) = &gate.deny {
            let items = deny
                .iter()
                .map(|s| quoted(s))
                .collect::<Result<Vec<_>>>()?;
            extra.push_str(&format!("deny = [{}]\n", items.join(", ")));
        }
        if let Some(mounts) = &gate.mounts {
            let items = mounts
                .iter()
                .map(|s| quoted(s))
                .collect::<Result<Vec<_>>>()?;
            extra.push_str(&format!("mounts = [{}]\n", items.join(", ")));
        }
        if let Some(trace) = gate.trace {
            extra.push_str(&format!("trace = {trace}\n"));
        }
    }
    let data = format!(
        "# Folders searched for GGUF models
model_dirs = {models}

# Model used by repl and serve
{model}

# Band-1 calibration cache
profiles_dir = {profiles}

# Folders indexed on startup
default_index_dirs = {indexes}
{extra}"
    );
    if data.len() > 65536 {
        return Err("config exceeds 64 KiB".into());
    }
    // Validate the generated TOML in memory before overwriting the user's file (M14).
    super::toml::parse(&data)
        .map_err(|e| format!("refusing to write invalid config.toml: {e}"))?;
    println!("\n┌─ {}", ui::path(&c.path));
    for line in data.lines() {
        println!("│ {line}");
    }
    println!("└─");
    let Some(reply) = prompt(&format!("Write to {}? [Y/n]", ui::path(&c.path)))? else {
        return Ok(None);
    };
    match reply.to_ascii_lowercase().as_str() {
        "" | "y" => {}
        "n" => return Ok(None),
        _ => return Err("expected y or n".into()),
    }
    atomic_write(&c.path, &data)?;
    println!("✓ saved {}", ui::path(&c.path));
    Ok(Some(Config::load(Some(path_str(&c.path)?))?))
}

fn format_retrieval_section(extra: &mut String, hybrid_lexical: bool, rosetta: bool) {
    if !hybrid_lexical || rosetta {
        extra.push_str(
            "\n# Candidate retrieval mode (default: dense+lexical union, native SubAnchor+CSLS)\n[retrieval]\n",
        );
        if !hybrid_lexical {
            extra.push_str("hybrid_lexical = false\n");
        }
        if rosetta {
            extra.push_str("rosetta = true\n");
        }
    }
}

/// Default GPU layer offload count for `anamnesis setup --rosetta`.
/// Uses `99` when compiled with CUDA and `CUDA_VISIBLE_DEVICES` is not disabled,
/// otherwise strictly `0` (CPU-only).
pub fn default_ngl() -> i32 {
    if option_env!("ANAMNESIS_BACKEND") == Some("cuda")
        && !matches!(
            std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
            Ok("" | "NoDevFiles" | "-1")
        )
    {
        99
    } else {
        0
    }
}

/// Parsed options for `anamnesis setup --rosetta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetupOptions {
    pub threads: i32,
    pub ngl: i32,
    pub wsig_layer: Option<u32>,
    pub wsig_layer_pinned: bool,
    pub anchors_max: Option<usize>,
}

impl Default for SetupOptions {
    fn default() -> Self {
        Self {
            threads: 4,
            ngl: default_ngl(),
            wsig_layer: None,
            wsig_layer_pinned: false,
            anchors_max: None,
        }
    }
}

fn read_n_layer_hint(model_path: &str) -> Option<u32> {
    super::tap::metadata_string(model_path, "general.architecture")
        .ok()
        .flatten()
        .and_then(|arch| {
            let key = format!("{arch}.block_count");
            super::tap::metadata_u32(model_path, &key).ok().flatten()
        })
}

pub(super) fn resolve_rosetta_wsig_layer(
    cfg_wsig_layer: i32,
    cli_wsig_layer: Option<u32>,
    wsig_layer_pinned: bool,
    using_backend_lib: bool,
    explicit_profile: bool,
    n_layer_hint: Option<u32>,
) -> Result<i32> {
    super::engine::profile::resolve_wsig_layer(
        cfg_wsig_layer,
        cli_wsig_layer,
        wsig_layer_pinned,
        using_backend_lib,
        explicit_profile,
        n_layer_hint,
    )
}

/// Non-interactive Rosetta calibration (`setup --rosetta`):
/// extracts the active backend's full-dim lower-spine `wsig` representation over the embedded
/// 1,024 clean public anchor sentences, solves uniform full-rank dual Ridge (`n_embd -> 256`)
/// against `assets/hub_anchors_f16.bin` with nested λ selection (`700/124/200`), evaluates on
/// the strictly untouched held-out test split, stamps the verification receipt into `ANMX0002`,
/// provisions the sealed `1.006 MiB` `JEPA v5` checkpoint, and saves `<model_fingerprint>.anmx`
/// (`0700` dir, `0600` file).
pub fn calibrate_rosetta(
    model_path: &Path,
    backend_lib: Option<&str>,
    backend_symbol: Option<&str>,
    models_dir: &Path,
    profiles_dir: Option<&Path>,
    opts: &SetupOptions,
) -> Result<(PathBuf, anamnesis_v2::RosettaGateReceipt)> {
    use anamnesis_v2::{
        fit_rosetta_v2, load_hub_anchors_f16, load_public_anchors, model_fingerprint_hex,
        provision_bundled_jepa_v5, save_passport_v2_f16,
    };
    let all_anchors = load_public_anchors();
    let all_hub_targets = load_hub_anchors_f16()?;
    if all_anchors.is_empty() || all_anchors.len() != all_hub_targets.len() {
        return Err(format!(
            "public anchor mismatch: {} sentences vs {} hub vectors",
            all_anchors.len(),
            all_hub_targets.len()
        )
        .into());
    }
    let (anchors, hub_targets) = match opts.anchors_max {
        Some(cap) if cap < all_anchors.len() => {
            if cap < 5 {
                return Err("--anchors-max must be >= 5".into());
            }
            let total = all_anchors.len();
            let mut a_sub = Vec::with_capacity(cap);
            let mut h_sub = Vec::with_capacity(cap);
            for k in 0..cap {
                let idx = (k * (total - 1) + (cap - 1) / 2) / (cap - 1).max(1);
                a_sub.push(all_anchors[idx].clone());
                h_sub.push(all_hub_targets[idx].clone());
            }
            (a_sub, h_sub)
        }
        _ => (all_anchors, all_hub_targets),
    };
    let model_hash = model_fingerprint_hex(model_path)?;
    let model_str = path_str(model_path)?;
    let mut cfg = fovea_kv::Config::new(model_str);
    cfg.ngl = opts.ngl;
    cfg.n_ctx = 512;
    cfg.band2_ring_cap = 512;
    cfg.band0_sink_cap = 512;
    cfg.threads = opts.threads.max(1);
    let using_backend_lib = backend_lib.is_some();
    let explicit_profile = std::env::var_os("FOVEA_KV_PROFILE").is_some_and(|s| !s.is_empty());
    let n_layer_hint = if !using_backend_lib && !explicit_profile {
        read_n_layer_hint(model_str)
    } else {
        None
    };
    if !using_backend_lib {
        if let Some(pdir) = profiles_dir {
            let _ = super::engine::profile::load_cached_if_present(
                &mut cfg,
                pdir,
                opts.wsig_layer.is_some() || opts.wsig_layer_pinned,
                n_layer_hint,
            )?;
        }
    }
    cfg.wsig_layer = resolve_rosetta_wsig_layer(
        cfg.wsig_layer,
        opts.wsig_layer,
        opts.wsig_layer_pinned,
        using_backend_lib,
        explicit_profile,
        n_layer_hint,
    )?;
    // Keep `LoadedBackend` intact so `kv` always drops before `dlclose` on every `?` return.
    enum CalibBackend {
        Stock(fovea_kv::FoveaKv),
        Plugin(super::backend_lib::LoadedBackend),
    }
    impl CalibBackend {
        fn kv_mut(&mut self) -> &mut fovea_kv::FoveaKv {
            match self {
                Self::Stock(kv) => kv,
                Self::Plugin(b) => &mut b.kv,
            }
        }
    }
    let mut backend = if let Some(lib_path) = backend_lib {
        let sym = backend_symbol.unwrap_or(super::backend_lib::DEFAULT_BACKEND_SYMBOL);
        CalibBackend::Plugin(super::backend_lib::open_backend(lib_path, sym, &cfg)?)
    } else {
        CalibBackend::Stock(fovea_kv::FoveaKv::open(&cfg)?)
    };
    if using_backend_lib && (cfg.gaze_layer >= 0 || cfg.wsig_layer >= 0) {
        backend
            .kv_mut()
            .set_backend_layers(cfg.gaze_layer, cfg.wsig_layer)?;
    }
    let wsig_layer = backend.kv_mut().model_info()?.resolved_wsig_layer;
    let source_spine = format!("model:{model_hash}:L{wsig_layer}");
    let mut src_vecs = Vec::with_capacity(anchors.len());
    for sentence in &anchors {
        src_vecs.push(super::catalog::extract_anchor_wsig(backend.kv_mut(), sentence)?);
    }
    drop(backend);

    let passport = fit_rosetta_v2(
        &src_vecs,
        &hub_targets,
        source_spine,
        "hub:qwen3_4b_l12".into(),
    )?;
    let receipt = passport.receipt();
    let _jepa_path = provision_bundled_jepa_v5(models_dir)?;
    let out_path = save_passport_v2_f16(&passport, models_dir, &model_hash)?;
    Ok((out_path, receipt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_escapes_tab_and_rejects_other_controls() -> Result<()> {
        assert_eq!(quoted("a\tb\\c\"d")?, "\"a\\tb\\\\c\\\"d\"");
        let parsed = super::super::toml::parse(&format!("default_model = {}\n", quoted("a\tb")?))?;
        assert_eq!(parsed.default_model.as_deref(), Some("a\tb"));
        assert!(quoted("a\nb").is_err());
        assert!(quoted("a\0b").is_err());
        Ok(())
    }

    #[test]
    fn format_retrieval_section_preserves_hybrid_lexical_and_rosetta() -> Result<()> {
        let mut extra = String::new();
        format_retrieval_section(&mut extra, false, true);
        let parsed = super::super::toml::parse(&extra)?;
        let ret = parsed.retrieval.ok_or("missing retrieval")?;
        assert_eq!(ret.hybrid_lexical, Some(false));
        assert_eq!(ret.rosetta, Some(true));
        let mut ros_only = String::new();
        format_retrieval_section(&mut ros_only, true, true);
        let parsed_ros = super::super::toml::parse(&ros_only)?;
        let ret_ros = parsed_ros.retrieval.ok_or("missing retrieval")?;
        assert_eq!(ret_ros.hybrid_lexical, None);
        assert_eq!(ret_ros.rosetta, Some(true));
        let mut default = String::new();
        format_retrieval_section(&mut default, true, false);
        assert!(default.is_empty());
        Ok(())
    }

    #[test]
    fn rosetta_wsig_layer_matches_lower_spine_default_and_pin() -> Result<()> {
        // Default unpinned real GGUF: resolves lower-spine n_layer / 3 (L12 on 36L, L9 on 28L).
        assert_eq!(
            resolve_rosetta_wsig_layer(-1, None, false, false, false, Some(36))?,
            12
        );
        assert_eq!(
            resolve_rosetta_wsig_layer(-1, None, false, false, false, Some(28))?,
            9
        );
        // Pinned profile preserves its configured layer.
        assert_eq!(
            resolve_rosetta_wsig_layer(30, None, true, false, false, Some(36))?,
            30
        );
        // Explicit --wsig-layer wins even when unpinned.
        assert_eq!(
            resolve_rosetta_wsig_layer(12, Some(24), false, false, false, Some(36))?,
            24
        );
        Ok(())
    }

    #[test]
    fn m14_setup_emits_wsig_layer_pinned_before_tables_and_validates() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anamnesis-m14-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let cfg_path = dir.join("c.toml");
        fs::write(
            &cfg_path,
            "model_dirs = []\nwsig_layer_pinned = true\n[retrieval]\nhybrid_lexical = false\n",
        )?;
        let loaded = Config::load(Some(cfg_path.to_str().ok_or("utf8")?))?;
        let mut lines = ["", "", "", "", "Y"].into_iter().map(|s| Ok(s.to_owned()));
        let updated = walk(loaded, &mut lines, true)?;
        assert!(updated.is_some());
        let saved = fs::read_to_string(&cfg_path)?;
        let parsed = super::super::toml::parse(&saved)?;
        assert_eq!(parsed.wsig_layer_pinned, Some(true));
        assert_eq!(parsed.retrieval.and_then(|r| r.hybrid_lexical), Some(false));
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
