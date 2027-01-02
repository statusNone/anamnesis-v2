// SPDX-License-Identifier: MIT
use super::{backend_lib, loom, toml, Result};
use anamnesis_v2::{DirectPagingConfig, ViewportHeaderStyle};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    os::unix::{ffi::OsStrExt, fs::OpenOptionsExt},
    path::{Path, PathBuf},
};

pub struct Config {
    pub path: PathBuf,
    pub model_dirs: Vec<PathBuf>,
    pub default_model: Option<String>,
    pub profiles_dir: PathBuf,
    pub default_index_dirs: Vec<PathBuf>,
    pub loom: bool,
    pub backend_lib: Option<String>,
    pub backend_symbol: Option<String>,
    pub backend_loops: Option<u32>,
    pub pagination_enabled: bool,
    pub pagination_explicit: bool,
    pub pagination: DirectPagingConfig,
    pub bank_file: Option<PathBuf>,
    pub bank_default: Option<String>,
    pub bank_strict: bool,
    pub log_states: bool,
    pub telemetry_path: Option<PathBuf>,
    pub wsig_layer_pinned: bool,
    pub hybrid_lexical: bool,
    pub rosetta: bool,
    pub gates: BTreeMap<String, toml::GateSettings>,
}

fn env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

fn home() -> Result<PathBuf> {
    env_path("HOME").ok_or_else(|| "HOME is unset or empty".into())
}

pub(super) fn base(key: &str, fallback: &str) -> Result<PathBuf> {
    let base = match env_path(key) {
        Some(path) => path,
        None => home()?.join(fallback),
    };
    Ok(base.join("anamnesis"))
}

pub fn expand(s: &str) -> Result<PathBuf> {
    if s.chars().any(char::is_control) {
        return Err("control character in path".into());
    }
    if s == "~" {
        return home();
    }
    if let Some(tail) = s.strip_prefix("~/") {
        return Ok(home()?.join(tail.trim_start_matches('/')));
    }
    if s.is_empty() || s.starts_with('~') {
        return Err("invalid path".into());
    }
    Ok(PathBuf::from(s))
}

fn dirs(items: Vec<String>) -> Result<Vec<PathBuf>> {
    items.iter().map(|s| expand(s)).collect()
}

fn read(path: &Path, explicit: bool) -> Result<toml::Settings> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(0o4000)
        .open(path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound && !explicit => return Ok(Default::default()),
        Err(e) => return Err(e.into()),
    };
    Ok(toml::parse(&read_text(file, "config")?)?)
}

pub(super) fn read_text(file: fs::File, name: &str) -> Result<String> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(format!("expected a regular {name} file").into());
    }
    const LIMIT: u64 = 65536;
    if meta.len() > LIMIT {
        return Err(format!("{name} exceeds 64 KiB").into());
    }
    let mut data = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut data)?;
    if data.len() as u64 > LIMIT {
        return Err(format!("{name} exceeds 64 KiB").into());
    }
    Ok(String::from_utf8(data)?)
}

impl Config {
    pub fn load(explicit: Option<&str>) -> Result<Self> {
        Self::load_for(explicit, explicit.is_some())
    }
    pub fn load_for(explicit: Option<&str>, required: bool) -> Result<Self> {
        let path = match explicit {
            Some(s) => expand(s)?,
            None => base("XDG_CONFIG_HOME", ".config")?.join("config.toml"),
        };
        let settings = read(&path, required).map_err(|e| format!("{}: {e}", path.display()))?;
        let model_dirs = match settings.model_dirs {
            Some(items) => dirs(items)?,
            None => vec![base("XDG_CACHE_HOME", ".cache")?.join("models")],
        };
        let profiles_dir = match settings.profiles_dir {
            Some(s) => expand(&s)?,
            None => base("XDG_CACHE_HOME", ".cache")?.join("profiles"),
        };
        if let Some(lib) = settings.backend_lib.as_deref() {
            backend_lib::validate_lib_path_syntax(lib)
                .map_err(|e| format!("{}: backend_lib: {e}", path.display()))?;
        }
        if let Some(sym) = settings.backend_symbol.as_deref() {
            backend_lib::validate_symbol(sym)
                .map_err(|e| format!("{}: backend_symbol: {e}", path.display()))?;
        }
        let backend_loops = settings
            .backend_loops
            .map(|n| {
                let k = u32::try_from(n).map_err(|_| {
                    format!(
                        "{}: backend_loops must be in {}..={}",
                        path.display(),
                        backend_lib::MIN_LOOPS,
                        backend_lib::MAX_LOOPS
                    )
                })?;
                backend_lib::validate_loops(k)
                    .map_err(|e| format!("{}: {e}", path.display()))
            })
            .transpose()?;
        let (pagination_enabled, pagination_explicit, pagination) = match settings.pagination {
            None => (false, false, DirectPagingConfig::default()),
            Some(pag) => {
                let mut cfg = DirectPagingConfig::default();
                if let Some(hops) = pag.max_hops {
                    cfg.max_hops = usize::try_from(hops).map_err(|_| {
                        format!(
                            "{}: [pagination]: max_hops out of range",
                            path.display()
                        )
                    })?;
                }
                if let Some(style) = pag.header_style.as_deref() {
                    cfg.header_style = ViewportHeaderStyle::parse_str(style).ok_or_else(|| {
                        format!(
                            "{}: [pagination]: invalid header_style {style:?} (expected \"calm_closeness\" or \"plain\")",
                            path.display()
                        )
                    })?;
                }
                if let Some(min_z) = pag.min_z {
                    let min_z_f32 = min_z as f32;
                    if !min_z.is_finite() || !min_z_f32.is_finite() {
                        return Err(format!(
                            "{}: [pagination]: min_z must be a finite float, got {min_z}",
                            path.display()
                        )
                        .into());
                    }
                    cfg.min_z = min_z_f32;
                }
                cfg.validate()
                    .map_err(|e| format!("{}: [pagination]: {e}", path.display()))?;
                (pag.enabled.unwrap_or(false), true, cfg)
            }
        };
        let (bank_file, bank_default, bank_strict) = match settings.bank {
            None => (None, None, false),
            Some(bank) => {
                let file = bank
                    .file
                    .as_deref()
                    .map(|s| expand(s).map_err(|e| format!("{}: [bank].file: {e}", path.display())))
                    .transpose()?;
                let default = bank
                    .default
                    .map(|id| {
                        anamnesis_v2::validate_bank_id(&id)
                            .map_err(|e| format!("{}: [bank].default: {e}", path.display()))?;
                        Ok::<String, String>(id)
                    })
                    .transpose()?;
                (file, default, bank.strict.unwrap_or(false))
            }
        };
        let (log_states, telemetry_path) = match settings.telemetry {
            None => (false, None),
            Some(tel) => {
                let p = tel
                    .path
                    .as_deref()
                    .map(|s| {
                        expand(s).map_err(|e| format!("{}: [telemetry].path: {e}", path.display()))
                    })
                    .transpose()?;
                (tel.log_states.unwrap_or(false), p)
            }
        };
        let wsig_layer_pinned = settings.wsig_layer_pinned.unwrap_or(false);
        let retrieval = settings.retrieval;
        let hybrid_lexical = retrieval
            .as_ref()
            .and_then(|r| r.hybrid_lexical)
            .unwrap_or(true);
        let rosetta = retrieval
            .as_ref()
            .and_then(|r| r.rosetta)
            .unwrap_or(false);
        for (name, gate) in &settings.gates {
            loom::validate_gate_name(name)
                .and_then(|()| loom::MemoryGate::from_settings(gate).map(|_| ()).map_err(|e| e.to_string()))
                .map_err(|e| format!("{}: [gates.{name}]: {e}", path.display()))?;
        }
        Ok(Self {
            path,
            model_dirs,
            profiles_dir,
            default_model: settings.default_model,
            default_index_dirs: dirs(settings.default_index_dirs.unwrap_or_default())?,
            loom: settings.loom.unwrap_or(false),
            backend_lib: settings.backend_lib,
            backend_symbol: settings.backend_symbol,
            backend_loops,
            pagination_enabled,
            pagination_explicit,
            pagination,
            bank_file,
            bank_default,
            bank_strict,
            log_states,
            telemetry_path,
            wsig_layer_pinned,
            hybrid_lexical,
            rosetta,
            gates: settings.gates,
        })
    }

    pub fn discover(&self) -> Vec<Model> {
        let mut roots = BTreeSet::new();
        let mut models = Vec::new();
        for dir in &self.model_dirs {
            match dir.canonicalize() {
                Ok(root) => {
                    if roots.insert(root.clone()) {
                        scan(&root, 2, &mut models);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => eprintln!("warning: {}: {e}", table_text(&dir.to_string_lossy())),
            }
        }
        models.sort_by(|a, b| (&a.stem, &a.path).cmp(&(&b.stem, &b.path)));
        models.dedup_by(|a, b| a.path == b.path);
        models
    }

    fn searched(&self) -> String {
        self.model_dirs
            .iter()
            .map(|p| table_text(&p.to_string_lossy()))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn resolve_using(&self, value: &str, models: impl FnOnce() -> Vec<Model>) -> Result<PathBuf> {
        let path = expand(value)?;
        if value.starts_with('~') || value.contains('/') || path.is_file() {
            if path.is_file() {
                return Ok(path.canonicalize()?);
            }
            return Err(format!("expected regular model file: {}", path.display()).into());
        }
        let query = value.to_lowercase();
        let query = query.strip_suffix(".gguf").unwrap_or(&query);
        if query.is_empty() {
            return Err("empty model name".into());
        }
        let mut matches = models();
        matches.retain(|m| m.stem.to_lowercase().contains(query));
        if matches.iter().any(|m| m.stem.to_lowercase() == query) {
            matches.retain(|m| m.stem.to_lowercase() == query);
        }
        match matches.as_slice() {
            [m] => Ok(m.path.clone()),
            [] => Err(format!(
                "no model matching {value:?} in [{}]; run anamnesis models",
                self.searched()
            )
            .into()),
            _ => Err(format!(
                "ambiguous model {value:?}:\n{}",
                matches
                    .iter()
                    .map(|m| format!(
                        "  {}  {}",
                        table_text(&m.stem),
                        table_text(&m.path.to_string_lossy())
                    ))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
            .into()),
        }
    }

    pub fn resolve(&self, cli: Option<&str>) -> Result<PathBuf> {
        let name = cli.or(self.default_model.as_deref()).ok_or_else(|| {
            format!(
                "pass --model <path-or-name> or set default_model in {}",
                table_text(&self.path.to_string_lossy())
            )
        })?;
        self.resolve_using(name, || self.discover())
    }

    pub fn list(&self, paths: bool, color: bool) -> Result<()> {
        let mut models = self.discover();
        models.sort_by(|a, b| {
            (a.path.parent(), &a.stem, &a.path).cmp(&(b.path.parent(), &b.stem, &b.path))
        });
        let mut out = io::stdout().lock();
        if paths {
            for model in models {
                out.write_all(model.path.as_os_str().as_bytes())?;
                writeln!(out)?;
            }
            return Ok(());
        }
        if models.is_empty() {
            writeln!(
                out,
                "No GGUF models found. Searched [{}] using config {}.",
                self.searched(),
                table_text(&self.path.to_string_lossy())
            )?;
            if let Some(lib) = self.backend_lib.as_deref() {
                writeln!(
                    out,
                    "{}",
                    backend_lib::format_configured_line(
                        lib,
                        self.backend_symbol.as_deref(),
                        self.backend_loops
                    )
                )?;
            }
            return Ok(());
        }
        let default = self.default_model.as_deref().and_then(|name| {
            self.resolve_using(name, || models.clone())
                .map_err(|e| eprintln!("warning: default_model: {e}"))
                .ok()
        });
        write_table(
            &mut out,
            &models,
            default.as_deref(),
            env_path("HOME").as_deref(),
            color,
        )?;
        if let Some(lib) = self.backend_lib.as_deref() {
            writeln!(
                out,
                "\n{}",
                backend_lib::format_configured_line(
                    lib,
                    self.backend_symbol.as_deref(),
                    self.backend_loops
                )
            )?;
        }
        Ok(())
    }
}

fn header_path(parent: &Path, home: Option<&Path>) -> PathBuf {
    match home.and_then(|home| parent.strip_prefix(home).ok()) {
        Some(relative) if relative.as_os_str().is_empty() => PathBuf::from("~"),
        Some(relative) => Path::new("~").join(relative),
        None => parent.to_path_buf(),
    }
}

pub fn table_text(text: &str) -> String {
    let mut result = String::new();
    for c in text.chars() {
        if c.is_control() {
            result.extend(c.escape_default());
        } else {
            result.push(c);
        }
    }
    result
}

fn write_table(
    out: &mut impl Write,
    models: &[Model],
    default: Option<&Path>,
    home: Option<&Path>,
    color: bool,
) -> io::Result<()> {
    let (dim, highlight, reset) = if color {
        ("\x1b[2m", "\x1b[1;32m", "\x1b[0m")
    } else {
        ("", "", "")
    };
    let rows: Vec<_> = models
        .iter()
        .map(|m| {
            let size = if m.bytes >= 1 << 30 {
                format!("{:.2} GiB", m.bytes as f64 / (1u64 << 30) as f64)
            } else {
                format!("{:.1} MiB", m.bytes as f64 / (1u64 << 20) as f64)
            };
            (m, table_text(&m.stem), size)
        })
        .collect();
    let stem_width = rows
        .iter()
        .map(|(_, stem, _)| stem.chars().count())
        .max()
        .unwrap_or(0)
        .max(12);
    let size_width = rows
        .iter()
        .map(|(_, _, size)| size.len())
        .max()
        .unwrap_or(0)
        .max(9);
    for (i, group) in rows
        .chunk_by(|a, b| a.0.path.parent() == b.0.path.parent())
        .enumerate()
    {
        if i != 0 {
            writeln!(out)?;
        }
        let parent = group[0].0.path.parent().unwrap_or(Path::new(""));
        let dir = header_path(parent, home);
        let count = group.len();
        let plural = if count == 1 { "" } else { "s" };
        writeln!(
            out,
            "{dim}{} ({count} model{plural}){reset}",
            table_text(&dir.to_string_lossy())
        )?;
        for (model, stem, size) in group {
            if default == Some(model.path.as_path()) {
                writeln!(out, "{highlight}* {stem:<stem_width$}{reset}   {dim}{size:>size_width$}{reset}  {highlight}(default){reset}")?;
            } else {
                writeln!(
                    out,
                    "  {stem:<stem_width$}   {dim}{size:>size_width$}{reset}"
                )?;
            }
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct Model {
    pub stem: String,
    pub path: PathBuf,
    pub bytes: u64,
}

fn scan(dir: &Path, depth: usize, models: &mut Vec<Model>) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            eprintln!("warning: {}: {e}", table_text(&dir.to_string_lossy()));
            return;
        }
    };
    for entry in entries {
        let result = (|| -> io::Result<()> {
            let entry = entry?;
            let kind = entry.file_type()?;
            let path = entry.path();
            // Entries here are one level below dir, like find -maxdepth.
            if kind.is_dir() && depth > 1 {
                scan(&path, depth - 1, models);
            }
            if kind.is_file()
                && path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                if let Some(stem) = path.file_stem() {
                    models.push(Model {
                        stem: stem.to_string_lossy().into_owned(),
                        bytes: entry.metadata()?.len(),
                        path,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            eprintln!(
                "warning: scanning {}: {e}",
                table_text(&dir.to_string_lossy())
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_uses_whole_home_components() {
        let home = Path::new("/home/ann");
        for (dir, prefix, expected) in [
            ("/home/ann", Some(home), "~"),
            ("/home/ann/models", Some(home), "~/models"),
            ("/home/anna/models", Some(home), "/home/anna/models"),
            ("/home/ann/models", None, "/home/ann/models"),
        ] {
            assert_eq!(header_path(Path::new(dir), prefix), Path::new(expected));
        }
    }

    #[test]
    fn group_sizes_align_across_directories() -> io::Result<()> {
        let models = [
            ("a/éé", 610 << 20),
            ("a/short", 2 << 30),
            ("b/longer-than-twelve", 20 << 30),
        ]
        .map(|(path, bytes)| Model {
            path: PathBuf::from(path).with_extension("gguf"),
            stem: path.split('/').next_back().unwrap().into(),
            bytes,
        });
        let mut bytes = Vec::new();
        write_table(&mut bytes, &models, Some(&models[1].path), None, false)?;
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            concat!(
                "a (2 models)\n",
                "  éé                   610.0 MiB\n",
                "* short                 2.00 GiB  (default)\n\n",
                "b (1 model)\n",
                "  longer-than-twelve   20.00 GiB\n",
            )
        );
        Ok(())
    }

    #[test]
    fn pagination_config_defaults_and_validation() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anamnesis-cfg-pag-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let file = dir.join("config.toml");
        let write_and_load = |body: &str| -> Result<Config> {
            fs::write(&file, body)?;
            Config::load(Some(file.to_str().ok_or("utf8")?))
        };

        let def = write_and_load("model_dirs = []\n")?;
        assert!(!def.pagination_enabled);
        assert!(!def.pagination_explicit);
        assert_eq!(def.pagination.max_hops, 3);
        assert_eq!(
            def.pagination.header_style,
            ViewportHeaderStyle::CalmCloseness
        );
        assert_eq!(def.pagination.min_z, 0.0);

        let valid = write_and_load(
            "[pagination]\nenabled = true\nmax_hops = 2\nheader_style = \"plain\"\nmin_z = 0.5\n",
        )?;
        assert!(valid.pagination_enabled);
        assert!(valid.pagination_explicit);
        assert_eq!(valid.pagination.max_hops, 2);
        assert_eq!(valid.pagination.header_style, ViewportHeaderStyle::Plain);
        assert_eq!(valid.pagination.min_z, 0.5);

        for bad in [
            "[pagination]\nmax_hops = 0\n",
            "[pagination]\nmax_hops = 17\n",
            "[pagination]\nheader_style = \"loud_caps\"\n",
            "[pagination]\nmin_z = 1e300\n",
        ] {
            assert!(write_and_load(bad).is_err(), "expected error for:\n{bad}");
        }
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
