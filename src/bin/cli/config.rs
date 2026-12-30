// SPDX-License-Identifier: MIT
use super::{toml, Result};
use std::{
    collections::BTreeSet,
    env,
    fs::{self, OpenOptions},
    io::{self, Read},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

pub struct Config {
    path: PathBuf,
    model_dirs: Vec<PathBuf>,
    default_model: Option<String>,
    pub profiles_dir: PathBuf,
    pub default_index_dirs: Vec<PathBuf>,
}

fn env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

fn home() -> Result<PathBuf> {
    env_path("HOME").ok_or_else(|| "HOME is unset or empty".into())
}

fn base(key: &str, fallback: &str) -> Result<PathBuf> {
    let base = match env_path(key) {
        Some(path) => path,
        None => home()?.join(fallback),
    };
    Ok(base.join("anamnesis"))
}

fn expand(s: &str) -> Result<PathBuf> {
    if s == "~" {
        return home();
    }
    if let Some(tail) = s.strip_prefix("~/") {
        return Ok(home()?.join(tail.trim_start_matches('/')));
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
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err("expected a regular config file".into());
    }
    const LIMIT: u64 = 65536;
    if meta.len() > LIMIT {
        return Err("config exceeds 64 KiB".into());
    }
    let mut data = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut data)?;
    if data.len() as u64 > LIMIT {
        return Err("config exceeds 64 KiB".into());
    }
    Ok(toml::parse(std::str::from_utf8(&data)?)?)
}

impl Config {
    pub fn load(explicit: Option<&str>) -> Result<Self> {
        let path = match explicit {
            Some(s) => expand(s)?,
            None => base("XDG_CONFIG_HOME", ".config")?.join("config.toml"),
        };
        let settings =
            read(&path, explicit.is_some()).map_err(|e| format!("{}: {e}", path.display()))?;
        let model_dirs = match settings.model_dirs {
            Some(items) => dirs(items)?,
            None => vec![base("XDG_CACHE_HOME", ".cache")?.join("models")],
        };
        let profiles_dir = match settings.profiles_dir {
            Some(s) => expand(&s)?,
            None => base("XDG_CACHE_HOME", ".cache")?.join("profiles"),
        };
        Ok(Self {
            path,
            model_dirs,
            profiles_dir,
            default_model: settings.default_model,
            default_index_dirs: dirs(settings.default_index_dirs.unwrap_or_default())?,
        })
    }

    fn discover(&self) -> Vec<Model> {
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
                Err(e) => eprintln!("warning: {}: {e}", dir.display()),
            }
        }
        models.sort_by(|a, b| (&a.stem, &a.path).cmp(&(&b.stem, &b.path)));
        models.dedup_by(|a, b| a.path == b.path);
        models
    }

    fn searched(&self) -> String {
        self.model_dirs
            .iter()
            .map(|p| p.display().to_string())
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
                    .map(|m| format!("  {}  {}", m.stem, m.path.display()))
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
                self.path.display()
            )
        })?;
        self.resolve_using(name, || self.discover())
    }

    pub fn list(&self) {
        let models = self.discover();
        if models.is_empty() {
            println!(
                "No GGUF models found. Searched [{}] using config {}.",
                self.searched(),
                self.path.display()
            );
            return;
        }
        let default = self.default_model.as_deref().and_then(|name| {
            self.resolve_using(name, || models.clone())
                .map_err(|e| eprintln!("warning: default_model: {e}"))
                .ok()
        });
        for m in models {
            let size = if m.bytes >= 1 << 30 {
                format!("{:.2} GiB", m.bytes as f64 / (1u64 << 30) as f64)
            } else {
                format!("{:.1} MiB", m.bytes as f64 / (1u64 << 20) as f64)
            };
            println!(
                "{}\t{size}\t{}{}",
                m.stem,
                m.path.display(),
                if default.as_ref() == Some(&m.path) {
                    " [default]"
                } else {
                    ""
                }
            );
        }
    }
}

#[derive(Clone)]
struct Model {
    stem: String,
    path: PathBuf,
    bytes: u64,
}

fn scan(dir: &Path, depth: usize, models: &mut Vec<Model>) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            eprintln!("warning: {}: {e}", dir.display());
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
            eprintln!("warning: scanning {}: {e}", dir.display());
        }
    }
}
