// SPDX-License-Identifier: MIT
use super::{calibrate, Config, Result};
use std::{
    env,
    fs::{self, OpenOptions},
    io::{self, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

fn cache_path(model: &Path, dir: &Path) -> Result<PathBuf> {
    let fp = anamnesis_v2::model_fingerprint_hex(model)?;
    let stem: String = model
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .chars()
        .take(233)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    Ok(dir.join(format!("{stem}-{fp}.json")))
}

/// Current calibration profile schema version (`v1.14+` lower-spine `~33%` defaults).
pub(super) const PROFILE_SCHEMA_VERSION: u32 = 2;

fn profile_meta_path(profile_path: &Path) -> PathBuf {
    let name = profile_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("profile.json");
    profile_path.with_file_name(format!("{name}.schema"))
}

fn read_profile_schema_version(profile_path: &Path) -> u32 {
    let meta = profile_meta_path(profile_path);
    match fs::read_to_string(&meta) {
        Ok(s) => s.trim().parse::<u32>().unwrap_or(1),
        Err(_) => 1,
    }
}

fn write_profile_schema_version(profile_path: &Path, version: u32) {
    let meta = profile_meta_path(profile_path);
    let _ = fs::write(meta, format!("{version}\n"));
}

fn is_legacy_upper_spine_layer(cached_layer: i32, n_layer: u32) -> bool {
    if cached_layer < 0 || n_layer < 3 {
        return false;
    }
    let lower_default = (n_layer / 3) as i32;
    // Detect stale v1.12 upper-spine layers (e.g. L30 on 36L or L23 on 28L, ~>= 65% depth).
    cached_layer > lower_default && (cached_layer as f64) >= (n_layer as f64) * 0.65
}

fn load(cfg: &mut Config, path: &Path) -> Result<i32> {
    // The native loader opens with O_NOFOLLOW | O_NONBLOCK, fstats the FD,
    // bounds its regular-file read to <1 MiB and rejects duplicate JSON keys.
    Ok(cfg.load_profile(path.to_str().ok_or("profile path requires UTF-8")?, true)?)
}

fn store(cfg: &mut Config, path: &Path, report: &str) -> Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().ok_or("profile path missing parent")?;
    fs::create_dir_all(dir)?;
    let (temp, mut file) = loop {
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(".profile-{}-{seq}.tmp", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(&temp)
        {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let result = (|| -> Result<()> {
        file.write_all(report.as_bytes())?;
        file.sync_all()?;
        load(cfg, &temp)?;
        fs::rename(&temp, path)?;
        write_profile_schema_version(path, PROFILE_SCHEMA_VERSION);
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

fn rewrite_json_int_field(json: &str, key: &str, new_val: i32) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let after_key = &json[pos + needle.len()..];
    let colon_off = after_key.find(':')?;
    let val_start_rel = pos + needle.len() + colon_off + 1;
    let rest = &json[val_start_rel..];
    let ws_len = rest.bytes().take_while(|b| b.is_ascii_whitespace()).count();
    let num_start = val_start_rel + ws_len;
    let num_slice = &json[num_start..];
    let num_len = num_slice
        .bytes()
        .take_while(|b| b.is_ascii_digit() || *b == b'-')
        .count();
    if num_len == 0 {
        return None;
    }
    let mut out = String::with_capacity(json.len() + 8);
    out.push_str(&json[..num_start]);
    out.push_str(&new_val.to_string());
    out.push_str(&json[num_start + num_len..]);
    Some(out)
}

fn rewrite_profile_wsig_layer_atomic(path: &Path, new_layer: i32) -> Result<()> {
    let raw = fs::read_to_string(path)?;
    let Some(updated) = rewrite_json_int_field(&raw, "wsig_layer", new_layer) else {
        return Ok(());
    };
    if updated == raw {
        return Ok(());
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().ok_or("profile path missing parent")?;
    let tmp = dir.join(format!(
        ".profile-mig-{}-{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let res = (|| -> Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(&tmp)?;
        f.write_all(updated.as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

pub(super) fn resolve_wsig_layer(
    current_layer: i32,
    cli_wsig_layer: Option<u32>,
    wsig_layer_pinned: bool,
    using_backend_lib: bool,
    explicit_profile: bool,
    n_layer_hint: Option<u32>,
) -> Result<i32> {
    if let Some(layer) = cli_wsig_layer {
        return i32::try_from(layer).map_err(|_| "wsig_layer out of range".into());
    }
    if !using_backend_lib && !explicit_profile && !wsig_layer_pinned {
        if let Some(n_layer) = n_layer_hint {
            if n_layer >= 3 {
                return Ok((n_layer / 3) as i32);
            }
        }
    }
    Ok(current_layer)
}

pub(super) fn migrate_profile_file_if_legacy(
    path: &Path,
    cfg: &mut Config,
    wsig_layer_pinned: bool,
    n_layer_hint: Option<u32>,
) -> bool {
    let schema = read_profile_schema_version(path);
    if schema >= PROFILE_SCHEMA_VERSION || wsig_layer_pinned {
        return false;
    }
    let next_layer = if let Some(n_layer) = n_layer_hint {
        if is_legacy_upper_spine_layer(cfg.wsig_layer, n_layer) {
            let new_layer = (n_layer / 3) as i32;
            eprintln!(
                "[profile] migrated legacy schema v{schema} layer L{} -> lower-spine L{new_layer}",
                cfg.wsig_layer
            );
            Some(new_layer)
        } else {
            None
        }
    } else {
        eprintln!(
            "[profile] migrated legacy schema v{schema} profile {}",
            super::super::ui::path(path)
        );
        Some(-1)
    };
    if let Some(new_layer) = next_layer {
        cfg.wsig_layer = new_layer;
        if let Err(e) = rewrite_profile_wsig_layer_atomic(path, new_layer) {
            eprintln!(
                "warning: could not persist migrated profile {}: {e}",
                super::super::ui::path(path)
            );
            // Do not stamp schema v2 if persisting the migrated JSON failed.
            return true;
        }
    }
    write_profile_schema_version(path, PROFILE_SCHEMA_VERSION);
    true
}

pub(super) fn apply_with_options(
    cfg: &mut Config,
    dir: &Path,
    wsig_layer_pinned: bool,
    n_layer_hint: Option<u32>,
) -> Result<i32> {
    if let Some(path) = env::var_os("FOVEA_KV_PROFILE").filter(|s| !s.is_empty()) {
        return load(cfg, Path::new(&path));
    }
    let path = cache_path(Path::new(&cfg.model_path), dir)?;
    match fs::symlink_metadata(&path) {
        Ok(_) => match load(cfg, &path) {
            Ok(delta) => {
                if !migrate_profile_file_if_legacy(&path, cfg, wsig_layer_pinned, n_layer_hint) {
                    eprintln!("[profile] loaded {}", super::super::ui::path(&path));
                }
                return Ok(delta);
            }
            Err(e) => eprintln!(
                "warning: rejected cached profile {}: {e}",
                super::super::ui::path(&path)
            ),
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => eprintln!("warning: {}: {e}", super::super::ui::path(&path)),
    }
    eprintln!("[profile] calibrating on CPU");
    let (delta, report) = calibrate(cfg)?;
    match store(cfg, &path, &report) {
        Ok(()) => eprintln!("[profile] saved {}", super::super::ui::path(&path)),
        Err(e) => eprintln!(
            "warning: could not cache profile {}: {e}",
            super::super::ui::path(&path)
        ),
    }
    Ok(delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_profile_migration_persists_to_disk_and_respects_pin() -> Result<()> {
        let dir = env::temp_dir().join(format!("anamnesis-prof-mig-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;

        // (a) Legacy v1.12 L30 on 36L without pin -> migrated to L12 and persisted on disk!
        let p36 = dir.join("qwen36.json");
        fs::write(&p36, "{\"wsig_layer\": 30, \"gaze_layer\": 18}\n")?;
        let mut cfg = Config::new("dummy.gguf");
        cfg.wsig_layer = 30;
        assert!(migrate_profile_file_if_legacy(&p36, &mut cfg, false, Some(36)));
        assert_eq!(cfg.wsig_layer, 12);
        assert_eq!(read_profile_schema_version(&p36), PROFILE_SCHEMA_VERSION);
        let disk = fs::read_to_string(&p36)?;
        assert!(disk.contains("\"wsig_layer\": 12"), "stale L30 remained on disk: {disk}");

        // Reloading with n_layer_hint = None now keeps persisted L12 (never reverts to L30).
        let mut reloaded = Config::new("dummy.gguf");
        reloaded.wsig_layer = 12;
        assert!(!migrate_profile_file_if_legacy(&p36, &mut reloaded, false, None));
        assert_eq!(reloaded.wsig_layer, 12);

        // Legacy v1.12 L23 on 28L without pin -> migrated to L9 and persisted!
        let p28 = dir.join("qwen28.json");
        fs::write(&p28, "{\"wsig_layer\": 23, \"gaze_layer\": 14}\n")?;
        let mut cfg28 = Config::new("dummy.gguf");
        cfg28.wsig_layer = 23;
        assert!(migrate_profile_file_if_legacy(&p28, &mut cfg28, false, Some(28)));
        assert_eq!(cfg28.wsig_layer, 9);
        assert!(fs::read_to_string(&p28)?.contains("\"wsig_layer\": 9"));

        // (b) wsig_layer_pinned = true preserves L30 through migration AND engine resolution!
        let p_pin = dir.join("pinned.json");
        fs::write(&p_pin, "{\"wsig_layer\": 30, \"gaze_layer\": 18}\n")?;
        let mut cfg_pin = Config::new("dummy.gguf");
        cfg_pin.wsig_layer = 30;
        assert!(!migrate_profile_file_if_legacy(&p_pin, &mut cfg_pin, true, Some(36)));
        assert_eq!(cfg_pin.wsig_layer, 30);
        assert_eq!(
            resolve_wsig_layer(30, None, true, false, false, Some(36))?,
            30
        );

        // (c) Explicit --wsig-layer 30 preserves 30 even when unpinned!
        assert_eq!(
            resolve_wsig_layer(12, Some(30), false, false, false, Some(36))?,
            30
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
