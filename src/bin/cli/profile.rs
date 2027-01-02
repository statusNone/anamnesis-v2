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

fn read_profile_meta(profile_path: &Path) -> (u32, Option<i32>) {
    let meta = profile_meta_path(profile_path);
    let Ok(s) = fs::read_to_string(&meta) else {
        return (1, None);
    };
    let mut schema = 1u32;
    let mut wsig_layer = None;
    for raw_line in s.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(v) = line.strip_prefix("schema=") {
            if let Ok(parsed) = v.trim().parse::<u32>() {
                schema = parsed;
            }
        } else if let Some(v) = line.strip_prefix("wsig_layer=") {
            if let Ok(parsed) = v.trim().parse::<i32>() {
                if parsed >= 0 {
                    wsig_layer = Some(parsed);
                }
            }
        } else if let Ok(parsed) = line.parse::<u32>() {
            schema = parsed;
        }
    }
    (schema, wsig_layer)
}

fn write_profile_meta_atomic(
    profile_path: &Path,
    version: u32,
    wsig_layer_override: Option<i32>,
) -> Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let meta = profile_meta_path(profile_path);
    let dir = meta.parent().ok_or("profile meta path missing parent")?;
    let tmp = dir.join(format!(
        ".profile-schema-{}-{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut body = format!("schema={version}\n");
    if let Some(layer) = wsig_layer_override.filter(|&l| l >= 0) {
        body.push_str(&format!("wsig_layer={layer}\n"));
    }
    let res = (|| -> Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(&tmp)?;
        f.write_all(body.as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp, &meta)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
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
        let _ = write_profile_meta_atomic(path, PROFILE_SCHEMA_VERSION, None);
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

pub(crate) fn resolve_wsig_layer(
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

/// Applies legacy `v1.12 -> v1.14` lower-spine migration (or replays a previously
/// persisted `.schema` sidecar `wsig_layer` override) WITHOUT ever modifying the
/// `fovea-kv`-integrity-checked `<profile>.json` file on disk.
pub(super) fn migrate_profile_file_if_legacy(
    path: &Path,
    cfg: &mut Config,
    wsig_layer_pinned: bool,
    n_layer_hint: Option<u32>,
) -> bool {
    if wsig_layer_pinned {
        return false;
    }
    let (schema, persisted_layer) = read_profile_meta(path);
    if schema >= PROFILE_SCHEMA_VERSION {
        if let Some(layer) = persisted_layer {
            cfg.wsig_layer = layer;
            eprintln!(
                "[profile] applied migrated lower-spine override L{layer} from {}",
                super::super::ui::path(&profile_meta_path(path))
            );
            return true;
        }
        return false;
    }
    if let Some(n_layer) = n_layer_hint {
        if is_legacy_upper_spine_layer(cfg.wsig_layer, n_layer) {
            let new_layer = (n_layer / 3) as i32;
            eprintln!(
                "[profile] migrated legacy schema v{schema} layer L{} -> lower-spine L{new_layer} (sidecar override)",
                cfg.wsig_layer
            );
            cfg.wsig_layer = new_layer;
            if let Err(e) = write_profile_meta_atomic(path, PROFILE_SCHEMA_VERSION, Some(new_layer)) {
                eprintln!(
                    "warning: could not persist profile sidecar {}: {e}",
                    super::super::ui::path(&profile_meta_path(path))
                );
            }
        } else if let Err(e) = write_profile_meta_atomic(path, PROFILE_SCHEMA_VERSION, None) {
            eprintln!(
                "warning: could not persist profile sidecar {}: {e}",
                super::super::ui::path(&profile_meta_path(path))
            );
        }
        return true;
    }
    // `n_layer_hint` is unknown on this load: clear legacy layer in memory without
    // stamping schema=2 or locking in `-1` so the next load with `n_layer_hint` migrates cleanly.
    eprintln!(
        "[profile] deferred legacy schema v{schema} migration for {} (unknown n_layer)",
        super::super::ui::path(path)
    );
    cfg.wsig_layer = -1;
    true
}

/// Loads an existing cached profile (or `FOVEA_KV_PROFILE`) if present without triggering
/// a new CPU calibration. Used by `setup --rosetta` to stay layer-aligned with `Engine::open`.
pub(crate) fn load_cached_if_present(
    cfg: &mut Config,
    dir: &Path,
    wsig_layer_pinned: bool,
    n_layer_hint: Option<u32>,
) -> Result<Option<i32>> {
    if let Some(path) = env::var_os("FOVEA_KV_PROFILE").filter(|s| !s.is_empty()) {
        return Ok(Some(load(cfg, Path::new(&path))?));
    }
    let path = cache_path(Path::new(&cfg.model_path), dir)?;
    match fs::symlink_metadata(&path) {
        Ok(_) => match load(cfg, &path) {
            Ok(delta) => {
                let _ = migrate_profile_file_if_legacy(&path, cfg, wsig_layer_pinned, n_layer_hint);
                Ok(Some(delta))
            }
            Err(e) => {
                eprintln!(
                    "warning: rejected cached profile {}: {e}",
                    super::super::ui::path(&path)
                );
                Ok(None)
            }
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => {
            eprintln!("warning: {}: {e}", super::super::ui::path(&path));
            Ok(None)
        }
    }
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
    use std::os::unix::fs::PermissionsExt;

    fn real_fovea_profile_json(n_layer: usize, peak_wsig_layer: usize, peak_gaze_layer: usize) -> String {
        let last_cand = (n_layer - 2).min((17 * n_layer) / 20);
        let first_cand = last_cand.min((2 * n_layer).div_ceil(5));
        let margins: Vec<String> = (0..n_layer)
            .map(|i| {
                if i < first_cand || i > last_cand {
                    "null".into()
                } else if i == peak_wsig_layer {
                    "0.2".into()
                } else {
                    "0.0".into()
                }
            })
            .collect();
        let gazes: Vec<String> = (0..n_layer)
            .map(|i| if i == peak_gaze_layer { "0.6".into() } else { "0.1".into() })
            .collect();
        let peak_gaze_depth = peak_gaze_layer as f64 / n_layer as f64;
        format!(
            "{{\n\
               \"schema\": \"fovea_calibration_v1\",\n\
               \"compatible\": true,\n\
               \"architecture\": \"synthetic\",\n\
               \"gguf_sha256\": \"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\",\n\
               \"n_layer\": {n_layer},\n\
               \"n_embd\": 64,\n\
               \"n_head\": 4,\n\
               \"n_head_kv\": 2,\n\
               \"n_ctx_train\": 512,\n\
               \"n_ctx\": 512,\n\
               \"rope_freq_base\": 10000,\n\
               \"rope_freq_scale\": 1,\n\
               \"rope_scaling\": \"none\",\n\
               \"sliding_window\": 0,\n\
               \"recurrent\": false,\n\
               \"hybrid\": false,\n\
               \"sharp_logit_error\": 0,\n\
               \"bokeh16_logit_error\": 0,\n\
               \"conservation_error\": 0.000001,\n\
               \"open_nvidia_fds\": 0,\n\
               \"gaze_metric\": \"rotated_target_minus_max\",\n\
               \"peak_gaze_layer\": {peak_gaze_layer},\n\
               \"peak_gaze_depth\": {peak_gaze_depth},\n\
               \"peak_wsig_layer\": {peak_wsig_layer},\n\
               \"per_layer_gaze\": [{}],\n\
               \"per_layer_wsig_margin\": [{}],\n\
               \"bokeh_tokens\": 20,\n\
               \"bokeh_sweep\": [\n\
                 {{\"delta\": 0, \"foreground\": 0.2, \"background\": 0.2, \"log_contrast\": 0, \"recall_probability\": 0.5, \"safe\": true}},\n\
                 {{\"delta\": 256, \"foreground\": 0.4, \"background\": 0.2, \"log_contrast\": 0.69314717806, \"recall_probability\": 0.4, \"safe\": true}}\n\
               ],\n\
               \"recommended_bokeh_delta\": 256,\n\
               \"question_mass\": [0.1, 0.3],\n\
               \"instruction_mass\": [0.2, 0.6],\n\
               \"slot_primacy_bias\": [0.25, 0.75]\n\
             }}\n",
            gazes.join(", "),
            margins.join(", ")
        )
    }

    #[test]
    fn legacy_profile_migration_uses_sidecar_leaves_json_untouched_and_respects_pin() -> Result<()> {
        let dir = env::temp_dir().join(format!("anamnesis-prof-mig-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;

        // (a) Real fovea-kv format legacy v1.12 L30 on 36L without pin ->
        // migrates to L12 via `.schema` sidecar, leaves JSON 100% byte-identical!
        let p36 = dir.join("qwen36.json");
        let raw36 = real_fovea_profile_json(36, 30, 18);
        fs::write(&p36, &raw36)?;
        let mut cfg = Config::new("dummy.gguf");
        cfg.wsig_layer = 30;
        assert!(migrate_profile_file_if_legacy(&p36, &mut cfg, false, Some(36)));
        assert_eq!(cfg.wsig_layer, 12);
        assert_eq!(fs::read_to_string(&p36)?, raw36, "fovea-kv JSON must stay byte-identical");
        let meta36 = profile_meta_path(&p36);
        assert_eq!(fs::read_to_string(&meta36)?, "schema=2\nwsig_layer=12\n");
        assert_eq!(fs::metadata(&meta36)?.permissions().mode() & 0o777, 0o644);
        assert_eq!(read_profile_meta(&p36), (PROFILE_SCHEMA_VERSION, Some(12)));

        // Reloading with n_layer_hint = None (starting from fovea-kv's peak_wsig_layer=30)
        // MUST reapply the persisted L12 override!
        let mut reloaded = Config::new("dummy.gguf");
        reloaded.wsig_layer = 30;
        assert!(migrate_profile_file_if_legacy(&p36, &mut reloaded, false, None));
        assert_eq!(reloaded.wsig_layer, 12);

        // Real fovea-kv format legacy v1.12 L23 on 28L without pin -> L9 sidecar, JSON untouched!
        let p28 = dir.join("qwen28.json");
        let raw28 = real_fovea_profile_json(28, 23, 14);
        fs::write(&p28, &raw28)?;
        let mut cfg28 = Config::new("dummy.gguf");
        cfg28.wsig_layer = 23;
        assert!(migrate_profile_file_if_legacy(&p28, &mut cfg28, false, Some(28)));
        assert_eq!(cfg28.wsig_layer, 9);
        assert_eq!(fs::read_to_string(&p28)?, raw28);
        assert_eq!(fs::read_to_string(profile_meta_path(&p28))?, "schema=2\nwsig_layer=9\n");

        // (b) wsig_layer_pinned = true preserves L30 even when a `.schema` sidecar exists!
        let mut cfg_pin_after = Config::new("dummy.gguf");
        cfg_pin_after.wsig_layer = 30;
        assert!(!migrate_profile_file_if_legacy(&p36, &mut cfg_pin_after, true, None));
        assert_eq!(cfg_pin_after.wsig_layer, 30);

        let p_pin = dir.join("pinned.json");
        fs::write(&p_pin, real_fovea_profile_json(36, 30, 18))?;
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

    #[test]
    fn real_fovea_profile_stays_loadable_by_native_loader_after_migration() -> Result<()> {
        let dir = env::temp_dir().join(format!("anamnesis-prof-native-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let model = dir.join("model.gguf");
        fs::write(&model, b"abc")?; // sha256 = ba7816bf... matching synthetic.fovea.json!
        let prof_dir = dir.join("profiles");
        fs::create_dir_all(&prof_dir)?;
        let path = cache_path(&model, &prof_dir)?;
        let raw = real_fovea_profile_json(36, 30, 18);
        fs::write(&path, &raw)?;

        // First load with n_layer_hint = Some(36) migrates 30 -> 12 via sidecar.
        let mut cfg1 = Config::new(model.to_str().ok_or("utf8")?);
        let d1 = apply_with_options(&mut cfg1, &prof_dir, false, Some(36))?;
        assert_eq!(d1, 256);
        assert_eq!(cfg1.wsig_layer, 12);
        assert_eq!(fs::read_to_string(&path)?, raw);
        assert_eq!(
            fs::read_to_string(profile_meta_path(&path))?,
            "schema=2\nwsig_layer=12\n"
        );

        // Second load with n_layer_hint = None STILL loads via native fovea_kv_load_profile
        // (zero Corrupt error!) and reapplies L12 from `.schema`!
        let mut cfg2 = Config::new(model.to_str().ok_or("utf8")?);
        let d2 = apply_with_options(&mut cfg2, &prof_dir, false, None)?;
        assert_eq!(d2, 256);
        assert_eq!(cfg2.wsig_layer, 12);

        // Third load with wsig_layer_pinned = true preserves L30 from the untouched JSON!
        let mut cfg3 = Config::new(model.to_str().ok_or("utf8")?);
        let d3 = apply_with_options(&mut cfg3, &prof_dir, true, None)?;
        assert_eq!(d3, 256);
        assert_eq!(cfg3.wsig_layer, 30);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
