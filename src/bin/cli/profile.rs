// SPDX-License-Identifier: MIT
use super::{calibrate, Config, Result};
use anamnesis_v2::hash::{hex_encode, sha256_parts};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

fn cache_path(model: &Path, dir: &Path) -> Result<PathBuf> {
    let file = File::open(model)?;
    let len = file.metadata()?.len();
    let size = len.min(65536) as usize;
    let mut first = vec![0; size];
    let mut last = vec![0; size];
    file.read_exact_at(&mut first, 0)?;
    file.read_exact_at(&mut last, len - size as u64)?;
    let digest = sha256_parts(&[&len.to_le_bytes(), &first, &last]);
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
    Ok(dir.join(format!("{stem}-{}.json", hex_encode(&digest[..8]))))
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
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

pub(super) fn apply(cfg: &mut Config, dir: &Path) -> Result<i32> {
    if let Some(path) = env::var_os("FOVEA_KV_PROFILE").filter(|s| !s.is_empty()) {
        return load(cfg, Path::new(&path));
    }
    let path = cache_path(Path::new(&cfg.model_path), dir)?;
    match fs::symlink_metadata(&path) {
        Ok(_) => match load(cfg, &path) {
            Ok(delta) => {
                eprintln!("[profile] loaded {}", super::super::ui::path(&path));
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
