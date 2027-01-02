// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Separate `0600` append-only vanilla multi-read state telemetry logger.
//!
//! Strictly writes numeric/vector state signatures and outcome metadata ONLY —
//! **ZERO raw user prose, ZERO prompt text, ZERO file contents.**

use crate::error::{Error, Result};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_NOFOLLOW: i32 = 0o100000;

/// Default telemetry JSONL path (`~/.local/share/anamnesis/state_reads.jsonl`).
pub fn default_state_telemetry_path() -> Result<PathBuf> {
    let base = env::var_os("XDG_DATA_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("HOME")
                .filter(|p| !p.is_empty())
                .map(|h| PathBuf::from(h).join(".local/share"))
        })
        .ok_or_else(|| Error::InvalidArg("HOME is unset; cannot resolve telemetry path".into()))?;
    Ok(base.join("anamnesis").join("state_reads.jsonl"))
}

/// Strictly numeric/structural multi-read state telemetry record (zero prose).
#[derive(Debug, Clone)]
pub struct StateReadRecord {
    pub ts_ms: u64,
    pub bank: String,
    pub basin_id: Option<String>,
    pub wpk_norm: f32,
    pub csls_score: f32,
    pub z_score: f32,
    pub ema_cos: f32,
    pub gaze_score: f32,
    pub energy_dustbin: f32,
    pub mounted: bool,
    pub outcome: String,
}

impl StateReadRecord {
    pub fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    fn sanitize_token(raw: &str, max_len: usize) -> String {
        raw.chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '/'))
            .take(max_len)
            .collect()
    }

    fn fmt_num(v: f32) -> String {
        if v.is_finite() {
            format!("{v:.6}")
        } else {
            "0.0".into()
        }
    }

    /// Formats a single JSONL line guaranteed to contain zero raw prose or control chars.
    pub fn to_jsonl_line(&self) -> String {
        let bank = Self::sanitize_token(&self.bank, 64);
        let basin = match self.basin_id.as_deref() {
            Some(b) => format!("\"{}\"", Self::sanitize_token(b, 64)),
            None => "null".into(),
        };
        let outcome = Self::sanitize_token(&self.outcome, 32);
        format!(
            "{{\"ts\":{},\"bank\":\"{}\",\"basin_id\":{},\"wpk_norm\":{},\"csls_score\":{},\"z_score\":{},\"ema_cos\":{},\"gaze_score\":{},\"energy_dustbin\":{},\"mounted\":{},\"outcome\":\"{}\"}}\n",
            self.ts_ms,
            bank,
            basin,
            Self::fmt_num(self.wpk_norm),
            Self::fmt_num(self.csls_score),
            Self::fmt_num(self.z_score),
            Self::fmt_num(self.ema_cos),
            Self::fmt_num(self.gaze_score),
            Self::fmt_num(self.energy_dustbin),
            if self.mounted { "true" } else { "false" },
            outcome,
        )
    }
}

/// Append-only `0600` `O_NOFOLLOW` telemetry writer.
#[derive(Debug, Clone)]
pub struct StateTelemetryLog {
    path: PathBuf,
}

impl StateTelemetryLog {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends a single numeric telemetry record, creating parent directories if needed
    /// and enforcing strict `0600` file permissions and `O_NOFOLLOW`.
    pub fn append(&self, rec: &StateReadRecord) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)
                    .map_err(|e| Error::Io {
                        context: format!("create telemetry dir {}", parent.display()),
                        detail: e.to_string(),
                    })?;
            }
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW)
            .open(&self.path)
            .map_err(|e| Error::Io {
                context: format!("open telemetry {}", self.path.display()),
                detail: e.to_string(),
            })?;
        let meta = f.metadata().map_err(|e| Error::Io {
            context: format!("stat telemetry {}", self.path.display()),
            detail: e.to_string(),
        })?;
        if !meta.is_file() {
            return Err(Error::InvalidArg("telemetry path must be a regular file".into()));
        }
        let mode = meta.permissions().mode();
        if mode & 0o077 != 0 {
            f.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|e| Error::Io {
                    context: format!("chmod 0600 telemetry {}", self.path.display()),
                    detail: e.to_string(),
                })?;
        }
        let line = rec.to_jsonl_line();
        f.write_all(line.as_bytes()).map_err(|e| Error::Io {
            context: format!("write telemetry {}", self.path.display()),
            detail: e.to_string(),
        })?;
        Ok(())
    }
}
