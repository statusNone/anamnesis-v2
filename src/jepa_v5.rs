// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-Rust native 256-D `JEPA v5` (`JPV50001`) projector loader, SHA-256 verifier,
//! and forward-pass inference engine (zero `crates.io` deps, zero CUDA).

use crate::error::{Error, Result};
use crate::hash::{f16_to_f32, hex_encode, sha256_bytes};
use crate::semantic::JEPA_DIM;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// Binary magic for compact `JEPA v5` checkpoints (`winner.f4.bin`, `winner.f2.bin`).
pub const JEPA_V5_MAGIC: &[u8; 8] = b"JPV50001";
/// Precision flag: IEEE-754 FP32 (`1,054,744 B` = `1.006 MiB`).
pub const JEPA_V5_PREC_F32: u32 = 1;
/// Precision flag: IEEE-754 FP16 (`527,384 B` = `0.503 MiB`).
pub const JEPA_V5_PREC_F16: u32 = 2;
/// Native `W_PK` input dimension.
pub const JEPA_V5_IN_DIM: usize = 256;
/// SwiGLU hidden width.
pub const JEPA_V5_HIDDEN_DIM: usize = 128;
/// Projected output dimension (matches `JEPA_DIM = 512`).
pub const JEPA_V5_OUT_DIM: usize = JEPA_DIM;
/// Exact byte size of sealed FP32 `winner.f4.bin`.
pub const JEPA_V5_F32_BYTES: usize = 1_054_744;
/// Exact byte size of sealed FP16 `winner.f2.bin`.
pub const JEPA_V5_F16_BYTES: usize = 527_384;
/// Sealed SHA-256 of `jepa-v5-wpk256/models/winner.f4.bin`.
pub const SEALED_JEPA_V5_F32_SHA256: &str =
    "cbfa5d20fe3f721a0cc815e64d9daa959efae8f71f569fbd646092433b5df9f8";
/// Sealed SHA-256 of `jepa-v5-wpk256/models/winner.f2.bin`.
pub const SEALED_JEPA_V5_F16_SHA256: &str =
    "28d7d2960d6068b05380bd0532d433169579bc5156237ed5bbffdfb8dfeb125f";
/// Embedded clean public-corpus sealed `1.006 MiB` `JEPA v5` (`winner.f4.bin`) checkpoint.
pub const BUNDLED_JEPA_V5_F32_BYTES: &[u8] = include_bytes!("../assets/jepa-v5-wpk256.f4.bin");

const LN_EPS: f64 = 1e-5;
const L2_EPS: f64 = 1e-6;
const MAX_CHECKPOINT_BYTES: u64 = 4 * 1024 * 1024;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_NOFOLLOW: i32 = 0o100000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JepaV5Precision {
    F32,
    F16,
}

impl JepaV5Precision {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    pub fn expected_file_bytes(self) -> usize {
        match self {
            Self::F32 => JEPA_V5_F32_BYTES,
            Self::F16 => JEPA_V5_F16_BYTES,
        }
    }

    pub fn sealed_sha256(self) -> &'static str {
        match self {
            Self::F32 => SEALED_JEPA_V5_F32_SHA256,
            Self::F16 => SEALED_JEPA_V5_F16_SHA256,
        }
    }
}

/// Pure-Rust native `256-D -> 512-D` `JEPA v5` SwiGLU residual projector.
#[derive(Debug, Clone)]
pub struct JepaV5Projector {
    precision: JepaV5Precision,
    sha256_hex: String,
    in_norm_w: Vec<f32>,
    in_norm_b: Vec<f32>,
    skip_w: Vec<f32>,
    gate_w: Vec<f32>,
    up_w: Vec<f32>,
    down_w: Vec<f32>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
}

fn read_u32_le(raw: &[u8], off: usize) -> Result<u32> {
    let b = raw
        .get(off..off + 4)
        .ok_or_else(|| Error::CorruptFormat("truncated JPV50001 header".into()))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn decode_f16_finite(bits: u16) -> Result<f32> {
    if (bits & 0x7c00) == 0x7c00 {
        return Err(Error::CorruptFormat(format!(
            "non-finite binary16 weight 0x{bits:04x} in JPV50001"
        )));
    }
    let v = f16_to_f32(bits);
    if !v.is_finite() {
        return Err(Error::CorruptFormat("non-finite decoded weight".into()));
    }
    Ok(v)
}

fn encode_f16_rne(x: f32) -> u16 {
    let bits = x.clamp(-65504.0, 65504.0).to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    if exp < -25 {
        return sign;
    }
    let mant = bits & 0x7fffff;
    let (base, sig, shift) = if exp < -14 {
        (0u32, mant | 0x800000, (-exp - 1) as u32)
    } else {
        (((exp + 15) as u32) << 10, mant, 13u32)
    };
    let trunc = sig >> shift;
    let rem = sig & ((1u32 << shift) - 1);
    let mid = 1u32 << (shift - 1);
    let inc = u32::from(rem > mid || (rem == mid && (trunc & 1) == 1));
    sign | (base + trunc + inc) as u16
}

fn read_regular_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
        .map_err(|e| Error::Io {
            context: format!("open jepa-v5 {}", path.display()),
            detail: e.to_string(),
        })?;
    let meta = f.metadata().map_err(|e| Error::Io {
        context: format!("stat jepa-v5 {}", path.display()),
        detail: e.to_string(),
    })?;
    if !meta.is_file() {
        return Err(Error::InvalidArg("jepa-v5 checkpoint must be a regular file".into()));
    }
    if meta.len() > limit {
        return Err(Error::InvalidArg(format!(
            "jepa-v5 checkpoint exceeds {limit} bytes"
        )));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    (&mut f)
        .take(limit + 1)
        .read_to_end(&mut buf)
        .map_err(|e| Error::Io {
            context: format!("read jepa-v5 {}", path.display()),
            detail: e.to_string(),
        })?;
    if buf.len() as u64 > limit {
        return Err(Error::InvalidArg(format!(
            "jepa-v5 checkpoint exceeds {limit} bytes"
        )));
    }
    Ok(buf)
}

impl JepaV5Projector {
    /// Parses a `JPV50001` compact checkpoint buffer strictly validating magic,
    /// precision, dimensions, payload length, and finite weights.
    pub fn from_bytes(raw: &[u8], expected_sha256: Option<&str>) -> Result<Self> {
        if raw.len() < 24 || &raw[..8] != JEPA_V5_MAGIC {
            return Err(Error::CorruptFormat(
                "invalid JPV50001 magic or truncated header".into(),
            ));
        }
        let sha256_hex = hex_encode(&sha256_bytes(raw));
        if let Some(exp) = expected_sha256 {
            if !sha256_hex.eq_ignore_ascii_case(exp.trim()) {
                return Err(Error::CorruptFormat(format!(
                    "JPV50001 SHA-256 mismatch: got {sha256_hex}, expected {exp}"
                )));
            }
        }
        let precision = match read_u32_le(raw, 8)? {
            JEPA_V5_PREC_F32 => JepaV5Precision::F32,
            JEPA_V5_PREC_F16 => JepaV5Precision::F16,
            other => {
                return Err(Error::CorruptFormat(format!(
                    "unsupported JPV50001 precision code {other}"
                )));
            }
        };
        let in_dim = read_u32_le(raw, 12)? as usize;
        let hidden_dim = read_u32_le(raw, 16)? as usize;
        let out_dim = read_u32_le(raw, 20)? as usize;
        if (in_dim, hidden_dim, out_dim) != (JEPA_V5_IN_DIM, JEPA_V5_HIDDEN_DIM, JEPA_V5_OUT_DIM) {
            return Err(Error::CorruptFormat(format!(
                "unsupported JPV50001 dims ({in_dim}, {hidden_dim}, {out_dim})"
            )));
        }
        let width = precision.elem_bytes();
        let mut cursor = 24usize;
        let mut take_vec = |count: usize| -> Result<Vec<f32>> {
            let nbytes = count
                .checked_mul(width)
                .ok_or_else(|| Error::CorruptFormat("JPV50001 tensor size overflow".into()))?;
            let end = cursor
                .checked_add(nbytes)
                .ok_or_else(|| Error::CorruptFormat("JPV50001 offset overflow".into()))?;
            let slice = raw
                .get(cursor..end)
                .ok_or_else(|| Error::CorruptFormat("truncated JPV50001 tensor payload".into()))?;
            cursor = end;
            let mut out = Vec::with_capacity(count);
            for chunk in slice.chunks_exact(width) {
                let v = if width == 4 {
                    let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !f.is_finite() {
                        return Err(Error::CorruptFormat("non-finite FP32 weight in JPV50001".into()));
                    }
                    f
                } else {
                    decode_f16_finite(u16::from_le_bytes([chunk[0], chunk[1]]))?
                };
                out.push(v);
            }
            Ok(out)
        };
        let in_norm_w = take_vec(JEPA_V5_IN_DIM)?;
        let in_norm_b = take_vec(JEPA_V5_IN_DIM)?;
        let skip_w = take_vec(JEPA_V5_OUT_DIM * JEPA_V5_IN_DIM)?;
        let gate_w = take_vec(JEPA_V5_HIDDEN_DIM * JEPA_V5_IN_DIM)?;
        let up_w = take_vec(JEPA_V5_HIDDEN_DIM * JEPA_V5_IN_DIM)?;
        let down_w = take_vec(JEPA_V5_OUT_DIM * JEPA_V5_HIDDEN_DIM)?;
        let out_norm_w = take_vec(JEPA_V5_OUT_DIM)?;
        let out_norm_b = take_vec(JEPA_V5_OUT_DIM)?;
        if cursor != raw.len() {
            return Err(Error::CorruptFormat(format!(
                "unexpected trailing bytes in JPV50001: {} extra",
                raw.len() - cursor
            )));
        }
        Ok(Self {
            precision,
            sha256_hex,
            in_norm_w,
            in_norm_b,
            skip_w,
            gate_w,
            up_w,
            down_w,
            out_norm_w,
            out_norm_b,
        })
    }

    /// Loads a `JPV50001` file with `O_NOFOLLOW`, bounded read, and optional SHA-256 verification.
    pub fn load(path: impl AsRef<Path>, expected_sha256: Option<&str>) -> Result<Self> {
        let raw = read_regular_bounded(path.as_ref(), MAX_CHECKPOINT_BYTES)?;
        Self::from_bytes(&raw, expected_sha256)
    }

    /// Loads a sealed `JPV50001` checkpoint matching either the FP32 or FP16 pinned SHA-256.
    pub fn load_sealed(path: impl AsRef<Path>) -> Result<Self> {
        let raw = read_regular_bounded(path.as_ref(), MAX_CHECKPOINT_BYTES)?;
        let model = Self::from_bytes(&raw, None)?;
        let expected = model.precision.sealed_sha256();
        if !model.sha256_hex.eq_ignore_ascii_case(expected) {
            return Err(Error::CorruptFormat(format!(
                "JPV50001 sealed SHA-256 mismatch: got {}, expected {expected}",
                model.sha256_hex
            )));
        }
        Ok(model)
    }

    /// Serializes the projector into `JPV50001` bytes at the requested precision.
    pub fn to_bytes(&self, precision: JepaV5Precision) -> Vec<u8> {
        let mut out = Vec::with_capacity(precision.expected_file_bytes());
        out.extend_from_slice(JEPA_V5_MAGIC);
        let code = match precision {
            JepaV5Precision::F32 => JEPA_V5_PREC_F32,
            JepaV5Precision::F16 => JEPA_V5_PREC_F16,
        };
        out.extend_from_slice(&code.to_le_bytes());
        out.extend_from_slice(&(JEPA_V5_IN_DIM as u32).to_le_bytes());
        out.extend_from_slice(&(JEPA_V5_HIDDEN_DIM as u32).to_le_bytes());
        out.extend_from_slice(&(JEPA_V5_OUT_DIM as u32).to_le_bytes());
        for slice in [
            &self.in_norm_w,
            &self.in_norm_b,
            &self.skip_w,
            &self.gate_w,
            &self.up_w,
            &self.down_w,
            &self.out_norm_w,
            &self.out_norm_b,
        ] {
            for &v in slice {
                match precision {
                    JepaV5Precision::F32 => out.extend_from_slice(&v.to_le_bytes()),
                    JepaV5Precision::F16 => out.extend_from_slice(&encode_f16_rne(v).to_le_bytes()),
                }
            }
        }
        out
    }

    /// Builds a deterministic synthetic projector for unit/E2E tests (zero external files).
    pub fn deterministic_for_test(seed: u64) -> Self {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = |scale: f32| -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let in_norm_w = vec![1.0f32; JEPA_V5_IN_DIM];
        let in_norm_b = vec![0.0f32; JEPA_V5_IN_DIM];
        let skip_w = (0..JEPA_V5_OUT_DIM * JEPA_V5_IN_DIM)
            .map(|_| next(0.08))
            .collect();
        let gate_w = (0..JEPA_V5_HIDDEN_DIM * JEPA_V5_IN_DIM)
            .map(|_| next(0.06))
            .collect();
        let up_w = (0..JEPA_V5_HIDDEN_DIM * JEPA_V5_IN_DIM)
            .map(|_| next(0.06))
            .collect();
        let down_w = (0..JEPA_V5_OUT_DIM * JEPA_V5_HIDDEN_DIM)
            .map(|_| next(0.06))
            .collect();
        let out_norm_w = vec![1.0f32; JEPA_V5_OUT_DIM];
        let out_norm_b = vec![0.0f32; JEPA_V5_OUT_DIM];
        let tmp = Self {
            precision: JepaV5Precision::F32,
            sha256_hex: String::new(),
            in_norm_w,
            in_norm_b,
            skip_w,
            gate_w,
            up_w,
            down_w,
            out_norm_w,
            out_norm_b,
        };
        let bytes = tmp.to_bytes(JepaV5Precision::F32);
        let sha256_hex = hex_encode(&sha256_bytes(&bytes));
        Self { sha256_hex, ..tmp }
    }

    pub fn precision(&self) -> JepaV5Precision {
        self.precision
    }

    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    /// Exact forward pass matching `jepa-v5-wpk256/src/scorer.rs` (`f64` reductions,
    /// `LN_EPS = 1e-5`, `L2_EPS = 1e-6`, L2-normalized `512-D` output).
    pub fn forward(&self, x: &[f32]) -> Result<[f32; JEPA_V5_OUT_DIM]> {
        if x.len() != JEPA_V5_IN_DIM || x.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArg(format!(
                "JEPA v5 forward expects {JEPA_V5_IN_DIM} finite f32 values"
            )));
        }
        let inv_in = 1.0 / (JEPA_V5_IN_DIM as f64);
        let mean: f64 = x.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_in;
        let var: f64 = x
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_in;
        let inv_std = 1.0 / (var + LN_EPS).sqrt();
        let mut h = [0.0f32; JEPA_V5_IN_DIM];
        for i in 0..JEPA_V5_IN_DIM {
            let norm = (f64::from(x[i]) - mean) * inv_std;
            h[i] = (norm * f64::from(self.in_norm_w[i]) + f64::from(self.in_norm_b[i])) as f32;
        }

        let mut mid = [0.0f32; JEPA_V5_HIDDEN_DIM];
        for (r, mid_r) in mid.iter_mut().enumerate() {
            let off = r * JEPA_V5_IN_DIM;
            let mut g = 0.0f64;
            let mut u = 0.0f64;
            for (c, &hc_f) in h.iter().enumerate() {
                let hc = f64::from(hc_f);
                g += f64::from(self.gate_w[off + c]) * hc;
                u += f64::from(self.up_w[off + c]) * hc;
            }
            let silu = g / (1.0 + (-g).exp());
            *mid_r = (silu * u) as f32;
        }

        let mut y = [0.0f64; JEPA_V5_OUT_DIM];
        for (r, y_r) in y.iter_mut().enumerate() {
            let off_s = r * JEPA_V5_IN_DIM;
            let mut s = 0.0f64;
            for (c, &hc_f) in h.iter().enumerate() {
                s += f64::from(self.skip_w[off_s + c]) * f64::from(hc_f);
            }
            let off_d = r * JEPA_V5_HIDDEN_DIM;
            let mut d = 0.0f64;
            for (c, &mc_f) in mid.iter().enumerate() {
                d += f64::from(self.down_w[off_d + c]) * f64::from(mc_f);
            }
            *y_r = s + d;
        }

        let inv_out = 1.0 / (JEPA_V5_OUT_DIM as f64);
        let ym: f64 = y.iter().sum::<f64>() * inv_out;
        let yv: f64 = y
            .iter()
            .map(|&v| {
                let d = v - ym;
                d * d
            })
            .sum::<f64>()
            * inv_out;
        let yinv = 1.0 / (yv + LN_EPS).sqrt();
        let mut z = [0.0f64; JEPA_V5_OUT_DIM];
        let mut nsq = 0.0f64;
        for i in 0..JEPA_V5_OUT_DIM {
            let v =
                (y[i] - ym) * yinv * f64::from(self.out_norm_w[i]) + f64::from(self.out_norm_b[i]);
            z[i] = v;
            nsq += v * v;
        }
        let inv_n = 1.0 / nsq.sqrt().max(L2_EPS);
        let mut out = [0.0f32; JEPA_V5_OUT_DIM];
        for i in 0..JEPA_V5_OUT_DIM {
            out[i] = (z[i] * inv_n) as f32;
        }
        Ok(out)
    }

    /// Projects a batch of `256-D` `W_PK` vectors into L2-normalized `512-D` embeddings.
    pub fn forward_batch(&self, inputs: &[[f32; JEPA_V5_IN_DIM]]) -> Result<Vec<[f32; JEPA_V5_OUT_DIM]>> {
        inputs.iter().map(|v| self.forward(v)).collect()
    }
}

/// Default models directory (`$XDG_DATA_HOME/anamnesis/models` or `~/.local/share/anamnesis/models`).
pub fn default_models_dir() -> Result<PathBuf> {
    let base = env::var_os("XDG_DATA_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("HOME")
                .filter(|p| !p.is_empty())
                .map(|h| PathBuf::from(h).join(".local/share"))
        })
        .ok_or_else(|| Error::InvalidArg("HOME is unset; cannot locate models directory".into()))?;
    Ok(base.join("anamnesis").join("models"))
}

/// Candidate filenames searched in order inside a models cache directory.
pub const JEPA_V5_FILENAMES: &[&str] = &[
    "jepa-v5-wpk256.f4.bin",
    "winner.f4.bin",
    "jepa-v5-wpk256.f2.bin",
    "winner.f2.bin",
];

/// Discovers a local `JPV50001` checkpoint inside `dir` (returns `Ok(None)` if absent).
/// Validates magic, dimensions, and SHA-256 against the sealed manifest when `require_sealed` is true.
pub fn discover_jepa_v5(dir: &Path, require_sealed: bool) -> Result<Option<(PathBuf, JepaV5Projector)>> {
    for name in JEPA_V5_FILENAMES {
        let candidate = dir.join(name);
        if candidate.is_file() {
            let model = if require_sealed {
                JepaV5Projector::load_sealed(&candidate)?
            } else {
                JepaV5Projector::load(&candidate, None)?
            };
            return Ok(Some((candidate, model)));
        }
    }
    Ok(None)
}

/// Deterministic `512-D` or arbitrary-dim unit vector -> `256-D` unit `W_PK` folding helper.
/// Native `256-D` inputs are L2-normalized directly without folding.
pub fn to_wpk256_unit(v: &[f32]) -> [f32; JEPA_V5_IN_DIM] {
    let mut out = [0.0f32; JEPA_V5_IN_DIM];
    if v.is_empty() {
        out[0] = 1.0;
        return out;
    }
    if v.len() == JEPA_V5_IN_DIM {
        let mut nsq = 0.0f64;
        for (i, &x) in v.iter().enumerate() {
            if x.is_finite() {
                out[i] = x;
                nsq += f64::from(x) * f64::from(x);
            }
        }
        let n = nsq.sqrt();
        if n > 1e-12 {
            let inv = (1.0 / n) as f32;
            for x in &mut out {
                *x *= inv;
            }
        } else {
            out[0] = 1.0;
        }
        return out;
    }
    // Deterministic energy-preserving folding for 512-D (or general D) routing sketches.
    let mut acc = [0.0f64; JEPA_V5_IN_DIM];
    for (i, &x) in v.iter().enumerate() {
        if x.is_finite() {
            let slot = i % JEPA_V5_IN_DIM;
            let sign = if (i / JEPA_V5_IN_DIM).is_multiple_of(2) { 1.0 } else { -1.0 };
            acc[slot] += sign * f64::from(x);
        }
    }
    let nsq: f64 = acc.iter().map(|d| d * d).sum();
    let n = nsq.sqrt();
    if n > 1e-12 {
        for (i, &d) in acc.iter().enumerate() {
            out[i] = (d / n) as f32;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

/// Loads the bundled sealed `1.006 MiB` `JEPA v5` checkpoint embedded from `assets/`,
/// strictly verifying its pinned SHA-256.
pub fn load_bundled_jepa_v5() -> Result<JepaV5Projector> {
    JepaV5Projector::from_bytes(BUNDLED_JEPA_V5_F32_BYTES, Some(SEALED_JEPA_V5_F32_SHA256))
}

/// Discovers a local `JPV50001` checkpoint inside `dir`. If a file is present in `dir`,
/// it is verified strictly (never silently masked by fallback when `require_sealed` is true).
/// If no file exists in `dir`, loads the bundled sealed checkpoint from `assets/`.
pub fn discover_jepa_v5_or_bundled(
    dir: Option<&Path>,
    require_sealed: bool,
) -> Result<(Option<PathBuf>, JepaV5Projector)> {
    if let Some(d) = dir {
        if let Some((path, model)) = discover_jepa_v5(d, require_sealed)? {
            return Ok((Some(path), model));
        }
    }
    Ok((None, load_bundled_jepa_v5()?))
}

/// Provisions the bundled sealed `jepa-v5-wpk256.f4.bin` into `dir` (`0700` dir, `0600` file)
/// if no `jepa-v5` file is already installed there.
pub fn provision_bundled_jepa_v5(dir: &Path) -> Result<PathBuf> {
    let dest = dir.join(JEPA_V5_FILENAMES[0]);
    if dest.is_file() {
        let _ = JepaV5Projector::load_sealed(&dest)?;
        return Ok(dest);
    }
    let _ = load_bundled_jepa_v5()?;
    write_atomic_0600(&dest, BUNDLED_JEPA_V5_F32_BYTES)?;
    Ok(dest)
}

/// Ensures `dir` exists with `0700` permissions (helper for model/passport cache writes).
pub fn ensure_private_dir(dir: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    if !dir.exists() {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| Error::Io {
                context: format!("create private dir {}", dir.display()),
                detail: e.to_string(),
            })?;
    }
    let meta = fs::symlink_metadata(dir).map_err(|e| Error::Io {
        context: format!("stat private dir {}", dir.display()),
        detail: e.to_string(),
    })?;
    if meta.is_dir() && (meta.permissions().mode() & 0o077 != 0) {
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| Error::Io {
            context: format!("chmod 0700 private dir {}", dir.display()),
            detail: e.to_string(),
        })?;
    }
    Ok(())
}

/// Writes raw bytes atomically with `0600` mode (helper for model cache writes).
pub fn write_atomic_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let parent = path
        .parent()
        .ok_or_else(|| Error::InvalidArg("missing parent directory".into()))?;
    ensure_private_dir(parent)?;
    let tmp = parent.join(format!(
        ".tmp-{}-{}.part",
        std::process::id(),
        path.file_name().and_then(|s| s.to_str()).unwrap_or("file")
    ));
    let mut f = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| Error::Io {
            context: format!("create temp {}", tmp.display()),
            detail: e.to_string(),
        })?;
    if let Err(e) = f.write_all(bytes).and_then(|()| f.sync_all()) {
        let _ = fs::remove_file(&tmp);
        return Err(Error::Io {
            context: format!("write temp {}", tmp.display()),
            detail: e.to_string(),
        });
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        Error::Io {
            context: format!("rename {}", path.display()),
            detail: e.to_string(),
        }
    })
}
