// SPDX-License-Identifier: MIT
//! Optional Pluggable Good-View JEPA (`W_sig -> D=512`) Projector & Lex-Gated Hybrid Fusion.
//!
//! Zero external crates.io dependencies, zero runtime panics/unwraps, and strict fail-closed
//! binary loading (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat S_ISREG` + bounded read +
//! header-and-payload CRC-32 / strict safetensors layout + finite & non-degenerate weight validation).
//!
//! Supports:
//! - Sealed `ANMJ0001` binary weights (`F32` or `BF16` payload; IEEE CRC-32 covers header `0..36`
//!   and payload `40..`).
//! - Direct `.safetensors` checkpoints (`in_norm.weight`, `linear.weight`, `mlp_fc1.weight`,
//!   `mlp_fc2.weight`, `resid_scale`) with strict JSON validation and exact contiguous `0..body.len()`
//!   non-overlapping tensor coverage.
//! - Compact FP32 `dense_swiglu_v2` checkpoints and Lex-Gated hybrid fusion with Key A2.

use crate::error::{Error, Result};
use crate::hash::{crc32_ieee_parts, f32_to_f16, Sha256};
use crate::posix_io::path_to_strict_utf8;
use crate::semantic::JEPA_DIM;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs::File;
use std::io::{self, Read};
use std::os::raw::{c_char, c_int};
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::FromRawFd;
use std::path::Path;

pub const ANMJ_MAGIC: &[u8; 8] = b"ANMJ0001";
pub const ANMJ_VERSION: u32 = 1;
pub const ANMJ_HEADER_BYTES: usize = 40;
pub const ANMJ_DTYPE_F32: u32 = 0;
pub const ANMJ_DTYPE_BF16: u32 = 1;

pub const JEPA_DEFAULT_RMS_EPS: f32 = 1e-6;
pub const JEPA_MAX_DIM: usize = 16_384;
pub const JEPA_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const SAFETENSORS_MAX_HEADER_BYTES: usize = 65_536;
const JSON_MAX_DEPTH: usize = 8;

/// Sentinel 8-byte projector fingerprint reserved for deterministic zero-training projections.
pub const DETERMINISTIC_PROJECTOR_FP: [u8; 8] = [0u8; 8];

/// Principled absolute-confidence lexical gate threshold (`top1_lex >= 0.18`):
/// replaces the multi-chunk-fragile `top1_lex - top2_lex` margin gate.
pub const LEX_GATED_TAU: f32 = 0.18;
/// Dense semantic weight ceiling (`alpha = 0.80`) for entity-free queries (`top1_lex -> 0.0`).
pub const LEX_GATED_ALPHA: f32 = 0.80;

const LINUX_O_RDONLY: c_int = 0;
const LINUX_O_NOFOLLOW: c_int = 0o400000;
const LINUX_O_NONBLOCK: c_int = 0o4000;
const LINUX_O_CLOEXEC: c_int = 0o2000000;
const ERRNO_ENOENT: i32 = 2;

extern "C" {
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn erff(x: f32) -> f32;
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x0000_7fffu32.wrapping_add((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT2: f32 = 0.707_106_78;
    0.5 * x * (1.0 + unsafe { erff(x * INV_SQRT2) })
}

#[inline]
fn canonical_f32_bits(v: f32) -> [u8; 4] {
    let norm = if v == 0.0 { 0.0f32 } else { v };
    norm.to_le_bytes()
}

fn validate_all_finite(vals: &[f32], label: &str) -> Result<()> {
    for &v in vals {
        if !v.is_finite() {
            return Err(Error::CorruptFormat(format!(
                "non-finite float in JEPA tensor {label}"
            )));
        }
    }
    Ok(())
}

fn compute_projector_fingerprint(
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    rms_eps: f32,
    resid_scale: f32,
    in_norm_w: &[f32],
    w_lin: &[f32],
    w_fc1: &[f32],
    w_fc2: &[f32],
) -> [u8; 8] {
    let mut h = Sha256::new();
    h.update(b"ANMJ_FP_V1:");
    h.update(&(in_dim as u64).to_le_bytes());
    h.update(&(hidden_dim as u64).to_le_bytes());
    h.update(&(out_dim as u64).to_le_bytes());
    h.update(&canonical_f32_bits(rms_eps));
    h.update(&canonical_f32_bits(resid_scale));
    for slice in [in_norm_w, w_lin, w_fc1, w_fc2] {
        for &v in slice {
            h.update(&canonical_f32_bits(v));
        }
    }
    let digest = h.finalize();
    let mut fp = [0u8; 8];
    fp.copy_from_slice(&digest[..8]);
    if fp == DETERMINISTIC_PROJECTOR_FP {
        fp[0] = 1;
    }
    fp
}

/// Trained projector mapping W_sig to a unit-normalized 512-dimensional embedding.
#[derive(Debug, Clone)]
pub struct JepaProjector {
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    fingerprint: [u8; 8],
    weights: Weights,
}

#[derive(Debug, Clone)]
enum Weights {
    Mlp(Mlp),
    Dense(Dense),
}

#[derive(Debug, Clone)]
struct Mlp {
    rms_eps: f32,
    resid_scale: f32,
    in_norm_w: Vec<f32>,
    w_lin: Vec<f32>,
    w_fc1: Vec<f32>,
    w_fc2: Vec<f32>,
}

const DENSE_IN: usize = 2560;
const DENSE_HIDDEN: usize = 128;

#[derive(Debug, Clone)]
struct Dense {
    in_norm: LayerNorm,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    skip: Vec<f32>,
    out_norm: LayerNorm,
}

#[derive(Debug, Clone)]
struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    // Accumulate population statistics in f64, then apply the affine transform in f32.
    fn apply(&self, x: &mut [f32]) {
        let n = x.len() as f64;
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let variance = x
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let inv_std = (variance + 1e-5).sqrt().recip();
        for ((v, w), b) in x.iter_mut().zip(&self.weight).zip(&self.bias) {
            *v = ((f64::from(*v) - mean) * inv_std) as f32 * w + b;
        }
    }
}

impl Dense {
    fn load(tensors: &BTreeMap<String, StTensorMeta>, body: &[u8]) -> Result<Self> {
        let read = |name: &str, shape: &[usize]| {
            let tensor = tensors
                .get(name)
                .ok_or_else(|| Error::CorruptFormat(format!("missing dense tensor {name}")))?;
            if tensor.dtype != "F32" || tensor.shape != shape {
                return Err(Error::CorruptFormat(format!(
                    "expected F32 {shape:?} for {name}"
                )));
            }
            extract_st_tensor(body, tensor, shape.iter().product())
        };
        Ok(Self {
            in_norm: LayerNorm {
                weight: read("in_norm.weight", &[DENSE_IN])?,
                bias: read("in_norm.bias", &[DENSE_IN])?,
            },
            gate: read("ffn.w_gate.weight", &[DENSE_HIDDEN, DENSE_IN])?,
            up: read("ffn.w_up.weight", &[DENSE_HIDDEN, DENSE_IN])?,
            down: read("ffn.w_down.weight", &[JEPA_DIM, DENSE_HIDDEN])?,
            skip: read("skip.weight", &[JEPA_DIM, DENSE_IN])?,
            out_norm: LayerNorm {
                weight: read("out_norm.weight", &[JEPA_DIM])?,
                bias: read("out_norm.bias", &[JEPA_DIM])?,
            },
        })
    }

    fn project(&self, wsig: &[f32]) -> Result<[f32; JEPA_DIM]> {
        if wsig.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArg("non-finite float in W_sig input".into()));
        }
        let mut x = wsig.to_vec();
        self.in_norm.apply(&mut x);
        let mut mid = [0.0; DENSE_HIDDEN];
        for ((v, gate), up) in mid
            .iter_mut()
            .zip(self.gate.chunks_exact(DENSE_IN))
            .zip(self.up.chunks_exact(DENSE_IN))
        {
            let (mut g, mut u) = (0.0f32, 0.0f32);
            for i in 0..DENSE_IN {
                g += gate[i] * x[i];
                u += up[i] * x[i];
            }
            *v = g / (1.0 + (-g).exp()) * u;
        }
        let mut out = [0.0; JEPA_DIM];
        for ((v, skip), down) in out
            .iter_mut()
            .zip(self.skip.chunks_exact(DENSE_IN))
            .zip(self.down.chunks_exact(DENSE_HIDDEN))
        {
            let residual: f32 = skip.iter().zip(&x).map(|(a, b)| a * b).sum();
            let ffn: f32 = down.iter().zip(&mid).map(|(a, b)| a * b).sum();
            *v = residual + ffn;
        }
        self.out_norm.apply(&mut out);
        let norm = out
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || norm < 1e-6 {
            return Err(Error::CorruptFormat("degenerate dense JEPA output".into()));
        }
        let inv = norm.recip() as f32;
        for v in &mut out {
            *v *= inv;
        }
        Ok(out)
    }
}

impl JepaProjector {
    /// Constructs a strictly validated, non-degenerate `JepaProjector` from weight vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        rms_eps: f32,
        resid_scale: f32,
        in_norm_w: Vec<f32>,
        w_lin: Vec<f32>,
        w_fc1: Vec<f32>,
        w_fc2: Vec<f32>,
    ) -> Result<Self> {
        if in_dim == 0 || in_dim > JEPA_MAX_DIM {
            return Err(Error::CorruptFormat(format!(
                "invalid JEPA in_dim={in_dim}"
            )));
        }
        if hidden_dim == 0 || hidden_dim > JEPA_MAX_DIM {
            return Err(Error::CorruptFormat(format!(
                "invalid JEPA hidden_dim={hidden_dim}"
            )));
        }
        if out_dim != JEPA_DIM {
            return Err(Error::CorruptFormat(format!(
                "invalid JEPA out_dim={out_dim} (expected {JEPA_DIM})"
            )));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(Error::CorruptFormat(format!(
                "invalid JEPA rms_eps={rms_eps}"
            )));
        }
        if !resid_scale.is_finite() {
            return Err(Error::CorruptFormat("non-finite JEPA resid_scale".into()));
        }
        let lin_len = out_dim
            .checked_mul(in_dim)
            .ok_or(Error::ArithmeticOverflow("jepa w_lin len"))?;
        let fc1_len = hidden_dim
            .checked_mul(in_dim)
            .ok_or(Error::ArithmeticOverflow("jepa w_fc1 len"))?;
        let fc2_len = out_dim
            .checked_mul(hidden_dim)
            .ok_or(Error::ArithmeticOverflow("jepa w_fc2 len"))?;

        if in_norm_w.len() != in_dim
            || w_lin.len() != lin_len
            || w_fc1.len() != fc1_len
            || w_fc2.len() != fc2_len
        {
            return Err(Error::CorruptFormat(
                "JEPA tensor length mismatch against declared dimensions".into(),
            ));
        }

        validate_all_finite(&in_norm_w, "in_norm.weight")?;
        validate_all_finite(&w_lin, "linear.weight")?;
        validate_all_finite(&w_fc1, "mlp_fc1.weight")?;
        validate_all_finite(&w_fc2, "mlp_fc2.weight")?;

        let norm_w_sq: f64 = in_norm_w.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if !norm_w_sq.is_finite() || norm_w_sq <= 1e-12 {
            return Err(Error::CorruptFormat(
                "degenerate zero-norm in_norm.weight in JEPA projector".into(),
            ));
        }

        let fingerprint = compute_projector_fingerprint(
            in_dim,
            hidden_dim,
            out_dim,
            rms_eps,
            resid_scale,
            &in_norm_w,
            &w_lin,
            &w_fc1,
            &w_fc2,
        );

        let proj = Self {
            in_dim,
            hidden_dim,
            out_dim,
            fingerprint,
            weights: Weights::Mlp(Mlp {
                rms_eps,
                resid_scale,
                in_norm_w,
                w_lin,
                w_fc1,
                w_fc2,
            }),
        };
        proj.validate_output()
    }

    fn validate_output(self) -> Result<Self> {
        // Reject weights that produce a zero or non-finite output on a fixed probe.
        let probe: Vec<f32> = (0..self.in_dim)
            .map(|i| ((i as f32) * 0.13 + 0.5).sin())
            .collect();
        self.project_f32(&probe).map_err(|_| {
            Error::CorruptFormat("degenerate zero-norm JEPA projector weights rejected".into())
        })?;

        Ok(self)
    }

    /// Strictly opens `path` with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, verifies `fstat S_ISREG`
    /// and rejects leaf symlinks. Enforces `JEPA_MAX_FILE_BYTES` before and during reading
    /// and parses either `ANMJ0001` binary or `.safetensors`.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let pstr = path_to_strict_utf8(path)?;
        if pstr.is_empty() || pstr.contains('\0') {
            return Err(Error::InvalidArg("empty or NUL JEPA projector path".into()));
        }
        let cpath = CString::new(pstr.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL byte in JEPA projector path".into()))?;
        let raw_fd = unsafe {
            open(
                cpath.as_ptr(),
                LINUX_O_RDONLY | LINUX_O_NOFOLLOW | LINUX_O_NONBLOCK | LINUX_O_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(ERRNO_ENOENT) {
                return Err(Error::NotFound(format!("JEPA projector not found: {pstr}")));
            }
            return Err(Error::Io {
                context: format!("open JEPA projector {pstr}"),
                detail: err.to_string(),
            });
        }
        let file = unsafe { File::from_raw_fd(raw_fd) };
        let meta = file.metadata().map_err(|e| Error::Io {
            context: format!("fstat JEPA projector {pstr}"),
            detail: e.to_string(),
        })?;
        if !meta.file_type().is_file() {
            let mode = meta.mode();
            let kind = match mode & 0o170000 {
                0o010000 => "fifo",
                0o020000 => "char_device",
                0o040000 => "directory",
                0o060000 => "block_device",
                0o120000 => "symlink",
                0o140000 => "socket",
                _ => "non_regular",
            };
            return Err(Error::NotRegularFile {
                path: pstr.to_string(),
                kind: kind.to_string(),
            });
        }
        let fsize = meta.size();
        if fsize == 0 || fsize > JEPA_MAX_FILE_BYTES {
            return Err(Error::CorruptFormat(format!(
                "JEPA projector size {fsize} out of bounds (1..={JEPA_MAX_FILE_BYTES})"
            )));
        }
        let cap = usize::try_from(fsize).map_err(|_| Error::ArithmeticOverflow("jepa file size"))?;
        let mut buf = Vec::with_capacity(cap);
        let mut limited = file.take(JEPA_MAX_FILE_BYTES + 1);
        limited.read_to_end(&mut buf).map_err(|e| Error::Io {
            context: format!("read JEPA projector {pstr}"),
            detail: e.to_string(),
        })?;
        if (buf.len() as u64) > JEPA_MAX_FILE_BYTES {
            return Err(Error::CorruptFormat(format!(
                "JEPA projector grew beyond JEPA_MAX_FILE_BYTES ({JEPA_MAX_FILE_BYTES})"
            )));
        }
        Self::from_bytes(&buf)
    }

    /// Parses either a sealed `ANMJ0001` binary buffer or a `.safetensors` buffer, enforcing
    /// `JEPA_MAX_FILE_BYTES` before parsing.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.is_empty() || (data.len() as u64) > JEPA_MAX_FILE_BYTES {
            return Err(Error::CorruptFormat(format!(
                "JEPA projector buffer size {} out of bounds (1..={JEPA_MAX_FILE_BYTES})",
                data.len()
            )));
        }
        if data.len() >= ANMJ_MAGIC.len() && data.get(..ANMJ_MAGIC.len()) == Some(ANMJ_MAGIC.as_slice()) {
            Self::from_anmj_bytes(data)
        } else {
            Self::from_safetensors_bytes(data)
        }
    }

    /// Serializes this projector into the sealed `ANMJ0001` binary format with IEEE CRC-32
    /// authenticating header bytes `0..36` (magic, version, dtype, dims, `rms_eps`, `resid_scale`)
    /// concatenated with payload bytes `40..`.
    pub fn to_anmj_bytes(&self, use_bf16: bool) -> Result<Vec<u8>> {
        let Weights::Mlp(mlp) = &self.weights else {
            return Err(Error::InvalidArg(
                "ANMJ0001 only supports MLP weights".into(),
            ));
        };
        let dtype_code = if use_bf16 {
            ANMJ_DTYPE_BF16
        } else {
            ANMJ_DTYPE_F32
        };
        let elem_bytes = if use_bf16 { 2usize } else { 4usize };
        let total_elems = mlp
            .in_norm_w
            .len()
            .checked_add(mlp.w_lin.len())
            .and_then(|v| v.checked_add(mlp.w_fc1.len()))
            .and_then(|v| v.checked_add(mlp.w_fc2.len()))
            .ok_or(Error::ArithmeticOverflow("anmj total elems"))?;
        let payload_bytes = total_elems
            .checked_mul(elem_bytes)
            .ok_or(Error::ArithmeticOverflow("anmj payload bytes"))?;

        let mut payload = Vec::with_capacity(payload_bytes);
        for slice in [&mlp.in_norm_w, &mlp.w_lin, &mlp.w_fc1, &mlp.w_fc2] {
            if use_bf16 {
                for &v in slice {
                    payload.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            } else {
                for &v in slice {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let in_dim_u32 = u32::try_from(self.in_dim).map_err(|_| Error::ArithmeticOverflow("in_dim"))?;
        let hid_u32 = u32::try_from(self.hidden_dim).map_err(|_| Error::ArithmeticOverflow("hidden_dim"))?;
        let out_u32 = u32::try_from(self.out_dim).map_err(|_| Error::ArithmeticOverflow("out_dim"))?;

        let mut header_prefix = Vec::with_capacity(36);
        header_prefix.extend_from_slice(ANMJ_MAGIC);
        header_prefix.extend_from_slice(&ANMJ_VERSION.to_le_bytes());
        header_prefix.extend_from_slice(&dtype_code.to_le_bytes());
        header_prefix.extend_from_slice(&in_dim_u32.to_le_bytes());
        header_prefix.extend_from_slice(&hid_u32.to_le_bytes());
        header_prefix.extend_from_slice(&out_u32.to_le_bytes());
        header_prefix.extend_from_slice(&mlp.rms_eps.to_le_bytes());
        header_prefix.extend_from_slice(&mlp.resid_scale.to_le_bytes());

        let crc = crc32_ieee_parts(&[&header_prefix, &payload]);

        let mut out = Vec::with_capacity(ANMJ_HEADER_BYTES.saturating_add(payload.len()));
        out.extend_from_slice(&header_prefix);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    fn from_anmj_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < ANMJ_HEADER_BYTES {
            return Err(Error::CorruptFormat(format!(
                "ANMJ0001 header too short: {} < {ANMJ_HEADER_BYTES}",
                data.len()
            )));
        }
        if data.get(0..8) != Some(ANMJ_MAGIC.as_slice()) {
            return Err(Error::CorruptFormat("invalid ANMJ0001 magic".into()));
        }
        let version = read_u32_le(data, 8)?;
        if version != ANMJ_VERSION {
            return Err(Error::CorruptFormat(format!(
                "unsupported ANMJ0001 version {version}"
            )));
        }
        let dtype_code = read_u32_le(data, 12)?;
        let elem_bytes = match dtype_code {
            ANMJ_DTYPE_F32 => 4usize,
            ANMJ_DTYPE_BF16 => 2usize,
            _ => {
                return Err(Error::CorruptFormat(format!(
                    "unsupported ANMJ0001 dtype_code {dtype_code}"
                )))
            }
        };
        let in_dim = read_u32_le(data, 16)? as usize;
        let hidden_dim = read_u32_le(data, 20)? as usize;
        let out_dim = read_u32_le(data, 24)? as usize;
        let rms_eps = f32::from_le_bytes(read_arr4(data, 28)?);
        let resid_scale = f32::from_le_bytes(read_arr4(data, 32)?);
        let expected_crc = read_u32_le(data, 36)?;

        if in_dim == 0 || in_dim > JEPA_MAX_DIM || hidden_dim == 0 || hidden_dim > JEPA_MAX_DIM || out_dim != JEPA_DIM {
            return Err(Error::CorruptFormat(format!(
                "invalid ANMJ0001 dims: in={in_dim} hidden={hidden_dim} out={out_dim}"
            )));
        }

        let lin_len = out_dim
            .checked_mul(in_dim)
            .ok_or(Error::ArithmeticOverflow("anmj lin_len"))?;
        let fc1_len = hidden_dim
            .checked_mul(in_dim)
            .ok_or(Error::ArithmeticOverflow("anmj fc1_len"))?;
        let fc2_len = out_dim
            .checked_mul(hidden_dim)
            .ok_or(Error::ArithmeticOverflow("anmj fc2_len"))?;
        let total_elems = in_dim
            .checked_add(lin_len)
            .and_then(|v| v.checked_add(fc1_len))
            .and_then(|v| v.checked_add(fc2_len))
            .ok_or(Error::ArithmeticOverflow("anmj total_elems"))?;
        let expected_payload_len = total_elems
            .checked_mul(elem_bytes)
            .ok_or(Error::ArithmeticOverflow("anmj expected_payload_len"))?;

        let header_prefix = data
            .get(0..36)
            .ok_or_else(|| Error::CorruptFormat("ANMJ0001 missing header prefix".into()))?;
        let payload = data
            .get(ANMJ_HEADER_BYTES..)
            .ok_or_else(|| Error::CorruptFormat("ANMJ0001 missing payload".into()))?;
        if payload.len() != expected_payload_len {
            return Err(Error::CorruptFormat(format!(
                "ANMJ0001 payload size mismatch: expected={expected_payload_len} actual={}",
                payload.len()
            )));
        }
        let actual_crc = crc32_ieee_parts(&[header_prefix, payload]);
        if actual_crc != expected_crc {
            return Err(Error::IntegrityMismatch {
                context: "ANMJ0001 CRC32".into(),
                expected: format!("{expected_crc:08x}"),
                observed: format!("{actual_crc:08x}"),
            });
        }

        let mut off = 0usize;
        let in_norm_w = decode_weight_slice(payload, &mut off, in_dim, dtype_code)?;
        let w_lin = decode_weight_slice(payload, &mut off, lin_len, dtype_code)?;
        let w_fc1 = decode_weight_slice(payload, &mut off, fc1_len, dtype_code)?;
        let w_fc2 = decode_weight_slice(payload, &mut off, fc2_len, dtype_code)?;

        Self::from_parts(
            in_dim,
            hidden_dim,
            out_dim,
            rms_eps,
            resid_scale,
            in_norm_w,
            w_lin,
            w_fc1,
            w_fc2,
        )
    }

    fn from_safetensors_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 10 {
            return Err(Error::CorruptFormat(
                "unrecognized JEPA binary (too short for ANMJ0001 or safetensors)".into(),
            ));
        }
        let hlen_u64 = u64::from_le_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]);
        if hlen_u64 < 2 || hlen_u64 > SAFETENSORS_MAX_HEADER_BYTES as u64 {
            return Err(Error::CorruptFormat(format!(
                "invalid safetensors header length {hlen_u64}"
            )));
        }
        let hlen = usize::try_from(hlen_u64).map_err(|_| Error::ArithmeticOverflow("st hlen"))?;
        let data_start = 8usize
            .checked_add(hlen)
            .ok_or(Error::ArithmeticOverflow("st data_start"))?;
        let header_bytes = data
            .get(8..data_start)
            .ok_or_else(|| Error::CorruptFormat("truncated safetensors header".into()))?;
        let header_str = std::str::from_utf8(header_bytes)
            .map_err(|_| Error::CorruptFormat("non-UTF-8 safetensors header".into()))?;
        let body = data
            .get(data_start..)
            .ok_or_else(|| Error::CorruptFormat("missing safetensors data section".into()))?;

        let mut metadata = BTreeMap::new();
        let tensors = parse_safetensors_header(header_str, &mut metadata)?;
        if !matches!(tensors.len(), 5 | 8) {
            return Err(Error::CorruptFormat(format!(
                "expected 5 MLP or 8 dense JEPA tensors in safetensors, got {}",
                tensors.len()
            )));
        }

        // Enforce exact, non-overlapping, contiguous tensor payload coverage `0..body.len()`.
        let mut spans: Vec<(usize, usize)> = tensors.values().map(|m| (m.start, m.end)).collect();
        spans.sort_by_key(|&(s, e)| (s, e));
        let mut cursor = 0usize;
        for (start, end) in spans {
            if start >= end || end > body.len() {
                return Err(Error::CorruptFormat(format!(
                    "safetensors invalid data_offsets [{start}, {end}] for body len {}",
                    body.len()
                )));
            }
            if start != cursor {
                return Err(Error::CorruptFormat(format!(
                    "safetensors non-contiguous or overlapping tensor offset: expected {cursor}, got {start}"
                )));
            }
            cursor = end;
        }
        if cursor != body.len() {
            return Err(Error::CorruptFormat(format!(
                "safetensors trailing unreferenced bytes: covered={cursor} body_len={}",
                body.len()
            )));
        }

        if tensors.len() == 8 {
            for (key, value) in [
                ("arch", "dense_swiglu_v2"),
                ("in_dim", "2560"),
                ("hidden_dim", "128"),
                ("out_dim", "512"),
            ] {
                if metadata.get(key).is_some_and(|v| v != value) {
                    return Err(Error::CorruptFormat(format!(
                        "inconsistent dense metadata {key}"
                    )));
                }
            }
            let dense = Dense::load(&tensors, body)?;
            let mut fingerprint = [0; 8];
            fingerprint.copy_from_slice(&crate::hash::sha256_bytes(data)[..8]);
            if fingerprint == DETERMINISTIC_PROJECTOR_FP {
                return Err(Error::CorruptFormat("reserved dense fingerprint".into()));
            }
            return Self {
                in_dim: DENSE_IN,
                hidden_dim: DENSE_HIDDEN,
                out_dim: JEPA_DIM,
                fingerprint,
                weights: Weights::Dense(dense),
            }
            .validate_output();
        }

        let t_norm = tensors
            .get("in_norm.weight")
            .ok_or_else(|| Error::CorruptFormat("safetensors missing in_norm.weight".into()))?;
        let t_lin = tensors
            .get("linear.weight")
            .ok_or_else(|| Error::CorruptFormat("safetensors missing linear.weight".into()))?;
        let t_fc1 = tensors
            .get("mlp_fc1.weight")
            .ok_or_else(|| Error::CorruptFormat("safetensors missing mlp_fc1.weight".into()))?;
        let t_fc2 = tensors
            .get("mlp_fc2.weight")
            .ok_or_else(|| Error::CorruptFormat("safetensors missing mlp_fc2.weight".into()))?;
        let t_scale = tensors
            .get("resid_scale")
            .ok_or_else(|| Error::CorruptFormat("safetensors missing resid_scale".into()))?;

        if t_norm.shape.len() != 1
            || t_lin.shape.len() != 2
            || t_fc1.shape.len() != 2
            || t_fc2.shape.len() != 2
            || !(t_scale.shape == vec![1] || t_scale.shape.is_empty())
        {
            return Err(Error::CorruptFormat(
                "unexpected tensor ranks in JEPA safetensors".into(),
            ));
        }

        let in_dim = t_norm.shape[0];
        let out_dim = t_lin.shape[0];
        let hidden_dim = t_fc1.shape[0];
        if t_lin.shape[1] != in_dim
            || t_fc1.shape[1] != in_dim
            || t_fc2.shape[0] != out_dim
            || t_fc2.shape[1] != hidden_dim
        {
            return Err(Error::CorruptFormat(format!(
                "inconsistent JEPA safetensors shapes: norm={:?} lin={:?} fc1={:?} fc2={:?}",
                t_norm.shape, t_lin.shape, t_fc1.shape, t_fc2.shape
            )));
        }

        let in_norm_w = extract_st_tensor(body, t_norm, in_dim)?;
        let w_lin = extract_st_tensor(
            body,
            t_lin,
            out_dim
                .checked_mul(in_dim)
                .ok_or(Error::ArithmeticOverflow("st lin"))?,
        )?;
        let w_fc1 = extract_st_tensor(
            body,
            t_fc1,
            hidden_dim
                .checked_mul(in_dim)
                .ok_or(Error::ArithmeticOverflow("st fc1"))?,
        )?;
        let w_fc2 = extract_st_tensor(
            body,
            t_fc2,
            out_dim
                .checked_mul(hidden_dim)
                .ok_or(Error::ArithmeticOverflow("st fc2"))?,
        )?;
        let scale_v = extract_st_tensor(body, t_scale, 1)?;
        let resid_scale = *scale_v
            .first()
            .ok_or_else(|| Error::CorruptFormat("empty resid_scale tensor".into()))?;

        Self::from_parts(
            in_dim,
            hidden_dim,
            out_dim,
            JEPA_DEFAULT_RMS_EPS,
            resid_scale,
            in_norm_w,
            w_lin,
            w_fc1,
            w_fc2,
        )
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Raw MLP residual parameter, or the fixed multiplier 1.0 for dense SwiGLU.
    pub fn resid_scale(&self) -> f32 {
        match &self.weights {
            Weights::Mlp(mlp) => mlp.resid_scale,
            Weights::Dense(_) => 1.0,
        }
    }

    /// First eight SHA-256 bytes of the exact dense checkpoint or canonical MLP weights
    /// (guaranteed non-zero so it never collides with `DETERMINISTIC_PROJECTOR_FP`).
    pub fn fingerprint(&self) -> [u8; 8] {
        self.fingerprint
    }

    /// Projects a `W_sig` vector (`wsig.len() == self.in_dim`) to a unit-normalized `D=512` `f32`
    /// embedding using the architecture selected at load time.
    pub fn project_f32(&self, wsig: &[f32]) -> Result<[f32; JEPA_DIM]> {
        if wsig.len() != self.in_dim {
            return Err(Error::InvalidArg(format!(
                "JEPA input dim mismatch: got {}, expected {}",
                wsig.len(),
                self.in_dim
            )));
        }
        let mlp = match &self.weights {
            Weights::Mlp(mlp) => mlp,
            Weights::Dense(dense) => return dense.project(wsig),
        };
        let mut sq_sum = 0.0f32;
        for &v in wsig {
            if !v.is_finite() {
                return Err(Error::InvalidArg("non-finite float in W_sig input".into()));
            }
            sq_sum += v * v;
        }
        let inv_rms = 1.0f32 / (sq_sum / (self.in_dim as f32) + mlp.rms_eps).sqrt();
        let mut h_norm = vec![0.0f32; self.in_dim];
        for i in 0..self.in_dim {
            h_norm[i] = wsig[i] * inv_rms * mlp.in_norm_w[i];
        }

        let mut z_out = [0.0f32; JEPA_DIM];
        for (o, out_slot) in z_out.iter_mut().enumerate() {
            let row = &mlp.w_lin[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for i in 0..self.in_dim {
                acc += row[i] * h_norm[i];
            }
            *out_slot = acc;
        }

        let mut hid = vec![0.0f32; self.hidden_dim];
        for (h, hid_slot) in hid.iter_mut().enumerate() {
            let row = &mlp.w_fc1[h * self.in_dim..(h + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for i in 0..self.in_dim {
                acc += row[i] * h_norm[i];
            }
            *hid_slot = gelu_exact(acc);
        }

        let scale = mlp.resid_scale.tanh();
        let mut norm_sq = 0.0f32;
        for (o, out_slot) in z_out.iter_mut().enumerate() {
            let row = &mlp.w_fc2[o * self.hidden_dim..(o + 1) * self.hidden_dim];
            let mut acc = 0.0f32;
            for h in 0..self.hidden_dim {
                acc += row[h] * hid[h];
            }
            let v = *out_slot + scale * acc;
            if !v.is_finite() {
                return Err(Error::CorruptFormat(
                    "non-finite value produced by JEPA projector".into(),
                ));
            }
            *out_slot = v;
            norm_sq += v * v;
        }
        if !norm_sq.is_finite() || norm_sq <= 1e-12 {
            return Err(Error::CorruptFormat(
                "degenerate zero-norm output produced by JEPA projector".into(),
            ));
        }
        let inv_norm = 1.0f32 / norm_sq.sqrt();
        for out_slot in &mut z_out {
            *out_slot *= inv_norm;
        }
        Ok(z_out)
    }

    /// Projects `W_sig` to compact IEEE-754 FP16 `[u16; 512]` (1,024 B) for `ANMP0002` storage.
    pub fn project_to_f16(&self, wsig: &[f32]) -> Result<[u16; JEPA_DIM]> {
        let z = self.project_f32(wsig)?;
        let mut out = [0u16; JEPA_DIM];
        for i in 0..JEPA_DIM {
            out[i] = f32_to_f16(z[i]);
        }
        Ok(out)
    }
}

/// Principled absolute-confidence lexical-gated hybrid fusion (`v1.0.1`):
/// - Checks **absolute** lexical strength (`top1_lex`), NOT `top1_lex - top2_lex`, so tying
///   adjacent chunks of the same chapter on multi-thousand-chunk corpora never falsely trip
///   into dense override.
/// - When `top1_lex >= tau_abs` (strong lexical evidence present): lexical anchors the ranking
///   (`0.70 * lex + 0.30 * dense_pos * (0.20 + 0.80 * lex / top1_lex)`), letting debiased dense
///   similarity boost aligned hits and break lexical ties without allowing a `lex == 0.0` hub to
///   leapfrog strong lexical hits.
/// - When `top1_lex < tau_abs` (entity-free / weak-keyword paraphrase queries): smoothly shifts
///   weight toward debiased dense similarity (`w_dense` from `alpha_weak` at `top1_lex = 0` down
///   to `0.30` at `top1_lex = tau_abs`).
pub fn lex_gated_hybrid_scores(
    dense_scores: &[f32],
    lex_scores: &[f32],
    tau_abs: f32,
    alpha_weak: f32,
) -> Result<Vec<f32>> {
    if dense_scores.len() != lex_scores.len() {
        return Err(Error::InvalidArg(format!(
            "lex_gated_hybrid_scores length mismatch: dense={} lex={}",
            dense_scores.len(),
            lex_scores.len()
        )));
    }
    if dense_scores.is_empty() {
        return Ok(Vec::new());
    }
    if dense_scores.len() == 1 {
        let d = if dense_scores[0].is_finite() {
            dense_scores[0]
        } else {
            0.0
        };
        let l = if lex_scores[0].is_finite() {
            lex_scores[0]
        } else {
            0.0
        };
        return Ok(vec![0.70 * l + 0.30 * d.clamp(0.0, 1.0)]);
    }

    let tau = if tau_abs.is_finite() && tau_abs > 0.0 {
        tau_abs
    } else {
        LEX_GATED_TAU
    };
    let alpha_w = if alpha_weak.is_finite() {
        alpha_weak.clamp(0.30, 0.95)
    } else {
        LEX_GATED_ALPHA
    };

    let mut top1_lex = 0.0f32;
    for &l in lex_scores {
        let lv = if l.is_finite() && l > 0.0 { l } else { 0.0 };
        if lv > top1_lex {
            top1_lex = lv;
        }
    }

    let mut out = Vec::with_capacity(dense_scores.len());
    if top1_lex >= tau {
        let inv_top1 = 1.0 / top1_lex;
        for (&d_raw, &l_raw) in dense_scores.iter().zip(lex_scores.iter()) {
            let d = if d_raw.is_finite() { d_raw } else { 0.0 };
            let l = if l_raw.is_finite() && l_raw > 0.0 {
                l_raw
            } else {
                0.0
            };
            let d_pos = d.clamp(0.0, 1.0);
            let lex_anchor = 0.20 + 0.80 * (l * inv_top1).clamp(0.0, 1.0);
            out.push(0.70 * l + 0.30 * d_pos * lex_anchor);
        }
    } else {
        let t = (top1_lex / tau).clamp(0.0, 1.0);
        let w_dense = alpha_w * (1.0 - t) + 0.30 * t;
        let w_lex = 1.0 - w_dense;
        for (&d_raw, &l_raw) in dense_scores.iter().zip(lex_scores.iter()) {
            let d = if d_raw.is_finite() { d_raw } else { 0.0 };
            let l = if l_raw.is_finite() && l_raw > 0.0 {
                l_raw
            } else {
                0.0
            };
            out.push(w_dense * d + w_lex * l);
        }
    }
    Ok(out)
}

fn read_arr4(buf: &[u8], off: usize) -> Result<[u8; 4]> {
    let end = off.checked_add(4).ok_or(Error::ArithmeticOverflow("read_arr4"))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| Error::CorruptFormat("unexpected EOF reading 4 bytes".into()))?;
    Ok([s[0], s[1], s[2], s[3]])
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(read_arr4(buf, off)?))
}

fn decode_weight_slice(
    payload: &[u8],
    offset: &mut usize,
    count: usize,
    dtype_code: u32,
) -> Result<Vec<f32>> {
    let elem_bytes = if dtype_code == ANMJ_DTYPE_BF16 { 2usize } else { 4usize };
    let byte_len = count
        .checked_mul(elem_bytes)
        .ok_or(Error::ArithmeticOverflow("decode weight bytes"))?;
    let end = offset
        .checked_add(byte_len)
        .ok_or(Error::ArithmeticOverflow("decode weight end"))?;
    let raw = payload
        .get(*offset..end)
        .ok_or_else(|| Error::CorruptFormat("truncated ANMJ0001 weight payload".into()))?;
    *offset = end;

    let mut out = Vec::with_capacity(count);
    if dtype_code == ANMJ_DTYPE_BF16 {
        for chunk in raw.chunks_exact(2) {
            let v = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            if !v.is_finite() {
                return Err(Error::CorruptFormat("non-finite BF16 weight in ANMJ0001".into()));
            }
            out.push(v);
        }
    } else {
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(Error::CorruptFormat("non-finite F32 weight in ANMJ0001".into()));
            }
            out.push(v);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct StTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn extract_st_tensor(body: &[u8], meta: &StTensorMeta, expected_elems: usize) -> Result<Vec<f32>> {
    if meta.end < meta.start || meta.end > body.len() {
        return Err(Error::CorruptFormat(format!(
            "safetensors data_offsets [{}, {}] out of body bounds {}",
            meta.start,
            meta.end,
            body.len()
        )));
    }
    let slice = body
        .get(meta.start..meta.end)
        .ok_or_else(|| Error::CorruptFormat("safetensors invalid slice".into()))?;
    let dtype_code = match meta.dtype.as_str() {
        "F32" => ANMJ_DTYPE_F32,
        "BF16" => ANMJ_DTYPE_BF16,
        other => {
            return Err(Error::CorruptFormat(format!(
                "unsupported safetensors dtype {other}"
            )))
        }
    };
    let elem_bytes = if dtype_code == ANMJ_DTYPE_BF16 { 2usize } else { 4usize };
    let expected_bytes = expected_elems
        .checked_mul(elem_bytes)
        .ok_or(Error::ArithmeticOverflow("st expected_bytes"))?;
    if slice.len() != expected_bytes {
        return Err(Error::CorruptFormat(format!(
            "safetensors tensor byte len {} != expected {}",
            slice.len(),
            expected_bytes
        )));
    }
    let mut off = 0usize;
    decode_weight_slice(slice, &mut off, expected_elems, dtype_code)
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        self.skip_ws();
        match self.bytes.get(self.pos) {
            Some(&b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(Error::CorruptFormat(format!(
                "safetensors JSON expected '{}' at offset {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let hex_slice = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
            Error::CorruptFormat("truncated \\uXXXX escape in JSON".into())
        })?;
        if !hex_slice.iter().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::CorruptFormat(
                "invalid non-hex digit in \\uXXXX escape".into(),
            ));
        }
        let hex_str = std::str::from_utf8(hex_slice)
            .map_err(|_| Error::CorruptFormat("invalid \\uXXXX utf8".into()))?;
        let code = u16::from_str_radix(hex_str, 16)
            .map_err(|_| Error::CorruptFormat("invalid \\uXXXX hex".into()))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| Error::CorruptFormat("unterminated JSON escape".into()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let first = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&first) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u".as_slice()) {
                                return Err(Error::CorruptFormat(
                                    "lone high UTF-16 surrogate in JSON string".into(),
                                ));
                            }
                            self.pos += 2;
                            let second = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err(Error::CorruptFormat(
                                    "invalid low UTF-16 surrogate in JSON string".into(),
                                ));
                            }
                            let scalar = 0x10000u32
                                + (((first as u32) - 0xD800) << 10)
                                + ((second as u32) - 0xDC00);
                            let ch = char::from_u32(scalar).ok_or_else(|| {
                                Error::CorruptFormat(
                                    "invalid Unicode scalar from UTF-16 surrogate pair".into(),
                                )
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&first) {
                            return Err(Error::CorruptFormat(
                                "lone low UTF-16 surrogate in JSON string".into(),
                            ));
                        } else {
                            let ch = char::from_u32(first as u32).ok_or_else(|| {
                                Error::CorruptFormat("invalid Unicode scalar in \\uXXXX".into())
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(Error::CorruptFormat(
                            "unsupported escape sequence in safetensors header".into(),
                        ))
                    }
                }
            } else if b >= 0x20 {
                // Allow valid UTF-8 characters (already validated UTF-8 slice at header boundary)
                let start = self.pos - 1;
                while let Some(&nb) = self.bytes.get(self.pos) {
                    if nb < 0x80 || (nb & 0xc0) != 0x80 {
                        break;
                    }
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
                    Error::CorruptFormat("invalid UTF-8 sequence in JSON string".into())
                })?;
                out.push_str(s);
            } else {
                return Err(Error::CorruptFormat(
                    "unescaped control byte in safetensors JSON string".into(),
                ));
            }
        }
        Err(Error::CorruptFormat("unterminated JSON string".into()))
    }

    fn parse_usize(&mut self) -> Result<usize> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'0') {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(Error::CorruptFormat(
                    "leading zero in safetensors JSON integer".into(),
                ));
            }
        } else {
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if self.pos == start {
            return Err(Error::CorruptFormat(
                "expected unsigned integer in safetensors JSON".into(),
            ));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::CorruptFormat("invalid integer utf8".into()))?;
        s.parse::<usize>()
            .map_err(|_| Error::CorruptFormat(format!("integer overflow in safetensors JSON: {s}")))
    }

    fn parse_usize_array(&mut self) -> Result<Vec<usize>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_usize()?);
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(Error::CorruptFormat(
                        "expected ',' or ']' in safetensors array".into(),
                    ))
                }
            }
        }
        Ok(out)
    }

    fn parse_json_number(&mut self) -> Result<()> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return Err(Error::CorruptFormat("leading zero in JSON number".into()));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(Error::CorruptFormat("invalid JSON number".into())),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(Error::CorruptFormat("empty fraction in JSON number".into()));
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(Error::CorruptFormat("empty exponent in JSON number".into()));
            }
        }
        Ok(())
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<()> {
        self.skip_ws();
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(Error::CorruptFormat("invalid JSON literal in safetensors header".into()))
        }
    }

    /// Strictly validates an arbitrary JSON value (used for `__metadata__`), enforcing depth
    /// limits and rejecting malformed tokens and duplicate object keys.
    fn parse_strict_json_value(&mut self, depth: usize) -> Result<()> {
        if depth > JSON_MAX_DEPTH {
            return Err(Error::CorruptFormat(
                "JSON nesting depth exceeded in safetensors __metadata__".into(),
            ));
        }
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => self.parse_strict_json_object(depth + 1, None),
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.parse_strict_json_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(Error::CorruptFormat(
                                "expected ',' or ']' in __metadata__ JSON array".into(),
                            ))
                        }
                    }
                }
            }
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.parse_json_number(),
            _ => Err(Error::CorruptFormat(
                "invalid JSON value in safetensors __metadata__".into(),
            )),
        }
    }

    fn parse_strict_json_object(
        &mut self,
        depth: usize,
        mut metadata: Option<&mut BTreeMap<String, String>>,
    ) -> Result<()> {
        if depth > JSON_MAX_DEPTH {
            return Err(Error::CorruptFormat(
                "JSON nesting depth exceeded in safetensors __metadata__".into(),
            ));
        }
        self.expect_byte(b'{')?;
        let mut seen = BTreeSet::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(Error::CorruptFormat(format!(
                    "duplicate key '{key}' in safetensors __metadata__"
                )));
            }
            self.expect_byte(b':')?;
            // Only top-level metadata describes the architecture. Preserve legacy
            // acceptance of arbitrary nested JSON while checking any dense declarations.
            if let Some(fields) = metadata.as_deref_mut() {
                let value = if self.peek() == Some(b'"') {
                    self.parse_string()?
                } else {
                    self.parse_strict_json_value(depth)?;
                    String::new()
                };
                fields.insert(key, value);
            } else {
                self.parse_strict_json_value(depth)?;
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(Error::CorruptFormat(
                        "expected ',' or '}' in safetensors __metadata__ object".into(),
                    ))
                }
            }
        }
    }

    fn parse_tensor_meta(&mut self) -> Result<StTensorMeta> {
        self.expect_byte(b'{')?;
        let mut dtype: Option<String> = None;
        let mut shape: Option<Vec<usize>> = None;
        let mut offsets: Option<Vec<usize>> = None;
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            match key.as_str() {
                "dtype" => {
                    if dtype.is_some() {
                        return Err(Error::CorruptFormat(
                            "duplicate 'dtype' field in safetensors tensor metadata".into(),
                        ));
                    }
                    dtype = Some(self.parse_string()?);
                }
                "shape" => {
                    if shape.is_some() {
                        return Err(Error::CorruptFormat(
                            "duplicate 'shape' field in safetensors tensor metadata".into(),
                        ));
                    }
                    shape = Some(self.parse_usize_array()?);
                }
                "data_offsets" => {
                    if offsets.is_some() {
                        return Err(Error::CorruptFormat(
                            "duplicate 'data_offsets' field in safetensors tensor metadata".into(),
                        ));
                    }
                    offsets = Some(self.parse_usize_array()?);
                }
                other => {
                    return Err(Error::CorruptFormat(format!(
                        "unexpected tensor metadata field '{other}' in safetensors"
                    )))
                }
            }
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(Error::CorruptFormat(
                        "expected ',' or '}' in safetensors tensor object".into(),
                    ))
                }
            }
        }
        let dtype = dtype.ok_or_else(|| Error::CorruptFormat("missing tensor dtype".into()))?;
        let shape = shape.ok_or_else(|| Error::CorruptFormat("missing tensor shape".into()))?;
        let offs = offsets.ok_or_else(|| Error::CorruptFormat("missing data_offsets".into()))?;
        if offs.len() != 2 {
            return Err(Error::CorruptFormat(
                "data_offsets must contain exactly 2 integers".into(),
            ));
        }
        Ok(StTensorMeta {
            dtype,
            shape,
            start: offs[0],
            end: offs[1],
        })
    }
}

fn parse_safetensors_header(
    header: &str,
    metadata: &mut BTreeMap<String, String>,
) -> Result<BTreeMap<String, StTensorMeta>> {
    let mut cur = JsonCursor::new(header);
    cur.expect_byte(b'{')?;
    let mut map = BTreeMap::new();
    let mut seen_metadata = false;
    if cur.peek() == Some(b'}') {
        cur.pos += 1;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(Error::CorruptFormat(
                "trailing bytes after safetensors header object".into(),
            ));
        }
        return Ok(map);
    }
    loop {
        let key = cur.parse_string()?;
        cur.expect_byte(b':')?;
        if key == "__metadata__" {
            if seen_metadata {
                return Err(Error::CorruptFormat(
                    "duplicate '__metadata__' key in safetensors header".into(),
                ));
            }
            seen_metadata = true;
            cur.parse_strict_json_object(1, Some(metadata))?;
        } else {
            if map.contains_key(&key) {
                return Err(Error::CorruptFormat(format!(
                    "duplicate tensor name '{key}' in safetensors header"
                )));
            }
            let meta = cur.parse_tensor_meta()?;
            map.insert(key, meta);
        }
        match cur.peek() {
            Some(b',') => {
                cur.pos += 1;
            }
            Some(b'}') => {
                cur.pos += 1;
                break;
            }
            _ => {
                return Err(Error::CorruptFormat(
                    "expected ',' or '}' in safetensors top-level object".into(),
                ))
            }
        }
    }
    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err(Error::CorruptFormat(
            "trailing bytes after safetensors header object".into(),
        ));
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    fn make_synthetic_projector(in_dim: usize, hid_dim: usize) -> JepaProjector {
        let in_norm_w: Vec<f32> = (0..in_dim).map(|i| 1.0 + ((i % 7) as f32) * 0.01).collect();
        let w_lin: Vec<f32> = (0..JEPA_DIM * in_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.002)
            .collect();
        let w_fc1: Vec<f32> = (0..hid_dim * in_dim)
            .map(|i| (((i * 29) % 89) as f32 - 44.0) * 0.002)
            .collect();
        let w_fc2: Vec<f32> = (0..JEPA_DIM * hid_dim)
            .map(|i| (((i * 53) % 97) as f32 - 48.0) * 0.002)
            .collect();
        JepaProjector::from_parts(
            in_dim,
            hid_dim,
            JEPA_DIM,
            JEPA_DEFAULT_RMS_EPS,
            0.12,
            in_norm_w,
            w_lin,
            w_fc1,
            w_fc2,
        )
        .unwrap()
    }

    fn build_synthetic_safetensors(in_dim: usize, hid_dim: usize, zero_weights: bool, extra_hdr_prefix: &str, overlapping: bool, trailing_bytes: &[u8]) -> Vec<u8> {
        let n_norm = in_dim * 4;
        let n_lin = JEPA_DIM * in_dim * 4;
        let n_fc1 = hid_dim * in_dim * 4;
        let n_fc2 = JEPA_DIM * hid_dim * 4;
        let n_scale = 4;

        let (o_scale, o_norm, o_lin, o_fc1, o_fc2, total) = if overlapping {
            let max_len = n_lin.max(n_fc1).max(n_fc2).max(n_norm).max(n_scale);
            ((0, n_scale), (0, n_norm), (0, n_lin), (0, n_fc1), (0, n_fc2), max_len)
        } else {
            let p0 = 0;
            let p1 = p0 + n_scale;
            let p2 = p1 + n_norm;
            let p3 = p2 + n_lin;
            let p4 = p3 + n_fc1;
            let p5 = p4 + n_fc2;
            ((p0, p1), (p1, p2), (p2, p3), (p3, p4), (p4, p5), p5)
        };

        let hdr = format!(
            "{{{extra_hdr_prefix}\"resid_scale\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{},{}]}},\
             \"in_norm.weight\":{{\"dtype\":\"F32\",\"shape\":[{in_dim}],\"data_offsets\":[{},{}]}},\
             \"linear.weight\":{{\"dtype\":\"F32\",\"shape\":[{JEPA_DIM},{in_dim}],\"data_offsets\":[{},{}]}},\
             \"mlp_fc1.weight\":{{\"dtype\":\"F32\",\"shape\":[{hid_dim},{in_dim}],\"data_offsets\":[{},{}]}},\
             \"mlp_fc2.weight\":{{\"dtype\":\"F32\",\"shape\":[{JEPA_DIM},{hid_dim}],\"data_offsets\":[{},{}]}}}}\n",
            o_scale.0, o_scale.1, o_norm.0, o_norm.1, o_lin.0, o_lin.1, o_fc1.0, o_fc1.1, o_fc2.0, o_fc2.1
        );
        let hdr_bytes = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + total + trailing_bytes.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        let mut body = vec![0u8; total];
        if !zero_weights {
            for (i, chunk) in body.chunks_exact_mut(4).enumerate() {
                let v = if i == 0 {
                    0.12f32
                } else {
                    (((i * 37) % 101) as f32 - 50.0) * 0.002 + 0.01
                };
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&body);
        out.extend_from_slice(trailing_bytes);
        out
    }

    #[test]
    fn test_jepa_anmj_roundtrip_header_crc_and_fail_closed_rejections() {
        let proj = make_synthetic_projector(64, 32);
        assert_ne!(proj.fingerprint(), DETERMINISTIC_PROJECTOR_FP);

        let raw_f32 = proj.to_anmj_bytes(false).unwrap();
        let loaded_f32 = JepaProjector::from_bytes(&raw_f32).unwrap();
        assert_eq!(loaded_f32.fingerprint(), proj.fingerprint());

        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin()).collect();
        let z1 = proj.project_f32(&x).unwrap();
        let z2 = loaded_f32.project_f32(&x).unwrap();
        let norm_sq: f32 = z2.iter().map(|v| v * v).sum();
        assert!((norm_sq - 1.0).abs() < 1e-4, "expected unit norm, got {norm_sq}");
        let max_diff = z1
            .iter()
            .zip(z2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-6, "max_diff={max_diff}");

        // BF16 round-trip
        let raw_bf16 = proj.to_anmj_bytes(true).unwrap();
        let loaded_bf16 = JepaProjector::from_bytes(&raw_bf16).unwrap();
        let z_bf16 = loaded_bf16.project_f32(&x).unwrap();
        let cos: f32 = z1.iter().zip(z_bf16.iter()).map(|(a, b)| a * b).sum();
        assert!(cos > 0.999, "bf16 cosine too low: {cos}");

        // Payload bitflip rejected by CRC32
        let mut bitflip = raw_f32.clone();
        bitflip[ANMJ_HEADER_BYTES + 8] ^= 0x04;
        assert!(matches!(
            JepaProjector::from_bytes(&bitflip),
            Err(Error::IntegrityMismatch { .. })
        ));

        // Finite resid_scale header tamper MUST be rejected by header+payload CRC32!
        let mut resid_tamper = raw_f32.clone();
        resid_tamper[32..36].copy_from_slice(&(-0.12f32).to_le_bytes());
        assert!(matches!(
            JepaProjector::from_bytes(&resid_tamper),
            Err(Error::IntegrityMismatch { .. })
        ));

        // Finite rms_eps header tamper MUST be rejected by header+payload CRC32!
        let mut eps_tamper = raw_f32.clone();
        eps_tamper[28..32].copy_from_slice(&(2e-6f32).to_le_bytes());
        assert!(matches!(
            JepaProjector::from_bytes(&eps_tamper),
            Err(Error::IntegrityMismatch { .. })
        ));

        // Truncated rejected
        assert!(JepaProjector::from_bytes(&raw_f32[..raw_f32.len() - 4]).is_err());

        // NaN weight with recomputed valid header+payload CRC32 MUST STILL be rejected fail-closed!
        let mut nan_buf = raw_f32.clone();
        nan_buf[ANMJ_HEADER_BYTES..ANMJ_HEADER_BYTES + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let new_crc = crc32_ieee_parts(&[&nan_buf[0..36], &nan_buf[ANMJ_HEADER_BYTES..]]);
        nan_buf[36..40].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            JepaProjector::from_bytes(&nan_buf),
            Err(Error::CorruptFormat(_))
        ));

        // Inf resid_scale with recomputed valid CRC32 rejected
        let mut inf_buf = raw_f32.clone();
        inf_buf[32..36].copy_from_slice(&f32::INFINITY.to_le_bytes());
        let inf_crc = crc32_ieee_parts(&[&inf_buf[0..36], &inf_buf[ANMJ_HEADER_BYTES..]]);
        inf_buf[36..40].copy_from_slice(&inf_crc.to_le_bytes());
        assert!(matches!(
            JepaProjector::from_bytes(&inf_buf),
            Err(Error::CorruptFormat(_))
        ));

        // All-zero degenerate weights rejected immediately at from_parts / from_bytes!
        assert!(matches!(
            JepaProjector::from_parts(
                64,
                32,
                JEPA_DIM,
                JEPA_DEFAULT_RMS_EPS,
                0.1,
                vec![0.0; 64],
                vec![0.0; JEPA_DIM * 64],
                vec![0.0; 32 * 64],
                vec![0.0; JEPA_DIM * 32],
            ),
            Err(Error::CorruptFormat(_))
        ));

        // Strict safetensors validation: valid passes; trailing garbage, overlapping offsets,
        // malformed __metadata__, duplicate keys, and all-zero weights ALL rejected!
        let st_ok = build_synthetic_safetensors(16, 8, false, "\"__metadata__\":{\"format\":\"pt\"},", false, &[]);
        assert!(JepaProjector::from_bytes(&st_ok).is_ok());

        let st_zero = build_synthetic_safetensors(16, 8, true, "", false, &[]);
        assert!(matches!(JepaProjector::from_bytes(&st_zero), Err(Error::CorruptFormat(_))));

        let st_trailing = build_synthetic_safetensors(16, 8, false, "", false, b"GARBAGE");
        assert!(matches!(JepaProjector::from_bytes(&st_trailing), Err(Error::CorruptFormat(_))));

        let st_overlap = build_synthetic_safetensors(16, 8, false, "", true, &[]);
        assert!(matches!(JepaProjector::from_bytes(&st_overlap), Err(Error::CorruptFormat(_))));

        let st_bad_meta = build_synthetic_safetensors(16, 8, false, "\"__metadata__\":{broken_json},", false, &[]);
        assert!(matches!(JepaProjector::from_bytes(&st_bad_meta), Err(Error::CorruptFormat(_))));

        let st_dup_meta = build_synthetic_safetensors(16, 8, false, "\"__metadata__\":{\"a\":\"1\",\"a\":\"2\"},", false, &[]);
        assert!(matches!(JepaProjector::from_bytes(&st_dup_meta), Err(Error::CorruptFormat(_))));

        let st_dup_tensor = build_synthetic_safetensors(
            16,
            8,
            false,
            "\"resid_scale\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},",
            false,
            &[],
        );
        assert!(matches!(JepaProjector::from_bytes(&st_dup_tensor), Err(Error::CorruptFormat(_))));

        // FIFO path rejected cleanly without blocking!
        let tmp_dir = std::env::temp_dir().join(format!("anamnesis_jepa_fifo_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let fifo = tmp_dir.join("evil.bin");
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let fifo_err = JepaProjector::load_from_path(&fifo);
        assert!(matches!(fifo_err, Err(Error::NotRegularFile { ref kind, .. }) if kind == "fifo"));
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_lex_gated_hybrid_fusion_switching() {
        // High-confidence lexical match (top1_lex = 0.80 >= 0.18) -> trusts Key A2!
        let dense = [0.20f32, 0.90f32, 0.10f32];
        let lex_hi = [0.80f32, 0.10f32, 0.05f32];
        let fused_hi = lex_gated_hybrid_scores(&dense, &lex_hi, LEX_GATED_TAU, LEX_GATED_ALPHA).unwrap();
        assert!(fused_hi[0] > fused_hi[1], "strong Key A2 must win: {fused_hi:?}");

        // Entity-free / weak lexical match (top1_lex = 0.10 < 0.18) -> JEPA dense lifts doc 1!
        let lex_lo = [0.10f32, 0.06f32, 0.02f32];
        let fused_lo = lex_gated_hybrid_scores(&dense, &lex_lo, LEX_GATED_TAU, LEX_GATED_ALPHA).unwrap();
        assert!(fused_lo[1] > fused_lo[0], "weak-lex JEPA dense must lift doc 1: {fused_lo:?}");

        // Multi-chunk lexical tie (two chunks from same chapter at 0.350 vs 0.348, margin 0.002):
        // lex==0.0 hub with huge dense (0.95) MUST NOT hijack either lexical chunk, while dense
        // cleanly breaks the tie in favor of chunk 1 (0.348, dense=0.25) over chunk 0 (0.350, dense=0.05)!
        let dense_tie = [0.05f32, 0.25f32, 0.95f32];
        let lex_tie = [0.350f32, 0.348f32, 0.0f32];
        let fused_tie = lex_gated_hybrid_scores(&dense_tie, &lex_tie, LEX_GATED_TAU, LEX_GATED_ALPHA).unwrap();
        assert!(fused_tie[1] > fused_tie[0], "dense should break multi-chunk lexical tie: {fused_tie:?}");
        assert!(fused_tie[0] > fused_tie[2], "lex==0 hub must NOT leapfrog tying lexical chunk: {fused_tie:?}");
        assert!(fused_tie[1] > fused_tie[2], "lex==0 hub must NOT hijack multi-chunk tie: {fused_tie:?}");
    }

    #[test]
    fn test_jepa_safetensors_json_unicode_and_surrogates() {
        // Literal UTF-8 emoji accepted
        let st_emoji = build_synthetic_safetensors(
            16,
            8,
            false,
            "\"__metadata__\":{\"note\":\"rocket 🚀 ok\"},",
            false,
            &[],
        );
        assert!(JepaProjector::from_bytes(&st_emoji).is_ok());

        // Valid UTF-16 surrogate pair (\uD83D\uDE80 == 🚀) and BMP escape (\u0041 == A) accepted
        let st_pair = build_synthetic_safetensors(
            16,
            8,
            false,
            "\"__metadata__\":{\"note\":\"\\u0041\\uD83D\\uDE80\"},",
            false,
            &[],
        );
        assert!(JepaProjector::from_bytes(&st_pair).is_ok());

        // Verify exact decoded string matches "A🚀"
        let mut cur = JsonCursor::new("\"\\u0041\\uD83D\\uDE80\"");
        assert_eq!(cur.parse_string().unwrap(), "A\u{1F680}");

        // Lone high surrogate rejected
        let st_lone_hi = build_synthetic_safetensors(
            16,
            8,
            false,
            "\"__metadata__\":{\"bad\":\"\\uD83D\"},",
            false,
            &[],
        );
        assert!(matches!(
            JepaProjector::from_bytes(&st_lone_hi),
            Err(Error::CorruptFormat(_))
        ));

        // High surrogate followed by non-low BMP escape rejected
        let st_bad_pair = build_synthetic_safetensors(
            16,
            8,
            false,
            "\"__metadata__\":{\"bad\":\"\\uD83D\\u0041\"},",
            false,
            &[],
        );
        assert!(matches!(
            JepaProjector::from_bytes(&st_bad_pair),
            Err(Error::CorruptFormat(_))
        ));

        // Lone low surrogate rejected
        let st_lone_lo = build_synthetic_safetensors(
            16,
            8,
            false,
            "\"__metadata__\":{\"bad\":\"\\uDE80\"},",
            false,
            &[],
        );
        assert!(matches!(
            JepaProjector::from_bytes(&st_lone_lo),
            Err(Error::CorruptFormat(_))
        ));

        // Signed hex (\u+041 and \u-041) rejected strictly!
        for bad_esc in ["\\u+041", "\\u-041"] {
            let st_signed = build_synthetic_safetensors(
                16,
                8,
                false,
                &format!("\"__metadata__\":{{\"bad\":\"{bad_esc}\"}},"),
                false,
                &[],
            );
            assert!(
                matches!(JepaProjector::from_bytes(&st_signed), Err(Error::CorruptFormat(_))),
                "signed unicode escape {bad_esc} must be rejected"
            );
        }
    }
}
