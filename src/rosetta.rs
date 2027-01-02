// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-Rust closed-form Rosetta passport solvers (zero `crates.io` deps):
//! - Full-dim rectangular dual-Ridge `n_embd -> 256` (`W = X^T (X X^T + lambda I_N)^{-1} Y`)
//!   saved as `ANMX0002` with nested λ-selection and strictly untouched held-out gate receipt.
//! - Orthogonal Procrustes (`R = V U^T` minimizing `||X R^T - Y||_F`) saved as `ANMX0001`.
//! - Ridge linear alignment (`(X^T X + lambda I)^{-1} X^T Y`) via Cholesky factorization.
//! - CORAL covariance alignment (`C_s^{-1/2} C_t^{1/2}`) via symmetric Jacobi eigendecomposition.

use crate::error::{Error, Result};
use crate::hash::{f16_to_f32, hex_encode, sha256_bytes};
use crate::wpk::{ProcrustesMap, RosettaGateReceipt, RosettaMapV2, RosettaPassport, WeightFormat};
use std::path::{Path, PathBuf};

/// Embedded clean public-corpus `1,024`-anchor pack (zero private session/vault text).
pub const PUBLIC_ANCHORS_TOML: &str = include_str!("../assets/public_anchors.toml");
/// Embedded exact `1,024 x 256` `Qwen3-4B L12` Hub `W_PK` FP16 vectors paired 1:1 with `PUBLIC_ANCHORS_TOML`.
pub const HUB_ANCHORS_F16_BYTES: &[u8] = include_bytes!("../assets/hub_anchors_f16.bin");
/// Expected dimension of each Hub anchor vector.
pub const HUB_ANCHORS_DIM: usize = 256;
/// Fixed regularization grid selected on the nested inner validation split.
pub const ROSETTA_LAMBDA_GRID: [f64; 5] = [0.1, 1.0, 5.0, 20.0, 100.0];
/// Default self-verifying held-out gate thresholds.
pub const ROSETTA_GATE_MIN_TOP1: f32 = 0.70;
pub const ROSETTA_GATE_MIN_MARGIN: f32 = 0.15;
pub const ROSETTA_GATE_MIN_RANK: u32 = 200;
pub const ROSETTA_GATE_MIN_SPAN_ENERGY: f32 = 0.75;
pub const ROSETTA_GATE_FULL_FIT_MIN: usize = 256;

/// Strictly decodes raw little-endian `N x 256` FP16 Hub anchor bytes, rejecting
/// truncated/misaligned buffers and raw FP16 `NaN`/`±Inf` (`exp == 31`) bit patterns.
pub fn decode_hub_anchors_f16_bytes(bytes: &[u8]) -> Result<Vec<Vec<f32>>> {
    let row_bytes = HUB_ANCHORS_DIM * 2;
    if bytes.is_empty() || !bytes.len().is_multiple_of(row_bytes) {
        return Err(Error::CorruptFormat(format!(
            "invalid hub_anchors_f16.bin length: {}",
            bytes.len()
        )));
    }
    let count = bytes.len() / row_bytes;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(row_bytes) {
        let mut row = Vec::with_capacity(HUB_ANCHORS_DIM);
        for pair in chunk.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(*pair);
            // Check raw FP16 exponent bits directly because `f16_to_f32` maps exp == 31 to 0.0.
            if ((bits >> 10) & 0x1f) == 0x1f {
                return Err(Error::CorruptFormat(format!(
                    "non-finite FP16 scalar 0x{bits:04x} in hub_anchors_f16.bin"
                )));
            }
            let v = crate::hash::f16_to_f32(bits);
            if !v.is_finite() {
                return Err(Error::CorruptFormat(
                    "non-finite scalar in hub_anchors_f16.bin".into(),
                ));
            }
            row.push(v);
        }
        out.push(row);
    }
    Ok(out)
}

/// Loads the clean paired `256-D` `Qwen3-4B L12` Hub `W_PK` anchor vectors (`1,024 x 256`).
pub fn load_hub_anchors_f16() -> Result<Vec<Vec<f32>>> {
    decode_hub_anchors_f16_bytes(HUB_ANCHORS_F16_BYTES)
}

/// Computes a canonical content-based SHA-256 hex fingerprint (first 16 hex chars)
/// for a GGUF model file by hashing its byte length plus its first and last 64 KiB.
/// Shared by `setup.rs`, `profile.rs`, and `engine.rs` so Rosetta passports and
/// calibration profiles never collide across equal-sized models.
pub fn model_fingerprint_hex(model_path: &Path) -> Result<String> {
    use std::os::unix::fs::FileExt;
    let file = std::fs::File::open(model_path).map_err(|e| Error::Io {
        context: format!("open model {}", model_path.display()),
        detail: e.to_string(),
    })?;
    let meta = file.metadata().map_err(|e| Error::Io {
        context: format!("stat model {}", model_path.display()),
        detail: e.to_string(),
    })?;
    if !meta.is_file() {
        return Err(Error::InvalidArg("model path must be a regular file".into()));
    }
    let len = meta.len();
    let size = len.min(65_536) as usize;
    let mut first = vec![0u8; size];
    let mut last = vec![0u8; size];
    if size > 0 {
        file.read_exact_at(&mut first, 0).map_err(|e| Error::Io {
            context: format!("read model head {}", model_path.display()),
            detail: e.to_string(),
        })?;
        file.read_exact_at(&mut last, len - size as u64).map_err(|e| Error::Io {
            context: format!("read model tail {}", model_path.display()),
            detail: e.to_string(),
        })?;
    }
    let digest = crate::hash::sha256_parts(&[&len.to_le_bytes(), &first, &last]);
    Ok(hex_encode(&digest[..8]))
}

/// Loads the clean public anchor sentences embedded in the binary, properly unescaping
/// TOML basic strings so 1:1 pairing with `hub_anchors_f16.bin` is preserved byte-for-byte.
pub fn load_public_anchors() -> Vec<String> {
    let mut out = Vec::new();
    let mut in_array = false;
    for raw_line in PUBLIC_ANCHORS_TOML.lines() {
        let line = raw_line.trim();
        if line.starts_with("anchors") && line.contains('[') {
            in_array = true;
            continue;
        }
        if !in_array {
            continue;
        }
        if line.starts_with(']') {
            break;
        }
        if let Some(rest) = line.strip_prefix('"') {
            let trimmed = rest.trim_end_matches(',');
            if let Some(inner) = trimmed.strip_suffix('"') {
                let mut unescaped = String::with_capacity(inner.len());
                let mut chars = inner.chars();
                while let Some(ch) = chars.next() {
                    if ch == '\\' {
                        match chars.next() {
                            Some('"') => unescaped.push('"'),
                            Some('\\') => unescaped.push('\\'),
                            Some('n') => unescaped.push('\n'),
                            Some('t') => unescaped.push('\t'),
                            Some('r') => unescaped.push('\r'),
                            Some(other) => {
                                unescaped.push('\\');
                                unescaped.push(other);
                            }
                            None => unescaped.push('\\'),
                        }
                    } else {
                        unescaped.push(ch);
                    }
                }
                if !unescaped.is_empty() {
                    out.push(unescaped);
                }
            }
        }
    }
    out
}

/// SHA-256 hex digest of the embedded clean public anchor pack.
pub fn public_anchors_sha256() -> String {
    hex_encode(&sha256_bytes(PUBLIC_ANCHORS_TOML.as_bytes()))
}

/// Deterministic filename for a model's cached `128 KB` FP16 `ANMX0001` passport.
pub fn passport_filename(model_hash_hex: &str) -> String {
    let clean: String = model_hash_hex
        .chars()
        .take(32)
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .collect();
    format!("{clean}.anmx")
}

/// Discovers a cached legacy `ANMX0001` Rosetta passport `<model_hash>.anmx` inside `models_dir`.
pub fn discover_passport(models_dir: &Path, model_hash_hex: &str) -> Result<Option<(PathBuf, ProcrustesMap)>> {
    let p = models_dir.join(passport_filename(model_hash_hex));
    if !p.is_file() {
        return Ok(None);
    }
    Ok(Some((p.clone(), ProcrustesMap::load(&p)?)))
}

/// Discovers a cached Rosetta passport (`ANMX0002` or legacy `ANMX0001`) inside `models_dir`.
pub fn discover_passport_any(
    models_dir: &Path,
    model_hash_hex: &str,
) -> Result<Option<(PathBuf, RosettaPassport)>> {
    let p = models_dir.join(passport_filename(model_hash_hex));
    if !p.is_file() {
        return Ok(None);
    }
    Ok(Some((p.clone(), RosettaPassport::load(&p)?)))
}

/// Symmetric Jacobi eigendecomposition for an `n x n` row-major symmetric matrix `A`.
/// Returns `(eigenvalues, eigenvectors_columns)` where `eigenvectors[r * n + c]` is the
/// `r`-th component of the `c`-th unit eigenvector, sorted by descending eigenvalue.
pub fn jacobi_symmetric_eigen(a_in: &[f64], n: usize, max_sweeps: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 || a_in.len() != n * n || a_in.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArg("invalid matrix for Jacobi eigendecomposition".into()));
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let eps = 1e-12;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= eps {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[r * n + p] = np;
                        a[p * n + r] = np;
                        a[r * n + q] = nq;
                        a[q * n + r] = nq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= eps {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let mut vals = Vec::with_capacity(n);
    let mut vecs = vec![0.0f64; n * n];
    for (col_new, &col_old) in order.iter().enumerate() {
        vals.push(a[col_old * n + col_old]);
        for r in 0..n {
            vecs[r * n + col_new] = v[r * n + col_old];
        }
    }
    Ok((vals, vecs))
}

/// Computes `C = A * B` for row-major matrices `A (m x k)` and `B (k x n)`.
fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for (p, &aip) in a_row.iter().enumerate() {
            if aip == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row.iter()) {
                *c_ij += aip * b_pj;
            }
        }
    }
    c
}

/// Computes the lower-triangular Cholesky factor `L` such that `A = L L^T`.
pub fn cholesky_factor(a: &[f64], d: usize) -> Result<Vec<f64>> {
    if d == 0 || a.len() != d * d {
        return Err(Error::InvalidArg("cholesky_factor dimension mismatch".into()));
    }
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        let li_off = i * d;
        for j in 0..=i {
            let lj_off = j * d;
            let mut sum = a[li_off + j];
            for k in 0..j {
                sum -= l[li_off + k] * l[lj_off + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(Error::InvalidArg("matrix not positive definite for Cholesky".into()));
                }
                l[li_off + j] = sum.sqrt();
            } else {
                l[li_off + j] = sum / l[lj_off + j];
            }
        }
    }
    Ok(l)
}

/// Solves `L L^T X = B` given a precomputed lower-triangular Cholesky factor `L`.
pub fn cholesky_solve_from_factor(l: &[f64], b: &[f64], d: usize, m: usize) -> Vec<f64> {
    let mut z = vec![0.0f64; d * m];
    for i in 0..d {
        let diag = l[i * d + i];
        let li_off = i * d;
        let zi_off = i * m;
        for c in 0..m {
            let mut sum = b[zi_off + c];
            for k in 0..i {
                sum -= l[li_off + k] * z[k * m + c];
            }
            z[zi_off + c] = sum / diag;
        }
    }
    let mut x = vec![0.0f64; d * m];
    for i in (0..d).rev() {
        let diag = l[i * d + i];
        let xi_off = i * m;
        for c in 0..m {
            let mut sum = z[xi_off + c];
            for k in (i + 1)..d {
                sum -= l[k * d + i] * x[k * m + c];
            }
            x[xi_off + c] = sum / diag;
        }
    }
    x
}

/// Solves a symmetric positive-definite system `A * X = B` via Cholesky factorization.
/// `A` is `d x d` row-major, `B` is `d x m` row-major.
pub fn cholesky_solve(a: &[f64], b: &[f64], d: usize, m: usize) -> Result<Vec<f64>> {
    if a.len() != d * d || b.len() != d * m {
        return Err(Error::InvalidArg("cholesky_solve dimension mismatch".into()));
    }
    let l = cholesky_factor(a, d)?;
    Ok(cholesky_solve_from_factor(&l, b, d, m))
}

/// Computes the exact polar orthogonal factor `R = argmin_{R^T R = I} ||R - M||_F`
/// of a square `d x d` matrix `M` using symmetric Jacobi eigendecomposition of `M^T M`
/// (with tiny diagonal regularization on rank-deficient directions for exact orthogonality).
pub fn orthogonal_polar_factor(m: &[f64], d: usize) -> Result<Vec<f64>> {
    if d == 0 || m.len() != d * d || m.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArg("invalid square matrix for polar factor".into()));
    }
    // Use one-sided Jacobi SVD on M (columns orthogonalization) for full numerical precision
    // even when singular values span many orders of magnitude or equal zero!
    let mut u = m.to_vec(); // d x d, columns become U * Sigma
    let mut v = vec![0.0f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    let tol = 1e-13;
    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut converged = true;
        for p in 0..d {
            for q in (p + 1)..d {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for r in 0..d {
                    let up = u[r * d + p];
                    let uq = u[r * d + q];
                    alpha += up * up;
                    beta += uq * uq;
                    gamma += up * uq;
                }
                if gamma.abs() <= tol * (alpha * beta).sqrt().max(1e-30) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..d {
                    let up = u[r * d + p];
                    let uq = u[r * d + q];
                    u[r * d + p] = c * up - s * uq;
                    u[r * d + q] = s * up + c * uq;

                    let vp = v[r * d + p];
                    let vq = v[r * d + q];
                    v[r * d + p] = c * vp - s * vq;
                    v[r * d + q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }
    // Normalize non-zero columns of U; fill null-space columns via modified Gram-Schmidt.
    let mut u_cols: Vec<Vec<f64>> = (0..d)
        .map(|col| (0..d).map(|r| u[r * d + col]).collect())
        .collect();
    let mut kept = vec![false; d];
    for (col, vec_col) in u_cols.iter_mut().enumerate() {
        let norm: f64 = vec_col.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for x in vec_col.iter_mut() {
                *x /= norm;
            }
            kept[col] = true;
        }
    }
    for col in 0..d {
        if kept[col] {
            continue;
        }
        let mut filled = false;
        for basis in 0..d {
            let mut cand = vec![0.0f64; d];
            cand[basis] = 1.0;
            for (j, other) in u_cols.iter().enumerate() {
                if !kept[j] {
                    continue;
                }
                let dot: f64 = cand.iter().zip(other.iter()).map(|(a, b)| a * b).sum();
                for (ci, oi) in cand.iter_mut().zip(other.iter()) {
                    *ci -= dot * oi;
                }
            }
            let norm: f64 = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-8 {
                for ci in &mut cand {
                    *ci /= norm;
                }
                u_cols[col] = cand;
                kept[col] = true;
                filled = true;
                break;
            }
        }
        if !filled {
            return Err(Error::InvalidArg("failed to complete orthogonal basis".into()));
        }
    }
    // R = U * V^T
    let mut r_mat = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut sum = 0.0f64;
            for k in 0..d {
                sum += u_cols[k][i] * v[j * d + k];
            }
            r_mat[i * d + j] = sum;
        }
    }
    Ok(r_mat)
}

/// Solves closed-form **Orthogonal Procrustes**:
/// finds orthogonal `R` (`d x d`, `R^T R = I`) minimizing `sum_i ||R x_i - y_i||_2^2`.
/// Note: `target = R * source` (matching `ProcrustesMap::map_forward`).
pub fn solve_procrustes(
    source: &[Vec<f32>],
    target: &[Vec<f32>],
    dim: usize,
    source_spine: String,
    target_spine: String,
) -> Result<ProcrustesMap> {
    if source.is_empty() || source.len() != target.len() || dim == 0 {
        return Err(Error::InvalidArg(
            "Procrustes requires non-empty paired source/target slices".into(),
        ));
    }
    // Cross-covariance M = sum_i y_i * x_i^T
    let mut m = vec![0.0f64; dim * dim];
    for (x, y) in source.iter().zip(target.iter()) {
        if x.len() != dim || y.len() != dim {
            return Err(Error::InvalidArg("Procrustes vector dimension mismatch".into()));
        }
        for (i, &yi) in y.iter().enumerate() {
            let yf = f64::from(yi);
            if !yf.is_finite() {
                return Err(Error::InvalidArg("non-finite target vector".into()));
            }
            let row = &mut m[i * dim..(i + 1) * dim];
            for (dst, &xj) in row.iter_mut().zip(x.iter()) {
                let xf = f64::from(xj);
                if !xf.is_finite() {
                    return Err(Error::InvalidArg("non-finite source vector".into()));
                }
                *dst += yf * xf;
            }
        }
    }
    let r64 = orthogonal_polar_factor(&m, dim)?;
    let r32: Vec<f32> = r64.into_iter().map(|v| v as f32).collect();
    ProcrustesMap::new(dim, source_spine, target_spine, r32)
}

/// Solves Ridge regression `W` (`dim x dim`) such that `y ≈ W x`:
/// `W^T = (X^T X + lambda I)^{-1} X^T Y`.
pub fn solve_ridge(source: &[Vec<f32>], target: &[Vec<f32>], dim: usize, lambda: f64) -> Result<Vec<f64>> {
    if source.is_empty() || source.len() != target.len() || dim == 0 || !lambda.is_finite() || lambda <= 0.0 {
        return Err(Error::InvalidArg("invalid Ridge solver inputs".into()));
    }
    let mut xtx = vec![0.0f64; dim * dim];
    let mut xty = vec![0.0f64; dim * dim];
    for (x, y) in source.iter().zip(target.iter()) {
        if x.len() != dim || y.len() != dim {
            return Err(Error::InvalidArg("Ridge vector dimension mismatch".into()));
        }
        for i in 0..dim {
            let xi = f64::from(x[i]);
            for j in 0..dim {
                xtx[i * dim + j] += xi * f64::from(x[j]);
                xty[i * dim + j] += xi * f64::from(y[j]);
            }
        }
    }
    for i in 0..dim {
        xtx[i * dim + i] += lambda;
    }
    let wt = cholesky_solve(&xtx, &xty, dim, dim)?;
    // Transpose back so W[r * dim + c] = wt[c * dim + r]
    let mut w = vec![0.0f64; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            w[r * dim + c] = wt[c * dim + r];
        }
    }
    Ok(w)
}

/// Closed-form CORAL alignment transform (`y = C_t^{1/2} C_s^{-1/2} (x - mu_s) + mu_t`).
#[derive(Debug, Clone)]
pub struct CoralTransform {
    pub dim: usize,
    pub mean_src: Vec<f64>,
    pub mean_tgt: Vec<f64>,
    pub matrix: Vec<f64>,
}

impl CoralTransform {
    pub fn fit(source: &[Vec<f32>], target: &[Vec<f32>], dim: usize, eps: f64) -> Result<Self> {
        if source.len() < 2 || target.len() < 2 || dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(Error::InvalidArg("invalid CORAL inputs".into()));
        }
        let cov_and_mean = |xs: &[Vec<f32>]| -> Result<(Vec<f64>, Vec<f64>)> {
            let mut mean = vec![0.0f64; dim];
            for x in xs {
                if x.len() != dim {
                    return Err(Error::InvalidArg("CORAL vector dimension mismatch".into()));
                }
                for (m, &v) in mean.iter_mut().zip(x.iter()) {
                    *m += f64::from(v);
                }
            }
            let inv_n = 1.0 / xs.len() as f64;
            for m in &mut mean {
                *m *= inv_n;
            }
            let mut cov = vec![0.0f64; dim * dim];
            let inv_df = 1.0 / (xs.len() - 1) as f64;
            for x in xs {
                for i in 0..dim {
                    let di = f64::from(x[i]) - mean[i];
                    for j in 0..dim {
                        cov[i * dim + j] += di * (f64::from(x[j]) - mean[j]);
                    }
                }
            }
            for c in &mut cov {
                *c *= inv_df;
            }
            for i in 0..dim {
                cov[i * dim + i] += eps;
            }
            Ok((mean, cov))
        };
        let (mean_src, cov_s) = cov_and_mean(source)?;
        let (mean_tgt, cov_t) = cov_and_mean(target)?;
        let (vals_s, vecs_s) = jacobi_symmetric_eigen(&cov_s, dim, 60)?;
        let (vals_t, vecs_t) = jacobi_symmetric_eigen(&cov_t, dim, 60)?;

        // C_s^{-1/2} = V_s diag(1/sqrt(lam)) V_s^T
        // C_t^{1/2}  = V_t diag(sqrt(lam)) V_t^T
        let build_sym_pow = |vals: &[f64], vecs: &[f64], exp: f64| -> Vec<f64> {
            let mut out = vec![0.0f64; dim * dim];
            for k in 0..dim {
                let s = vals[k].max(eps).powf(exp);
                for i in 0..dim {
                    let vik = vecs[i * dim + k] * s;
                    for j in 0..dim {
                        out[i * dim + j] += vik * vecs[j * dim + k];
                    }
                }
            }
            out
        };
        let cs_inv_sqrt = build_sym_pow(&vals_s, &vecs_s, -0.5);
        let ct_sqrt = build_sym_pow(&vals_t, &vecs_t, 0.5);
        let matrix = matmul(&ct_sqrt, dim, dim, &cs_inv_sqrt, dim);
        Ok(Self {
            dim,
            mean_src,
            mean_tgt,
            matrix,
        })
    }

    pub fn apply(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.dim {
            return Err(Error::InvalidArg("CORAL input dimension mismatch".into()));
        }
        let mut out = vec![0.0f32; self.dim];
        for i in 0..self.dim {
            let row = &self.matrix[i * self.dim..(i + 1) * self.dim];
            let mut sum = self.mean_tgt[i];
            for j in 0..self.dim {
                sum += row[j] * (f64::from(x[j]) - self.mean_src[j]);
            }
            out[i] = sum as f32;
        }
        Ok(out)
    }
}

/// Solves and saves a `128 KB` FP16 `ANMX0001` Rosetta passport atomically.
pub fn save_passport_f16(map: &ProcrustesMap, models_dir: &Path, model_hash_hex: &str) -> Result<PathBuf> {
    crate::jepa_v5::ensure_private_dir(models_dir)?;
    let path = models_dir.join(passport_filename(model_hash_hex));
    map.save_with_format(&path, WeightFormat::F16)?;
    Ok(path)
}

/// Solves and saves an FP16 `ANMX0002` rectangular dual-Ridge Rosetta passport atomically.
pub fn save_passport_v2_f16(
    map: &RosettaMapV2,
    models_dir: &Path,
    model_hash_hex: &str,
) -> Result<PathBuf> {
    crate::jepa_v5::ensure_private_dir(models_dir)?;
    let path = models_dir.join(passport_filename(model_hash_hex));
    map.save_with_format(&path, WeightFormat::F16)?;
    Ok(path)
}

fn round_f32_through_f16(v: f32) -> Result<f32> {
    if !v.is_finite() || v.abs() > 65504.0 {
        return Err(Error::InvalidArg("dual-Ridge weight outside finite binary16 range".into()));
    }
    let bits = v.clamp(-65504.0, 65504.0).to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    if exp < -25 {
        return Ok(f16_to_f32(sign));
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
    let h = sign | (base + trunc + inc) as u16;
    if h & 0x7c00 == 0x7c00 {
        return Err(Error::InvalidArg("dual-Ridge weight overflowed binary16".into()));
    }
    Ok(f16_to_f32(h))
}

fn unit_normalize_f64(v: &[f64]) -> Result<Vec<f64>> {
    let nsq: f64 = v.iter().map(|x| x * x).sum();
    let n = nsq.sqrt();
    if !n.is_finite() || n <= 1e-12 {
        return Err(Error::InvalidArg("near-zero vector during Rosetta normalization".into()));
    }
    let inv = 1.0 / n;
    Ok(v.iter().map(|x| x * inv).collect())
}

fn compute_gram_symmetric(rows: &[Vec<f64>]) -> Vec<f64> {
    let n = rows.len();
    let mut g = vec![0.0f64; n * n];
    for i in 0..n {
        let ri = &rows[i];
        for j in 0..=i {
            let mut s = 0.0f64;
            for (&a, &b) in ri.iter().zip(rows[j].iter()) {
                s += a * b;
            }
            g[i * n + j] = s;
            g[j * n + i] = s;
        }
    }
    g
}

fn compute_cross_gram(queries: &[Vec<f64>], keys: &[Vec<f64>]) -> Vec<f64> {
    let nq = queries.len();
    let nk = keys.len();
    let mut k = vec![0.0f64; nq * nk];
    for (qi, q) in queries.iter().enumerate() {
        let row = &mut k[qi * nk..(qi + 1) * nk];
        for (kj, key) in keys.iter().enumerate() {
            let mut s = 0.0f64;
            for (&a, &b) in q.iter().zip(key.iter()) {
                s += a * b;
            }
            row[kj] = s;
        }
    }
    k
}

/// Computes exact numerical rank of `X_fit` and mean held-out span energy
/// `mean_v ||P_{span(X_fit)} x_val_v||_2^2` via pivoted Cholesky on `G_fit = X_fit X_fit^T`.
/// Directly catches low-rank / underdetermined maps without forming an `N x N` eigendecomposition.
pub fn pivoted_cholesky_rank_and_span(
    g_fit: &[f64],
    k_val: &[f64],
    n_fit: usize,
    n_val: usize,
    rel_tol: f64,
) -> (u32, f32) {
    if n_fit == 0 || g_fit.len() != n_fit * n_fit {
        return (0, 0.0);
    }
    let mut diag: Vec<f64> = (0..n_fit).map(|i| g_fit[i * n_fit + i].max(0.0)).collect();
    let max_diag = diag.iter().copied().fold(0.0f64, f64::max);
    if !max_diag.is_finite() || max_diag <= 1e-15 {
        return (0, 0.0);
    }
    let cutoff = max_diag * rel_tol;
    let mut piv: Vec<usize> = (0..n_fit).collect();
    // Store L as rows of length `n_fit`, allocated up to discovered rank `r`.
    let mut l_rows: Vec<Vec<f64>> = Vec::with_capacity(n_fit.min(512));
    for step in 0..n_fit {
        let mut best_pos = step;
        let mut best_val = diag[piv[step]];
        for pos in (step + 1)..n_fit {
            let v = diag[piv[pos]];
            if v > best_val {
                best_val = v;
                best_pos = pos;
            }
        }
        if !best_val.is_finite() || best_val <= cutoff {
            break;
        }
        piv.swap(step, best_pos);
        for l_prev in &mut l_rows {
            l_prev.swap(step, best_pos);
        }
        let p_idx = piv[step];
        let pivot_sqrt = best_val.sqrt();
        let mut row = vec![0.0f64; n_fit];
        row[step] = pivot_sqrt;
        for pos in (step + 1)..n_fit {
            let j_idx = piv[pos];
            let mut sum = g_fit[p_idx * n_fit + j_idx];
            for l_prev in &l_rows {
                sum -= l_prev[step] * l_prev[pos];
            }
            let val = sum / pivot_sqrt;
            row[pos] = val;
            diag[j_idx] = (diag[j_idx] - val * val).max(0.0);
        }
        l_rows.push(row);
    }
    let rank = l_rows.len();
    if rank == 0 || n_val == 0 || k_val.len() != n_val * n_fit {
        return (rank as u32, 0.0);
    }
    let mut total_energy = 0.0f64;
    let mut z = vec![0.0f64; rank];
    for v in 0..n_val {
        let kv = &k_val[v * n_fit..(v + 1) * n_fit];
        let mut energy = 0.0f64;
        for r in 0..rank {
            let l_r = &l_rows[r];
            let mut sum = kv[piv[r]];
            for (k, &zk) in z.iter().enumerate().take(r) {
                sum -= l_rows[k][r] * zk;
            }
            let zr = sum / l_r[r];
            z[r] = zr;
            energy += zr * zr;
        }
        total_energy += energy.clamp(0.0, 1.0);
    }
    (rank as u32, (total_energy / n_val as f64) as f32)
}

/// Solves closed-form rectangular **dual Ridge** in pure Rust `f64`:
/// given `X (N x src_dim)` and `Y (N x dst_dim)`, computes
/// `W^T = X^T (X X^T + lambda I_N)^{-1} Y` and returns row-major
/// `W (dst_dim x src_dim)` such that `y_hat[j] = sum_i W[j * src_dim + i] * x[i]`.
pub fn solve_dual_ridge(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    src_dim: usize,
    dst_dim: usize,
    lambda: f64,
) -> Result<Vec<f64>> {
    let n = x.len();
    if n == 0 || y.len() != n || src_dim == 0 || dst_dim == 0 || !lambda.is_finite() || lambda <= 0.0
    {
        return Err(Error::InvalidArg("invalid dual-Ridge solver inputs".into()));
    }
    for (xi, yi) in x.iter().zip(y.iter()) {
        if xi.len() != src_dim || yi.len() != dst_dim {
            return Err(Error::InvalidArg("dual-Ridge vector dimension mismatch".into()));
        }
        if xi.iter().any(|v| !v.is_finite()) || yi.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArg("non-finite dual-Ridge input".into()));
        }
    }
    let mut g = compute_gram_symmetric(x);
    for i in 0..n {
        g[i * n + i] += lambda;
    }
    let mut y_flat = Vec::with_capacity(n * dst_dim);
    for yi in y {
        y_flat.extend_from_slice(yi);
    }
    let a = cholesky_solve(&g, &y_flat, n, dst_dim)?;
    // W[j * src_dim + i] = sum_k A[k * dst_dim + j] * X[k][i]
    let mut w = vec![0.0f64; dst_dim * src_dim];
    for j in 0..dst_dim {
        let w_row = &mut w[j * src_dim..(j + 1) * src_dim];
        for (k, xk) in x.iter().enumerate() {
            let akj = a[k * dst_dim + j];
            if akj == 0.0 {
                continue;
            }
            for (dst, &xki) in w_row.iter_mut().zip(xk.iter()) {
                *dst += akj * xki;
            }
        }
    }
    Ok(w)
}

fn eval_twin_metrics(preds: &[Vec<f32>], targets: &[Vec<f64>]) -> (f32, f32, f32) {
    let n = preds.len();
    if n == 0 || targets.len() != n {
        return (0.0, 0.0, 0.0);
    }
    let mut top1_hits = 0usize;
    let mut diag_sum = 0.0f64;
    let mut off_sum = 0.0f64;
    let mut off_count = 0usize;
    for (i, p) in preds.iter().enumerate() {
        let mut best_j = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for (j, t) in targets.iter().enumerate() {
            let s: f64 = p.iter().zip(t.iter()).map(|(&a, &b)| f64::from(a) * b).sum();
            if s > best_s {
                best_s = s;
                best_j = j;
            }
            if i == j {
                diag_sum += s;
            } else {
                off_sum += s;
                off_count += 1;
            }
        }
        if best_j == i {
            top1_hits += 1;
        }
    }
    let mean_cos = diag_sum / n as f64;
    let margin = if off_count > 0 {
        mean_cos - (off_sum / off_count as f64)
    } else {
        0.0
    };
    ((top1_hits as f64 / n as f64) as f32, margin as f32, mean_cos as f32)
}

fn select_evenly_spaced(indices: &[usize], count: usize) -> (Vec<usize>, Vec<usize>) {
    if count == 0 || indices.is_empty() {
        return (Vec::new(), indices.to_vec());
    }
    if count >= indices.len() {
        return (indices.to_vec(), Vec::new());
    }
    let mut picked_mask = vec![false; indices.len()];
    let mut picked = Vec::with_capacity(count);
    for k in 0..count {
        let pos = (k * (indices.len() - 1) + (count - 1) / 2) / (count - 1).max(1);
        let mut p = pos.min(indices.len() - 1);
        while picked_mask[p] && p + 1 < indices.len() {
            p += 1;
        }
        while picked_mask[p] && p > 0 {
            p -= 1;
        }
        if !picked_mask[p] {
            picked_mask[p] = true;
            picked.push(indices[p]);
        }
    }
    let mut rest = Vec::with_capacity(indices.len() - picked.len());
    for (pos, &idx) in indices.iter().enumerate() {
        if !picked_mask[pos] {
            rest.push(idx);
        }
    }
    (picked, rest)
}

/// Computes the scale-invariant symmetric inverse square root `M^{-1/2} = Q Lambda^{-1/2} Q^T`
/// using the pure-Rust Jacobi symmetric eigensolver, zeroing any eigenvalue
/// `<= rel_tol * lambda_max` so rank-deficient inputs (e.g. `src_dim < dst_dim`) remain finite.
fn sym_inv_sqrt(m_in: &[f64], dim: usize, rel_tol: f64) -> Result<Vec<f64>> {
    if dim == 0 || m_in.len() != dim * dim || m_in.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArg("invalid Gram matrix for polar inverse sqrt".into()));
    }
    let scale = (0..dim)
        .map(|i| m_in[i * dim + i].abs())
        .fold(0.0f64, f64::max);
    if !scale.is_finite() || scale <= 1e-30 {
        return Ok(vec![0.0f64; dim * dim]);
    }
    let inv_scale = 1.0 / scale;
    let m_scaled: Vec<f64> = m_in.iter().map(|&v| v * inv_scale).collect();
    let (vals, vecs) = jacobi_symmetric_eigen(&m_scaled, dim, 60)?;
    let lam_max = vals.iter().copied().fold(0.0f64, f64::max);
    if !lam_max.is_finite() || lam_max <= 1e-30 {
        return Ok(vec![0.0f64; dim * dim]);
    }
    let cutoff = lam_max * rel_tol;
    let inv_sqrt_scale = inv_scale.sqrt();
    let mut out = vec![0.0f64; dim * dim];
    for c in 0..dim {
        let lam = vals[c];
        if !lam.is_finite() || lam <= cutoff {
            continue;
        }
        let s = (1.0 / lam.sqrt()) * inv_sqrt_scale;
        for a in 0..dim {
            let vac = vecs[a * dim + c] * s;
            let row = &mut out[a * dim..(a + 1) * dim];
            for (b, dst) in row.iter_mut().enumerate() {
                *dst += vac * vecs[b * dim + c];
            }
        }
    }
    Ok(out)
}

/// Applies polar semi-orthogonalization `W_polar = W (W^T W)^{-1/2}` to a row-major
/// matrix `w_rm` of shape `(dst_dim, src_dim)` (representing column-vector map `W` of
/// shape `(src_dim, dst_dim)`). Yields exact `W_polar^T W_polar = I_{dst_dim}` when
/// `rank(W) == dst_dim`, and safely orthonormalizes the active `min(src_dim, dst_dim)`
/// subspace when `src_dim < dst_dim` by zeroing eigenvalues `<= 1e-12 * lambda_max`.
pub fn polar_semi_orthogonalize(
    w_rm: &[f64],
    src_dim: usize,
    dst_dim: usize,
) -> Result<Vec<f64>> {
    if src_dim == 0 || dst_dim == 0 || w_rm.len() != dst_dim * src_dim {
        return Err(Error::InvalidArg("invalid matrix dimensions for polar semi-orthogonalization".into()));
    }
    if w_rm.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArg("non-finite weight in polar semi-orthogonalization".into()));
    }
    let mut m = vec![0.0f64; dst_dim * dst_dim];
    for a in 0..dst_dim {
        let ra = &w_rm[a * src_dim..(a + 1) * src_dim];
        for b in 0..=a {
            let rb = &w_rm[b * src_dim..(b + 1) * src_dim];
            let mut s = 0.0f64;
            for (&x, &y) in ra.iter().zip(rb.iter()) {
                s += x * y;
            }
            m[a * dst_dim + b] = s;
            m[b * dst_dim + a] = s;
        }
    }
    let m_inv_sqrt = sym_inv_sqrt(&m, dst_dim, 1e-12)?;
    let mut w_polar = vec![0.0f64; dst_dim * src_dim];
    for a in 0..dst_dim {
        let inv_row = &m_inv_sqrt[a * dst_dim..(a + 1) * dst_dim];
        let out_row = &mut w_polar[a * src_dim..(a + 1) * src_dim];
        for (b, &coeff) in inv_row.iter().enumerate() {
            if coeff == 0.0 {
                continue;
            }
            let wb = &w_rm[b * src_dim..(b + 1) * src_dim];
            for (dst, &v) in out_row.iter_mut().zip(wb.iter()) {
                *dst += coeff * v;
            }
        }
    }
    // Up to 2 Newton-Schulz polar polish steps: W <- 0.5 * W * (3I - W^T W).
    // Quadratically eliminates Jacobi rounding residual on ill-conditioned inputs
    // (`1e-7 -> 1e-14`) while keeping exact zero eigenvalues zero on rank-deficient inputs.
    for _ in 0..2 {
        let mut g = vec![0.0f64; dst_dim * dst_dim];
        let mut max_diag = 0.0f64;
        for a in 0..dst_dim {
            let ra = &w_polar[a * src_dim..(a + 1) * src_dim];
            for b in 0..=a {
                let rb = &w_polar[b * src_dim..(b + 1) * src_dim];
                let mut s = 0.0f64;
                for (&x, &y) in ra.iter().zip(rb.iter()) {
                    s += x * y;
                }
                g[a * dst_dim + b] = s;
                g[b * dst_dim + a] = s;
            }
            if g[a * dst_dim + a] > max_diag {
                max_diag = g[a * dst_dim + a];
            }
        }
        if !max_diag.is_finite() || max_diag > 1.05 {
            break;
        }
        let mut idemp_err_sq = 0.0f64;
        let mut p = vec![0.0f64; dst_dim * dst_dim];
        for a in 0..dst_dim {
            for b in 0..dst_dim {
                let gab = g[a * dst_dim + b];
                // Compute residual against projector property G^2 = G (exact for both I_k and rank-d).
                let target = if a == b { 3.0 - gab } else { -gab };
                p[a * dst_dim + b] = 0.5 * target;
                let mut g2 = 0.0f64;
                for c in 0..dst_dim {
                    g2 += g[a * dst_dim + c] * g[c * dst_dim + b];
                }
                let d = g2 - gab;
                idemp_err_sq += d * d;
            }
        }
        if idemp_err_sq.sqrt() <= 1e-12 {
            break;
        }
        let mut next = vec![0.0f64; dst_dim * src_dim];
        for a in 0..dst_dim {
            let p_row = &p[a * dst_dim..(a + 1) * dst_dim];
            let out_row = &mut next[a * src_dim..(a + 1) * src_dim];
            for (b, &coeff) in p_row.iter().enumerate() {
                if coeff == 0.0 {
                    continue;
                }
                let wb = &w_polar[b * src_dim..(b + 1) * src_dim];
                for (dst, &v) in out_row.iter_mut().zip(wb.iter()) {
                    *dst += coeff * v;
                }
            }
        }
        w_polar = next;
    }
    Ok(w_polar)
}

/// Computes the mean fraction of squared norm of mapped held-out vectors `z_val`
/// captured by the orthonormal basis of mapped fit vectors `z_fit` in the projected
/// `dst_dim` Hub output space (using 2-pass modified Gram-Schmidt in `f64`).
/// Avoids unfairly penalizing wide models (`n_embd = 2560/4096/5120`) while still
/// catching low-rank / underdetermined output collapse (e.g. rank-64).
pub fn output_span_energy(
    z_fit: &[Vec<f64>],
    z_val: &[Vec<f64>],
    dst_dim: usize,
    tol_sq: f64,
) -> f32 {
    if z_fit.is_empty() || z_val.is_empty() || dst_dim == 0 {
        return 0.0;
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(dst_dim);
    for row in z_fit {
        if basis.len() >= dst_dim {
            break;
        }
        if row.len() != dst_dim {
            continue;
        }
        let orig_nsq: f64 = row.iter().map(|x| x * x).sum();
        if !orig_nsq.is_finite() || orig_nsq <= 1e-24 {
            continue;
        }
        let inv_orig = 1.0 / orig_nsq.sqrt();
        let mut v: Vec<f64> = row.iter().map(|x| x * inv_orig).collect();
        // Two-pass modified Gram-Schmidt for accurate numerical orthogonality.
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = v.iter().zip(b.iter()).map(|(&a, &c)| a * c).sum();
                for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= dot * bi;
                }
            }
        }
        let nsq: f64 = v.iter().map(|x| x * x).sum();
        if nsq.is_finite() && nsq > tol_sq {
            let inv = 1.0 / nsq.sqrt();
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
        }
    }
    if basis.is_empty() {
        return 0.0;
    }
    let mut total_energy = 0.0f64;
    for row in z_val {
        if row.len() != dst_dim {
            continue;
        }
        let nsq: f64 = row.iter().map(|x| x * x).sum();
        if !nsq.is_finite() || nsq <= 1e-24 {
            continue;
        }
        let mut proj_sq = 0.0f64;
        for b in &basis {
            let dot: f64 = row.iter().zip(b.iter()).map(|(&a, &c)| a * c).sum();
            proj_sq += dot * dot;
        }
        total_energy += (proj_sq / nsq).clamp(0.0, 1.0);
    }
    (total_energy / z_val.len() as f64) as f32
}

/// Evaluates whether a held-out Rosetta gate receipt satisfies all fail-closed thresholds.
pub fn receipt_passes_gate(r: &RosettaGateReceipt) -> bool {
    r.n_fit as usize >= ROSETTA_GATE_FULL_FIT_MIN
        && r.effective_rank >= ROSETTA_GATE_MIN_RANK
        && r.val_top1 >= ROSETTA_GATE_MIN_TOP1
        && r.val_margin >= ROSETTA_GATE_MIN_MARGIN
        && r.val_span_energy >= ROSETTA_GATE_MIN_SPAN_ENERGY
}

/// Fits a full-dim rectangular polar semi-orthogonal dual-Ridge `ANMX0002` Rosetta passport
/// uniformly across any model width `src_dim = n_embd` using:
/// 1. Deterministic domain-stratified nested split (`700` fit / `124` λ-val / `200` strictly
///    untouched final held-out test for `N = 1,024`, scaled proportionally for smaller mocks).
/// 2. Nested λ selection over `ROSETTA_LAMBDA_GRID` using the kernel trick + polar factor
///    `W_polar = W (W^T W)^{-1/2}` on `G_inner`.
/// 3. Final refit on `fit + λ-val`, polar semi-orthogonalization, non-tautological `256-D`
///    `val_span_energy = min(E_val / E_fit, cov(span(z_fit) -> y_val))` computed strictly after
///    `W_polar` is frozen, and FP16 quantization applied BEFORE held-out evaluation so the
///    stamped `RosettaGateReceipt` truthfully certifies the exact bytes written to disk.
pub fn fit_rosetta_v2(
    source: &[Vec<f32>],
    target: &[Vec<f32>],
    source_spine: String,
    target_spine: String,
) -> Result<RosettaMapV2> {
    let n = source.len();
    if n < 5 || target.len() != n {
        return Err(Error::InvalidArg(
            "Rosetta v2 calibration requires >= 5 paired source/target anchors".into(),
        ));
    }
    let src_dim = source[0].len();
    let dst_dim = target[0].len();
    if src_dim == 0 || dst_dim == 0 {
        return Err(Error::InvalidArg("Rosetta v2 anchor dimensions must be > 0".into()));
    }
    // 1. Unit-normalize every raw source & target vector in f64.
    let mut u_src = Vec::with_capacity(n);
    let mut y_all = Vec::with_capacity(n);
    for (s, t) in source.iter().zip(target.iter()) {
        if s.len() != src_dim || t.len() != dst_dim {
            return Err(Error::InvalidArg("Rosetta v2 anchor dimension mismatch".into()));
        }
        if s.iter().any(|v| !v.is_finite()) || t.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArg("non-finite Rosetta v2 anchor vector".into()));
        }
        let s64: Vec<f64> = s.iter().map(|&v| f64::from(v)).collect();
        let t64: Vec<f64> = t.iter().map(|&v| f64::from(v)).collect();
        u_src.push(unit_normalize_f64(&s64)?);
        y_all.push(unit_normalize_f64(&t64)?);
    }

    // 2. Stratified interleaved split: held-out final test is strictly untouched during λ selection.
    let all_idx: Vec<usize> = (0..n).collect();
    let n_val = if n >= 1000 { 200 } else { (n / 5).max(1) };
    let (val_idx, fit_total_idx) = select_evenly_spaced(&all_idx, n_val);
    let n_fit_total = fit_total_idx.len();
    let n_inner_val = if n >= 1000 {
        124.min(n_fit_total - 1)
    } else {
        ((n_fit_total * 15) / 100).max(1).min(n_fit_total - 1)
    };
    let (inner_val_idx, inner_fit_idx) = select_evenly_spaced(&fit_total_idx, n_inner_val);

    let compute_mean = |idxs: &[usize]| -> Vec<f64> {
        let mut mu = vec![0.0f64; src_dim];
        for &i in idxs {
            for (m, &v) in mu.iter_mut().zip(u_src[i].iter()) {
                *m += v;
            }
        }
        let inv = 1.0 / idxs.len() as f64;
        for m in &mut mu {
            *m *= inv;
        }
        mu
    };
    let center_norm = |idxs: &[usize], mu: &[f64]| -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(idxs.len());
        for &i in idxs {
            let c: Vec<f64> = u_src[i].iter().zip(mu.iter()).map(|(&v, &m)| v - m).collect();
            out.push(unit_normalize_f64(&c)?);
        }
        Ok(out)
    };

    // 3. Nested λ selection via kernel trick + polar factor M = A^T G_inner A on inner_fit / inner_val.
    let mu_inner = compute_mean(&inner_fit_idx);
    let x_inner_fit = center_norm(&inner_fit_idx, &mu_inner)?;
    let x_inner_val = center_norm(&inner_val_idx, &mu_inner)?;
    let g_inner = compute_gram_symmetric(&x_inner_fit);
    let k_inner_val = compute_cross_gram(&x_inner_val, &x_inner_fit);
    let ni = inner_fit_idx.len();
    let nv_in = inner_val_idx.len();
    let mut y_inner_flat = Vec::with_capacity(ni * dst_dim);
    for &i in &inner_fit_idx {
        y_inner_flat.extend_from_slice(&y_all[i]);
    }
    let y_inner_val: Vec<Vec<f64>> = inner_val_idx.iter().map(|&i| y_all[i].clone()).collect();

    let mut best_lambda = ROSETTA_LAMBDA_GRID[1];
    let mut best_score = f64::NEG_INFINITY;
    let mut best_top1 = -1.0f32;
    for &lam in &ROSETTA_LAMBDA_GRID {
        let mut g_reg = g_inner.clone();
        for i in 0..ni {
            g_reg[i * ni + i] += lam;
        }
        let Ok(a) = cholesky_solve(&g_reg, &y_inner_flat, ni, dst_dim) else {
            continue;
        };
        // Exact Gram matrix M = W^T W = A^T G_inner A without forming d x k matrix W.
        let ga = matmul(&g_inner, ni, ni, &a, dst_dim);
        let mut m = vec![0.0f64; dst_dim * dst_dim];
        for r in 0..dst_dim {
            for c in 0..=r {
                let mut s = 0.0f64;
                for k in 0..ni {
                    s += a[k * dst_dim + r] * ga[k * dst_dim + c];
                }
                m[r * dst_dim + c] = s;
                m[c * dst_dim + r] = s;
            }
        }
        let Ok(m_inv_sqrt) = sym_inv_sqrt(&m, dst_dim, 1e-12) else {
            continue;
        };
        let raw_preds = matmul(&k_inner_val, nv_in, ni, &a, dst_dim);
        let polar_preds = matmul(&raw_preds, nv_in, dst_dim, &m_inv_sqrt, dst_dim);
        let mut preds = Vec::with_capacity(nv_in);
        for vi in 0..nv_in {
            let row = &polar_preds[vi * dst_dim..(vi + 1) * dst_dim];
            if let Ok(u) = unit_normalize_f64(row) {
                preds.push(u.into_iter().map(|x| x as f32).collect());
            } else {
                preds.push(vec![0.0f32; dst_dim]);
            }
        }
        let (t1, _m, mc) = eval_twin_metrics(&preds, &y_inner_val);
        let mc64 = f64::from(mc);
        if mc64 > best_score + 1e-6 || ((mc64 - best_score).abs() <= 1e-6 && t1 > best_top1) {
            best_score = mc64;
            best_top1 = t1;
            best_lambda = lam;
        }
    }

    // 4. Final refit on fit_total (fit + inner λ-val) with polar semi-orthogonalization,
    // FP32 x_mean, and FP16-rounded weights.
    let mu_fit_64 = compute_mean(&fit_total_idx);
    let x_mean_f32: Vec<f32> = mu_fit_64.iter().map(|&v| v as f32).collect();
    let mu_fit_eff: Vec<f64> = x_mean_f32.iter().map(|&v| f64::from(v)).collect();
    let x_fit = center_norm(&fit_total_idx, &mu_fit_eff)?;
    let x_val = center_norm(&val_idx, &mu_fit_eff)?;
    let y_fit: Vec<Vec<f64>> = fit_total_idx.iter().map(|&i| y_all[i].clone()).collect();
    let y_val: Vec<Vec<f64>> = val_idx.iter().map(|&i| y_all[i].clone()).collect();

    let g_fit = compute_gram_symmetric(&x_fit);
    let (effective_rank, _) = pivoted_cholesky_rank_and_span(&g_fit, &[], n_fit_total, 0, 1e-4);

    let mut g_reg = g_fit;
    for i in 0..n_fit_total {
        g_reg[i * n_fit_total + i] += best_lambda;
    }
    let mut y_fit_flat = Vec::with_capacity(n_fit_total * dst_dim);
    for yi in &y_fit {
        y_fit_flat.extend_from_slice(yi);
    }
    let a = cholesky_solve(&g_reg, &y_fit_flat, n_fit_total, dst_dim)?;
    let mut w_rm = vec![0.0f64; dst_dim * src_dim];
    for j in 0..dst_dim {
        let row = &mut w_rm[j * src_dim..(j + 1) * src_dim];
        for (k, xk) in x_fit.iter().enumerate() {
            let akj = a[k * dst_dim + j];
            if akj == 0.0 {
                continue;
            }
            for (dst, &xki) in row.iter_mut().zip(xk.iter()) {
                *dst += akj * xki;
            }
        }
    }
    let w_polar = polar_semi_orthogonalize(&w_rm, src_dim, dst_dim)?;

    // Non-tautological, n_embd-invariant 256-D span gate (computed strictly after W_polar is
    // frozen, zero held-out leakage):
    // 1. Projected energy retention ratio E_val / E_fit catches held-out nullspace collapse
    //    (e.g. disjoint subspaces, pure random noise) without penalizing wide spines.
    // 2. Hub target manifold coverage cov(span(z_fit) -> y_val) catches low-rank output
    //    collapse (e.g. rank-64 aligned to Hub[0..64]).
    let project_f64 = |xs: &[Vec<f64>]| -> Vec<Vec<f64>> {
        xs.iter()
            .map(|x| {
                let mut z = vec![0.0f64; dst_dim];
                for (j, zj) in z.iter_mut().enumerate() {
                    let row = &w_polar[j * src_dim..(j + 1) * src_dim];
                    let mut s = 0.0f64;
                    for (&wji, &xi) in row.iter().zip(x.iter()) {
                        s += wji * xi;
                    }
                    *zj = s;
                }
                z
            })
            .collect()
    };
    let mean_sq_norm = |zs: &[Vec<f64>]| -> f64 {
        if zs.is_empty() {
            return 0.0;
        }
        zs.iter()
            .map(|z| z.iter().map(|&v| v * v).sum::<f64>())
            .sum::<f64>()
            / zs.len() as f64
    };
    let z_fit = project_f64(&x_fit);
    let z_val = project_f64(&x_val);
    let e_fit = mean_sq_norm(&z_fit);
    let e_val = mean_sq_norm(&z_val);
    let energy_ratio = if e_fit > 1e-12 {
        (e_val / e_fit).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let target_cov = output_span_energy(&z_fit, &y_val, dst_dim, 1e-4);
    let val_span_energy = (energy_ratio as f32).min(target_cov);

    let mut w_f16_rounded = Vec::with_capacity(dst_dim * src_dim);
    for v in w_polar {
        w_f16_rounded.push(round_f32_through_f16(v as f32)?);
    }

    // 5. Evaluate exact serialized FP16 polar map on the strictly untouched held-out test split.
    let provisional = RosettaMapV2::new(
        src_dim,
        dst_dim,
        source_spine.clone(),
        target_spine.clone(),
        Some(x_mean_f32.clone()),
        None,
        w_f16_rounded.clone(),
        WeightFormat::F16,
        RosettaGateReceipt {
            verified: false,
            n_fit: n_fit_total as u32,
            n_val: n_val as u32,
            effective_rank,
            lambda: best_lambda as f32,
            val_top1: 0.0,
            val_margin: 0.0,
            val_mean_cos: 0.0,
            val_span_energy,
        },
    )?;
    let mut val_preds = Vec::with_capacity(n_val);
    for &i in &val_idx {
        let raw_f32: Vec<f32> = u_src[i].iter().map(|&v| v as f32).collect();
        val_preds.push(provisional.project(&raw_f32)?);
    }
    let (val_top1, val_margin, val_mean_cos) = eval_twin_metrics(&val_preds, &y_val);
    let mut receipt = RosettaGateReceipt {
        verified: false,
        n_fit: n_fit_total as u32,
        n_val: n_val as u32,
        effective_rank,
        lambda: best_lambda as f32,
        val_top1,
        val_margin,
        val_mean_cos,
        val_span_energy,
    };
    receipt.verified = receipt_passes_gate(&receipt);

    RosettaMapV2::new(
        src_dim,
        dst_dim,
        source_spine,
        target_spine,
        Some(x_mean_f32),
        None,
        w_f16_rounded,
        WeightFormat::F16,
        receipt,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn gram_err_fro(w_rm: &[f64], src_dim: usize, dst_dim: usize) -> f64 {
        let mut sq = 0.0f64;
        for a in 0..dst_dim {
            let ra = &w_rm[a * src_dim..(a + 1) * src_dim];
            for b in 0..dst_dim {
                let rb = &w_rm[b * src_dim..(b + 1) * src_dim];
                let dot: f64 = ra.iter().zip(rb.iter()).map(|(&x, &y)| x * y).sum();
                let target = if a == b { 1.0 } else { 0.0 };
                let diff = dot - target;
                sq += diff * diff;
            }
        }
        sq.sqrt()
    }

    #[test]
    fn polar_semi_orthogonal_exact_orthonormality_and_cosine_preservation() {
        let dst_dim = 256usize;
        for src_dim in [512usize, 1024usize] {
            let mut seed = 0xdead_beef_cafe_0000u64 + src_dim as u64;
            // Intentionally anisotropic row scales (100x spread) mimicking dual-Ridge squashing.
            let mut w_rm = vec![0.0f64; dst_dim * src_dim];
            for r in 0..dst_dim {
                let scale = 0.05 + 10.0 * (r as f64 / dst_dim as f64).powi(2);
                let row = &mut w_rm[r * src_dim..(r + 1) * src_dim];
                for v in row.iter_mut() {
                    *v = lcg(&mut seed) * scale;
                }
            }
            let w_polar = polar_semi_orthogonalize(&w_rm, src_dim, dst_dim).unwrap();
            let err = gram_err_fro(&w_polar, src_dim, dst_dim);
            assert!(
                err < 1e-8,
                "src_dim={src_dim}: ||W_polar^T W_polar - I_256||_F = {err:.3e} >= 1e-8"
            );

            // Out-of-domain vectors strictly inside span(W_polar): cosine must be preserved exactly.
            let project = |w: &[f64], x: &[f64]| -> Vec<f64> {
                (0..dst_dim)
                    .map(|r| {
                        w[r * src_dim..(r + 1) * src_dim]
                            .iter()
                            .zip(x.iter())
                            .map(|(&a, &b)| a * b)
                            .sum()
                    })
                    .collect()
            };
            let mut u = vec![0.0f64; src_dim];
            let mut v = vec![0.0f64; src_dim];
            for r in [3usize, 17, 64, 199, 250] {
                let cu = lcg(&mut seed);
                let cv = lcg(&mut seed);
                for i in 0..src_dim {
                    u[i] += cu * w_polar[r * src_dim + i];
                    v[i] += cv * w_polar[r * src_dim + i];
                }
            }
            let cos = |a: &[f64], b: &[f64]| -> f64 {
                let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
                let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
                let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
                dot / (na * nb)
            };
            let c_in = cos(&u, &v);
            let c_polar = cos(&project(&w_polar, &u), &project(&w_polar, &v));
            assert!(
                (c_in - c_polar).abs() < 1e-10,
                "src_dim={src_dim}: polar cosine distorted {c_in} -> {c_polar}"
            );
        }
    }

    #[test]
    fn polar_semi_orthogonal_rank_deficient_small_dims() {
        let dst_dim = 256usize;
        for src_dim in [8usize, 64usize] {
            let mut seed = 0x1122_3344_5566_7788u64 + src_dim as u64;
            let mut w_rm = vec![0.0f64; dst_dim * src_dim];
            for v in &mut w_rm {
                *v = lcg(&mut seed);
            }
            let w_polar = polar_semi_orthogonalize(&w_rm, src_dim, dst_dim).unwrap();
            assert!(w_polar.iter().all(|v| v.is_finite()), "NaN/Inf for d={src_dim}");
            // For d < 256, W_polar^T W_polar is a rank-d projector with trace(W_polar^T W_polar) == d.
            let trace: f64 = (0..dst_dim)
                .map(|r| {
                    w_polar[r * src_dim..(r + 1) * src_dim]
                        .iter()
                        .map(|x| x * x)
                        .sum::<f64>()
                })
                .sum();
            assert!(
                (trace - src_dim as f64).abs() < 1e-8,
                "d={src_dim}: expected projector trace {src_dim}, got {trace}"
            );
        }
    }

    #[test]
    fn wide_model_2560_output_span_energy_gate_passes_while_rank64_fails() {
        let n = 1024usize;
        let src_dim = 2560usize;
        let mut seed = 0x4b4b_2560_1024_0001u64;
        let hub = load_hub_anchors_f16().unwrap();
        let mut src_wide = Vec::with_capacity(n);
        for row in &hub {
            let mut x = vec![0.0f32; src_dim];
            for (j, &hv) in row.iter().enumerate() {
                x[j] = hv + 0.01 * (lcg(&mut seed) as f32);
            }
            src_wide.push(x);
        }
        let wide_map = fit_rosetta_v2(
            &src_wide,
            &hub,
            "model:wide2560:L12".into(),
            "hub:qwen3_4b_l12".into(),
        )
        .unwrap();
        let wr = wide_map.receipt();
        assert!(
            wr.val_span_energy >= 0.95,
            "wide 2560-D model must pass output-space span energy >= 0.95: {wr:?}"
        );
        assert!(wr.verified, "wide 2560-D aligned model must verify true: {wr:?}");
        assert!(wr.val_top1 >= 0.95 && wr.val_margin >= 0.50);

        // Rank-64 underdetermined 2560-D model MUST still fail!
        let basis: Vec<Vec<f32>> = (0..64)
            .map(|_| (0..src_dim).map(|_| lcg(&mut seed) as f32).collect())
            .collect();
        let src_r64: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                let mut x = vec![0.0f32; src_dim];
                for b in &basis {
                    let c = lcg(&mut seed) as f32;
                    for (xi, &bi) in x.iter_mut().zip(b.iter()) {
                        *xi += c * bi;
                    }
                }
                x
            })
            .collect();
        let r64_map = fit_rosetta_v2(
            &src_r64,
            &hub,
            "model:r64_2560:L12".into(),
            "hub:qwen3_4b_l12".into(),
        )
        .unwrap();
        let rr = r64_map.receipt();
        assert!(!rr.verified, "rank-64 2560-D model MUST fail gate: {rr:?}");
        assert!(rr.effective_rank <= 64, "expected rank <= 64, got {}", rr.effective_rank);
    }

    #[test]
    fn non_tautological_span_gate_adversarial_matrix() {
        let n = 1024usize;
        let src_dim = 2560usize;
        let dst_dim = 256usize;
        let mut seed = 0x51a7_b1b1_2560_2027u64;
        let hub = load_hub_anchors_f16().unwrap();

        // 1. WIDE_2560_CLEAN: aligned inside dims 0..256 -> span >= 0.85, verified == true.
        let src_clean: Vec<Vec<f32>> = hub
            .iter()
            .map(|row| {
                let mut x = vec![0.0f32; src_dim];
                x[..dst_dim].copy_from_slice(row);
                x
            })
            .collect();
        let clean_r = fit_rosetta_v2(&src_clean, &hub, "m:clean:L12".into(), "hub:l12".into())
            .unwrap()
            .receipt();
        assert!(
            clean_r.val_span_energy >= 0.85 && clean_r.verified,
            "WIDE_2560_CLEAN failed: {clean_r:?}"
        );

        // 2. WIDE_2560_NOISY: aligned + small noise across all 2,304 extra dims -> span >= 0.85, verified == true.
        let src_noisy: Vec<Vec<f32>> = hub
            .iter()
            .map(|row| {
                let mut x = vec![0.0f32; src_dim];
                x[..dst_dim].copy_from_slice(row);
                for v in &mut x[dst_dim..] {
                    *v = 0.005 * (lcg(&mut seed) as f32);
                }
                x
            })
            .collect();
        let noisy_r = fit_rosetta_v2(&src_noisy, &hub, "m:noisy:L12".into(), "hub:l12".into())
            .unwrap()
            .receipt();
        assert!(
            noisy_r.val_span_energy >= 0.85 && noisy_r.verified,
            "WIDE_2560_NOISY failed: {noisy_r:?}"
        );

        // 3. ADV_DISJOINT: X_fit in dims 0..256, X_val in dims 256..512 -> span < 0.10, verified == false.
        let all_idx: Vec<usize> = (0..n).collect();
        let (val_idx, _fit_idx) = select_evenly_spaced(&all_idx, 200);
        let mut is_val = vec![false; n];
        for i in val_idx {
            is_val[i] = true;
        }
        let src_disjoint: Vec<Vec<f32>> = hub
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut x = vec![0.0f32; src_dim];
                if is_val[i] {
                    x[dst_dim..(2 * dst_dim)].copy_from_slice(row);
                } else {
                    x[..dst_dim].copy_from_slice(row);
                }
                x
            })
            .collect();
        let disjoint_r =
            fit_rosetta_v2(&src_disjoint, &hub, "m:disjoint:L12".into(), "hub:l12".into())
                .unwrap()
                .receipt();
        assert!(
            disjoint_r.val_span_energy < 0.10 && !disjoint_r.verified,
            "ADV_DISJOINT must fail closed with span < 0.10: {disjoint_r:?}"
        );

        // 4. PURE_RANDOM: uncorrelated 2560-D noise -> span < 0.65, verified == false.
        let src_random: Vec<Vec<f32>> = (0..n)
            .map(|_| (0..src_dim).map(|_| lcg(&mut seed) as f32).collect())
            .collect();
        let rand_r = fit_rosetta_v2(&src_random, &hub, "m:rand:L12".into(), "hub:l12".into())
            .unwrap()
            .receipt();
        assert!(
            rand_r.val_span_energy < 0.65 && !rand_r.verified,
            "PURE_RANDOM must fail closed with span < 0.65: {rand_r:?}"
        );

        // 5. ADV_R64_ALIGNED: rank-64 aligned to Hub[0..64] (n_fit=824) -> span < 0.75, verified == false.
        let src_r64_aligned: Vec<Vec<f32>> = hub
            .iter()
            .map(|row| {
                let mut x = vec![0.0f32; src_dim];
                x[..64].copy_from_slice(&row[..64]);
                x
            })
            .collect();
        let r64_al_r =
            fit_rosetta_v2(&src_r64_aligned, &hub, "m:r64al:L12".into(), "hub:l12".into())
                .unwrap()
                .receipt();
        assert!(
            r64_al_r.val_span_energy < 0.75 && !r64_al_r.verified,
            "ADV_R64_ALIGNED must fail closed with span < 0.75: {r64_al_r:?}"
        );
    }
}
