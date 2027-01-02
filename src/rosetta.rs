// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-Rust closed-form `ANMX0001` Rosetta passport solvers (zero `crates.io` deps):
//! - Orthogonal Procrustes (`R = V U^T` minimizing `||X R^T - Y||_F`) saved as `128 KB` FP16 `ANMX0001`.
//! - Ridge linear alignment (`(X^T X + lambda I)^{-1} X^T Y`) via Cholesky factorization.
//! - CORAL covariance alignment (`C_s^{-1/2} C_t^{1/2}`) via symmetric Jacobi eigendecomposition.

use crate::error::{Error, Result};
use crate::hash::{hex_encode, sha256_bytes};
use crate::wpk::{ProcrustesMap, WeightFormat};
use std::path::{Path, PathBuf};

/// Embedded clean public-corpus anchor pack (zero private session/vault text).
pub const PUBLIC_ANCHORS_TOML: &str = include_str!("../assets/public_anchors.toml");
/// Embedded exact `256-D` `Qwen3-4B L12` Hub `W_PK` FP16 vectors paired 1:1 with `PUBLIC_ANCHORS_TOML`.
pub const HUB_ANCHORS_F16_BYTES: &[u8] = include_bytes!("../assets/hub_anchors_f16.bin");
/// Expected dimension of each Hub anchor vector.
pub const HUB_ANCHORS_DIM: usize = 256;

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

/// Loads the clean paired `256-D` `Qwen3-4B L12` Hub `W_PK` anchor vectors (`64 x 256`).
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

/// Loads the clean public anchor sentences embedded in the binary.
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
                if !inner.is_empty() {
                    out.push(inner.to_owned());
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

/// Discovers a cached Rosetta passport `<model_hash>.anmx` inside `models_dir`.
pub fn discover_passport(models_dir: &Path, model_hash_hex: &str) -> Result<Option<(PathBuf, ProcrustesMap)>> {
    let p = models_dir.join(passport_filename(model_hash_hex));
    if !p.is_file() {
        return Ok(None);
    }
    Ok(Some((p.clone(), ProcrustesMap::load(&p)?)))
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

/// Solves a symmetric positive-definite system `A * X = B` via Cholesky factorization.
/// `A` is `d x d` row-major, `B` is `d x m` row-major.
pub fn cholesky_solve(a: &[f64], b: &[f64], d: usize, m: usize) -> Result<Vec<f64>> {
    if a.len() != d * d || b.len() != d * m {
        return Err(Error::InvalidArg("cholesky_solve dimension mismatch".into()));
    }
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = a[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(Error::InvalidArg("matrix not positive definite for Cholesky".into()));
                }
                l[i * d + j] = sum.sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    // Forward solve L * Z = B
    let mut z = vec![0.0f64; d * m];
    for i in 0..d {
        let diag = l[i * d + i];
        for c in 0..m {
            let mut sum = b[i * m + c];
            for k in 0..i {
                sum -= l[i * d + k] * z[k * m + c];
            }
            z[i * m + c] = sum / diag;
        }
    }
    // Back solve L^T * X = Z
    let mut x = vec![0.0f64; d * m];
    for i in (0..d).rev() {
        let diag = l[i * d + i];
        for c in 0..m {
            let mut sum = z[i * m + c];
            for k in (i + 1)..d {
                sum -= l[k * d + i] * x[k * m + c];
            }
            x[i * m + c] = sum / diag;
        }
    }
    Ok(x)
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
