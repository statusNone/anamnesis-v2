// SPDX-License-Identifier: MIT
//! Compact orthogonal projection and alignment of embedding spaces.
use crate::{crc32_ieee, f16_to_f32, path_to_strict_utf8, Error, Result, RootPolicy, ROOT_INDEX};
use std::path::Path;

const LIMIT: usize = 64 << 20;
fn invalid(msg: &str) -> Error {
    Error::InvalidArg(msg.into())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightFormat {
    F32,
    F16,
}

impl WeightFormat {
    fn width(self) -> usize {
        if self == Self::F16 {
            2
        } else {
            4
        }
    }
    fn decode(self, data: &[u8], count: usize) -> Result<Vec<f32>> {
        if count.checked_mul(self.width()) != Some(data.len()) {
            return Err(invalid("invalid matrix payload length"));
        }
        data.chunks_exact(self.width())
            .map(|c| match self {
                Self::F16 => half(u16::from_le_bytes([c[0], c[1]])),
                Self::F32 => finite(f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            })
            .collect()
    }
    fn encode(self, values: &[f32], out: &mut Vec<u8>) {
        for &v in values {
            match self {
                Self::F16 => out.extend(encode_half(v).to_le_bytes()),
                Self::F32 => out.extend(v.to_le_bytes()),
            }
        }
    }
}

fn finite(x: f32) -> Result<f32> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(invalid("nonfinite vector or weight"))
    }
}
fn half(x: u16) -> Result<f32> {
    if x & 0x7c00 == 0x7c00 {
        Err(invalid("nonfinite binary16"))
    } else {
        Ok(f16_to_f32(x))
    }
}
// Round to nearest, ties to even. Callers supply finite, normalized
// projections or validated orthogonal weights, all within binary16 range.
fn encode_half(x: f32) -> u16 {
    let bits = x.clamp(-65504., 65504.).to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    if exponent < -25 {
        return sign;
    }
    let mantissa = bits & 0x7fffff;
    let (base, significand, shift) = if exponent < -14 {
        (0, mantissa | 0x800000, (-exponent - 1) as u32)
    } else {
        (((exponent + 15) as u32) << 10, mantissa, 13)
    };
    let truncated = significand >> shift;
    let remainder = significand & ((1 << shift) - 1);
    let midpoint = 1 << (shift - 1);
    let increment =
        u32::from(remainder > midpoint || (remainder == midpoint && truncated & 1 == 1));
    sign | (base + truncated + increment) as u16
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn check_rows(m: &[f32], rows: usize, cols: usize, fmt: WeightFormat) -> Result<()> {
    if rows == 0
        || rows > cols
        || rows.checked_mul(cols) != Some(m.len())
        || m.len() > LIMIT / 2
        || m.iter().any(|v| !v.is_finite())
    {
        return Err(invalid("invalid orthogonal matrix dimensions or weights"));
    }
    let tol = match fmt {
        WeightFormat::F32 => 1e-3,
        WeightFormat::F16 => 1.5e-3 * (rows as f64).sqrt(),
    };
    let mut squared = 0.;
    for (i, a) in m.chunks_exact(cols).enumerate() {
        for (j, b) in m.chunks_exact(cols).take(i + 1).enumerate() {
            let delta = dot(a, b) - f64::from(i == j);
            squared += delta * delta * if i == j { 1. } else { 2. };
            if squared > tol * tol || delta.abs() > 0.005 {
                return Err(invalid("matrix fails orthogonality tolerance"));
            }
        }
    }
    Ok(())
}

fn location(path: &Path) -> Result<(RootPolicy, &str)> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| invalid("missing filename"))?;
    Ok((
        RootPolicy::pack_scope(
            ROOT_INDEX,
            &std::fs::canonicalize(parent).map_err(|e| invalid(&e.to_string()))?,
        )?,
        path_to_strict_utf8(Path::new(name))?,
    ))
}
fn load_data(path: &Path, magic: &[u8; 8]) -> Result<Vec<u8>> {
    let (_magic, data) = load_data_any(path, &[magic])?;
    Ok(data)
}
fn load_data_any(path: &Path, magics: &[&[u8; 8]]) -> Result<([u8; 8], Vec<u8>)> {
    let (root, name) = location(path)?;
    let (mut data, _) = root.read_all_under_root_bounded(ROOT_INDEX, name, LIMIT as u64)?;
    if data.len() < 24 {
        return Err(invalid("invalid matrix header"));
    }
    let matched = magics
        .iter()
        .copied()
        .find(|m| data.starts_with(*m))
        .ok_or_else(|| invalid("invalid matrix header"))?;
    let end = data.len() - 4;
    if data[end..] != crc32_ieee(&data[..end]).to_le_bytes() {
        return Err(invalid("matrix checksum mismatch"));
    }
    data.truncate(end);
    Ok((*matched, data))
}
fn encode_half_strict(x: f32) -> Result<u16> {
    if !x.is_finite() || x.abs() > 65504.0 {
        return Err(invalid("weight outside finite binary16 range"));
    }
    let bits = encode_half(x);
    if bits & 0x7c00 == 0x7c00 {
        return Err(invalid("encoded nonfinite binary16 weight"));
    }
    Ok(bits)
}
fn read_f32_le(data: &mut &[u8]) -> Result<f32> {
    let b = take(data, 4)?;
    finite(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}
fn store_data(path: &Path, mut data: Vec<u8>) -> Result<()> {
    if data.len() > LIMIT - 4 {
        return Err(invalid("matrix exceeds file size limit"));
    }
    data.extend(crc32_ieee(&data).to_le_bytes());
    let (root, name) = location(path)?;
    root.atomic_write_under_root(ROOT_INDEX, name, &data)
}
fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (a, b) = data
        .split_at_checked(n)
        .ok_or_else(|| invalid("short matrix file"))?;
    *data = b;
    Ok(a)
}
fn number(data: &mut &[u8]) -> Result<usize> {
    let bytes = take(data, 4)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
}
fn put(out: &mut Vec<u8>, n: usize) -> Result<()> {
    out.extend(
        u32::try_from(n)
            .map_err(|_| invalid("header overflow"))?
            .to_le_bytes(),
    );
    Ok(())
}

/// Row-major projection with an optional input-space mean. Projection returns a unit vector.
#[derive(Clone, Debug)]
pub struct WpkBasis {
    dim_in: usize,
    dim_out: usize,
    weights: Vec<f32>,
    mean: Option<Vec<f32>>,
    format: WeightFormat,
}
impl WpkBasis {
    pub fn new(
        dim_in: usize,
        dim_out: usize,
        weights: Vec<f32>,
        mean: Option<Vec<f32>>,
    ) -> Result<Self> {
        Self::validated(dim_in, dim_out, weights, mean, WeightFormat::F32)
    }
    fn validated(
        dim_in: usize,
        dim_out: usize,
        weights: Vec<f32>,
        mean: Option<Vec<f32>>,
        format: WeightFormat,
    ) -> Result<Self> {
        if mean
            .as_ref()
            .is_some_and(|m| m.len() != dim_in || m.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("invalid projection mean"));
        }
        check_rows(&weights, dim_out, dim_in, format)?;
        Ok(Self {
            dim_in,
            dim_out,
            weights,
            mean,
            format,
        })
    }
    pub fn dim_in(&self) -> usize {
        self.dim_in
    }
    pub fn dim_out(&self) -> usize {
        self.dim_out
    }
    pub fn project_f32(&self, v: &[f32]) -> Result<Vec<f32>> {
        if v.len() != self.dim_in || v.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid projection input"));
        }
        let centered: Vec<f64> = v
            .iter()
            .enumerate()
            .map(|(i, x)| f64::from(*x) - self.mean.as_ref().map_or(0., |m| f64::from(m[i])))
            .collect();
        let y: Vec<f64> = self
            .weights
            .chunks_exact(self.dim_in)
            .map(|r| {
                r.iter()
                    .zip(&centered)
                    .map(|(x, z)| f64::from(*x) * z)
                    .sum()
            })
            .collect();
        let norm = y.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            return Err(invalid("near-zero projection norm"));
        }
        Ok(y.into_iter().map(|x| (x / norm) as f32).collect())
    }
    pub fn project_f16(&self, v: &[f32]) -> Result<Vec<u16>> {
        Ok(self.project_f32(v)?.into_iter().map(encode_half).collect())
    }
    pub fn project_i8(&self, v: &[f32]) -> Result<WpkQuantI8> {
        WpkQuantI8::quantize(&self.project_f32(v)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        self.save_with_format(path, self.format)
    }
    /// ANMW0001 stores the optional FP32 mean before the row-major weights.
    pub fn save_with_format(&self, path: &Path, fmt: WeightFormat) -> Result<()> {
        let mut data = b"ANMW0001".to_vec();
        put(&mut data, self.dim_in)?;
        put(&mut data, self.dim_out)?;
        put(
            &mut data,
            usize::from(self.mean.is_some()) + 2 * usize::from(fmt == WeightFormat::F16),
        )?;
        if let Some(mean) = &self.mean {
            WeightFormat::F32.encode(mean, &mut data);
        }
        let start = data.len();
        fmt.encode(&self.weights, &mut data);
        if fmt != self.format {
            check_rows(
                &fmt.decode(&data[start..], self.weights.len())?,
                self.dim_out,
                self.dim_in,
                fmt,
            )?;
        }
        store_data(path, data)
    }
    pub fn load(path: &Path) -> Result<Self> {
        let data = load_data(path, b"ANMW0001")?;
        let mut body = &data[8..];
        let cols = number(&mut body)?;
        let rows = number(&mut body)?;
        let flags = number(&mut body)?;
        if flags > 3 {
            return Err(invalid("unknown projection flags"));
        }
        let fmt = if flags & 2 != 0 {
            WeightFormat::F16
        } else {
            WeightFormat::F32
        };
        let mean = if flags & 1 != 0 {
            Some(
                WeightFormat::F32.decode(
                    take(
                        &mut body,
                        cols.checked_mul(4)
                            .ok_or_else(|| invalid("mean size overflow"))?,
                    )?,
                    cols,
                )?,
            )
        } else {
            None
        };
        let weights = fmt.decode(
            body,
            rows.checked_mul(cols)
                .ok_or_else(|| invalid("matrix size overflow"))?,
        )?;
        Self::validated(cols, rows, weights, mean, fmt)
    }
}

#[derive(Clone, Debug)]
pub struct WpkQuantI8 {
    scale: f32,
    values: Vec<i8>,
}
impl WpkQuantI8 {
    pub fn quantize(v: &[f32]) -> Result<Self> {
        let peak = v.iter().map(|x| x.abs()).fold(0., f32::max);
        let scale = peak / 127.;
        if scale == 0. || !(127. * scale).is_finite() || v.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid quantization input"));
        }
        let values = v
            .iter()
            .map(|x| (x / scale).round_ties_even().clamp(-127., 127.) as i8)
            .collect();
        Ok(Self { scale, values })
    }
    pub fn values(&self) -> &[i8] {
        &self.values
    }
    pub fn scale(&self) -> f32 {
        self.scale
    }
    pub fn dequantize(&self) -> Vec<f32> {
        self.values.iter().map(|&x| x as f32 * self.scale).collect()
    }
}
fn cosine(pairs: impl Iterator<Item = Result<(f64, f64)>>) -> Result<f32> {
    let (mut xy, mut xx, mut yy) = (0., 0., 0.);
    for pair in pairs {
        let (x, y) = pair?;
        xy += x * y;
        xx += x * x;
        yy += y * y;
    }
    if xx == 0. || yy == 0. {
        return Err(invalid("zero cosine norm"));
    }
    Ok((xy / (xx * yy).sqrt()).clamp(-1., 1.) as f32)
}
pub fn cosine_i8(a: &WpkQuantI8, b: &WpkQuantI8) -> Result<f32> {
    if a.values.len() != b.values.len() {
        return Err(invalid("cosine dimension mismatch"));
    }
    cosine(
        a.values
            .iter()
            .zip(&b.values)
            .map(|(&x, &y)| Ok((x as f64, y as f64))),
    )
}
pub fn cosine_f16(a: &[u16], b: &[u16]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(invalid("cosine dimension mismatch"));
    }
    cosine(
        a.iter()
            .zip(b)
            .map(|(&x, &y)| Ok((half(x)? as f64, half(y)? as f64))),
    )
}

#[derive(Clone, Debug)]
pub enum WpkCentroid {
    F16(Vec<u16>),
    I8(WpkQuantI8),
}
impl WpkCentroid {
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            Self::F16(v) => cosine_f16(v, v)?,
            Self::I8(v) => cosine_i8(v, v)?,
        };
        Ok(())
    }
    pub fn similarity(&self, q: &[f32]) -> Result<f32> {
        let n = match self {
            Self::F16(v) => v.len(),
            Self::I8(v) => v.values.len(),
        };
        if n != q.len() {
            return Err(invalid("centroid dimension mismatch"));
        }
        cosine(q.iter().enumerate().map(|(i, &x)| {
            Ok((
                finite(x)? as f64,
                match self {
                    Self::F16(v) => half(v[i])? as f64,
                    Self::I8(v) => v.values[i] as f64,
                },
            ))
        }))
    }
}

/// Column-vector alignment. Forward applies R, inverse applies its transpose.
/// For unit inputs, the round-trip error before arithmetic rounding is bounded
/// by the decoded matrix's Gram residual in Frobenius norm.
#[derive(Clone, Debug)]
pub struct ProcrustesMap {
    dim: usize,
    source_spine: String,
    target_spine: String,
    matrix: Vec<f32>,
    format: WeightFormat,
}
pub(crate) fn validate_spine(s: &str) -> Result<()> {
    if s.is_empty() || s.len() > 256 || s.contains('\0') {
        Err(invalid("invalid spine identifier"))
    } else {
        Ok(())
    }
}
fn check_map(matrix: &[f32], dim: usize, fmt: WeightFormat) -> Result<()> {
    if !(1..=4096).contains(&dim) {
        return Err(invalid("invalid map dimension"));
    }
    check_rows(matrix, dim, dim, fmt)?;
    let transpose: Vec<_> = (0..matrix.len())
        .map(|i| matrix[(i % dim) * dim + i / dim])
        .collect();
    check_rows(&transpose, dim, dim, fmt)
}
impl ProcrustesMap {
    pub fn new(
        dim: usize,
        source_spine: String,
        target_spine: String,
        matrix: Vec<f32>,
    ) -> Result<Self> {
        Self::validated(dim, source_spine, target_spine, matrix, WeightFormat::F32)
    }
    fn validated(
        dim: usize,
        source_spine: String,
        target_spine: String,
        matrix: Vec<f32>,
        format: WeightFormat,
    ) -> Result<Self> {
        validate_spine(&source_spine)?;
        validate_spine(&target_spine)?;
        check_map(&matrix, dim, format)?;
        Ok(Self {
            dim,
            source_spine,
            target_spine,
            matrix,
            format,
        })
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn source_spine(&self) -> &str {
        &self.source_spine
    }
    pub fn target_spine(&self) -> &str {
        &self.target_spine
    }
    fn map(&self, v: &[f32], inverse: bool) -> Result<Vec<f32>> {
        if v.len() != self.dim || v.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid alignment input"));
        }
        (0..self.dim)
            .map(|i| {
                let sum: f64 = if inverse {
                    self.matrix
                        .chunks_exact(self.dim)
                        .zip(v)
                        .map(|(row, &x)| f64::from(row[i]) * f64::from(x))
                        .sum()
                } else {
                    dot(&self.matrix[i * self.dim..(i + 1) * self.dim], v)
                };
                finite(sum as f32)
            })
            .collect()
    }
    pub fn map_forward(&self, v: &[f32]) -> Result<Vec<f32>> {
        self.map(v, false)
    }
    pub fn map_inverse(&self, v: &[f32]) -> Result<Vec<f32>> {
        self.map(v, true)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        self.save_with_format(path, self.format)
    }
    /// ANMX0001 stores two byte-length-prefixed UTF-8 identifiers before the weights.
    pub fn save_with_format(&self, path: &Path, fmt: WeightFormat) -> Result<()> {
        let mut data = b"ANMX0001".to_vec();
        put(&mut data, self.dim)?;
        put(&mut data, usize::from(fmt == WeightFormat::F16))?;
        for s in [&self.source_spine, &self.target_spine] {
            put(&mut data, s.len())?;
            data.extend(s.as_bytes());
        }
        let start = data.len();
        fmt.encode(&self.matrix, &mut data);
        if fmt != self.format {
            check_map(
                &fmt.decode(&data[start..], self.matrix.len())?,
                self.dim,
                fmt,
            )?;
        }
        store_data(path, data)
    }
    pub fn load(path: &Path) -> Result<Self> {
        let data = load_data(path, b"ANMX0001")?;
        let mut body = &data[8..];
        let dim = number(&mut body)?;
        let fmt = match number(&mut body)? {
            0 => WeightFormat::F32,
            1 => WeightFormat::F16,
            _ => return Err(invalid("unknown map flags")),
        };
        let mut read_id = || {
            let len = number(&mut body)?;
            if len > 256 {
                return Err(invalid("spine identifier too long"));
            }
            std::str::from_utf8(take(&mut body, len)?)
                .map(String::from)
                .map_err(|_| invalid("invalid UTF-8 spine"))
        };
        let source = read_id()?;
        let target = read_id()?;
        let matrix = fmt.decode(
            body,
            dim.checked_mul(dim)
                .ok_or_else(|| invalid("matrix size overflow"))?,
        )?;
        Self::validated(dim, source, target, matrix, fmt)
    }
}

/// Binary magic for rectangular dual-Ridge Rosetta passports with held-out verification receipts.
pub const ANMX_V2_MAGIC: &[u8; 8] = b"ANMX0002";
const ANMX_V2_FLAG_F16: usize = 1;
const ANMX_V2_FLAG_X_MEAN: usize = 2;
const ANMX_V2_FLAG_Y_MEAN: usize = 4;
const ANMX_V2_FLAG_VERIFIED: usize = 8;
const ANMX_V2_MAX_SRC_DIM: usize = 16_384;
const ANMX_V2_MAX_DST_DIM: usize = 4_096;

/// Held-out verification receipt stamped into every `ANMX0002` Rosetta passport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RosettaGateReceipt {
    pub verified: bool,
    pub n_fit: u32,
    pub n_val: u32,
    pub effective_rank: u32,
    pub lambda: f32,
    pub val_top1: f32,
    pub val_margin: f32,
    pub val_mean_cos: f32,
    pub val_span_energy: f32,
}

impl RosettaGateReceipt {
    pub(crate) fn validate(&self) -> Result<()> {
        if !self.lambda.is_finite()
            || !self.val_top1.is_finite()
            || !self.val_margin.is_finite()
            || !self.val_mean_cos.is_finite()
            || !self.val_span_energy.is_finite()
        {
            return Err(invalid("nonfinite ANMX0002 gate receipt scalar"));
        }
        if self.n_fit > 0 && self.lambda <= 0.0 {
            return Err(invalid("ANMX0002 lambda must be positive"));
        }
        if !(0.0..=1.0).contains(&self.val_top1) {
            return Err(invalid("ANMX0002 val_top1 outside [0, 1]"));
        }
        if !(-1.001..=1.001).contains(&self.val_mean_cos) {
            return Err(invalid("ANMX0002 val_mean_cos outside [-1, 1]"));
        }
        if !(-2.001..=2.001).contains(&self.val_margin) {
            return Err(invalid("ANMX0002 val_margin outside [-2, 2]"));
        }
        if !(0.0..=1.001).contains(&self.val_span_energy) {
            return Err(invalid("ANMX0002 val_span_energy outside [0, 1]"));
        }
        Ok(())
    }
}

/// Rectangular dual-Ridge Rosetta passport (`ANMX0002`) mapping full hidden dimension
/// `src_dim = n_embd` directly to `dst_dim = 256` without `i % 256` folding loss.
#[derive(Clone, Debug)]
pub struct RosettaMapV2 {
    src_dim: usize,
    dst_dim: usize,
    source_spine: String,
    target_spine: String,
    x_mean: Option<Vec<f32>>,
    y_mean: Option<Vec<f32>>,
    /// Row-major `[dst_dim][src_dim]` projection weights.
    weights: Vec<f32>,
    format: WeightFormat,
    receipt: RosettaGateReceipt,
}

impl RosettaMapV2 {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        src_dim: usize,
        dst_dim: usize,
        source_spine: String,
        target_spine: String,
        x_mean: Option<Vec<f32>>,
        y_mean: Option<Vec<f32>>,
        weights: Vec<f32>,
        format: WeightFormat,
        receipt: RosettaGateReceipt,
    ) -> Result<Self> {
        validate_spine(&source_spine)?;
        validate_spine(&target_spine)?;
        receipt.validate()?;
        if !(1..=ANMX_V2_MAX_SRC_DIM).contains(&src_dim)
            || !(1..=ANMX_V2_MAX_DST_DIM).contains(&dst_dim)
        {
            return Err(invalid("invalid ANMX0002 matrix dimensions"));
        }
        if weights.len() != src_dim.checked_mul(dst_dim).ok_or_else(|| invalid("matrix size overflow"))?
            || weights.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("invalid ANMX0002 weight buffer"));
        }
        if x_mean
            .as_ref()
            .is_some_and(|m| m.len() != src_dim || m.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("invalid ANMX0002 x_mean"));
        }
        if y_mean
            .as_ref()
            .is_some_and(|m| m.len() != dst_dim || m.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("invalid ANMX0002 y_mean"));
        }
        Ok(Self {
            src_dim,
            dst_dim,
            source_spine,
            target_spine,
            x_mean,
            y_mean,
            weights,
            format,
            receipt,
        })
    }

    pub fn src_dim(&self) -> usize {
        self.src_dim
    }
    pub fn dst_dim(&self) -> usize {
        self.dst_dim
    }
    pub fn source_spine(&self) -> &str {
        &self.source_spine
    }
    pub fn target_spine(&self) -> &str {
        &self.target_spine
    }
    pub fn x_mean(&self) -> Option<&[f32]> {
        self.x_mean.as_deref()
    }
    pub fn y_mean(&self) -> Option<&[f32]> {
        self.y_mean.as_deref()
    }
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
    pub fn format(&self) -> WeightFormat {
        self.format
    }
    pub fn receipt(&self) -> RosettaGateReceipt {
        self.receipt
    }
    pub fn is_verified(&self) -> bool {
        self.receipt.verified
    }

    /// Projects a raw `src_dim` hidden-state signature into a unit-normalized `dst_dim` Hub vector:
    /// `normalize(v) -> subtract x_mean -> normalize -> W * x + y_mean -> normalize`.
    pub fn project(&self, raw_v: &[f32]) -> Result<Vec<f32>> {
        if raw_v.len() != self.src_dim || raw_v.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid ANMX0002 projection input"));
        }
        let u_norm = raw_v
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        if u_norm <= 1e-12 {
            return Err(invalid("near-zero ANMX0002 input norm"));
        }
        let mut x = Vec::with_capacity(self.src_dim);
        if let Some(mu) = self.x_mean.as_deref() {
            let mut c_nsq = 0.0f64;
            for (&v, &m) in raw_v.iter().zip(mu.iter()) {
                let c = f64::from(v) / u_norm - f64::from(m);
                c_nsq += c * c;
                x.push(c);
            }
            let c_norm = c_nsq.sqrt();
            if c_norm <= 1e-12 {
                return Err(invalid("near-zero centered ANMX0002 input norm"));
            }
            let inv = 1.0 / c_norm;
            for xi in &mut x {
                *xi *= inv;
            }
        } else {
            let inv = 1.0 / u_norm;
            for &v in raw_v {
                x.push(f64::from(v) * inv);
            }
        }
        let mut y = Vec::with_capacity(self.dst_dim);
        let mut y_nsq = 0.0f64;
        for (j, row) in self.weights.chunks_exact(self.src_dim).enumerate() {
            let mut sum = self
                .y_mean
                .as_deref()
                .map_or(0.0f64, |ym| f64::from(ym[j]));
            for (&w, &xi) in row.iter().zip(x.iter()) {
                sum += f64::from(w) * xi;
            }
            if !sum.is_finite() {
                return Err(invalid("nonfinite ANMX0002 projection output"));
            }
            y_nsq += sum * sum;
            y.push(sum);
        }
        let y_norm = y_nsq.sqrt();
        if y_norm <= 1e-12 {
            return Err(invalid("near-zero ANMX0002 projection output norm"));
        }
        let inv = 1.0 / y_norm;
        Ok(y.into_iter().map(|v| (v * inv) as f32).collect())
    }

    /// Serializes this passport as `ANMX0002` with trailing IEEE CRC-32 and atomic write.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.save_with_format(path, self.format)
    }

    pub fn save_with_format(&self, path: &Path, fmt: WeightFormat) -> Result<()> {
        let mut data = ANMX_V2_MAGIC.to_vec();
        put(&mut data, self.src_dim)?;
        put(&mut data, self.dst_dim)?;
        let flags = (if fmt == WeightFormat::F16 {
            ANMX_V2_FLAG_F16
        } else {
            0
        }) | (if self.x_mean.is_some() {
            ANMX_V2_FLAG_X_MEAN
        } else {
            0
        }) | (if self.y_mean.is_some() {
            ANMX_V2_FLAG_Y_MEAN
        } else {
            0
        }) | (if self.receipt.verified {
            ANMX_V2_FLAG_VERIFIED
        } else {
            0
        });
        put(&mut data, flags)?;
        for s in [&self.source_spine, &self.target_spine] {
            put(&mut data, s.len())?;
            data.extend(s.as_bytes());
        }
        data.extend(self.receipt.n_fit.to_le_bytes());
        data.extend(self.receipt.n_val.to_le_bytes());
        data.extend(self.receipt.effective_rank.to_le_bytes());
        data.extend(self.receipt.lambda.to_le_bytes());
        data.extend(self.receipt.val_top1.to_le_bytes());
        data.extend(self.receipt.val_margin.to_le_bytes());
        data.extend(self.receipt.val_mean_cos.to_le_bytes());
        data.extend(self.receipt.val_span_energy.to_le_bytes());
        if let Some(xm) = &self.x_mean {
            for &v in xm {
                data.extend(finite(v)?.to_le_bytes());
            }
        }
        if let Some(ym) = &self.y_mean {
            for &v in ym {
                data.extend(finite(v)?.to_le_bytes());
            }
        }
        match fmt {
            WeightFormat::F16 => {
                for &v in &self.weights {
                    data.extend(encode_half_strict(v)?.to_le_bytes());
                }
            }
            WeightFormat::F32 => {
                for &v in &self.weights {
                    data.extend(finite(v)?.to_le_bytes());
                }
            }
        }
        store_data(path, data)
    }

    fn from_verified_bytes(data: &[u8]) -> Result<Self> {
        let mut body = &data[8..];
        let src_dim = number(&mut body)?;
        let dst_dim = number(&mut body)?;
        let flags = number(&mut body)?;
        let known = ANMX_V2_FLAG_F16 | ANMX_V2_FLAG_X_MEAN | ANMX_V2_FLAG_Y_MEAN | ANMX_V2_FLAG_VERIFIED;
        if flags & !known != 0 {
            return Err(invalid("unknown ANMX0002 flags"));
        }
        let fmt = if flags & ANMX_V2_FLAG_F16 != 0 {
            WeightFormat::F16
        } else {
            WeightFormat::F32
        };
        let mut read_id = || {
            let len = number(&mut body)?;
            if len > 256 {
                return Err(invalid("spine identifier too long"));
            }
            std::str::from_utf8(take(&mut body, len)?)
                .map(String::from)
                .map_err(|_| invalid("invalid UTF-8 spine"))
        };
        let source_spine = read_id()?;
        let target_spine = read_id()?;
        let receipt = RosettaGateReceipt {
            verified: flags & ANMX_V2_FLAG_VERIFIED != 0,
            n_fit: number(&mut body)? as u32,
            n_val: number(&mut body)? as u32,
            effective_rank: number(&mut body)? as u32,
            lambda: read_f32_le(&mut body)?,
            val_top1: read_f32_le(&mut body)?,
            val_margin: read_f32_le(&mut body)?,
            val_mean_cos: read_f32_le(&mut body)?,
            val_span_energy: read_f32_le(&mut body)?,
        };
        let x_mean = if flags & ANMX_V2_FLAG_X_MEAN != 0 {
            let nb = src_dim
                .checked_mul(4)
                .ok_or_else(|| invalid("x_mean size overflow"))?;
            Some(WeightFormat::F32.decode(take(&mut body, nb)?, src_dim)?)
        } else {
            None
        };
        let y_mean = if flags & ANMX_V2_FLAG_Y_MEAN != 0 {
            let nb = dst_dim
                .checked_mul(4)
                .ok_or_else(|| invalid("y_mean size overflow"))?;
            Some(WeightFormat::F32.decode(take(&mut body, nb)?, dst_dim)?)
        } else {
            None
        };
        let wcount = src_dim
            .checked_mul(dst_dim)
            .ok_or_else(|| invalid("matrix size overflow"))?;
        let weights = fmt.decode(body, wcount)?;
        Self::new(
            src_dim,
            dst_dim,
            source_spine,
            target_spine,
            x_mean,
            y_mean,
            weights,
            fmt,
            receipt,
        )
    }

    pub fn load(path: &Path) -> Result<Self> {
        let data = load_data(path, ANMX_V2_MAGIC)?;
        Self::from_verified_bytes(&data)
    }
}

/// Unified Rosetta passport supporting both legacy `ANMX0001` (`256x256` orthogonal)
/// and `ANMX0002` (rectangular dual-Ridge `n_embd -> 256` with held-out gate receipt).
#[derive(Clone, Debug)]
pub enum RosettaPassport {
    V1(ProcrustesMap),
    V2(RosettaMapV2),
}

impl RosettaPassport {
    pub fn load(path: &Path) -> Result<Self> {
        let (magic, data) = load_data_any(path, &[b"ANMX0001", ANMX_V2_MAGIC])?;
        if &magic == ANMX_V2_MAGIC {
            Ok(Self::V2(RosettaMapV2::from_verified_bytes(&data)?))
        } else {
            let mut body = &data[8..];
            let dim = number(&mut body)?;
            let fmt = match number(&mut body)? {
                0 => WeightFormat::F32,
                1 => WeightFormat::F16,
                _ => return Err(invalid("unknown map flags")),
            };
            let mut read_id = || {
                let len = number(&mut body)?;
                if len > 256 {
                    return Err(invalid("spine identifier too long"));
                }
                std::str::from_utf8(take(&mut body, len)?)
                    .map(String::from)
                    .map_err(|_| invalid("invalid UTF-8 spine"))
            };
            let source = read_id()?;
            let target = read_id()?;
            let matrix = fmt.decode(
                body,
                dim.checked_mul(dim)
                    .ok_or_else(|| invalid("matrix size overflow"))?,
            )?;
            Ok(Self::V1(ProcrustesMap::validated(
                dim, source, target, matrix, fmt,
            )?))
        }
    }

    pub fn format_label(&self) -> &'static str {
        match self {
            Self::V1(_) => "ANMX0001",
            Self::V2(_) => "ANMX0002",
        }
    }
    pub fn src_dim(&self) -> usize {
        match self {
            Self::V1(m) => m.dim(),
            Self::V2(m) => m.src_dim(),
        }
    }
    pub fn dst_dim(&self) -> usize {
        match self {
            Self::V1(m) => m.dim(),
            Self::V2(m) => m.dst_dim(),
        }
    }
    pub fn source_spine(&self) -> &str {
        match self {
            Self::V1(m) => m.source_spine(),
            Self::V2(m) => m.source_spine(),
        }
    }
    pub fn target_spine(&self) -> &str {
        match self {
            Self::V1(m) => m.target_spine(),
            Self::V2(m) => m.target_spine(),
        }
    }
    /// Only `ANMX0002` passports that passed the strictly untouched held-out gate are verified.
    pub fn is_verified(&self) -> bool {
        match self {
            Self::V1(_) => false,
            Self::V2(m) => m.is_verified(),
        }
    }
    pub fn receipt(&self) -> Option<RosettaGateReceipt> {
        match self {
            Self::V1(_) => None,
            Self::V2(m) => Some(m.receipt()),
        }
    }

    /// Maps a native hidden-state signature `raw_v` into a unit `256-D` Hub `W_PK` vector.
    /// `V2` projects full `n_embd` directly without folding; `V1` folds then rotates.
    pub fn map_to_wpk256(&self, raw_v: &[f32]) -> Result<[f32; 256]> {
        match self {
            Self::V2(m) => {
                if m.dst_dim() != 256 {
                    return Err(invalid("ANMX0002 dst_dim must be 256 for W_PK Hub"));
                }
                let y = m.project(raw_v)?;
                let mut out = [0.0f32; 256];
                out.copy_from_slice(&y);
                Ok(out)
            }
            Self::V1(m) => {
                if m.dim() != 256 {
                    return Err(invalid("ANMX0001 dim must be 256 for W_PK Hub"));
                }
                let folded = crate::jepa_v5::to_wpk256_unit(raw_v);
                let mapped = m.map_forward(&folded)?;
                Ok(crate::jepa_v5::to_wpk256_unit(&mapped))
            }
        }
    }
}
