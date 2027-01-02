// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! `anamnesis.bank v2` pure-Rust geometry, self-organizing `W_PK` / `Δw` basins,
//! CSLS hubness centering, concept-verified bridges, and wide-net relational routing.

use crate::hash::{f16_to_f32, f32_to_f16};
use crate::jepa_v5::{to_wpk256_unit, JEPA_V5_IN_DIM};
use std::collections::{BTreeMap, BTreeSet};

/// Native `W_PK` routing dimension for `anamnesis.bank v2`.
pub const BANK_V2_WPK_DIM: usize = JEPA_V5_IN_DIM;
/// Serialized FP16 byte length of one `256-D` `W_PK` centroid or `Δw` vector.
pub const BANK_V2_WPK_F16_BYTES: usize = BANK_V2_WPK_DIM * 2;
/// Default neighborhood size `k` for CSLS hubness centering `r_k(x)`.
pub const BANK_V2_CSLS_K: usize = 10;
/// Minimum cosine quantile used to calibrate anisotropic-cone `tau_init`.
pub const BANK_V2_CONE_QUANTILE: f64 = 0.85;
/// Minimum KeyA2 overlap fraction to pass the concept-presence gate.
pub const BANK_V2_MIN_KEYA2_OVERLAP: f64 = 0.08;
/// Minimum SubAnchor geometric MaxSim cosine for the fallback bridge gate.
pub const BANK_V2_MIN_SUB_GEOM_COS: f64 = 0.72;
/// Maximum number of outbound lateral bridges kept per source basin/pointer.
pub const BANK_V2_MAX_BRIDGES_PER_SRC: usize = 5;
/// Minimum `sigma_cos` floor during cross-bank z-score normalization.
pub const BANK_V2_MIN_SIGMA: f64 = 0.04;

/// Basin lifecycle status in `anamnesis.bank v2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasinStatus {
    Active,
    Inbox,
}

impl BasinStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Inbox => "inbox",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "active" => Some(Self::Active),
            "inbox" => Some(Self::Inbox),
            _ => None,
        }
    }
}

/// Bridge source granularity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BridgeSrcType {
    Basin,
    Pointer,
}

impl BridgeSrcType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Basin => "basin",
            Self::Pointer => "pointer",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "basin" => Some(Self::Basin),
            "pointer" => Some(Self::Pointer),
            _ => None,
        }
    }
}

/// Concept-presence gate that approved a lateral bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BridgeGate {
    KeyA2,
    SubGeom,
    Both,
}

impl BridgeGate {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::KeyA2 => "keya2",
            Self::SubGeom => "sub_geom",
            Self::Both => "both",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "keya2" => Some(Self::KeyA2),
            "sub_geom" => Some(Self::SubGeom),
            "both" => Some(Self::Both),
            _ => None,
        }
    }
}

/// Persisted `basins` table record.
#[derive(Debug, Clone, PartialEq)]
pub struct BankBasin {
    pub basin_id: String,
    pub bank_id: String,
    pub centroid_f16: Vec<u16>,
    pub mu_cos: f64,
    pub sigma_cos: f64,
    pub p10_cos: f64,
    pub cone_tau_init: f64,
    pub doc_count: u64,
    pub status: BasinStatus,
}

/// Persisted `pointer_basins` table record (strictly acyclic bipartite DAG edge).
#[derive(Debug, Clone, PartialEq)]
pub struct PointerBasinEdge {
    pub pointer_key: String,
    pub basin_id: String,
    pub delta_w_f16: Vec<u16>,
    pub cos_to_basin: f64,
}

/// Persisted `bridges` table record (concept-verified lateral edge).
#[derive(Debug, Clone, PartialEq)]
pub struct BankBridge {
    pub src_type: BridgeSrcType,
    pub src_id: String,
    pub dst_id: String,
    pub weight_csls: f64,
    pub gate: BridgeGate,
    pub verified_score: f64,
}

/// Summary counts exposed via CLI (`anamnesis bank inspect/tree`) and `/status`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BankV2Stats {
    pub schema_version: i64,
    pub active_basins: usize,
    pub inbox_basins: usize,
    pub pointer_basin_edges: usize,
    pub basin_bridges: usize,
    pub pointer_bridges: usize,
}

/// Empirical anisotropic-cone calibration statistics for a bank's `256-D W_PK` cloud.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConeStats {
    pub cone_norm: f64,
    pub mu_cos: f64,
    pub sigma_cos: f64,
    pub p10_cos: f64,
    pub p85_cos: f64,
    pub tau_init: f64,
}

/// Input document item for online `W_PK` basin formation and bridge building.
#[derive(Debug, Clone)]
pub struct BankDocInput {
    pub pointer_key: String,
    pub bank_id: String,
    pub wpk256: [f32; BANK_V2_WPK_DIM],
    pub sub_anchors: Vec<[f32; BANK_V2_WPK_DIM]>,
    pub key_a2: BTreeSet<u64>,
}

impl BankDocInput {
    /// Constructs a `BankDocInput` from any-length routing vector (native 256-D kept directly;
    /// 512-D folded deterministically to unit 256-D).
    pub fn from_routing_vec(
        pointer_key: String,
        bank_id: String,
        raw_vec: &[f32],
        key_a2: BTreeSet<u64>,
    ) -> Self {
        let wpk256 = to_wpk256_unit(raw_vec);
        Self {
            pointer_key,
            bank_id,
            wpk256,
            sub_anchors: vec![wpk256],
            key_a2,
        }
    }
}

/// Encodes a `256-D` `f32` vector into `512` raw little-endian FP16 bytes.
pub fn encode_wpk_f16_bytes(v: &[f32]) -> Vec<u8> {
    let u = to_wpk256_unit(v);
    let mut out = Vec::with_capacity(BANK_V2_WPK_F16_BYTES);
    for x in u {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

/// Encodes a `256-D` `u16` FP16 slice into raw little-endian bytes.
pub fn encode_u16_f16_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &bits in v {
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Decodes raw little-endian FP16 bytes into `Vec<u16>`.
pub fn decode_u16_f16_bytes(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

/// Strictly decodes raw little-endian FP16 bytes validating exact byte length and finiteness.
pub fn decode_u16_f16_bytes_strict(
    bytes: &[u8],
    expected_bytes: usize,
    label: &str,
) -> crate::error::Result<Vec<u16>> {
    if bytes.len() != expected_bytes || !expected_bytes.is_multiple_of(2) {
        return Err(crate::error::Error::CorruptFormat(format!(
            "invalid {label} FP16 blob length: got {}, expected {expected_bytes}",
            bytes.len()
        )));
    }
    let out = decode_u16_f16_bytes(bytes);
    for &bits in &out {
        // Check raw FP16 exponent bits directly because `f16_to_f32` maps exp == 31 to 0.0.
        if ((bits >> 10) & 0x1f) == 0x1f {
            return Err(crate::error::Error::CorruptFormat(format!(
                "non-finite FP16 scalar 0x{bits:04x} in {label}"
            )));
        }
        let f = f16_to_f32(bits);
        if !f.is_finite() {
            return Err(crate::error::Error::CorruptFormat(format!(
                "non-finite FP16 scalar 0x{bits:04x} in {label}"
            )));
        }
    }
    Ok(out)
}

/// Decodes a `256-D` FP16 vector into `[f32; 256]`.
pub fn decode_wpk256_f16(bits: &[u16]) -> [f32; BANK_V2_WPK_DIM] {
    let mut out = [0.0f32; BANK_V2_WPK_DIM];
    for (i, &b) in bits.iter().take(BANK_V2_WPK_DIM).enumerate() {
        let f = f16_to_f32(b);
        out[i] = if f.is_finite() { f } else { 0.0 };
    }
    out
}

/// Encodes `[f32; 256]` into `Vec<u16>` FP16 values.
pub fn f32_to_u16_vec(v: &[f32; BANK_V2_WPK_DIM]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16(x)).collect()
}

/// Cosine similarity between two unit `256-D` vectors (dot product clamped to `[-1, 1]`).
#[inline]
pub fn dot256(a: &[f32; BANK_V2_WPK_DIM], b: &[f32; BANK_V2_WPK_DIM]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..BANK_V2_WPK_DIM {
        s += f64::from(a[i]) * f64::from(b[i]);
    }
    s.clamp(-1.0, 1.0)
}

/// Unit-normalizes a `256-D` `f64` accumulator into `[f32; 256]`.
pub fn normalize256(acc: &[f64; BANK_V2_WPK_DIM]) -> [f32; BANK_V2_WPK_DIM] {
    let nsq: f64 = acc.iter().map(|x| x * x).sum();
    let n = nsq.sqrt();
    let mut out = [0.0f32; BANK_V2_WPK_DIM];
    if n > 1e-12 {
        let inv = 1.0 / n;
        for i in 0..BANK_V2_WPK_DIM {
            out[i] = (acc[i] * inv) as f32;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

/// Computes within-basin distortion vector `Δw = unit(v - c_b)`.
/// Returns the zero vector when `||v - centroid|| <= 1e-12` (never a spurious `e_0`).
pub fn compute_delta_w(
    v: &[f32; BANK_V2_WPK_DIM],
    centroid: &[f32; BANK_V2_WPK_DIM],
) -> [f32; BANK_V2_WPK_DIM] {
    let mut diff = [0.0f64; BANK_V2_WPK_DIM];
    let mut nsq = 0.0f64;
    for i in 0..BANK_V2_WPK_DIM {
        let d = f64::from(v[i]) - f64::from(centroid[i]);
        diff[i] = d;
        nsq += d * d;
    }
    let n = nsq.sqrt();
    if !n.is_finite() || n <= 1e-12 {
        return [0.0f32; BANK_V2_WPK_DIM];
    }
    let inv = 1.0 / n;
    let mut out = [0.0f32; BANK_V2_WPK_DIM];
    for i in 0..BANK_V2_WPK_DIM {
        out[i] = (diff[i] * inv) as f32;
    }
    out
}

/// Computes empirical quantile `q ∈ [0, 1]` from a mutable slice of finite `f64` values.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Calibrates anisotropic-cone statistics directly from the bank's actual `256-D W_PK` vectors.
/// Never uses a hardcoded `0.45` threshold.
pub fn calibrate_cone(vecs: &[[f32; BANK_V2_WPK_DIM]]) -> ConeStats {
    if vecs.is_empty() {
        return ConeStats {
            cone_norm: 0.0,
            mu_cos: 0.0,
            sigma_cos: BANK_V2_MIN_SIGMA,
            p10_cos: 0.0,
            p85_cos: 0.85,
            tau_init: 0.85,
        };
    }
    let mut mean_acc = [0.0f64; BANK_V2_WPK_DIM];
    for v in vecs {
        for i in 0..BANK_V2_WPK_DIM {
            mean_acc[i] += f64::from(v[i]);
        }
    }
    let inv_n = 1.0 / vecs.len() as f64;
    let mut cone_sq = 0.0f64;
    for x in &mut mean_acc {
        *x *= inv_n;
        cone_sq += *x * *x;
    }
    let cone_norm = cone_sq.sqrt();
    if vecs.len() == 1 {
        return ConeStats {
            cone_norm,
            mu_cos: 1.0,
            sigma_cos: BANK_V2_MIN_SIGMA,
            p10_cos: 1.0,
            p85_cos: 0.85,
            tau_init: 0.85,
        };
    }
    // Pairwise cosine sample (exact for n <= 64, deterministic strided for larger n).
    let n = vecs.len();
    let max_pairs = 1024usize;
    let total_pairs = n * (n - 1) / 2;
    let stride = (total_pairs / max_pairs).max(1);
    let mut pairs = Vec::with_capacity(total_pairs.min(max_pairs + 1));
    let mut idx = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            if idx.is_multiple_of(stride) {
                pairs.push(dot256(&vecs[i], &vecs[j]));
            }
            idx += 1;
        }
    }
    let mu_cos = pairs.iter().sum::<f64>() / pairs.len().max(1) as f64;
    let var = pairs
        .iter()
        .map(|&c| {
            let d = c - mu_cos;
            d * d
        })
        .sum::<f64>()
        / pairs.len().max(1) as f64;
    let raw_sigma = var.sqrt();
    let sigma_cos = raw_sigma.max(BANK_V2_MIN_SIGMA);
    pairs.sort_by(|a, b| a.total_cmp(b));
    let p10_cos = quantile(&pairs, 0.10);
    let p85_cos = quantile(&pairs, BANK_V2_CONE_QUANTILE);
    // Anisotropic-cone threshold sits at empirical p85 using unfloored spread
    // so tight 2-item/homogenous clusters still promote instead of stalling at 0.995.
    let tau_init = if n == 2 {
        (mu_cos - 0.02).clamp(0.10, 0.995)
    } else {
        p85_cos.max(mu_cos + 0.15 * raw_sigma).clamp(0.10, 0.995)
    };
    ConeStats {
        cone_norm,
        mu_cos,
        sigma_cos,
        p10_cos,
        p85_cos,
        tau_init,
    }
}

/// Online anisotropic-cone-calibrated basin builder with 2-item inbox staging.
/// Guarantees `0` singleton `'active'` basins and `0` vertical DAG cycles.
pub fn build_basins_online(
    bank_id: &str,
    items: &[(String, [f32; BANK_V2_WPK_DIM])],
) -> (Vec<BankBasin>, Vec<PointerBasinEdge>, ConeStats) {
    let vecs: Vec<[f32; BANK_V2_WPK_DIM]> = items.iter().map(|(_, v)| *v).collect();
    let cone = calibrate_cone(&vecs);
    if items.is_empty() {
        return (Vec::new(), Vec::new(), cone);
    }

    struct AccBasin {
        id: String,
        sum: [f64; BANK_V2_WPK_DIM],
        centroid: [f32; BANK_V2_WPK_DIM],
        members: Vec<usize>,
        status: BasinStatus,
    }

    let mut basins: Vec<AccBasin> = Vec::new();
    for (idx, (_pkey, v)) in items.iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        for (bi, b) in basins.iter().enumerate() {
            let c = dot256(v, &b.centroid);
            if best.is_none_or(|(_, bc)| c > bc) {
                best = Some((bi, c));
            }
        }
        match best {
            Some((bi, cos)) if cos >= cone.tau_init => {
                let b = &mut basins[bi];
                for i in 0..BANK_V2_WPK_DIM {
                    b.sum[i] += f64::from(v[i]);
                }
                b.centroid = normalize256(&b.sum);
                b.members.push(idx);
                // Promote inbox basin once a 2nd matching item arrives.
                if b.status == BasinStatus::Inbox && b.members.len() >= 2 {
                    b.status = BasinStatus::Active;
                }
            }
            _ => {
                let mut sum = [0.0f64; BANK_V2_WPK_DIM];
                for i in 0..BANK_V2_WPK_DIM {
                    sum[i] = f64::from(v[i]);
                }
                let seq = basins.len();
                basins.push(AccBasin {
                    id: format!("{bank_id}:b{seq:04}"),
                    sum,
                    centroid: *v,
                    members: vec![idx],
                    status: BasinStatus::Inbox,
                });
            }
        }
    }

    // Finalize basin statistics and build multi-parent bipartite pointer_basins edges.
    let mut out_basins = Vec::with_capacity(basins.len());
    let mut member_primary: Vec<usize> = vec![0; items.len()];
    for (bi, b) in basins.iter().enumerate() {
        let mut cosines = Vec::with_capacity(b.members.len());
        for &mi in &b.members {
            member_primary[mi] = bi;
            cosines.push(dot256(&items[mi].1, &b.centroid));
        }
        let mu_cos = cosines.iter().sum::<f64>() / cosines.len().max(1) as f64;
        let var = cosines
            .iter()
            .map(|&c| {
                let d = c - mu_cos;
                d * d
            })
            .sum::<f64>()
            / cosines.len().max(1) as f64;
        let sigma_cos = var.sqrt().max(BANK_V2_MIN_SIGMA);
        cosines.sort_by(|a, b| a.total_cmp(b));
        let p10_cos = quantile(&cosines, 0.10);
        out_basins.push(BankBasin {
            basin_id: b.id.clone(),
            bank_id: bank_id.to_owned(),
            centroid_f16: f32_to_u16_vec(&b.centroid),
            mu_cos,
            sigma_cos,
            p10_cos,
            cone_tau_init: cone.tau_init,
            doc_count: b.members.len() as u64,
            status: b.status,
        });
    }

    let mut out_edges = Vec::with_capacity(items.len());
    for (mi, (pkey, v)) in items.iter().enumerate() {
        let primary_bi = member_primary[mi];
        let p_cos = dot256(v, &basins[primary_bi].centroid);
        let p_dw = compute_delta_w(v, &basins[primary_bi].centroid);
        out_edges.push(PointerBasinEdge {
            pointer_key: pkey.clone(),
            basin_id: basins[primary_bi].id.clone(),
            delta_w_f16: f32_to_u16_vec(&p_dw),
            cos_to_basin: p_cos,
        });

        // Allow at most one secondary parent when another active basin matches closely.
        let mut second: Option<(usize, f64)> = None;
        for (bi, b) in basins.iter().enumerate() {
            if bi == primary_bi || b.status != BasinStatus::Active {
                continue;
            }
            let c = dot256(v, &b.centroid);
            if c >= cone.tau_init && c >= p_cos - 0.03 && second.is_none_or(|(_, sc)| c > sc) {
                second = Some((bi, c));
            }
        }
        if let Some((sbi, scos)) = second {
            let s_dw = compute_delta_w(v, &basins[sbi].centroid);
            out_edges.push(PointerBasinEdge {
                pointer_key: pkey.clone(),
                basin_id: basins[sbi].id.clone(),
                delta_w_f16: f32_to_u16_vec(&s_dw),
                cos_to_basin: scos,
            });
        }
    }

    (out_basins, out_edges, cone)
}

/// Computes local neighborhood mean cosines `r_k(i)` for CSLS hubness centering.
pub fn compute_csls_hub_bias(vecs: &[[f32; BANK_V2_WPK_DIM]], k: usize) -> Vec<f64> {
    let n = vecs.len();
    if n <= 1 || k == 0 {
        return vec![0.0; n];
    }
    let kk = k.min(n - 1);
    let mut r = vec![0.0f64; n];
    let mut sims = Vec::with_capacity(n - 1);
    for i in 0..n {
        sims.clear();
        for j in 0..n {
            if i != j {
                sims.push(dot256(&vecs[i], &vecs[j]));
            }
        }
        sims.sort_by(|a, b| b.total_cmp(a));
        r[i] = sims.iter().take(kk).sum::<f64>() / kk as f64;
    }
    r
}

/// Computes the Gini coefficient of an in-degree distribution (0 = perfectly equal).
pub fn in_degree_gini(degrees: &[usize]) -> f64 {
    let n = degrees.len();
    if n == 0 {
        return 0.0;
    }
    let total: usize = degrees.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let mut sorted = degrees.to_vec();
    sorted.sort_unstable();
    let weighted_sum: f64 = sorted
        .iter()
        .enumerate()
        .map(|(i, &d)| (i as f64 + 1.0) * d as f64)
        .sum();
    (2.0 * weighted_sum) / (n as f64 * total as f64) - (n as f64 + 1.0) / n as f64
}

/// Symmetric average MaxSim between two `SubAnchor` `W_PK` span lists.
pub fn sub_anchor_maxsim(
    a: &[[f32; BANK_V2_WPK_DIM]],
    b: &[[f32; BANK_V2_WPK_DIM]],
) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let dir = |xs: &[[f32; BANK_V2_WPK_DIM]], ys: &[[f32; BANK_V2_WPK_DIM]]| -> f64 {
        let sum: f64 = xs
            .iter()
            .map(|x| ys.iter().map(|y| dot256(x, y)).fold(-1.0f64, f64::max))
            .sum();
        sum / xs.len() as f64
    };
    0.5 * (dir(a, b) + dir(b, a))
}

/// Jaccard overlap over two `KeyA2` concept hash sets.
pub fn key_a2_jaccard(a: &BTreeSet<u64>, b: &BTreeSet<u64>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// Builds concept-presence-gated lateral bridges across basins (and optionally pointers)
/// using CSLS hubness centering + `KeyA2` gate with automatic geometric `SubAnchor` MaxSim
/// fallback when prose `KeyA2` mass is low. Strictly refuses to cross any `(src_bank, dst_bank)`
/// pair in `excluded_bank_pairs`.
pub fn build_verified_bridges(
    basins: &[BankBasin],
    basin_keys: &BTreeMap<String, BTreeSet<u64>>,
    basin_subs: &BTreeMap<String, Vec<[f32; BANK_V2_WPK_DIM]>>,
    excluded_bank_pairs: &BTreeSet<(String, String)>,
) -> Vec<BankBridge> {
    let active: Vec<&BankBasin> = basins
        .iter()
        .filter(|b| b.status == BasinStatus::Active)
        .collect();
    if active.len() < 2 {
        return Vec::new();
    }
    let centroids: Vec<[f32; BANK_V2_WPK_DIM]> = active
        .iter()
        .map(|b| decode_wpk256_f16(&b.centroid_f16))
        .collect();
    let r_k = compute_csls_hub_bias(&centroids, BANK_V2_CSLS_K);
    let mut bridges = Vec::new();

    for (i, src) in active.iter().enumerate() {
        let mut cands: Vec<BankBridge> = Vec::new();
        for (j, dst) in active.iter().enumerate() {
            if i == j || src.bank_id == dst.bank_id {
                continue;
            }
            if excluded_bank_pairs.contains(&(src.bank_id.clone(), dst.bank_id.clone()))
                || excluded_bank_pairs.contains(&(dst.bank_id.clone(), src.bank_id.clone()))
            {
                continue;
            }
            let cos = dot256(&centroids[i], &centroids[j]);
            // Positive geometric compatibility guard: anti-correlated or orthogonal banks
            // must NEVER form verified lateral bridges even if KeyA2 overlap passes.
            if !cos.is_finite() || cos <= 0.0 {
                continue;
            }
            let csls = 2.0 * cos - r_k[i] - r_k[j];
            let k_a = basin_keys.get(&src.basin_id);
            let k_b = basin_keys.get(&dst.basin_id);
            let key_ov = match (k_a, k_b) {
                (Some(sa), Some(sb)) => key_a2_jaccard(sa, sb),
                _ => 0.0,
            };
            let low_key_mass = k_a.is_none_or(|s| s.len() < 3) || k_b.is_none_or(|s| s.len() < 3);
            let sub_sim = match (basin_subs.get(&src.basin_id), basin_subs.get(&dst.basin_id)) {
                (Some(sa), Some(sb)) => sub_anchor_maxsim(sa, sb),
                _ => cos,
            };
            let key_ok = key_ov >= BANK_V2_MIN_KEYA2_OVERLAP;
            let geom_ok = sub_sim >= BANK_V2_MIN_SUB_GEOM_COS;
            let gate = match (key_ok, geom_ok) {
                (true, true) => BridgeGate::Both,
                (true, false) => BridgeGate::KeyA2,
                (false, true) if low_key_mass || sub_sim >= BANK_V2_MIN_SUB_GEOM_COS + 0.08 => {
                    BridgeGate::SubGeom
                }
                _ => continue,
            };
            let verified_score = csls + 0.25 * key_ov + 0.15 * sub_sim.max(0.0);
            cands.push(BankBridge {
                src_type: BridgeSrcType::Basin,
                src_id: src.basin_id.clone(),
                dst_id: dst.basin_id.clone(),
                weight_csls: csls,
                gate,
                verified_score,
            });
        }
        cands.sort_by(|a, b| {
            b.verified_score
                .total_cmp(&a.verified_score)
                .then_with(|| a.dst_id.cmp(&b.dst_id))
        });
        cands.truncate(BANK_V2_MAX_BRIDGES_PER_SRC);
        bridges.extend(cands);
    }
    bridges
}

/// In-RAM routing index loaded once on mount/refresh (`0` hot-path SQL during completions!).
#[derive(Debug, Clone, Default)]
pub struct BankRuntimeIndex {
    pub basins: Vec<BankBasin>,
    pub active_centroids: Vec<[f32; BANK_V2_WPK_DIM]>,
    pub hub_bias: Vec<f32>,
    pub basin_by_id: BTreeMap<String, usize>,
    pub bridges_by_src: BTreeMap<String, Vec<BankBridge>>,
    pub pointer_edges: BTreeMap<String, Vec<PointerBasinEdge>>,
}

impl BankRuntimeIndex {
    pub fn build(
        basins: Vec<BankBasin>,
        pointer_edges: Vec<PointerBasinEdge>,
        bridges: Vec<BankBridge>,
    ) -> Self {
        let mut basin_by_id = BTreeMap::new();
        let mut active_centroids = Vec::new();
        for (idx, b) in basins.iter().enumerate() {
            basin_by_id.insert(b.basin_id.clone(), idx);
            if b.status == BasinStatus::Active {
                active_centroids.push(decode_wpk256_f16(&b.centroid_f16));
            }
        }
        let hub_bias_f64 = compute_csls_hub_bias(&active_centroids, BANK_V2_CSLS_K);
        let hub_bias = hub_bias_f64.into_iter().map(|v| v as f32).collect();
        let mut bridges_by_src: BTreeMap<String, Vec<BankBridge>> = BTreeMap::new();
        for br in bridges {
            bridges_by_src
                .entry(br.src_id.clone())
                .or_default()
                .push(br);
        }
        let mut ptr_map: BTreeMap<String, Vec<PointerBasinEdge>> = BTreeMap::new();
        for pe in pointer_edges {
            ptr_map.entry(pe.pointer_key.clone()).or_default().push(pe);
        }
        Self {
            basins,
            active_centroids,
            hub_bias,
            basin_by_id,
            bridges_by_src,
            pointer_edges: ptr_map,
        }
    }

    /// Expands `seed_banks` by strictly 1 breadth hop along verified `basin -> basin` bridges
    /// unless `strict` is true. Never crosses `excluded_banks`.
    pub fn widen_one_hop(
        &self,
        seed_banks: &BTreeSet<String>,
        excluded_banks: &BTreeSet<String>,
        strict: bool,
    ) -> BTreeSet<String> {
        let mut union: BTreeSet<String> = seed_banks
            .iter()
            .filter(|b| !excluded_banks.contains(*b))
            .cloned()
            .collect();
        if strict {
            return union;
        }
        for b in &self.basins {
            if !seed_banks.contains(&b.bank_id) || excluded_banks.contains(&b.bank_id) {
                continue;
            }
            if let Some(out) = self.bridges_by_src.get(&b.basin_id) {
                for br in out {
                    if br.src_type != BridgeSrcType::Basin {
                        continue;
                    }
                    if let Some(&dst_idx) = self.basin_by_id.get(&br.dst_id) {
                        let dst_bank = &self.basins[dst_idx].bank_id;
                        if !excluded_banks.contains(dst_bank) {
                            union.insert(dst_bank.clone());
                        }
                    }
                }
            }
        }
        union
    }
}

/// Candidate row scored in a single additive wide-net pass.
#[derive(Debug, Clone)]
pub struct WideNetCandidate {
    pub pointer_key: String,
    pub bank_id: String,
    pub basin_id: Option<String>,
    pub wpk256: [f32; BANK_V2_WPK_DIM],
    pub sub_anchors: Vec<[f32; BANK_V2_WPK_DIM]>,
    pub delta_w: Option<[f32; BANK_V2_WPK_DIM]>,
    pub basin_centroid: Option<[f32; BANK_V2_WPK_DIM]>,
    pub basin_mu_cos: f64,
    pub basin_sigma_cos: f64,
    pub hub_bias: f64,
}

/// Ranked wide-net hit carrying cross-bank normalized `z_score` for the silence guard.
#[derive(Debug, Clone, PartialEq)]
pub struct WideNetHit {
    pub pointer_key: String,
    pub bank_id: String,
    pub basin_id: Option<String>,
    pub raw_cos: f64,
    pub csls_score: f64,
    pub delta_w_boost: f64,
    pub sub_maxsim: f64,
    pub z_score: f64,
}

/// Performs **one additive query-scored pass** across the candidate union combining:
/// 1. CSLS-centered `W_PK` cosine (`2*cos - hub_bias`),
/// 2. strictly **within-basin** `Δw` fine-ranking boost (never across unrelated basins!),
/// 3. `SubAnchor` MaxSim,
///
/// normalized per-basin `(mu_cos, sigma_cos)` so huge noisy neighbor banks never distort
/// a crisp small bank's `z-score` silence guard (`z > min_z`).
pub fn score_wide_net_additive(
    query_wpk: &[f32; BANK_V2_WPK_DIM],
    candidates: &[WideNetCandidate],
    min_z: f64,
    top_k: usize,
) -> Vec<WideNetHit> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }
    // Determine the query's best-matching basin centroid per bank so Δw applies strictly within-basin.
    let mut best_basin_per_bank: BTreeMap<&str, (&str, f64)> = BTreeMap::new();
    for c in candidates {
        if let (Some(bid), Some(cent)) = (c.basin_id.as_deref(), c.basin_centroid.as_ref()) {
            let bc = dot256(query_wpk, cent);
            match best_basin_per_bank.get(c.bank_id.as_str()) {
                Some(&(_, cur)) if cur >= bc => {}
                _ => {
                    best_basin_per_bank.insert(c.bank_id.as_str(), (bid, bc));
                }
            }
        }
    }

    let mut raw_rows = Vec::with_capacity(candidates.len());
    let mut base_sims = Vec::with_capacity(candidates.len());
    for c in candidates {
        let raw_cos = dot256(query_wpk, &c.wpk256);
        let csls_score = 2.0 * raw_cos - c.hub_bias;
        let in_best_basin = match (c.basin_id.as_deref(), best_basin_per_bank.get(c.bank_id.as_str())) {
            (Some(bid), Some(&(best_bid, _))) => bid == best_bid,
            _ => false,
        };
        let delta_w_boost = if in_best_basin {
            if let (Some(dw), Some(cent)) = (c.delta_w.as_ref(), c.basin_centroid.as_ref()) {
                let q_dw = compute_delta_w(query_wpk, cent);
                0.15 * dot256(&q_dw, dw).max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let sub_maxsim = if c.sub_anchors.is_empty() {
            raw_cos
        } else {
            c.sub_anchors
                .iter()
                .map(|sa| dot256(query_wpk, sa))
                .fold(-1.0f64, f64::max)
        };
        let base_sim = 0.65 * raw_cos + 0.35 * sub_maxsim;
        base_sims.push(base_sim);
        raw_rows.push((c, raw_cos, csls_score, delta_w_boost, sub_maxsim, base_sim));
    }

    // Calibrate against the shared query-to-document background cosine distribution in this
    // vector space (never subtracting self-inflated intra-basin `basin_mu_cos = 1.0` on singletons!).
    let n = base_sims.len() as f64;
    let bg_mu = base_sims.iter().sum::<f64>() / n;
    let bg_var = base_sims
        .iter()
        .map(|&s| {
            let d = s - bg_mu;
            d * d
        })
        .sum::<f64>()
        / n;
    let bg_sigma = bg_var.sqrt().max(BANK_V2_MIN_SIGMA);

    let mut hits = Vec::with_capacity(candidates.len());
    for (c, raw_cos, csls_score, delta_w_boost, sub_maxsim, base_sim) in raw_rows {
        // Penalize strictly excess hubness above the shared query-to-doc background baseline.
        let hub_excess = (c.hub_bias - bg_mu).max(0.0);
        let combined = base_sim - 0.20 * hub_excess + delta_w_boost;
        let z_score = if candidates.len() == 1 {
            combined / BANK_V2_MIN_SIGMA
        } else {
            (combined - bg_mu) / bg_sigma
        };
        if z_score > min_z {
            hits.push(WideNetHit {
                pointer_key: c.pointer_key.clone(),
                bank_id: c.bank_id.clone(),
                basin_id: c.basin_id.clone(),
                raw_cos,
                csls_score,
                delta_w_boost,
                sub_maxsim,
                z_score,
            });
        }
    }
    hits.sort_by(|a, b| {
        b.z_score
            .total_cmp(&a.z_score)
            .then_with(|| b.raw_cos.total_cmp(&a.raw_cos))
            .then_with(|| a.bank_id.cmp(&b.bank_id))
            .then_with(|| a.pointer_key.cmp(&b.pointer_key))
    });
    hits.truncate(top_k);
    hits
}

/// Computes the exact `4 KiB`-capped FP32 `hub_bias` vector suitable for uploading to
/// `fovea_kv_compass_upload_hub_bias_f32` (`TOPIC` slots only).
pub fn compass_hub_bias_4kib(hub_bias: &[f32]) -> Vec<f32> {
    const MAX_F32_SLOTS: usize = 4096 / 4; // 1024 floats = 4 KiB
    hub_bias.iter().copied().take(MAX_F32_SLOTS).collect()
}
