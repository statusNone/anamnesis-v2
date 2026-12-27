// SPDX-License-Identifier: MIT
//! Independent, corpus-bound dense extensions. All disk numbers are little-endian.
use crate::{
    bm25::active,
    index::{build_space_entries, decode_unit_f32, dot_512, project_signature},
    *,
};
use std::{collections::BTreeMap, io::Read, sync::Arc};

const SUB: &[u8; 8] = b"ANMS0001";
const REAL: &[u8; 8] = b"ANMR0001";
type Vector = [f32; JEPA_DIM];
type Half = [u16; JEPA_DIM];

fn corrupt() -> Error {
    Error::CorruptFormat("invalid dense sidecar".into())
}
fn invalid() -> Error {
    Error::InvalidArg("invalid dense vector or metadata".into())
}
fn take<const N: usize>(src: &mut &[u8]) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    src.read_exact(&mut bytes).map_err(|_| corrupt())?;
    Ok(bytes)
}
fn header(magic: &[u8; 8], digest: [u8; 32]) -> Vec<u8> {
    let mut data = magic.to_vec();
    data.extend(1u32.to_le_bytes());
    data.extend(digest);
    data
}
fn save(mut data: Vec<u8>, policy: &RootPolicy, root: &str, path: &str) -> Result<usize> {
    match policy.stat_regular_under_root(root, path) {
        Ok(_) | Err(Error::SourceMissing { .. }) => {}
        Err(e) => return Err(e),
    }
    data.extend(crc32_ieee(&data).to_le_bytes());
    data.extend(sha256_bytes(&data));
    if data.len() as u64 > posix_io::MAX_SAFE_READ_BYTES {
        return Err(Error::InvalidArg("sidecar too large".into()));
    }
    policy.atomic_write_under_root(root, path, &data)?;
    Ok(data.len())
}
fn verify<'a>(data: &'a [u8], magic: &[u8; 8]) -> Result<([u8; 32], &'a [u8])> {
    let (body, sha) = data.split_at(data.len().checked_sub(32).ok_or_else(corrupt)?);
    let (mut input, crc) = body.split_at(body.len().checked_sub(4).ok_or_else(corrupt)?);
    if sha != sha256_bytes(body)
        || crc != crc32_ieee(input).to_le_bytes()
        || &take::<8>(&mut input)? != magic
        || u32::from_le_bytes(take(&mut input)?) != 1
    {
        return Err(corrupt());
    }
    Ok((take(&mut input)?, input))
}
fn count(src: &mut &[u8]) -> Result<usize> {
    match take::<1>(src)?[0] {
        n @ 1..=4 => Ok(n as usize),
        _ => Err(corrupt()),
    }
}
fn unit(v: &[f32]) -> Result<Vector> {
    let norm = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    if v.len() != JEPA_DIM || !norm.is_finite() || norm == 0. {
        return Err(invalid());
    }
    Ok(std::array::from_fn(|i| (f64::from(v[i]) / norm) as f32))
}

/// Score a prepared FP32 bank, excluding no candidates. Penalties are per anchor.
pub fn maxsim_scores(
    query: &Vector,
    anchors: &[Vector],
    penalties: &[f32],
    counts: &[u8],
) -> Result<Vec<f32>> {
    if anchors.len() != penalties.len() || query.iter().any(|x| !x.is_finite()) {
        return Err(invalid());
    }
    let mut pos = 0;
    let mut scores = Vec::with_capacity(counts.len());
    for &n in counts {
        if !(1..=4).contains(&n) || anchors.len() - pos < n as usize {
            return Err(invalid());
        }
        let mut best = f32::NEG_INFINITY;
        for _ in 0..n {
            let s = dot_512(query, &anchors[pos]) - penalties[pos];
            if !s.is_finite() {
                return Err(invalid());
            }
            best = best.max(s);
            pos += 1;
        }
        scores.push(best);
    }
    if pos != anchors.len() {
        return Err(invalid());
    }
    Ok(scores)
}

#[derive(Debug, Clone)]
pub struct SubAnchorSidecar {
    corpus: [u8; 32],
    fp: [u8; 8],
    counts: Vec<u8>,
    encoded: Vec<Half>,
    anchors: Vec<Vector>,
    penalties: Vec<f32>,
}
impl SubAnchorSidecar {
    pub(crate) fn matches_index(&self, index: &PointerIndex) -> bool {
        self.corpus == index.corpus_digest()
    }

    /// Rows follow active ANMP record order. The file always stores raw unit vectors.
    pub fn build(
        index: &PointerIndex,
        fp: [u8; 8],
        rows: &[Vec<Vector>],
        debias: bool,
    ) -> Result<Self> {
        if rows.len() != index.live().count() {
            return Err(invalid());
        }
        let mut encoded = Vec::new();
        let mut counts = Vec::new();
        for row in rows {
            if !(1..=4).contains(&row.len()) {
                return Err(invalid());
            }
            counts.push(row.len() as u8);
            for v in row {
                encoded.push(unit(v)?.map(f32_to_f16));
            }
        }
        Ok(Self::prepare(
            index.corpus_digest(),
            fp,
            counts,
            encoded,
            debias,
        ))
    }
    fn prepare(
        corpus: [u8; 32],
        fp: [u8; 8],
        counts: Vec<u8>,
        encoded: Vec<Half>,
        debias: bool,
    ) -> Self {
        let (anchors, penalties) = if debias {
            let ordinals = counts
                .iter()
                .enumerate()
                .flat_map(|(i, &n)| std::iter::repeat_n(i, n as usize));
            let items = ordinals.zip(encoded.iter().copied()).collect::<Vec<_>>();
            build_space_entries(&items, true)
                .into_iter()
                .map(|(_, e)| (e.vec, e.r_t_penalty))
                .unzip()
        } else {
            (
                encoded.iter().map(decode_unit_f32).collect(),
                vec![0.; encoded.len()],
            )
        };
        Self {
            corpus,
            fp,
            counts,
            encoded,
            anchors,
            penalties,
        }
    }
    pub fn scores(&self, query: &[f32]) -> Result<Vec<f32>> {
        maxsim_scores(&unit(query)?, &self.anchors, &self.penalties, &self.counts)
    }
    pub fn save_atomic_under_root(
        &self,
        policy: &RootPolicy,
        root: &str,
        path: &str,
    ) -> Result<usize> {
        let mut data = header(SUB, self.corpus);
        data.extend(self.fp);
        data.extend((self.counts.len() as u64).to_le_bytes());
        data.extend(&self.counts);
        for v in &self.encoded {
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        save(data, policy, root, path)
    }
    /// A verified bank from a different corpus or projector is a cache miss.
    pub fn load_verified_under_root(
        policy: &RootPolicy,
        root: &str,
        path: &str,
        index: &PointerIndex,
        fp: [u8; 8],
        debias: bool,
    ) -> Result<Option<Self>> {
        let (data, _) = policy.read_all_under_root(root, path)?;
        let (corpus, mut input) = verify(&data, SUB)?;
        let stored = take::<8>(&mut input)?;
        let n = u64::from_le_bytes(take(&mut input)?);
        if corpus != index.corpus_digest() || stored != fp {
            return Ok(None);
        }
        if n != index.live().count() as u64 {
            return Err(corrupt());
        }
        let counts = (0..n)
            .map(|_| count(&mut input).map(|n| n as u8))
            .collect::<Result<Vec<_>>>()?;
        let mut encoded = Vec::new();
        for &n in &counts {
            for _ in 0..n {
                let mut row = [0; JEPA_DIM];
                for x in &mut row {
                    *x = u16::from_le_bytes(take(&mut input)?);
                    // The general FP16 decoder sanitizes non-finite values to zero.
                    if *x & 0x7c00 == 0x7c00 {
                        return Err(corrupt());
                    }
                }
                let norm = row.iter().map(|&x| f16_to_f32(x).powi(2)).sum::<f32>();
                if !(0.998..=1.002).contains(&norm) {
                    return Err(corrupt());
                }
                encoded.push(row);
            }
        }
        if !input.is_empty() {
            return Err(corrupt());
        }
        Ok(Some(Self::prepare(corpus, fp, counts, encoded, debias)))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RealizedAlias {
    pub vector: Vector,
    pub captured_at_ns: u64,
    pub peak_gaze_mass: f32,
    pub entropy_nats: f32,
    pub source: JepaSourceTag,
    pub projector_fp: [u8; 8],
}
#[derive(Clone, Default, Debug)]
pub struct RealizedConceptSidecar {
    aliases: BTreeMap<PointerId, Vec<RealizedAlias>>,
}
impl RealizedConceptSidecar {
    fn add(&mut self, id: PointerId, a: RealizedAlias) -> Result<bool> {
        if !a.entropy_nats.is_finite()
            || a.entropy_nats < 0.
            || !(0.0..=1.).contains(&a.peak_gaze_mass)
        {
            return Err(invalid());
        }
        let row = self.aliases.entry(id).or_default();
        let priority = |a: &RealizedAlias, b: &RealizedAlias| {
            a.peak_gaze_mass
                .total_cmp(&b.peak_gaze_mass)
                .then(a.captured_at_ns.cmp(&b.captured_at_ns))
        };
        let duplicate = |b: &RealizedAlias| {
            b.source == a.source
                && b.projector_fp == a.projector_fp
                && dot_512(&a.vector, &b.vector) > 0.98
        };
        if row.iter().any(|b| duplicate(b) && !priority(&a, b).is_gt()) {
            return Ok(false);
        }
        row.retain(|b| !duplicate(b));
        let pos = row.partition_point(|b| !priority(&a, b).is_gt());
        if pos >= 4 {
            return Ok(false);
        }
        row.insert(pos, a);
        row.truncate(4);
        Ok(true)
    }
    pub fn save_atomic_under_root(
        &self,
        policy: &RootPolicy,
        root: &str,
        path: &str,
        index: &PointerIndex,
    ) -> Result<usize> {
        let mut data = header(REAL, index.corpus_digest());
        for (&id, row) in &self.aliases {
            if !index.get(&id).is_some_and(active) {
                continue;
            }
            data.extend(id.0);
            data.push(row.len() as u8);
            for a in row {
                data.push(a.source as u8);
                data.extend(a.projector_fp);
                data.extend(a.captured_at_ns.to_le_bytes());
                data.extend(a.peak_gaze_mass.to_le_bytes());
                data.extend(a.entropy_nats.to_le_bytes());
                data.extend(a.vector.iter().flat_map(|x| x.to_le_bytes()));
            }
        }
        save(data, policy, root, path)
    }
    pub fn load_verified_under_root(
        policy: &RootPolicy,
        root: &str,
        path: &str,
        index: &PointerIndex,
    ) -> Result<Self> {
        let (data, _) = policy.read_all_under_root(root, path)?;
        let (digest, mut input) = verify(&data, REAL)?;
        if digest != index.corpus_digest() {
            return Err(corrupt());
        }
        let mut result = Self::default();
        while !input.is_empty() {
            let id = PointerId(take(&mut input)?);
            if !index.get(&id).is_some_and(active) || result.aliases.contains_key(&id) {
                return Err(corrupt());
            }
            let n = count(&mut input)?;
            for _ in 0..n {
                let source =
                    JepaSourceTag::from_u8(take::<1>(&mut input)?[0]).ok_or_else(corrupt)?;
                let projector_fp = take(&mut input)?;
                let captured_at_ns = u64::from_le_bytes(take(&mut input)?);
                let peak_gaze_mass = f32::from_le_bytes(take(&mut input)?);
                let entropy_nats = f32::from_le_bytes(take(&mut input)?);
                let mut vector = [0.; JEPA_DIM];
                for x in &mut vector {
                    *x = f32::from_le_bytes(take(&mut input)?);
                }
                if !(0.99999..=1.00001).contains(&dot_512(&vector, &vector))
                    || !result.add(
                        id,
                        RealizedAlias {
                            source,
                            projector_fp,
                            captured_at_ns,
                            peak_gaze_mass,
                            entropy_nats,
                            vector,
                        },
                    )?
                {
                    return Err(corrupt());
                }
            }
            if result.aliases.get(&id).map(Vec::len) != Some(n) {
                return Err(corrupt());
            }
        }
        Ok(result)
    }
}

impl PointerIndex {
    pub fn set_sub_anchors(&mut self, bank: Option<SubAnchorSidecar>) {
        self.anchors = bank
            .filter(|b| b.corpus == self.corpus_digest())
            .map(Arc::new);
    }
    pub fn realized_aliases(&self, id: PointerId) -> &[RealizedAlias] {
        self.realized
            .aliases
            .get(&id)
            .filter(|_| self.get(&id).is_some_and(active))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }
    pub fn iter_realized_pointers(&self) -> impl Iterator<Item = PointerId> + '_ {
        self.realized
            .aliases
            .keys()
            .copied()
            .filter(|id| self.get(id).is_some_and(active))
    }
    /// A 512-vector is already projected into the pointer's space. For raw trained
    /// signatures use the engine, which owns the matching projector.
    pub fn attach_realized_concept(
        &mut self,
        id: PointerId,
        v: &[f32],
        captured_at_ns: u64,
        peak_gaze_mass: f32,
        entropy_nats: f32,
    ) -> Result<bool> {
        let r = self.get(&id).filter(|r| active(r)).ok_or_else(invalid)?;
        let vector = if v.len() == JEPA_DIM {
            unit(v)?
        } else {
            if r.jepa_source_tag != JepaSourceTag::WsigProjected512
                || v.iter().any(|x| !x.is_finite())
            {
                return Err(invalid());
            }
            unit(&decode_unit_f32(&project_wsig_to_jepa512(v)))?
        };
        self.realized.add(
            id,
            RealizedAlias {
                vector,
                captured_at_ns,
                peak_gaze_mass,
                entropy_nats,
                source: r.jepa_source_tag,
                projector_fp: r.projector_fp,
            },
        )
    }

    pub(crate) fn anchor_scores(
        &self,
        q: &Vector,
        tag: JepaSourceTag,
        fp: [u8; 8],
    ) -> Option<Vec<f32>> {
        let bank = self.anchors.as_ref()?;
        if bank.fp != fp
            || tag == JepaSourceTag::TextSketch512
            || bank.corpus != self.corpus_digest()
        {
            return None;
        }
        bank.scores(q).ok()
    }
}
impl<B: crate::FoveaBackend> AnamnesisEngine<B> {
    pub fn set_sub_anchors(&mut self, bank: Option<SubAnchorSidecar>) {
        self.index.set_sub_anchors(bank);
    }
    pub fn realized_aliases(&self, id: PointerId) -> &[RealizedAlias] {
        self.index.realized_aliases(id)
    }
    pub fn iter_realized_pointers(&self) -> impl Iterator<Item = PointerId> + '_ {
        self.index.iter_realized_pointers()
    }
    pub fn set_realized_concepts(&mut self, sidecar: RealizedConceptSidecar) {
        self.index.realized = sidecar;
    }
    pub fn attach_realized_concept(
        &mut self,
        id: PointerId,
        v: &[f32],
        captured_at_ns: u64,
        peak_gaze_mass: f32,
        entropy_nats: f32,
    ) -> Result<bool> {
        if !self.index.get(&id).is_some_and(active)
            || v.iter().any(|x| !x.is_finite())
            || v.iter().all(|&x| x == 0.)
        {
            return Err(invalid());
        }
        let (vector, source, projector_fp) = if v.len() == JEPA_DIM {
            match self.jepa_projector() {
                Some(p) => (unit(v)?, JepaSourceTag::GoodViewJepa512, p.fingerprint()),
                None => (
                    unit(v)?,
                    JepaSourceTag::WsigProjected512,
                    DETERMINISTIC_PROJECTOR_FP,
                ),
            }
        } else {
            if v.len() != self.model_info().n_embd as usize {
                return Err(invalid());
            }
            let (half, tag, fp) = project_signature(v, self.jepa_projector())?;
            (unit(&decode_unit_f32(&half))?, tag, fp)
        };
        self.index.realized.add(
            id,
            RealizedAlias {
                vector,
                source,
                projector_fp,
                captured_at_ns,
                peak_gaze_mass,
                entropy_nats,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maxsim_negative_scores_and_invalid_layouts() {
        let mut q = [0.; JEPA_DIM];
        q[0] = 1.;
        let anchors = [q.map(|x| -x), q.map(|x| -x)];
        assert_eq!(
            maxsim_scores(&q, &anchors, &[0.25, -0.125], &[2]).unwrap(),
            [-0.875]
        );
        assert!(maxsim_scores(&q, &anchors, &[0.; 2], &[1]).is_err());
        assert!(maxsim_scores(&q, &anchors, &[0.; 2], &[3]).is_err());
        assert!(maxsim_scores(&q, &anchors, &[0.; 2], &[0, 2]).is_err());
        assert!(maxsim_scores(&q, &anchors, &[f32::NAN, 0.], &[2]).is_err());
    }

    #[test]
    fn sub_anchors_exclude_their_own_pointer_from_csls() {
        let mut a = [0; JEPA_DIM];
        a[0] = f32_to_f16(1.);
        let mut b = [0; JEPA_DIM];
        b[1] = f32_to_f16(1.);
        let rows = build_space_entries(&[(0, a), (0, a), (0, a), (0, a), (1, b)], true);
        // Opposite centered directions, so each neighborhood mean is -1.
        assert!(rows.iter().all(|(_, e)| e.r_t_penalty.abs() < 1e-6));
    }
}
