// SPDX-License-Identifier: MIT
//! Compact checksummed `ANMP0002` pointer index (~1.35 KB/entry, strictly `<= 2.0 KB/entry`,
//! zero duplicated source prose/code/conversation text, portable logical root-relative paths,
//! lossless `Option<String>` encoding, and strict bare-filename validation for WarmDiskKv).

use crate::{EpistemicVoidSignal, TracedSaturatedHit};
use crate::error::{Error, Result};
use crate::hash::{crc32_ieee_parts, f16_to_f32, hex_encode, sha256_parts};
use crate::jepa::{
    lex_gated_hybrid_scores, JepaProjector, DETERMINISTIC_PROJECTOR_FP, LEX_GATED_ALPHA,
    LEX_GATED_TAU,
};
use crate::paginate::{ChunkPosition, PagedSearchResult, MAX_SEARCH_PAGE_SIZE};
use crate::pointer::{
    ArtifactLifecycle, BirthRole, MountMode, PointerId, PointerRecord, PointerState, SourceRef,
};
use crate::posix_io::{
    normalize_rel_path, validate_bare_filename, RootPolicy, StatHint,
};
use crate::semantic::{
    extract_key_a2, key_a2_similarity, project_wsig_to_jepa512,
    text_to_jepa512_sketch, JepaSourceTag, JEPA_DIM, KEY_A2_MAX_TERMS,
};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

#[cfg(test)]
use crate::semantic::jepa512_cosine;

pub const ANMP_MAGIC: &[u8; 8] = b"ANMP0002";
pub const ANMP_VERSION: u32 = 4;
pub const ANMP_HEADER_BYTES: usize = 64;

const CSLS_MAX_K: usize = 10;
const CSLS_MIN_DOCS: usize = 8;
const CSLS_EXACT_LIMIT: usize = 2500;
const CSLS_ANCHOR_SAMPLE: usize = 1024;

type DenseSpaceKey = (u8, [u8; 8]);

#[derive(Debug, Clone)]
pub(crate) struct DebiasedSpaceEntry {
    /// Unit-normalized document or sub-anchor vector.
    pub(crate) vec: [f32; JEPA_DIM],
    /// Local CSLS hubness penalty `0.5 * (r_T(d) - mean_r_T)`.
    pub(crate) r_t_penalty: f32,
}

#[derive(Debug, Clone)]
struct DenseDebiasCache {
    revision: u64,
    /// Sequential scan per projection space, indexed by live-record ordinal.
    spaces: HashMap<DenseSpaceKey, Vec<(usize, DebiasedSpaceEntry)>>,
}

pub(crate) fn decode_unit_f32(v16: &[u16; JEPA_DIM]) -> [f32; JEPA_DIM] {
    let mut out = [0.0f32; JEPA_DIM];
    let mut norm_sq = 0.0f64;
    for i in 0..JEPA_DIM {
        let v = f16_to_f32(v16[i]);
        out[i] = v;
        norm_sq += (v as f64) * (v as f64);
    }
    if norm_sq > 1e-12 {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for x in &mut out {
            *x *= inv;
        }
    }
    out
}

#[inline]
pub(crate) fn dot_512(a: &[f32; JEPA_DIM], b: &[f32; JEPA_DIM]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..JEPA_DIM {
        s += a[i] * b[i];
    }
    s
}

pub(crate) fn build_space_entries(
    items: &[(usize, [u16; JEPA_DIM])],
    sub: bool,
) -> Vec<(usize, DebiasedSpaceEntry)> {
    let m = items.len();
    let mut raw: Vec<[f32; JEPA_DIM]> = Vec::with_capacity(m);
    for (_, v16) in items {
        raw.push(decode_unit_f32(v16));
    }

    let debias = m >= CSLS_MIN_DOCS || (sub && m > 1);
    // 1. Document corpus mean-centering (`d_c = normalize(d - mu)`) for M >= CSLS_MIN_DOCS (8)
    //    removes shared format/anisotropy cones on multi-document corpora without introducing
    //    high-variance sample-mean distortion on tiny (< 8 doc) indexes or query vectors.
    let mut centered: Vec<[f32; JEPA_DIM]> = Vec::with_capacity(m);
    if debias {
        let mut mu = [0.0f64; JEPA_DIM];
        for v in &raw {
            for d in 0..JEPA_DIM {
                mu[d] += v[d] as f64;
            }
        }
        let inv_m = 1.0 / (m as f64);
        for m in &mut mu {
            *m *= inv_m;
        }
        for v in &raw {
            let mut c = [0.0f32; JEPA_DIM];
            let mut nsq = 0.0f64;
            for d in 0..JEPA_DIM {
                let diff = (v[d] as f64) - mu[d];
                c[d] = diff as f32;
                nsq += diff * diff;
            }
            if nsq > 1e-12 {
                let inv = (1.0 / nsq.sqrt()) as f32;
                for x in &mut c {
                    *x *= inv;
                }
                centered.push(c);
            } else {
                centered.push(*v);
            }
        }
    } else {
        centered = raw;
    }

    // 2. Local CSLS neighborhood mean `r_T(d)` for M >= 8 (`K = min(10, M / 4)`):
    //    penalizes high-density hub chunks while keeping mean penalty zero-centered.
    let mut penalties = vec![0.0f32; m];
    if debias {
        let k = (m / 4).clamp(2, CSLS_MAX_K);
        let anchor_indices: Vec<usize> = if m <= CSLS_EXACT_LIMIT {
            (0..m).collect()
        } else {
            (0..CSLS_ANCHOR_SAMPLE)
                .map(|s| (s * m) / CSLS_ANCHOR_SAMPLE)
                .collect()
        };
        let eff_k = k.min(anchor_indices.len().saturating_sub(1)).max(1);
        let mut r_t = vec![0.0f64; m];
        let mut top_buf: Vec<f32> = Vec::with_capacity(eff_k + 1);
        for i in 0..m {
            top_buf.clear();
            let vi = &centered[i];
            for &j in &anchor_indices {
                // Sub-anchors belonging to the same pointer are never neighbors.
                if items[j].0 == items[i].0 {
                    continue;
                }
                let sim = dot_512(vi, &centered[j]);
                if top_buf.len() < eff_k {
                    top_buf.push(sim);
                    if top_buf.len() == eff_k {
                        // Keep minimum at index 0 for O(K) top-K maintenance
                        let mut min_idx = 0usize;
                        for idx in 1..top_buf.len() {
                            if top_buf[idx] < top_buf[min_idx] {
                                min_idx = idx;
                            }
                        }
                        top_buf.swap(0, min_idx);
                    }
                } else if sim > top_buf[0] {
                    top_buf[0] = sim;
                    let mut min_idx = 0usize;
                    for idx in 1..top_buf.len() {
                        if top_buf[idx] < top_buf[min_idx] {
                            min_idx = idx;
                        }
                    }
                    top_buf.swap(0, min_idx);
                }
            }
            if !top_buf.is_empty() {
                let sum: f64 = top_buf.iter().map(|&v| v as f64).sum();
                r_t[i] = sum / (top_buf.len() as f64);
            }
        }
        let mean_r_t: f64 = r_t.iter().sum::<f64>() / (m as f64);
        for i in 0..m {
            penalties[i] = (0.5 * (r_t[i] - mean_r_t)) as f32;
        }
    }

    items
        .iter()
        .zip(centered)
        .zip(penalties)
        .map(|(((ordinal, _), vec), r_t_penalty)| {
            (*ordinal, DebiasedSpaceEntry { vec, r_t_penalty })
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub pointer_id: PointerId,
    pub hybrid_score: f32,
    pub semantic_score: f32,
    /// Lexical cosine for legacy searches, raw Okapi BM25 for RRF searches.
    pub key_a2_score: f32,
    /// True when the record's dense vector space (`jepa_source_tag` + `projector_fp`) matched the
    /// active query projection; false when an incompatible record fell back cleanly to Key A2.
    pub dense_space_matched: bool,
}

#[derive(Debug, Default)]
pub struct PointerIndex {
    pub(crate) anchors: Option<std::sync::Arc<crate::SubAnchorSidecar>>,
    pub(crate) live_anchors: Option<std::sync::Arc<crate::LiveAnchorBank>>,
    pub realized: crate::RealizedConceptSidecar,
    pub lineage: crate::TemporalLineage,
    records: Vec<PointerRecord>,
    by_id: HashMap<PointerId, usize>,
    pub(crate) revision: u64,
    pub(crate) lexical: Mutex<crate::bm25::Cache>,
    debias_cache: Mutex<Option<DenseDebiasCache>>,
}

impl Clone for PointerIndex {
    fn clone(&self) -> Self {
        Self {
            records: self.records.clone(),
            anchors: self.anchors.clone(),
            live_anchors: self.live_anchors.clone(),
            realized: self.realized.clone(),
            lineage: self.lineage.clone(),
            by_id: self.by_id.clone(),
            revision: self.revision,
            lexical: Mutex::new(self.lexical.lock().unwrap_or_else(|e| e.into_inner()).clone()),
            debias_cache: Mutex::new(None),
        }
    }
}

pub(crate) type Projection = ([u16; JEPA_DIM], JepaSourceTag, [u8; 8]);

pub(crate) fn project_signature(
    wsig: &[f32],
    projector: Option<&JepaProjector>,
) -> Result<Projection> {
    match projector {
        Some(jepa) => Ok((
            jepa.project_to_f16(wsig)?,
            JepaSourceTag::GoodViewJepa512,
            jepa.fingerprint(),
        )),
        None => Ok((
            project_wsig_to_jepa512(wsig),
            JepaSourceTag::WsigProjected512,
            DETERMINISTIC_PROJECTOR_FP,
        )),
    }
}

pub(crate) fn projection(
    sig: Option<&[f32]>,
    projector: Option<&JepaProjector>,
) -> Result<Option<Projection>> {
    if sig.is_some_and(|v| v.iter().any(|x| !x.is_finite())) {
        return Err(Error::InvalidArg("nonfinite query signature".into()));
    }
    sig.filter(|v| !v.is_empty())
        .map(|v| project_signature(v, projector))
        .transpose()
}

pub(crate) fn query_sketch(text: &str, projected: Option<&Projection>) -> [u16; JEPA_DIM] {
    match projected {
        Some((sketch, JepaSourceTag::TextSketch512, _)) => *sketch,
        _ => text_to_jepa512_sketch(text),
    }
}

// Preserve each ranking's order and original scores. A duplicate consumes its
// rank, so a lower-ranked hit cannot jump ahead of another list's top hit.
pub(crate) fn rank_parts<T>(
    parts: &[T],
    top_k: usize,
    mut search: impl FnMut(&T) -> Result<Vec<SearchHit>>,
) -> Result<Vec<SearchHit>> {
    match parts {
        [] => return Ok(Vec::new()),
        [one] => return search(one),
        _ if parts.len() > crate::query::MAX_PARTS => {
            return Err(Error::InvalidArg(
                "expected at most four sub-queries".into(),
            ));
        }
        _ if top_k == 0 => return Ok(Vec::new()),
        _ => {}
    }
    let rankings: Vec<_> = parts.iter().map(search).collect::<Result<_>>()?;
    let mut seen = HashSet::new();
    let mut hits = Vec::new();
    for rank in 0..rankings.iter().map(Vec::len).max().unwrap_or(0) {
        for ranking in &rankings {
            if let Some(hit) = ranking.get(rank) {
                if seen.insert(hit.pointer_id) {
                    hits.push(hit.clone());
                    if hits.len() == top_k {
                        return Ok(hits);
                    }
                }
            }
        }
    }
    Ok(hits)
}

impl PointerIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Include exact compound identifiers when the caller can resolve source spans.
    pub fn search_with_void_under_root(
        &self,
        policy: &RootPolicy,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        k: usize,
    ) -> Result<(Vec<TracedSaturatedHit>, EpistemicVoidSignal)> {
        let (mut hits, mut signal) = self.search_with_void(text, wsig, projector, k.max(1))?;
        if let Some(h) = hits.first() {
            signal = signal.verify_compounds(text, self, h.hit.pointer_id, policy, None)?;
        }
        hits.truncate(k);
        Ok((hits, signal))
    }

    pub fn records(&self) -> &[PointerRecord] {
        &self.records
    }

    pub fn records_mut(&mut self) -> &mut [PointerRecord] {
        self.revision = self.revision.wrapping_add(1);
        &mut self.records
    }

    pub fn get(&self, id: &PointerId) -> Option<&PointerRecord> {
        self.by_id.get(id).and_then(|&idx| self.records.get(idx))
    }

    pub fn get_mut(&mut self, id: &PointerId) -> Option<&mut PointerRecord> {
        self.revision = self.revision.wrapping_add(1);
        let idx = *self.by_id.get(id)?;
        self.records.get_mut(idx)
    }

    pub fn find_by_page_id(&self, page_id: &str) -> Option<&PointerRecord> {
        self.records.iter().find(|r| match &r.state {
            PointerState::HotKv { page_id: pid, .. } => pid == page_id,
            _ => false,
        })
    }

    pub fn find_by_page_id_mut(&mut self, page_id: &str) -> Option<&mut PointerRecord> {
        self.revision = self.revision.wrapping_add(1);
        self.records.iter_mut().find(|r| match &r.state {
            PointerState::HotKv { page_id: pid, .. } => pid == page_id,
            _ => false,
        })
    }

    /// Resolves a canonical hex `PointerId` string or `ptr_<16hex>` Band-1 page ID to an indexed `PointerId`.
    pub fn resolve_pointer_id(&self, pointer_id: &str) -> Option<PointerId> {
        let s = pointer_id.trim().to_ascii_lowercase();
        if s.is_empty() {
            return None;
        }
        if s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
            let mut raw = [0u8; 16];
            for (i, slot) in raw.iter_mut().enumerate() {
                let hi = hex_nibble(s.as_bytes()[2 * i])?;
                let lo = hex_nibble(s.as_bytes()[2 * i + 1])?;
                *slot = (hi << 4) | lo;
            }
            let pid = PointerId(raw);
            if self.by_id.contains_key(&pid) {
                return Some(pid);
            }
        }
        self.records
            .iter()
            .find(|r| r.pointer_id.to_page_id() == s)
            .map(|r| r.pointer_id)
    }

    /// Returns the deterministic ordered live chunk chain sharing `pointer_id`'s logical source identity,
    /// along with `pointer_id`'s 0-based index within that chain. Returns `None` if missing, stale, or tombstoned.
    fn live_chunk_chain(&self, id: &PointerId) -> Option<(Vec<PointerId>, usize)> {
        let target = self.get(id)?;
        if matches!(target.state, PointerState::Stale { .. } | PointerState::Tombstoned) {
            return None;
        }
        let ordered: Vec<PointerId> = match &target.source {
            SourceRef::LocalFile {
                root_id, rel_path, ..
            } => {
                let mut items: Vec<(u64, u64, PointerId)> = self
                    .records
                    .iter()
                    .filter(|r| !matches!(r.state, PointerState::Stale { .. } | PointerState::Tombstoned))
                    .filter_map(|r| match &r.source {
                        SourceRef::LocalFile {
                            root_id: rid,
                            rel_path: rp,
                            byte_start,
                            byte_end,
                            ..
                        } if rid == root_id && rp == rel_path => {
                            Some((*byte_start, *byte_end, r.pointer_id))
                        }
                        _ => None,
                    })
                    .collect();
                items.sort_by_key(|&(s, e, pid)| (s, e, pid));
                items.into_iter().map(|(_, _, pid)| pid).collect()
            }
            SourceRef::GitBlob {
                root_id,
                git_sha,
                rel_path,
                ..
            } => {
                let mut items: Vec<(u64, u64, PointerId)> = self
                    .records
                    .iter()
                    .filter(|r| !matches!(r.state, PointerState::Stale { .. } | PointerState::Tombstoned))
                    .filter_map(|r| match &r.source {
                        SourceRef::GitBlob {
                            root_id: rid,
                            git_sha: sha,
                            rel_path: rp,
                            byte_start,
                            byte_end,
                            ..
                        } if rid == root_id && sha == git_sha && rp == rel_path => {
                            Some((*byte_start, *byte_end, r.pointer_id))
                        }
                        _ => None,
                    })
                    .collect();
                items.sort_by_key(|&(s, e, pid)| (s, e, pid));
                items.into_iter().map(|(_, _, pid)| pid).collect()
            }
            SourceRef::StateDbTurn {
                root_id,
                db_rel_path,
                ..
            } => {
                let mut items: Vec<(u64, u32, PointerId)> = self
                    .records
                    .iter()
                    .filter(|r| !matches!(r.state, PointerState::Stale { .. } | PointerState::Tombstoned))
                    .filter_map(|r| match &r.source {
                        SourceRef::StateDbTurn {
                            root_id: rid,
                            db_rel_path: dbp,
                            turn_id,
                            lead_in_k,
                            ..
                        } if rid == root_id && dbp == db_rel_path => {
                            Some((*turn_id, *lead_in_k, r.pointer_id))
                        }
                        _ => None,
                    })
                    .collect();
                items.sort_by_key(|&(t, k, pid)| (t, k, pid));
                items.into_iter().map(|(_, _, pid)| pid).collect()
            }
            SourceRef::EphemeralArtifact { .. } => vec![*id],
        };
        let pos = ordered.iter().position(|pid| pid == id)?;
        Some((ordered, pos))
    }

    /// Returns deterministic chunk-chain coordinates for a live pointer (`0`-indexed `chunk_index`).
    pub fn chunk_position(&self, pointer_id: &str) -> Option<ChunkPosition> {
        let pid = self.resolve_pointer_id(pointer_id)?;
        self.chunk_position_by_id(&pid)
    }

    /// Convenience typed variant of `chunk_position`.
    pub fn chunk_position_by_id(&self, id: &PointerId) -> Option<ChunkPosition> {
        let (chain, pos) = self.live_chunk_chain(id)?;
        let total = chain.len();
        Some(ChunkPosition {
            chunk_index: pos,
            total_chunks: total,
            has_prev: pos > 0,
            has_next: pos.saturating_add(1) < total,
        })
    }

    /// Safely steps `delta` chunks (`+1` / `-1` etc.) along the live logical source chain using
    /// checked arithmetic. Returns `None` on missing/stale/tombstoned pointers, `delta == 0`, or boundaries.
    pub fn adjacent_chunk(&self, pointer_id: &str, delta: isize) -> Option<String> {
        let pid = self.resolve_pointer_id(pointer_id)?;
        self.adjacent_chunk_by_id(&pid, delta).map(|id| id.to_hex())
    }

    /// Convenience typed variant of `adjacent_chunk`.
    pub fn adjacent_chunk_by_id(&self, id: &PointerId, delta: isize) -> Option<PointerId> {
        if delta == 0 {
            return None;
        }
        let (chain, pos) = self.live_chunk_chain(id)?;
        let target = pos.checked_add_signed(delta)?;
        chain.get(target).copied()
    }

    pub fn insert(&mut self, mut record: PointerRecord) -> Result<PointerId> {
        if record.source.expected_sha256() != record.source_sha256 {
            return Err(Error::IntegrityMismatch {
                context: "PointerRecord source_sha256 vs SourceRef::expected_sha256".into(),
                expected: hex_encode(&record.source.expected_sha256()),
                observed: hex_encode(&record.source_sha256),
            });
        }
        if let PointerState::WarmDiskKv {
            ref ckvp_filename, ..
        } = record.state
        {
            let _ = validate_bare_filename(ckvp_filename)?;
        }
        if record.key_a2.len() > KEY_A2_MAX_TERMS {
            record.key_a2.truncate(KEY_A2_MAX_TERMS);
        }
        let id = record.pointer_id;
        if let Some(&idx) = self.by_id.get(&id) {
            if let Some(slot) = self.records.get_mut(idx) {
                *slot = record;
            }
        } else {
            let idx = self.records.len();
            self.records.push(record);
            self.by_id.insert(id, idx);
        }
        self.revision = self.revision.wrapping_add(1);
        Ok(id)
    }

    /// Removes all `Tombstoned` records and rebuilds the lookup map. Returns count removed.
    pub fn compact_tombstones(&mut self) -> usize {
        let before = self.records.len();
        self.records
            .retain(|r| !matches!(r.state, PointerState::Tombstoned));
        self.rebuild_map();
        self.revision = self.revision.wrapping_add(1);
        before.saturating_sub(self.records.len())
    }

    fn rebuild_map(&mut self) {
        self.by_id.clear();
        for (idx, rec) in self.records.iter().enumerate() {
            self.by_id.insert(rec.pointer_id, idx);
        }
    }

    fn build_debias_cache(&self, live: &[&PointerRecord]) -> DenseDebiasCache {
        let mut grouped: HashMap<DenseSpaceKey, Vec<(usize, [u16; JEPA_DIM])>> = HashMap::new();
        for (ordinal, rec) in live.iter().enumerate() {
            let key: DenseSpaceKey = (rec.jepa_source_tag as u8, rec.projector_fp);
            grouped
                .entry(key)
                .or_default()
                .push((ordinal, rec.jepa_512));
        }
        let mut spaces = HashMap::with_capacity(grouped.len());
        for (key, items) in grouped {
            let entries = if key.0 == JepaSourceTag::TextSketch512 as u8 {
                items.iter().map(|(ordinal, bits)| (*ordinal, DebiasedSpaceEntry {
                    vec: decode_unit_f32(bits), r_t_penalty: 0.,
                })).collect()
            } else {
                build_space_entries(&items, false)
            };
            spaces.insert(key, entries);
        }
        DenseDebiasCache {
            revision: self.revision,
            spaces,
        }
    }

    pub(crate) fn compute_debiased_dense_scores(
        &self,
        live: &[&PointerRecord],
        query_projector: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        query_jepa_text: &[u16; JEPA_DIM],
    ) -> (Vec<f32>, Vec<bool>, Vec<bool>) {
        let q_text_u = decode_unit_f32(query_jepa_text);
        let q_proj_u = query_projector.map(|(qv, qtag, qfp)| (decode_unit_f32(qv), qtag, qfp));

        let bank = q_proj_u
            .as_ref()
            .and_then(|(q, t, f)| self.anchor_scores(q, *t, *f));
        let (mut dense_scores, mut space_matched) = if let Some(scores) = bank {
            (scores, vec![true; live.len()])
        } else {
            self.ingest_scores(live, &q_text_u, q_proj_u.as_ref())
        };
        let mut aliases = vec![false; live.len()];
        for (i, r) in live.iter().enumerate() {
            for a in self.realized_aliases(r.pointer_id) {
                let q = if a.source == JepaSourceTag::TextSketch512 {
                    &q_text_u
                } else if let Some((q, _, _)) = q_proj_u
                    .as_ref()
                    .filter(|(_, t, f)| *t == a.source && *f == a.projector_fp)
                {
                    q
                } else {
                    continue;
                };
                let score = dot_512(q, &a.vector);
                if !space_matched[i] || score > dense_scores[i] {
                    dense_scores[i] = score;
                    aliases[i] = true;
                    space_matched[i] = true;
                }
            }
        }
        (dense_scores, space_matched, aliases)
    }

    fn ingest_scores(
        &self,
        live: &[&PointerRecord],
        q_text_u: &[f32; JEPA_DIM],
        q_proj_u: Option<&([f32; JEPA_DIM], JepaSourceTag, [u8; 8])>,
    ) -> (Vec<f32>, Vec<bool>) {
        let mut guard = match self.debias_cache.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let needs_rebuild = match guard.as_ref() {
            Some(c) => c.revision != self.revision,
            None => true,
        };
        if needs_rebuild {
            *guard = Some(self.build_debias_cache(live));
        }

        let mut dense_scores = vec![0.; live.len()];
        let mut space_matched = vec![false; live.len()];
        if let Some(cache) = guard.as_ref() {
            for (&(tag, fp), entries) in &cache.spaces {
                let query = if tag == JepaSourceTag::TextSketch512 as u8 {
                    q_text_u
                } else if let Some((q, _, _)) =
                    q_proj_u.filter(|(_, t, f)| *t as u8 == tag && *f == fp)
                {
                    q
                } else {
                    continue;
                };
                for (i, e) in entries {
                    dense_scores[*i] = dot_512(query, &e.vec) - e.r_t_penalty;
                    space_matched[*i] = true;
                }
            }
        }
        (dense_scores, space_matched)
    }

    /// Search up to four (text, optional raw W_sig) pairs independently and
    /// interleave their hits by rank. An empty list returns no hits.
    pub fn search_decomposed(
        &self,
        sub_queries: &[(&str, Option<&[f32]>)],
        projector: Option<&JepaProjector>,
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        rank_parts(sub_queries, top_k, |&(text, wsig)| {
            let projected = wsig
                .filter(|v| !v.is_empty())
                .map(|v| project_signature(v, projector))
                .transpose()?;
            Ok(self.search_projected(text, projected.as_ref(), projector.is_some(), top_k))
        })
    }

    pub(crate) fn search_projected(
        &self,
        text: &str,
        projected: Option<&Projection>,
        use_lex_gated: bool,
        top_k: usize,
    ) -> Vec<SearchHit> {
        self.projected_detailed(text, projected, use_lex_gated, top_k)
            .into_iter()
            .map(|h| h.hit)
            .collect()
    }

    pub(crate) fn projected_detailed(
        &self,
        text: &str,
        projected: Option<&Projection>,
        use_lex_gated: bool,
        top_k: usize,
    ) -> Vec<crate::DenseHit> {
        let sketch = query_sketch(text, projected);
        let key = extract_key_a2(text);
        let query = projected.map(|(vec, tag, fp)| (vec, *tag, *fp));
        let weights = (!use_lex_gated).then_some((0.35, 0.65));
        self.hybrid_detailed(query, &sketch, &key, weights, top_k)
    }

    /// Hybrid (`W_sig/JEPA + Key A2`) retrieval across all live (non-stale, non-tombstoned) pointers
    /// using cached doc-centered CSLS dense debiasing.
    /// Compares dense embeddings ONLY when `(jepa_source_tag, projector_fp)` match the active query
    /// space; incompatible records cleanly fall back to lexical Key A2 scoring (`semantic_score = 0.0`).
    pub fn search_hybrid(
        &self,
        query_projector: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        query_jepa_text: &[u16; JEPA_DIM],
        query_key_a2: &[(u64, u16)],
        w_sem: f32,
        w_lex: f32,
        top_k: usize,
    ) -> Vec<SearchHit> {
        self.hybrid_detailed(
            query_projector,
            query_jepa_text,
            query_key_a2,
            Some((w_sem, w_lex)),
            top_k,
        )
        .into_iter()
        .map(|h| h.hit)
        .collect()
    }

    /// Hubness-debiased (`doc mean-centering + local CSLS`) + Absolute-Confidence Lexical-Gated
    /// (`top1_lex >= 0.18`) hybrid retrieval across all live (non-stale, non-tombstoned) pointers.
    /// Only compares dense vectors for records whose `(jepa_source_tag, projector_fp)` match the
    /// active query space; incompatible records cleanly fall back to lexical Key A2.
    pub fn search_lex_gated(
        &self,
        query_projector: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        query_jepa_text: &[u16; JEPA_DIM],
        query_key_a2: &[(u64, u16)],
        top_k: usize,
    ) -> Vec<SearchHit> {
        self.hybrid_detailed(query_projector, query_jepa_text, query_key_a2, None, top_k)
            .into_iter()
            .map(|h| h.hit)
            .collect()
    }

    pub(crate) fn key_scores(live: &[&PointerRecord], query: &[(u64, u16)]) -> Vec<f32> {
        let mut df: HashMap<u64, usize> = HashMap::new();
        for rec in live {
            for &(h, _) in &rec.key_a2 {
                *df.entry(h).or_insert(0) += 1;
            }
        }
        let n_docs = live.len();
        live.iter()
            .map(|rec| key_a2_similarity(query, &rec.key_a2, &df, n_docs))
            .collect()
    }

    fn hybrid_detailed(
        &self,
        query_projector: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        query_jepa_text: &[u16; JEPA_DIM],
        query_key_a2: &[(u64, u16)],
        weights: Option<(f32, f32)>,
        top_k: usize,
    ) -> Vec<crate::DenseHit> {
        let live: Vec<&PointerRecord> = self
            .records
            .iter()
            .filter(|r| {
                !matches!(
                    r.state,
                    PointerState::Stale { .. } | PointerState::Tombstoned
                )
            })
            .collect();
        if live.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let lex_scores = Self::key_scores(&live, query_key_a2);
        let (dense_scores, space_matched, aliases) =
            self.compute_debiased_dense_scores(&live, query_projector, query_jepa_text);

        let fused = if let Some((w_sem, w_lex)) = weights {
            lex_scores
                .iter()
                .enumerate()
                .map(|(i, &lex)| {
                    if space_matched[i] {
                        w_sem * dense_scores[i] + w_lex * lex
                    } else {
                        w_lex * lex
                    }
                })
                .collect()
        } else if live.len() == 1 && !space_matched[0] {
            vec![lex_scores[0]]
        } else {
            lex_gated_hybrid_scores(&dense_scores, &lex_scores, LEX_GATED_TAU, LEX_GATED_ALPHA)
                .unwrap_or_else(|_| lex_scores.clone())
        };

        let mut hits: Vec<crate::DenseHit> = live
            .iter()
            .enumerate()
            .map(|(i, rec)| crate::DenseHit {
                matched_realized_alias: aliases[i],
                hit: SearchHit {
                    pointer_id: rec.pointer_id,
                    hybrid_score: fused[i],
                    semantic_score: dense_scores[i],
                    key_a2_score: lex_scores[i],
                    dense_space_matched: space_matched[i],
                },
            })
            .collect();

        hits.sort_by(|a, b| {
            b.hit
                .hybrid_score
                .total_cmp(&a.hit.hybrid_score)
                .then_with(|| a.hit.pointer_id.cmp(&b.hit.pointer_id))
        });
        hits.truncate(top_k);
        hits
    }

    /// 1-indexed paginated search across all live (non-stale, non-tombstoned) pointers with
    /// deterministic total ordering, zero duplicate hits across pages, and panic-free bounds checks.
    pub fn search_paged(
        &self,
        query_projector: Option<(&[u16; JEPA_DIM], JepaSourceTag, [u8; 8])>,
        query_jepa_text: &[u16; JEPA_DIM],
        query_key_a2: &[(u64, u16)],
        use_lex_gated: bool,
        page: usize,
        page_size: usize,
    ) -> Result<PagedSearchResult> {
        if page == 0 {
            return Err(Error::InvalidArg("search_paged page must be >= 1".into()));
        }
        if page_size == 0 || page_size > MAX_SEARCH_PAGE_SIZE {
            return Err(Error::InvalidArg(format!(
                "search_paged page_size must be in 1..={MAX_SEARCH_PAGE_SIZE}, got {page_size}"
            )));
        }
        let all_hits = if use_lex_gated {
            self.search_lex_gated(query_projector, query_jepa_text, query_key_a2, usize::MAX)
        } else {
            self.search_hybrid(
                query_projector,
                query_jepa_text,
                query_key_a2,
                0.35,
                0.65,
                usize::MAX,
            )
        };
        let total_hits = all_hits.len();
        let total_pages = if total_hits == 0 {
            0
        } else {
            total_hits.div_ceil(page_size)
        };
        let start_opt = page.saturating_sub(1).checked_mul(page_size);
        let hits = match start_opt {
            Some(start) if start < total_hits => {
                let end = start.saturating_add(page_size).min(total_hits);
                all_hits
                    .get(start..end)
                    .map(|s| s.to_vec())
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let has_more = page < total_pages;
        Ok(PagedSearchResult {
            hits,
            page,
            page_size,
            total_hits,
            total_pages,
            has_more,
        })
    }

    /// Serializes the entire index into compact checksummed `ANMP0002` binary bytes
    /// (CRC-32 and SHA-256 authenticate both header prefix `0..28` and payload `64..`).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let rec_count = u32::try_from(self.records.len())
            .map_err(|_| Error::ArithmeticOverflow("record_count"))?;
        let mut payload = Vec::with_capacity(self.records.len().saturating_mul(1536));
        for rec in &self.records {
            let rec_bytes = encode_record(rec)?;
            let rlen = u32::try_from(rec_bytes.len())
                .map_err(|_| Error::ArithmeticOverflow("record byte len"))?;
            payload.extend_from_slice(&rlen.to_le_bytes());
            payload.extend_from_slice(&rec_bytes);
        }

        let payload_len = payload.len() as u64;
        let mut header_prefix = Vec::with_capacity(28);
        header_prefix.extend_from_slice(ANMP_MAGIC);
        header_prefix.extend_from_slice(&ANMP_VERSION.to_le_bytes());
        header_prefix.extend_from_slice(&0u32.to_le_bytes()); // flags (must be 0)
        header_prefix.extend_from_slice(&rec_count.to_le_bytes());
        header_prefix.extend_from_slice(&payload_len.to_le_bytes());

        let payload_crc = crc32_ieee_parts(&[&header_prefix, &payload]);
        let payload_sha = sha256_parts(&[&header_prefix, &payload]);

        let total_cap = ANMP_HEADER_BYTES
            .checked_add(payload.len())
            .ok_or(Error::ArithmeticOverflow("anmp total size"))?;
        let mut out = Vec::with_capacity(total_cap);
        out.extend_from_slice(&header_prefix);
        out.extend_from_slice(&payload_crc.to_le_bytes());
        out.extend_from_slice(&payload_sha);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Deserializes and cryptographically verifies an `ANMP0002` binary buffer
    /// (rejecting non-zero unknown header flags and verifying header+payload CRC-32 & SHA-256).
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < ANMP_HEADER_BYTES {
            return Err(Error::CorruptFormat(format!(
                "ANMP0002 buffer too short: {} < {ANMP_HEADER_BYTES}",
                data.len()
            )));
        }
        if data.get(0..8) != Some(ANMP_MAGIC.as_slice()) {
            return Err(Error::CorruptFormat("invalid ANMP0002 magic".into()));
        }
        let version = read_u32_le(data, 8)?;
        if version != ANMP_VERSION {
            return Err(Error::CorruptFormat(format!(
                "unsupported ANMP version {version}"
            )));
        }
        let flags = read_u32_le(data, 12)?;
        if flags != 0 {
            return Err(Error::CorruptFormat(format!(
                "unsupported ANMP0002 header flags 0x{flags:08x}"
            )));
        }
        let rec_count = read_u32_le(data, 16)? as usize;
        let payload_len = read_u64_le(data, 20)?;
        let expected_crc = read_u32_le(data, 28)?;
        let sha_slice = data
            .get(32..64)
            .ok_or_else(|| Error::CorruptFormat("ANMP0002 truncated header sha".into()))?;
        let mut expected_sha = [0u8; 32];
        expected_sha.copy_from_slice(sha_slice);

        let header_prefix = data
            .get(0..28)
            .ok_or_else(|| Error::CorruptFormat("ANMP0002 missing header prefix".into()))?;
        let payload = data
            .get(ANMP_HEADER_BYTES..)
            .ok_or_else(|| Error::CorruptFormat("ANMP0002 missing payload".into()))?;
        if (payload.len() as u64) != payload_len {
            return Err(Error::CorruptFormat(format!(
                "ANMP0002 payload_len mismatch: header={payload_len} actual={}",
                payload.len()
            )));
        }
        let actual_crc = crc32_ieee_parts(&[header_prefix, payload]);
        if actual_crc != expected_crc {
            return Err(Error::IntegrityMismatch {
                context: "ANMP0002 CRC32".into(),
                expected: format!("{expected_crc:08x}"),
                observed: format!("{actual_crc:08x}"),
            });
        }
        let actual_sha = sha256_parts(&[header_prefix, payload]);
        if actual_sha != expected_sha {
            return Err(Error::IntegrityMismatch {
                context: "ANMP0002 SHA-256".into(),
                expected: hex_encode(&expected_sha),
                observed: hex_encode(&actual_sha),
            });
        }

        let mut cur = Cursor::new(payload);
        let mut index = Self::new();
        for _ in 0..rec_count {
            let rlen = cur.read_u32()? as usize;
            let rec_slice = cur.read_slice(rlen)?;
            let rec = decode_record(rec_slice)?;
            index.insert(rec)?;
        }
        if cur.remaining() != 0 {
            return Err(Error::CorruptFormat(format!(
                "trailing {} bytes in ANMP0002 payload",
                cur.remaining()
            )));
        }
        Ok(index)
    }

    pub fn save_atomic_under_root(
        &self,
        policy: &RootPolicy,
        root_id: &str,
        rel_path: &str,
    ) -> Result<usize> {
        let bytes = self.to_bytes()?;
        policy.atomic_write_under_root(root_id, rel_path, &bytes)?;
        Ok(bytes.len())
    }

    pub fn load_verified_under_root(
        policy: &RootPolicy,
        root_id: &str,
        rel_path: &str,
    ) -> Result<Self> {
        let (bytes, _hint) = policy.read_all_under_root(root_id, rel_path)?;
        Self::from_bytes(&bytes)
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::ArithmeticOverflow("read_u32"))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| Error::CorruptFormat("unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let end = off.checked_add(8).ok_or(Error::ArithmeticOverflow("read_u64"))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| Error::CorruptFormat("unexpected EOF reading u64".into()))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(Error::ArithmeticOverflow("cursor advance"))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| Error::CorruptFormat("unexpected EOF in ANMP0002 record".into()))?;
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_slice(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let s = self.read_slice(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let s = self.read_slice(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let s = self.read_slice(8)?;
        Ok(i64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let s = self.read_slice(4)?;
        let v = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        if !v.is_finite() {
            return Err(Error::CorruptFormat("non-finite f32 in ANMP0002".into()));
        }
        Ok(v)
    }

    fn read_bytes32(&mut self) -> Result<[u8; 32]> {
        let s = self.read_slice(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(s);
        Ok(out)
    }

    fn read_str(&mut self) -> Result<String> {
        let len = self.read_u16()? as usize;
        let s = self.read_slice(len)?;
        String::from_utf8(s.to_vec())
            .map_err(|_| Error::CorruptFormat("invalid UTF-8 string in ANMP0002".into()))
    }

    /// Lossless tagged `Option<String>`: `0 = None`, `1 = Some(str)` (preserves `Some("")` vs `None`!).
    fn read_opt_str(&mut self) -> Result<Option<String>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_str()?)),
            tag => Err(Error::CorruptFormat(format!(
                "invalid Option<String> tag {tag}"
            ))),
        }
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u16::try_from(s.len()).map_err(|_| Error::InvalidArg("string > 65535 bytes".into()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn push_opt_str(out: &mut Vec<u8>, opt: &Option<String>) -> Result<()> {
    match opt {
        None => {
            out.push(0);
            Ok(())
        }
        Some(s) => {
            out.push(1);
            push_str(out, s)
        }
    }
}

fn encode_record(rec: &PointerRecord) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(1536);
    out.extend_from_slice(&rec.pointer_id.0);
    out.push(rec.birth_role as u8);
    out.extend_from_slice(&rec.source_sha256);

    match rec.stat_hint {
        Some(h) => {
            out.push(1);
            out.extend_from_slice(&h.dev.to_le_bytes());
            out.extend_from_slice(&h.ino.to_le_bytes());
            out.extend_from_slice(&h.size.to_le_bytes());
            out.extend_from_slice(&h.mtime_ns.to_le_bytes());
        }
        None => out.push(0),
    }

    out.extend_from_slice(&rec.created_at_ns.to_le_bytes());
    out.extend_from_slice(&rec.created_step.to_le_bytes());
    out.extend_from_slice(&rec.last_access_step.to_le_bytes());
    out.extend_from_slice(&rec.access_count.to_le_bytes());
    let gaze = if rec.peak_gaze_mass.is_finite() {
        rec.peak_gaze_mass
    } else {
        0.0
    };
    out.extend_from_slice(&gaze.to_le_bytes());

    match &rec.source {
        SourceRef::LocalFile {
            root_id,
            rel_path,
            byte_start,
            byte_end,
            whole_file,
            ..
        } => {
            out.push(if *whole_file { 4 } else { 0 });
            push_str(&mut out, root_id)?;
            push_str(&mut out, rel_path)?;
            out.extend_from_slice(&byte_start.to_le_bytes());
            out.extend_from_slice(&byte_end.to_le_bytes());
        }
        SourceRef::GitBlob {
            root_id,
            git_sha,
            rel_path,
            byte_start,
            byte_end,
            ..
        } => {
            out.push(1);
            push_str(&mut out, root_id)?;
            push_str(&mut out, git_sha)?;
            push_str(&mut out, rel_path)?;
            out.extend_from_slice(&byte_start.to_le_bytes());
            out.extend_from_slice(&byte_end.to_le_bytes());
        }
        SourceRef::StateDbTurn {
            root_id,
            db_rel_path,
            turn_id,
            lead_in_k,
            ..
        } => {
            out.push(2);
            push_str(&mut out, root_id)?;
            push_str(&mut out, db_rel_path)?;
            out.extend_from_slice(&turn_id.to_le_bytes());
            out.extend_from_slice(&lead_in_k.to_le_bytes());
        }
        SourceRef::EphemeralArtifact {
            root_id,
            rel_path,
            origin_uri,
            captured_at_ns,
            lifecycle,
            ..
        } => {
            out.push(3);
            push_str(&mut out, root_id)?;
            push_str(&mut out, rel_path)?;
            push_opt_str(&mut out, origin_uri)?;
            out.extend_from_slice(&captured_at_ns.to_le_bytes());
            out.push(*lifecycle as u8);
        }
    }

    match &rec.state {
        PointerState::HotKv {
            page_id,
            mode,
            rope_delta,
            n_tokens,
        } => {
            out.push(0);
            push_str(&mut out, page_id)?;
            out.push(*mode as u8);
            out.extend_from_slice(&rope_delta.to_le_bytes());
            out.extend_from_slice(&n_tokens.to_le_bytes());
        }
        PointerState::WarmDiskKv {
            ckvp_filename,
            ckvp_sha256,
            n_tokens,
        } => {
            let bare = validate_bare_filename(ckvp_filename)?;
            out.push(1);
            push_str(&mut out, bare)?;
            out.extend_from_slice(ckvp_sha256);
            out.extend_from_slice(&n_tokens.to_le_bytes());
        }
        PointerState::ColdDormant => out.push(2),
        PointerState::Stale {
            old_sha256,
            observed_sha256,
        } => {
            out.push(3);
            out.extend_from_slice(old_sha256);
            out.extend_from_slice(observed_sha256);
        }
        PointerState::Tombstoned => out.push(4),
    }

    out.push(rec.jepa_source_tag as u8);
    out.extend_from_slice(&rec.projector_fp);
    for &h in &rec.jepa_512 {
        out.extend_from_slice(&h.to_le_bytes());
    }
    let ka2_len = rec.key_a2.len().min(KEY_A2_MAX_TERMS);
    out.push(ka2_len as u8);
    for &(hash, tf) in rec.key_a2.iter().take(ka2_len) {
        out.extend_from_slice(&hash.to_le_bytes());
        out.extend_from_slice(&tf.to_le_bytes());
    }
    Ok(out)
}

fn decode_record(buf: &[u8]) -> Result<PointerRecord> {
    let mut cur = Cursor::new(buf);
    let pid_slice = cur.read_slice(16)?;
    let mut pid = [0u8; 16];
    pid.copy_from_slice(pid_slice);
    let pointer_id = PointerId(pid);

    let birth_role = BirthRole::from_u8(cur.read_u8()?)
        .ok_or_else(|| Error::CorruptFormat("invalid BirthRole".into()))?;
    let source_sha256 = cur.read_bytes32()?;

    let has_stat = cur.read_u8()?;
    let stat_hint = match has_stat {
        0 => None,
        1 => Some(StatHint {
            dev: cur.read_u64()?,
            ino: cur.read_u64()?,
            size: cur.read_u64()?,
            mtime_ns: cur.read_i64()?,
        }),
        _ => return Err(Error::CorruptFormat("invalid stat_hint flag".into())),
    };

    let created_at_ns = cur.read_u64()?;
    let created_step = cur.read_u64()?;
    let last_access_step = cur.read_u64()?;
    let access_count = cur.read_u32()?;
    let peak_gaze_mass = cur.read_f32()?;

    let src_tag = cur.read_u8()?;
    let source = match src_tag {
        0 | 4 => {
            let root_id = cur.read_str()?;
            let rel_path = normalize_rel_path(&cur.read_str()?)?;
            let byte_start = cur.read_u64()?;
            let byte_end = cur.read_u64()?;
            if src_tag == 4 && byte_start != 0 {
                return Err(Error::CorruptFormat("whole-file range starts after zero".into()));
            }
            SourceRef::LocalFile {
                root_id,
                rel_path,
                byte_start,
                byte_end,
                whole_file: src_tag == 4,
                expected_sha256: source_sha256,
            }
        }
        1 => {
            let root_id = cur.read_str()?;
            let git_sha = cur.read_str()?;
            let rel_path = cur.read_str()?;
            SourceRef::GitBlob {
                root_id,
                git_sha,
                rel_path,
                byte_start: cur.read_u64()?,
                byte_end: cur.read_u64()?,
                expected_sha256: source_sha256,
            }
        }
        2 => {
            let root_id = cur.read_str()?;
            let db_rel_path = normalize_rel_path(&cur.read_str()?)?;
            SourceRef::StateDbTurn {
                root_id,
                db_rel_path,
                turn_id: cur.read_u64()?,
                lead_in_k: cur.read_u32()?,
                expected_sha256: source_sha256,
            }
        }
        3 => {
            let root_id = cur.read_str()?;
            let rel_raw = cur.read_str()?;
            let origin_uri = cur.read_opt_str()?;
            let captured_at_ns = cur.read_u64()?;
            let lifecycle = ArtifactLifecycle::from_u8(cur.read_u8()?)
                .ok_or_else(|| Error::CorruptFormat("invalid ArtifactLifecycle".into()))?;
            let rel_path = match lifecycle {
                ArtifactLifecycle::Ephemeral => normalize_rel_path(&rel_raw)?,
                ArtifactLifecycle::PinnedClipping => validate_bare_filename(&rel_raw)?.to_string(),
            };
            SourceRef::EphemeralArtifact {
                root_id,
                rel_path,
                origin_uri,
                captured_at_ns,
                lifecycle,
                expected_sha256: source_sha256,
            }
        }
        _ => return Err(Error::CorruptFormat(format!("invalid SourceRef tag {src_tag}"))),
    };

    let st_tag = cur.read_u8()?;
    let state = match st_tag {
        0 => PointerState::HotKv {
            page_id: cur.read_str()?,
            mode: MountMode::from_u8(cur.read_u8()?)
                .ok_or_else(|| Error::CorruptFormat("invalid MountMode".into()))?,
            rope_delta: cur.read_i32()?,
            n_tokens: cur.read_u32()?,
        },
        1 => {
            let raw_name = cur.read_str()?;
            let ckvp_filename = validate_bare_filename(&raw_name)
                .map_err(|_| Error::CorruptFormat(format!("non-bare WarmDiskKv filename rejected: {raw_name}")))?
                .to_string();
            PointerState::WarmDiskKv {
                ckvp_filename,
                ckvp_sha256: cur.read_bytes32()?,
                n_tokens: cur.read_u32()?,
            }
        }
        2 => PointerState::ColdDormant,
        3 => PointerState::Stale {
            old_sha256: cur.read_bytes32()?,
            observed_sha256: cur.read_bytes32()?,
        },
        4 => PointerState::Tombstoned,
        _ => return Err(Error::CorruptFormat(format!("invalid PointerState tag {st_tag}"))),
    };

    let jepa_source_tag = JepaSourceTag::from_u8(cur.read_u8()?)
        .ok_or_else(|| Error::CorruptFormat("invalid JepaSourceTag".into()))?;
    let fp_slice = cur.read_slice(8)?;
    let mut projector_fp = [0u8; 8];
    projector_fp.copy_from_slice(fp_slice);
    let mut jepa_512 = [0u16; JEPA_DIM];
    for slot in &mut jepa_512 {
        *slot = cur.read_u16()?;
    }
    let ka2_len = cur.read_u8()? as usize;
    if ka2_len > KEY_A2_MAX_TERMS {
        return Err(Error::CorruptFormat(format!(
            "key_a2 length {ka2_len} > {KEY_A2_MAX_TERMS}"
        )));
    }
    let mut key_a2 = Vec::with_capacity(ka2_len);
    for _ in 0..ka2_len {
        let h = cur.read_u64()?;
        let tf = cur.read_u16()?;
        key_a2.push((h, tf));
    }
    if cur.remaining() != 0 {
        return Err(Error::CorruptFormat("trailing bytes inside PointerRecord".into()));
    }

    Ok(PointerRecord {
        pointer_id,
        source,
        birth_role,
        source_sha256,
        stat_hint,
        created_at_ns,
        created_step,
        last_access_step,
        access_count,
        peak_gaze_mass,
        jepa_source_tag,
        projector_fp,
        jepa_512,
        key_a2,
        state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::sha256_bytes;
    use crate::jepa::DETERMINISTIC_PROJECTOR_FP;
    use crate::posix_io::ROOT_EPHEMERAL;

    #[test]
    fn test_option_origin_uri_some_empty_vs_none_and_warm_bare_filename() {
        let sha = sha256_bytes(b"hello");
        let s_none = SourceRef::EphemeralArtifact {
            root_id: ROOT_EPHEMERAL.into(),
            rel_path: "a.txt".into(),
            origin_uri: None,
            captured_at_ns: 10,
            lifecycle: ArtifactLifecycle::Ephemeral,
            expected_sha256: sha,
        };
        let s_empty = SourceRef::EphemeralArtifact {
            root_id: ROOT_EPHEMERAL.into(),
            rel_path: "b.txt".into(),
            origin_uri: Some(String::new()),
            captured_at_ns: 10,
            lifecycle: ArtifactLifecycle::Ephemeral,
            expected_sha256: sha,
        };
        let mut idx = PointerIndex::new();
        for src in [s_none, s_empty] {
            let pid = PointerId::derive(&src, BirthRole::External);
            idx.insert(PointerRecord {
                pointer_id: pid,
                source: src,
                birth_role: BirthRole::External,
                source_sha256: sha,
                stat_hint: None,
                created_at_ns: 10,
                created_step: 1,
                last_access_step: 1,
                access_count: 1,
                peak_gaze_mass: 0.0,
                jepa_source_tag: JepaSourceTag::TextSketch512,
                projector_fp: DETERMINISTIC_PROJECTOR_FP,
                jepa_512: [0u16; JEPA_DIM],
                key_a2: Vec::new(),
                state: PointerState::ColdDormant,
            })
            .unwrap();
        }
        assert_eq!(idx.len(), 2);
        let raw = idx.to_bytes().unwrap();
        let reloaded = PointerIndex::from_bytes(&raw).unwrap();
        assert_eq!(reloaded.records(), idx.records());
        assert_eq!(reloaded.to_bytes().unwrap(), raw);

        // Non-zero unknown header flags MUST be rejected!
        let mut bad_flags = raw.clone();
        bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            PointerIndex::from_bytes(&bad_flags),
            Err(Error::CorruptFormat(_))
        ));

        // Non-bare WarmDiskKv filename rejected on insert!
        let bad_src = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "x.txt".into(),
            byte_start: 0,
            byte_end: 5,
            whole_file: false,
            expected_sha256: sha,
        };
        let bad_rec = PointerRecord {
            pointer_id: PointerId::derive(&bad_src, BirthRole::External),
            source: bad_src,
            birth_role: BirthRole::External,
            source_sha256: sha,
            stat_hint: None,
            created_at_ns: 1,
            created_step: 1,
            last_access_step: 1,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::TextSketch512,
            projector_fp: DETERMINISTIC_PROJECTOR_FP,
            jepa_512: [0u16; JEPA_DIM],
            key_a2: Vec::new(),
            state: PointerState::WarmDiskKv {
                ckvp_filename: "../escape.ckvp".into(),
                ckvp_sha256: sha,
                n_tokens: 4,
            },
        };
        assert!(idx.insert(bad_rec).is_err());
    }

    #[test]
    fn test_anmp_header_auth_and_incompatible_projector_fallback() {
        use crate::semantic::{extract_key_a2, text_to_jepa512_sketch};

        let sha_a = sha256_bytes(b"doc_a");
        let sha_b = sha256_bytes(b"doc_b");
        let src_a = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "a.txt".into(),
            byte_start: 0,
            byte_end: 5,
            whole_file: false,
            expected_sha256: sha_a,
        };
        let src_b = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "b.txt".into(),
            byte_start: 0,
            byte_end: 5,
            whole_file: false,
            expected_sha256: sha_b,
        };
        let fp_a = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let fp_b = [0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x01];
        let vec_one = text_to_jepa512_sketch("quantum entanglement coherence");

        let mut idx = PointerIndex::new();
        let pid_a = PointerId::derive(&src_a, BirthRole::External);
        let pid_b = PointerId::derive(&src_b, BirthRole::External);
        idx.insert(PointerRecord {
            pointer_id: pid_a,
            source: src_a,
            birth_role: BirthRole::External,
            source_sha256: sha_a,
            stat_hint: None,
            created_at_ns: 1,
            created_step: 1,
            last_access_step: 1,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp_a,
            jepa_512: vec_one,
            key_a2: extract_key_a2("unique_alpha_token thermal manifold"),
            state: PointerState::ColdDormant,
        })
        .unwrap();
        idx.insert(PointerRecord {
            pointer_id: pid_b,
            source: src_b,
            birth_role: BirthRole::External,
            source_sha256: sha_b,
            stat_hint: None,
            created_at_ns: 2,
            created_step: 2,
            last_access_step: 2,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp_b,
            jepa_512: vec_one,
            key_a2: extract_key_a2("unique_beta_token optical lattice"),
            state: PointerState::ColdDormant,
        })
        .unwrap();

        // Header rec_count tamper without updating CRC/SHA MUST be rejected by IntegrityMismatch
        let mut raw = idx.to_bytes().unwrap();
        raw[16..20].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            PointerIndex::from_bytes(&raw),
            Err(Error::IntegrityMismatch { .. })
        ));

        // Querying with fp_a matches pid_a densely, falls back to lexical on pid_b (semantic=0.0)
        let q_text = text_to_jepa512_sketch("unique_beta_token");
        let q_ka2 = extract_key_a2("unique_beta_token");
        let hits = idx.search_lex_gated(
            Some((&vec_one, JepaSourceTag::GoodViewJepa512, fp_a)),
            &q_text,
            &q_ka2,
            2,
        );
        assert_eq!(hits.len(), 2);
        let ha = hits.iter().find(|h| h.pointer_id == pid_a).unwrap();
        let hb = hits.iter().find(|h| h.pointer_id == pid_b).unwrap();
        assert!(ha.dense_space_matched);
        assert!(ha.semantic_score > 0.9);
        assert!(!hb.dense_space_matched);
        assert_eq!(hb.semantic_score, 0.0);
        // Strong lexical match on pid_b still wins via Key A2 fallback!
        assert_eq!(hits[0].pointer_id, pid_b);
    }

    #[test]
    fn test_v1_0_1_hubness_suppression_and_multichunk_lexical_tie() {
        use crate::hash::{f32_to_f16, sha256_bytes};
        use crate::semantic::{extract_key_a2, text_to_jepa512_sketch};

        fn vec_from_basis(weights: &[(usize, f32)]) -> [u16; JEPA_DIM] {
            let mut v = [0.0f32; JEPA_DIM];
            for &(idx, w) in weights {
                v[idx % JEPA_DIM] += w;
            }
            let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let mut out = [0u16; JEPA_DIM];
            if n > 1e-9 {
                for i in 0..JEPA_DIM {
                    out[i] = f32_to_f16(v[i] / n);
                }
            }
            out
        }

        let fp = [0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89];
        let mut idx = PointerIndex::new();

        // Build 14 background documents tightly clustered around (axis 0, axis 1) plus 1 synthetic
        // hub right at the cluster centroid. A specific target lives off-cluster on (axis 0, axis 2).
        for i in 0..14usize {
            let name = format!("bg_{i:02}.txt");
            let sha = sha256_bytes(name.as_bytes());
            let src = SourceRef::LocalFile {
                root_id: "workspace".into(),
                rel_path: name,
                byte_start: 0,
                byte_end: 10,
                whole_file: false,
                expected_sha256: sha,
            };
            let pid = PointerId::derive(&src, BirthRole::External);
            let v = vec_from_basis(&[(0, 0.85), (1, 0.50), (10 + i, 0.16)]);
            idx.insert(PointerRecord {
                pointer_id: pid,
                source: src,
                birth_role: BirthRole::External,
                source_sha256: sha,
                stat_hint: None,
                created_at_ns: i as u64,
                created_step: 1,
                last_access_step: 1,
                access_count: 1,
                peak_gaze_mass: 0.0,
                jepa_source_tag: JepaSourceTag::GoodViewJepa512,
                projector_fp: fp,
                jepa_512: v,
                key_a2: extract_key_a2(&format!("background filler document_{i}")),
                state: PointerState::ColdDormant,
            })
            .unwrap();
        }

        // Synthetic hub at the dense cluster centroid (high raw cosine to cone + high r_T(d))
        let hub_sha = sha256_bytes(b"synthetic_hub");
        let hub_src = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "hub.txt".into(),
            byte_start: 0,
            byte_end: 13,
            whole_file: false,
            expected_sha256: hub_sha,
        };
        let hub_pid = PointerId::derive(&hub_src, BirthRole::External);
        let hub_vec = vec_from_basis(&[(0, 0.85), (1, 0.52)]);
        idx.insert(PointerRecord {
            pointer_id: hub_pid,
            source: hub_src,
            birth_role: BirthRole::External,
            source_sha256: hub_sha,
            stat_hint: None,
            created_at_ns: 100,
            created_step: 1,
            last_access_step: 1,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp,
            jepa_512: hub_vec,
            key_a2: extract_key_a2("unrelated shannon abstract preface"),
            state: PointerState::ColdDormant,
        })
        .unwrap();

        // Specific semantic target with strong component on axis 2 (outside the dense cluster -> low r_T(d))
        let tgt_sha = sha256_bytes(b"specific_semantic_target");
        let tgt_src = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "target_sem.txt".into(),
            byte_start: 0,
            byte_end: 24,
            whole_file: false,
            expected_sha256: tgt_sha,
        };
        let tgt_pid = PointerId::derive(&tgt_src, BirthRole::External);
        let tgt_vec = vec_from_basis(&[(0, 0.85), (2, 0.52)]);
        idx.insert(PointerRecord {
            pointer_id: tgt_pid,
            source: tgt_src,
            birth_role: BirthRole::External,
            source_sha256: tgt_sha,
            stat_hint: None,
            created_at_ns: 101,
            created_step: 1,
            last_access_step: 1,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp,
            jepa_512: tgt_vec,
            key_a2: extract_key_a2("cryogenic bolometer optical baffle"),
            state: PointerState::ColdDormant,
        })
        .unwrap();

        // 1. Entity-free query (lex == 0 for all docs):
        //    Raw cosine lets hub_vec beat tgt_vec, but doc mean-centering + CSLS suppresses the
        //    dense-cluster hub so specific tgt_pid wins Top-1!
        let q_vec = vec_from_basis(&[(0, 0.86), (1, 0.36), (2, 0.35)]);
        assert!(
            jepa512_cosine(&q_vec, &hub_vec) > jepa512_cosine(&q_vec, &tgt_vec),
            "precondition: raw cosine must be hijacked by the synthetic hub"
        );
        let q_text = text_to_jepa512_sketch("completely entity free paraphrase");
        let q_empty_lex = extract_key_a2("completely entity free paraphrase");
        let hits_sem = idx.search_lex_gated(
            Some((&q_vec, JepaSourceTag::GoodViewJepa512, fp)),
            &q_text,
            &q_empty_lex,
            5,
        );
        assert_eq!(
            hits_sem[0].pointer_id, tgt_pid,
            "debiased CSLS must suppress synthetic cone hub and rank specific target #1: {hits_sem:?}"
        );

        // 2. Multi-chunk lexical tie preservation (also tests cache invalidation after insert!):
        //    Insert two adjacent chapter chunks sharing the exact same keywords (margin ~ 0.0).
        //    A lex==0 hub with high dense similarity MUST NOT hijack Top-1 or Top-2!
        let ch1_sha = sha256_bytes(b"chapter_chunk_1");
        let ch1_src = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "book_ch4.txt".into(),
            byte_start: 0,
            byte_end: 15,
            whole_file: false,
            expected_sha256: ch1_sha,
        };
        let ch1_pid = PointerId::derive(&ch1_src, BirthRole::External);
        let ch2_sha = sha256_bytes(b"chapter_chunk_2");
        let ch2_src = SourceRef::LocalFile {
            root_id: "workspace".into(),
            rel_path: "book_ch4.txt".into(),
            byte_start: 15,
            byte_end: 30,
            whole_file: false,
            expected_sha256: ch2_sha,
        };
        let ch2_pid = PointerId::derive(&ch2_src, BirthRole::External);

        idx.insert(PointerRecord {
            pointer_id: ch1_pid,
            source: ch1_src,
            birth_role: BirthRole::External,
            source_sha256: ch1_sha,
            stat_hint: None,
            created_at_ns: 200,
            created_step: 2,
            last_access_step: 2,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp,
            jepa_512: vec_from_basis(&[(3, 1.0)]),
            key_a2: extract_key_a2("wolpert kolchinsky mismatch cost circuit thermodynamics alpha"),
            state: PointerState::ColdDormant,
        })
        .unwrap();
        idx.insert(PointerRecord {
            pointer_id: ch2_pid,
            source: ch2_src,
            birth_role: BirthRole::External,
            source_sha256: ch2_sha,
            stat_hint: None,
            created_at_ns: 201,
            created_step: 2,
            last_access_step: 2,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::GoodViewJepa512,
            projector_fp: fp,
            jepa_512: vec_from_basis(&[(1, 0.8), (2, 0.6)]),
            key_a2: extract_key_a2("wolpert kolchinsky mismatch cost circuit thermodynamics beta"),
            state: PointerState::ColdDormant,
        })
        .unwrap();

        let q_tie = extract_key_a2("wolpert kolchinsky mismatch cost circuit thermodynamics");
        let hits_tie = idx.search_lex_gated(
            Some((&q_vec, JepaSourceTag::GoodViewJepa512, fp)),
            &q_text,
            &q_tie,
            3,
        );
        // Both tying chunks MUST occupy Top-1 and Top-2 (lex==0 hub/target must NOT hijack),
        // and ch2_pid (aligned with q_vec on axis 1 & 2) must win the tie over ch1_pid!
        assert_eq!(hits_tie[0].pointer_id, ch2_pid, "dense should break multi-chunk tie: {hits_tie:?}");
        assert_eq!(hits_tie[1].pointer_id, ch1_pid, "second tying chunk must hold #2 over lex=0 distractors: {hits_tie:?}");
        assert!(hits_tie[0].key_a2_score > 0.5 && hits_tie[1].key_a2_score > 0.5);
    }
}
