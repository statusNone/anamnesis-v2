// SPDX-License-Identifier: MIT
//! Okapi BM25 on active ANMP records and reciprocal rank fusion with CSLS.
use crate::hash::Sha256;
use crate::index::{project_signature, rank_parts, Projection};
use crate::semantic::terms;
use crate::{
    hash_term_64, hex_encode, resolve_source_live, text_to_jepa512_sketch, AnamnesisEngine, Error,
    JepaProjector, PointerIndex, PointerRecord, PointerState, Result, RootPolicy, SearchHit,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

mod sidecar;

#[derive(Debug, Clone, Copy)]
pub struct Bm25Config {
    pub k1: f32,
    pub b: f32,
}
impl Default for Bm25Config {
    fn default() -> Self {
        Self { k1: 1.5, b: 0.75 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RrfConfig {
    pub k_rrf: f32,
    pub w_dense: f32,
    pub w_bm25: f32,
    pub bm25: Bm25Config,
}
impl Default for RrfConfig {
    fn default() -> Self {
        Self {
            k_rrf: 60.,
            w_dense: 1.,
            w_bm25: 1.,
            bm25: Default::default(),
        }
    }
}

fn frequencies(text: &str) -> BTreeMap<u64, usize> {
    let mut counts = BTreeMap::new();
    for (_, word) in terms(text) {
        *counts.entry(hash_term_64(&word)).or_default() += 1;
    }
    counts
}

pub(crate) fn active(r: &PointerRecord) -> bool {
    !matches!(
        r.state,
        PointerState::Stale { .. } | PointerState::Tombstoned
    )
}

pub(crate) fn verified_span(r: &PointerRecord, policy: &RootPolicy) -> Result<Vec<u8>> {
    let resolved = resolve_source_live(&r.source, policy)?;
    if resolved.observed_sha256 != r.source_sha256 || r.source.expected_sha256() != r.source_sha256
    {
        return Err(Error::PointerStale {
            pointer_id: r.pointer_id.to_hex(),
            old_sha256: hex_encode(&r.source_sha256),
            observed_sha256: hex_encode(&resolved.observed_sha256),
        });
    }
    Ok(resolved.bytes)
}

#[derive(Debug, Default)]
pub struct Bm25Index {
    // Posting ordinals refer to active records in insertion order.
    postings: HashMap<u64, Vec<(usize, usize)>>,
    lengths: Vec<usize>,
    avgdl: f64,
}
impl Bm25Index {
    fn push(&mut self, counts: BTreeMap<u64, usize>) {
        let doc = self.lengths.len();
        self.lengths.push(counts.values().sum());
        for (hash, tf) in counts {
            if tf > 0 {
                self.postings.entry(hash).or_default().push((doc, tf));
            }
        }
    }

    fn finish(mut self) -> Self {
        self.avgdl = self.lengths.iter().map(|&n| n as f64).sum::<f64>()
            / self.document_count().max(1) as f64;
        self
    }

    fn stored(index: &PointerIndex) -> Self {
        let mut stats = Self::default();
        for r in index.live() {
            let mut counts = BTreeMap::new();
            for &(h, tf) in &r.key_a2 {
                *counts.entry(h).or_default() += usize::from(tf);
            }
            stats.push(counts);
        }
        stats.finish()
    }

    pub fn document_count(&self) -> usize {
        self.lengths.len()
    }
    pub(crate) fn signature_terms(&self, limit: usize) -> Vec<(u64, f64)> {
        let mut terms: Vec<_> = self.postings.keys().map(|&h| (h, self.idf(h))).collect();
        terms.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        terms.truncate(limit);
        terms
    }
    pub fn avgdl(&self) -> f64 {
        self.avgdl
    }
    pub fn df(&self, hash: u64) -> usize {
        self.postings.get(&hash).map_or(0, Vec::len)
    }
    pub fn idf(&self, hash: u64) -> f64 {
        let df = self.df(hash) as f64;
        ((self.document_count() as f64 - df + 0.5) / (df + 0.5)).ln_1p()
    }

    /// Scores in active-record order. Repeated query terms contribute repeatedly.
    pub fn scores(&self, text: &str, cfg: Bm25Config) -> Result<Vec<f64>> {
        if !cfg.k1.is_finite() || cfg.k1 < 0. || !(0.0..=1.0).contains(&cfg.b) {
            return Err(Error::InvalidArg("invalid BM25 parameters".into()));
        }
        let (k, b) = (f64::from(cfg.k1), f64::from(cfg.b));
        let mut scores = vec![0.; self.document_count()];
        // Stable term order also fixes floating-point summation order.
        for (hash, qtf) in frequencies(text) {
            if let Some(list) = self.postings.get(&hash) {
                let weight = qtf as f64 * self.idf(hash);
                for &(doc, tf) in list {
                    let norm = 1. - b + b * self.lengths[doc] as f64 / self.avgdl;
                    scores[doc] += weight * tf as f64 * (k + 1.) / (tf as f64 + k * norm);
                }
            }
        }
        Ok(scores)
    }
}

#[derive(Debug, Clone)]
pub struct Bm25Sidecar {
    corpus: [u8; 32],
    stats: Arc<Bm25Index>,
}
impl Bm25Sidecar {
    /// Offline build. Each exact source span must pass its ANMP SHA-256 check.
    pub fn build(index: &PointerIndex, policy: &RootPolicy) -> Result<Self> {
        let mut stats = Bm25Index::default();
        for record in index.live() {
            let bytes = verified_span(record, policy)?;
            stats.push(frequencies(&String::from_utf8_lossy(&bytes)));
        }
        Ok(Self {
            corpus: index.corpus_digest(),
            stats: Arc::new(stats.finish()),
        })
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct Cache {
    revision: u64,
    stats: Option<Arc<Bm25Index>>,
    corpus: Option<[u8; 32]>,
}

impl PointerIndex {
    pub(crate) fn live(&self) -> impl Iterator<Item = &PointerRecord> {
        self.records().iter().filter(|r| active(r))
    }

    pub(crate) fn corpus_digest(&self) -> [u8; 32] {
        let mut sha = Sha256::new();
        for r in self.live() {
            sha.update(&r.pointer_id.0);
            sha.update(&r.source_sha256);
        }
        sha.finalize()
    }

    /// Attach only to the same ordered live corpus. Pass None to revert to Key A2.
    pub fn set_bm25_sidecar(&self, sidecar: Option<Bm25Sidecar>) -> Result<()> {
        let mut cache = self.lexical.lock().unwrap_or_else(|e| e.into_inner());
        *cache = match sidecar {
            Some(sc)
                if sc.corpus == self.corpus_digest()
                    && sc.stats.document_count() == self.live().count() =>
            {
                Cache {
                    revision: self.revision,
                    stats: Some(sc.stats),
                    corpus: Some(sc.corpus),
                }
            }
            Some(_) => return Err(Error::InvalidArg("BM25 sidecar corpus mismatch".into())),
            None => Cache::default(),
        };
        Ok(())
    }

    pub fn bm25_index(&self) -> Arc<Bm25Index> {
        let mut cache = self.lexical.lock().unwrap_or_else(|e| e.into_inner());
        if cache.revision != self.revision {
            // Tier/access changes need not discard a verified full-term sidecar.
            if !cache.corpus.is_some_and(|h| h == self.corpus_digest()) {
                *cache = Cache::default();
            }
            cache.revision = self.revision;
        }
        Arc::clone(
            cache
                .stats
                .get_or_insert_with(|| Arc::new(Bm25Index::stored(self))),
        )
    }

    pub fn search_rrf(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        cfg: RrfConfig,
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        Ok(self
            .search_rrf_detailed(text, wsig, projector, cfg, top_k)?
            .into_iter()
            .map(|h| h.hit)
            .collect())
    }

    pub fn search_rrf_detailed(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        cfg: RrfConfig,
        top_k: usize,
    ) -> Result<Vec<crate::DenseHit>> {
        let projected = wsig
            .filter(|s| !s.is_empty())
            .map(|s| project_signature(s, projector))
            .transpose()?;
        self.rrf_projected(text, projected.as_ref(), cfg, top_k)
    }

    pub fn search_rrf_decomposed(
        &self,
        parts: &[(&str, Option<&[f32]>)],
        projector: Option<&JepaProjector>,
        cfg: RrfConfig,
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        rank_parts(parts, top_k, |&(text, sig)| {
            self.search_rrf(text, sig, projector, cfg, top_k)
        })
    }

    fn rrf_projected(
        &self,
        text: &str,
        projected: Option<&Projection>,
        cfg: RrfConfig,
        top_k: usize,
    ) -> Result<Vec<crate::DenseHit>> {
        if [cfg.k_rrf, cfg.w_dense, cfg.w_bm25]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(Error::InvalidArg("invalid RRF parameters".into()));
        }
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let bm = self.bm25_index().scores(text, cfg.bm25)?;
        let live: Vec<_> = self.live().collect();
        let query = projected.map(|(v, t, f)| (v, *t, *f));
        let (dense, matched, aliases) =
            self.compute_debiased_dense_scores(&live, query, &text_to_jepa512_sketch(text));
        let mut order: Vec<_> = (0..live.len()).filter(|&i| matched[i]).collect();
        let by_id = |i: usize, j: usize| live[i].pointer_id.cmp(&live[j].pointer_id);
        order.sort_unstable_by(|&i, &j| dense[j].total_cmp(&dense[i]).then_with(|| by_id(i, j)));
        let mut fused = vec![0f64; live.len()];
        let credit =
            |weight: f32, idx: usize| f64::from(weight) / (f64::from(cfg.k_rrf) + 1. + idx as f64);
        let dense_weight = if cfg.w_dense == 0. && !bm.iter().any(|&v| v > 0.) {
            // A lexical-first configuration still has a dense fallback.
            1.
        } else {
            cfg.w_dense
        };
        for (rank, &i) in order.iter().enumerate() {
            fused[i] = credit(dense_weight, rank);
        }
        order.clear();
        order.extend((0..live.len()).filter(|&i| bm[i] > 0.));
        order.sort_unstable_by(|&i, &j| bm[j].total_cmp(&bm[i]).then_with(|| by_id(i, j)));
        for (rank, &i) in order.iter().enumerate() {
            fused[i] += credit(cfg.w_bm25, rank);
        }
        order.clear();
        order.extend(0..live.len());
        let compare =
            |&i: &usize, &j: &usize| fused[j].total_cmp(&fused[i]).then_with(|| by_id(i, j));
        if top_k < order.len() {
            order.select_nth_unstable_by(top_k, compare);
            order.truncate(top_k);
        }
        order.sort_unstable_by(compare);
        Ok(order
            .into_iter()
            .take(top_k)
            .map(|i| crate::DenseHit {
                matched_realized_alias: aliases[i],
                hit: SearchHit {
                    pointer_id: live[i].pointer_id,
                    hybrid_score: fused[i].min(f32::MAX as f64) as f32,
                    semantic_score: dense[i],
                    key_a2_score: bm[i] as f32,
                    dense_space_matched: matched[i],
                },
            })
            .collect())
    }
}

impl<B: crate::FoveaBackend> AnamnesisEngine<B> {
    pub fn search_rrf(
        &mut self,
        text: &str,
        capture_query_wsig: bool,
        cfg: RrfConfig,
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        Ok(self
            .search_rrf_detailed(text, capture_query_wsig, cfg, top_k)?
            .into_iter()
            .map(|h| h.hit)
            .collect())
    }

    pub fn search_rrf_detailed(
        &mut self,
        text: &str,
        capture_query_wsig: bool,
        cfg: RrfConfig,
        top_k: usize,
    ) -> Result<Vec<crate::DenseHit>> {
        let projection = self.capture_projection(text, capture_query_wsig)?;
        self.index()
            .rrf_projected(text, projection.as_ref(), cfg, top_k)
    }
    pub fn search_rrf_decomposed(
        &mut self,
        text: &str,
        capture_query_wsig: bool,
        cfg: RrfConfig,
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        let Some(parts) = crate::query::compound_parts(text) else {
            return self.search_rrf(text, capture_query_wsig, cfg, top_k);
        };
        rank_parts(&parts, top_k, |part| {
            self.search_rrf(part, capture_query_wsig, cfg, top_k)
        })
    }
}
