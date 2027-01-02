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

/// An exact sum of independent DF tables. Keep them factored so mounting or
/// replacing an index never requires copying the combined vocabulary.
#[derive(Debug, Default)]
pub(crate) struct CorpusStats {
    documents: usize,
    tokens: u128,
    banks: Vec<Arc<Bm25Index>>,
}

pub(crate) struct QueryStats {
    documents: usize,
    avgdl: f64,
    dfs: BTreeMap<u64, usize>,
}

fn idf(n: usize, df: usize) -> f64 {
    ((n as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln_1p()
}

impl CorpusStats {
    pub(crate) fn document_count(&self) -> usize {
        self.documents
    }

    pub(crate) fn add(&mut self, bank: &Arc<Bm25Index>) {
        self.documents += bank.document_count();
        self.tokens += bank.tokens;
        self.banks.push(Arc::clone(bank));
    }

    pub(crate) fn remove(&mut self, bank: &Arc<Bm25Index>) {
        if let Some(i) = self.banks.iter().position(|b| Arc::ptr_eq(b, bank)) {
            self.banks.swap_remove(i);
            self.documents -= bank.document_count();
            self.tokens -= bank.tokens;
        }
    }

    pub(crate) fn query(&self, text: &str) -> QueryStats {
        let dfs = frequencies(text)
            .into_keys()
            .map(|h| (h, self.banks.iter().map(|bank| bank.df(h)).sum()))
            .collect();
        QueryStats {
            documents: self.documents,
            avgdl: self.tokens as f64 / self.documents.max(1) as f64,
            dfs,
        }
    }
}

impl QueryStats {
    fn df(&self, h: u64) -> usize {
        self.dfs.get(&h).copied().unwrap_or_default()
    }
}

#[derive(Debug, Default)]
pub struct Bm25Index {
    // Posting ordinals refer to active records in insertion order.
    postings: HashMap<u64, Vec<(usize, usize)>>,
    lengths: Vec<usize>,
    tokens: u128,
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
        self.tokens = self.lengths.iter().map(|&n| n as u128).sum();
        self.avgdl = self.tokens as f64 / self.document_count().max(1) as f64;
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

    pub(crate) fn from_single_text(text: &str) -> Self {
        let mut stats = Self::default();
        stats.push(frequencies(text));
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
        idf(self.document_count(), self.df(hash))
    }

    /// Fraction of unique query terms that appear at least once in this BM25 index.
    pub fn query_term_overlap(&self, text: &str) -> f32 {
        let q = frequencies(text);
        if q.is_empty() {
            return 0.0;
        }
        let hits = q.keys().filter(|&&h| self.df(h) > 0).count();
        hits as f32 / q.len() as f32
    }

    /// Reconstructs per-document hashed Key A2 signatures (top `KEY_A2_MAX_TERMS` by TF)
    /// in a single O(total_postings) pass. Zero raw text.
    pub(crate) fn all_doc_key_a2(&self) -> Vec<Vec<(u64, u16)>> {
        let mut docs: Vec<Vec<(u64, u16)>> = vec![Vec::new(); self.lengths.len()];
        for (&h, list) in &self.postings {
            for &(doc, tf) in list {
                if let Some(entries) = docs.get_mut(doc) {
                    let tf_u16 = u16::try_from(tf).unwrap_or(u16::MAX);
                    entries.push((h, tf_u16));
                }
            }
        }
        for entries in &mut docs {
            entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            entries.truncate(crate::semantic::KEY_A2_MAX_TERMS);
        }
        docs
    }

    fn contains(&self, doc: usize, hash: u64) -> bool {
        self.postings
            .get(&hash)
            .is_some_and(|p| p.binary_search_by_key(&doc, |e| e.0).is_ok())
    }

    // Fraction of query information present at this document. Unseen words
    // stay in the denominator, with the same smoothing as singleton words.
    pub(crate) fn coverage(
        &self,
        doc: usize,
        text: &str,
        corpus: Option<&QueryStats>,
    ) -> (f64, bool) {
        let mut total = 0.;
        let mut covered = 0.;
        for hash in frequencies(text).into_keys() {
            let (n, df) = corpus.map_or_else(
                || (self.document_count(), self.df(hash)),
                |c| (c.documents, c.df(hash)),
            );
            let weight = idf(n.max(1), df.max(1));
            total += weight;
            if self.contains(doc, hash) {
                covered += weight;
            }
        }
        let n = corpus.map_or(self.document_count(), |c| c.documents);
        // The information of two singleton matches is enough for a lexical
        // contribution, even when a long question contains incidental words.
        let multi_term = covered >= 2. * idf(n.max(1), 1);
        (
            if total > 0. && (covered == total || covered >= std::f64::consts::LN_2) {
                covered / total
            } else {
                0.
            },
            multi_term,
        )
    }

    pub(crate) fn identifier_coverage(
        &self,
        doc: usize,
        text: &str,
        corpus: Option<&QueryStats>,
    ) -> f32 {
        self.identifier_coverage_with_text(doc, text, corpus, None, true)
    }

    pub fn standalone_identifier_coverage(query: &str, evidence: &str) -> f32 {
        let mut bank = Self::default();
        bank.push(frequencies(evidence));
        bank.identifier_coverage_with_text(0, query, None, Some(evidence), false)
    }

    pub(crate) fn identifier_coverage_with_text(
        &self,
        doc: usize,
        text: &str,
        corpus: Option<&QueryStats>,
        evidence: Option<&str>,
        allow_singleton_lowercase: bool,
    ) -> f32 {
        let mut keys = BTreeMap::new();
        let compounds: Vec<_> = evidence
            .map(|_| crate::void::compound_ids(text).collect())
            .unwrap_or_default();
        let qualified_paths: Vec<_> = evidence
            .map(|_| extract_qualified_paths(text))
            .unwrap_or_default();
        let quoted_symbols: Vec<_> = evidence
            .map(|_| extract_quoted_symbols(text))
            .unwrap_or_default();
        if let Some(evidence) = evidence {
            let evidence_lower = evidence.to_ascii_lowercase();
            let present: std::collections::BTreeSet<_> = crate::void::compound_ids(evidence)
                .map(str::to_ascii_lowercase)
                .collect();
            for compound in &compounds {
                let key = compound.to_ascii_lowercase();
                keys.insert(key.clone(), present.contains(&key));
            }
            for sym in &qualified_paths {
                let key = sym.to_ascii_lowercase();
                keys.insert(key.clone(), evidence_lower.contains(&key));
            }
            for sym in &quoted_symbols {
                let key = sym.to_ascii_lowercase();
                keys.insert(key.clone(), evidence_lower.contains(&key));
            }
        }
        let origin = text.as_ptr() as usize;
        let in_special_span = |offset: usize, len: usize| {
            let end = offset + len;
            let overlaps = |span: &str| {
                let s = span.as_ptr() as usize - origin;
                let e = s + span.len();
                offset < e && end > s
            };
            compounds.iter().copied().any(overlaps)
                || qualified_paths.iter().copied().any(overlaps)
                || quoted_symbols.iter().copied().any(overlaps)
        };
        let doc_count = corpus.map_or(self.document_count(), |c| c.documents);
        for (offset, word) in terms(text) {
            if in_special_span(offset, word.len()) {
                continue;
            }
            let at_sentence_start = matches!(
                text[..offset].trim_end().chars().next_back(),
                None | Some('.' | '?' | '!' | '\n')
            );
            // Common English question words, verbs, and code-navigation scaffolding
            // are never mandatory identifiers.
            if is_query_stopword(&word) {
                continue;
            }
            let raw = &text[offset..offset + word.len()];
            let hash = hash_term_64(&word);
            let df = corpus.map_or_else(|| self.df(hash), |c| c.df(hash));
            let digits = word.bytes().filter(u8::is_ascii_digit).count();
            let has_underscore = word.contains('_');
            let is_camel_or_pascal = has_camel_case(raw);
            let named = !at_sentence_start && raw.as_bytes()[0].is_ascii_uppercase() && df <= 2;
            if has_underscore
                || is_camel_or_pascal
                || digits >= 2
                || (digits > 0 && digits < word.len())
                || named
                || ((allow_singleton_lowercase || doc_count > 1) && word.len() >= 5 && df <= 1)
            {
                keys.insert(word, self.contains(doc, hash));
            }
        }
        if keys.is_empty() {
            1.
        } else {
            keys.values().filter(|&&hit| hit).count() as f32 / keys.len() as f32
        }
    }

    /// Scores in active-record order. Repeated query terms contribute repeatedly.
    pub fn scores(&self, text: &str, cfg: Bm25Config) -> Result<Vec<f64>> {
        self.corpus_scores(text, cfg, None)
    }

    pub(crate) fn corpus_scores(
        &self,
        text: &str,
        cfg: Bm25Config,
        corpus: Option<&QueryStats>,
    ) -> Result<Vec<f64>> {
        let avgdl = corpus.map_or(self.avgdl, |c| c.avgdl);
        if !cfg.k1.is_finite() || cfg.k1 < 0. || !(0.0..=1.0).contains(&cfg.b) {
            return Err(Error::InvalidArg("invalid BM25 parameters".into()));
        }
        let (k, b) = (f64::from(cfg.k1), f64::from(cfg.b));
        let mut scores = vec![0.; self.document_count()];
        // Stable term order also fixes floating-point summation order.
        for (hash, qtf) in frequencies(text) {
            if let Some(list) = self.postings.get(&hash) {
                let weight = qtf as f64
                    * corpus.map_or_else(|| self.idf(hash), |c| idf(c.documents, c.df(hash)));
                for &(doc, tf) in list {
                    let norm = 1. - b + b * self.lengths[doc] as f64 / avgdl;
                    scores[doc] += weight * tf as f64 * (k + 1.) / (tf as f64 + k * norm);
                }
            }
        }
        Ok(scores)
    }
}

type PerDocCounts = (BTreeMap<crate::PointerId, usize>, Vec<BTreeMap<u64, usize>>);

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

    /// Build directly from an ordered corpus digest and per-document texts
    /// (zero extra disk reads when indexing in memory).
    pub fn from_corpus_texts<I, S>(corpus: [u8; 32], texts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut stats = Bm25Index::default();
        for t in texts {
            stats.push(frequencies(t.as_ref()));
        }
        Self {
            corpus,
            stats: Arc::new(stats.finish()),
        }
    }

    fn extract_per_doc_counts(
        old_index: &PointerIndex,
    ) -> Result<PerDocCounts> {
        let old_bm25 = old_index.bm25_index();
        let old_live_ord: BTreeMap<crate::PointerId, usize> = old_index
            .live()
            .enumerate()
            .map(|(i, r)| (r.pointer_id, i))
            .collect();
        if old_bm25.document_count() != old_live_ord.len() {
            return Err(Error::InvalidArg("BM25 sidecar ordinal count mismatch".into()));
        }
        let mut per_doc: Vec<BTreeMap<u64, usize>> = vec![BTreeMap::new(); old_bm25.document_count()];
        for (&hash, list) in &old_bm25.postings {
            for &(doc, tf) in list {
                let entry = per_doc
                    .get_mut(doc)
                    .ok_or_else(|| Error::InvalidArg("BM25 ordinal out of range".into()))?;
                *entry.entry(hash).or_default() += tf;
            }
        }
        Ok((old_live_ord, per_doc))
    }

    /// Build a filtered subset sidecar purely in memory from `old_index`'s existing
    /// BM25 postings for the active records present in `next_index` (zero disk reads).
    pub fn rebuild_subset(old_index: &PointerIndex, next_index: &PointerIndex) -> Result<Self> {
        let (old_live_ord, per_doc) = Self::extract_per_doc_counts(old_index)?;
        let mut stats = Bm25Index::default();
        for rec in next_index.live() {
            let ord = old_live_ord.get(&rec.pointer_id).ok_or_else(|| {
                Error::InvalidArg("unexpected live pointer during subset BM25 rebuild".into())
            })?;
            stats.push(per_doc[*ord].clone());
        }
        Ok(Self {
            corpus: next_index.corpus_digest(),
            stats: Arc::new(stats.finish()),
        })
    }

    /// Incrementally rebuild a sidecar in memory from `old_index`'s existing BM25
    /// postings, substituting `new_text` for `replaced_old_id` -> `new_id` inside
    /// `next_index` without touching unrelated sibling files on disk.
    pub fn rebuild_replacing_pointer(
        old_index: &PointerIndex,
        next_index: &PointerIndex,
        replaced_old_id: crate::PointerId,
        new_id: crate::PointerId,
        new_text: &str,
    ) -> Result<Self> {
        let (old_live_ord, per_doc) = Self::extract_per_doc_counts(old_index)?;
        let replacement = frequencies(new_text);
        let mut stats = Bm25Index::default();
        for rec in next_index.live() {
            if rec.pointer_id == new_id || rec.pointer_id == replaced_old_id {
                stats.push(replacement.clone());
            } else if let Some(&ord) = old_live_ord.get(&rec.pointer_id) {
                stats.push(per_doc[ord].clone());
            } else {
                return Err(Error::InvalidArg(
                    "unexpected live pointer during incremental BM25 rebuild".into(),
                ));
            }
        }
        Ok(Self {
            corpus: next_index.corpus_digest(),
            stats: Arc::new(stats.finish()),
        })
    }

    /// Access the underlying in-memory BM25 index.
    pub fn index(&self) -> &Bm25Index {
        &self.stats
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

fn is_query_stopword(word: &str) -> bool {
    matches!(
        word,
        "defines"
            | "defined"
            | "define"
            | "definition"
            | "definitions"
            | "declares"
            | "declared"
            | "declare"
            | "declaration"
            | "implements"
            | "implemented"
            | "implement"
            | "implementation"
            | "calls"
            | "called"
            | "calling"
            | "uses"
            | "used"
            | "using"
            | "contains"
            | "contained"
            | "contain"
            | "references"
            | "referenced"
            | "reference"
            | "returns"
            | "return"
            | "returning"
            | "returned"
            | "takes"
            | "accepts"
            | "exports"
            | "imports"
            | "exists"
            | "located"
            | "belongs"
            | "stores"
            | "stored"
            | "creates"
            | "created"
            | "builds"
            | "built"
            | "handles"
            | "handled"
            | "means"
            | "file"
            | "files"
            | "function"
            | "functions"
            | "method"
            | "methods"
            | "struct"
            | "structs"
            | "enum"
            | "enums"
            | "trait"
            | "traits"
            | "module"
            | "modules"
            | "class"
            | "classes"
            | "type"
            | "types"
            | "field"
            | "fields"
            | "constant"
            | "constants"
            | "variable"
            | "variables"
            | "value"
            | "values"
            | "symbol"
            | "symbols"
            | "helper"
            | "wrapper"
            | "code"
            | "codes"
            | "source"
            | "sources"
            | "line"
            | "lines"
            | "block"
            | "blocks"
            | "path"
            | "paths"
            | "name"
            | "names"
            | "named"
            | "entry"
            | "entries"
            | "item"
            | "items"
            | "record"
            | "records"
            | "report"
            | "reports"
            | "document"
            | "documents"
            | "notes"
            | "where"
            | "which"
            | "whose"
            | "while"
            | "after"
            | "before"
            | "between"
            | "inside"
            | "within"
            | "across"
            | "above"
            | "below"
            | "without"
            | "through"
            | "there"
            | "thereby"
            | "current"
            | "latest"
            | "previous"
            | "first"
            | "second"
            | "third"
            | "exact"
            | "actual"
            | "default"
            | "common"
            | "standard"
            | "number"
            | "count"
            | "total"
            | "length"
            | "limit"
            | "state"
            | "status"
            | "error"
            | "errors"
            | "warning"
            | "result"
            | "results"
            | "output"
            | "input"
            | "query"
            | "search"
            | "index"
            | "match"
            | "matches"
            | "found"
            | "present"
            | "missing"
            | "available"
            | "please"
            | "find"
            | "show"
            | "list"
            | "explain"
            | "describe"
            | "tell"
            | "check"
            | "give"
            | "compare"
            | "summarize"
            | "summary"
            | "identify"
            | "locate"
            | "print"
            | "verify"
            | "lookup"
            | "read"
            | "fetch"
            | "display"
            | "open"
            | "view"
            | "inspect"
            | "audit"
            | "write"
            | "reply"
            | "respond"
            | "repeat"
            | "answer"
            | "provide"
            | "mention"
            | "quote"
            | "include"
            | "briefly"
            | "concisely"
            | "simply"
            | "exactly"
            | "strictly"
            | "literally"
            | "single"
            | "short"
            | "plain"
            | "words"
            | "sentence"
            | "sentences"
            | "format"
            | "detail"
            | "details"
            | "based"
            | "given"
            | "whether"
            | "because"
            | "since"
            | "until"
            | "during"
            | "regarding"
            | "concerning"
            | "according"
            | "other"
            | "another"
            | "different"
    )
}

fn has_camel_case(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let has_lower = bytes.iter().any(u8::is_ascii_lowercase);
    if !has_lower {
        return false;
    }
    bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
        || bytes.len() >= 3
            && bytes[0].is_ascii_uppercase()
            && bytes[1].is_ascii_uppercase()
            && bytes[2].is_ascii_lowercase()
}

fn extract_qualified_paths(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for tok in text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | ':'))) {
        let trimmed = tok.trim_matches(':');
        if trimmed.contains("::")
            && trimmed
                .split("::")
                .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
        {
            out.push(trimmed);
        }
    }
    out
}

fn extract_quoted_symbols(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let q = bytes[i];
        if matches!(q, b'`' | b'"') {
            if let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == q) {
                let inner = &text[i + 1..i + 1 + rel_end];
                if inner.len() >= 2
                    && inner
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
                {
                    out.push(inner);
                }
                i += rel_end + 2;
                continue;
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_coverage_in_one_and_two_document_corpora() {
        for n in [1, 2] {
            let mut bank = Bm25Index::default();
            for _ in 0..n {
                bank.push(frequencies("limestone"));
            }
            assert_eq!(bank.finish().coverage(0, "limestone", None).0, 1.);
        }
    }
}
