// SPDX-License-Identifier: MIT
//! BM25 confidence gating with local reranking of a saturated lexical pool.
use crate::{
    index::{project_signature, Projection},
    *,
};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy)]
pub struct SaturationGateConfig {
    pub tau_low: f64,
    pub tau_sat: f64,
    pub sat_pool_k: usize,
    pub sharp_w_bm25: f64,
    pub sat_w_bm25: f64,
    pub blind_w_bm25: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrievalRegime {
    Blind,
    Saturated,
    Sharp,
}

#[derive(Debug, Clone)]
pub struct DenseHit {
    pub hit: SearchHit,
    pub matched_realized_alias: bool,
}

/// Additive options preserve exhaustive v1.4 configuration literals.
#[derive(Debug, Clone, Copy)]
pub struct GateOptions {
    pub fusion: SaturationGateConfig,
    pub diversify_top2_on_disagreement: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ResearchGateOptions {
    pub gate: GateOptions,
    pub retrieval_mode: RetrievalMode,
}

impl GateOptions {
    pub fn with_retrieval_mode(self, retrieval_mode: RetrievalMode) -> ResearchGateOptions {
        ResearchGateOptions {
            gate: self,
            retrieval_mode,
        }
    }
}

pub type GateRegime = RetrievalRegime;

#[derive(Debug, Clone, Copy)]
pub struct GateTrace {
    pub regime: GateRegime,
    pub z_bm25: f64,
    pub z_jepa: f64,
    pub bm25_sharp: bool,
    pub dense_sharp: bool,
    pub channels_disagree: bool,
    pub top2_diversified: bool,
}

// Population moments of the strongest active scores. Normalizing by the
// largest magnitude first keeps tiny and very large scales equivalent.
fn shape(scores: impl Iterator<Item = f64>) -> (f64, bool) {
    let v: Vec<_> = scores.take(32).collect();
    let &[peak, second, ..] = v.as_slice() else {
        return (0., false);
    };
    let scale = v.iter().map(|x| x.abs()).fold(0., f64::max);
    if scale == 0. {
        return (0., false);
    }
    let mean = v.iter().map(|x| x / scale).sum::<f64>() / v.len() as f64;
    let sd = (v.iter().map(|x| (x / scale - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    if sd == 0. || v.first() == v.last() {
        return (0., false);
    }
    let z = (peak / scale - mean) / sd;
    (z, peak > 0. && z >= 2. && (peak - second) / scale >= sd)
}

#[derive(Debug, Clone)]
pub struct SaturatedHit {
    pub hit: SearchHit,
    pub regime: RetrievalRegime,
    pub matched_realized_alias: bool,
}

#[derive(Debug, Clone)]
pub struct TracedSaturatedHit {
    pub result: SaturatedHit,
    pub trace: GateTrace,
}
impl std::ops::Deref for TracedSaturatedHit {
    type Target = SaturatedHit;
    fn deref(&self) -> &Self::Target {
        &self.result
    }
}

fn results(hits: Vec<TracedSaturatedHit>) -> Vec<SaturatedHit> {
    hits.into_iter().map(|h| h.result).collect()
}

impl Default for SaturationGateConfig {
    fn default() -> Self {
        Self {
            tau_low: 8.,
            tau_sat: 0.80,
            sat_pool_k: 32,
            sharp_w_bm25: 0.65,
            sat_w_bm25: 0.35,
            blind_w_bm25: 0.15,
        }
    }
}

impl Default for GateOptions {
    fn default() -> Self {
        Self {
            fusion: SaturationGateConfig::query_aware(),
            diversify_top2_on_disagreement: false,
        }
    }
}

impl SaturationGateConfig {
    /// Defaults for raw query text with corpus coverage and corroboration.
    pub fn query_aware() -> Self {
        Self {
            blind_w_bm25: 0.0,
            ..Self::default()
        }
    }

    pub fn with_top2_diversity(self, enabled: bool) -> GateOptions {
        GateOptions {
            fusion: self,
            diversify_top2_on_disagreement: enabled,
        }
    }
    pub fn validate(&self) -> Result<()> {
        if !self.tau_low.is_finite()
            || self.tau_low <= 0.
            || self.sat_pool_k == 0
            || self.tau_sat <= 0.
            || [
                self.tau_sat,
                self.sharp_w_bm25,
                self.sat_w_bm25,
                self.blind_w_bm25,
            ]
            .iter()
            .any(|v| !(0.0..=1.).contains(v))
        {
            return Err(Error::InvalidArg("invalid saturation configuration".into()));
        }
        Ok(())
    }

    /// Score aligned, already computed rows, e.g. for replaying a frozen bank.
    pub fn rank(
        &self,
        ids: &[PointerId],
        bm: &[f64],
        dense: &[f32],
        top_k: usize,
    ) -> Result<Vec<SaturatedHit>> {
        self.with_top2_diversity(false)
            .rank(ids, bm, dense, top_k)
            .map(results)
    }
}

impl GateOptions {
    pub fn rank(
        &self,
        ids: &[PointerId],
        bm: &[f64],
        dense: &[f32],
        top_k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        self.fuse(ids, bm, dense, None, top_k)
    }

    /// Fuse external dense scores (for example W_PK cosines) with the same
    /// query-aware lexical evidence used by index searches. Concatenate live
    /// IDs and scores in bank order, preserving document order in each bank.
    pub fn rank_with_query(
        &self,
        text: &str,
        banks: &[std::sync::Arc<Bm25Index>],
        ids: &[PointerId],
        dense: &[f32],
        top_k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        let mut stats = crate::bm25::CorpusStats::default();
        for bank in banks {
            stats.add(bank);
        }
        let corpus = (banks.len() > 1).then(|| stats.query(text));
        let mut ends = Vec::with_capacity(banks.len());
        let mut bm = Vec::new();
        for bank in banks {
            bm.extend(bank.corpus_scores(text, Bm25Config::default(), corpus.as_ref())?);
            ends.push(bm.len());
        }
        self.fuse_with_coverage(ids, &bm, dense, None, top_k, |i| {
            let pack = ends.partition_point(|&end| end <= i);
            let start = ends
                .get(..pack)
                .and_then(|s| s.last())
                .copied()
                .unwrap_or_default();
            Some(banks[pack].coverage(i - start, text, corpus.as_ref()))
        })
    }

    pub(crate) fn fuse(
        &self,
        ids: &[PointerId],
        bm: &[f64],
        dense: &[f32],
        flags: Option<(&[bool], &[bool])>,
        top_k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        self.fuse_with_coverage(ids, bm, dense, flags, top_k, |_| None)
    }

    pub(crate) fn fuse_with_coverage(
        &self,
        ids: &[PointerId],
        bm: &[f64],
        dense: &[f32],
        flags: Option<(&[bool], &[bool])>,
        top_k: usize,
        coverage: impl FnOnce(usize) -> Option<(f64, bool)>,
    ) -> Result<Vec<TracedSaturatedHit>> {
        self.fusion.validate()?;
        if flags.is_some_and(|(m, a)| m.len() != ids.len() || a.len() != ids.len())
            || ids.len() != bm.len()
            || bm.len() != dense.len()
            || bm.iter().any(|&b| !(0.0..=f32::MAX as f64).contains(&b))
            || dense.iter().any(|d| !d.is_finite())
        {
            return Err(Error::InvalidArg("invalid saturation score row".into()));
        }
        if ids.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let mut pool: Vec<_> = (0..ids.len()).collect();
        pool.sort_unstable_by(|&a, &b| bm[b].total_cmp(&bm[a]).then(ids[a].cmp(&ids[b])));
        let peak = bm[pool[0]];
        let leader_coverage = coverage(pool[0]);
        let reliable = leader_coverage.is_none_or(|(fraction, _)| {
            // Corroboration uses the full dense bank before any lexical pool cut.
            let leader = dense[pool[0]];
            let corroborated = leader > 0.
                && flags.is_none_or(|(m, _)| m[pool[0]])
                && dense
                    .iter()
                    .enumerate()
                    .filter(|&(i, d)| *d >= leader && flags.is_none_or(|(m, _)| m[i]))
                    .take(9)
                    .count()
                    <= 8;
            fraction >= 0.5 || corroborated
        });
        let mut eligible = dense
            .iter()
            .enumerate()
            .filter(|(i, _)| flags.is_none_or(|(m, _)| m[*i]))
            .map(|(_, d)| d);
        let dense_active = eligible
            .next()
            .is_some_and(|first| eligible.any(|d| d != first));
        let (z_bm25, bm25_sharp) = shape(pool.iter().map(|&i| bm[i]));
        let (regime, w) = if peak == 0. && !dense_active {
            (RetrievalRegime::Blind, self.fusion.blind_w_bm25)
        } else if leader_coverage.is_some() && !dense_active {
            (RetrievalRegime::Sharp, 1.)
        } else if !reliable
            && peak >= self.fusion.tau_low
            && leader_coverage.is_some_and(|(_, multi_term)| multi_term)
        {
            // Strong distributed lexical evidence contributes to full-bank fusion.
            // Only a corroborated or well-covered leader may narrow the pool.
            (RetrievalRegime::Sharp, self.fusion.sharp_w_bm25)
        } else if !reliable || peak < self.fusion.tau_low {
            if !dense_active && peak > 0. {
                // Preserve the sole active lexical channel when no compatible dense
                // scores exist (e.g., projector-mismatched KeyA2Hybrid packs).
                (RetrievalRegime::Sharp, 1.)
            } else {
                (RetrievalRegime::Blind, self.fusion.blind_w_bm25)
            }
        } else if pool
            .get(2)
            .is_some_and(|&i| bm[i] / peak >= self.fusion.tau_sat)
        {
            pool.truncate(self.fusion.sat_pool_k);
            pool.retain(|&i| bm[i] > 0.);
            (RetrievalRegime::Saturated, self.fusion.sat_w_bm25)
        } else {
            (RetrievalRegime::Sharp, self.fusion.sharp_w_bm25)
        };
        let matched = |i: usize| flags.is_none_or(|(m, _)| m[i]);
        let lexical = pool[0];
        let mut semantic: Vec<_> = pool
            .iter()
            .copied()
            .filter(|&i| matched(i) && dense[i] != 0.)
            .collect();
        let by_dense =
            |&a: &usize, &b: &usize| dense[b].total_cmp(&dense[a]).then(ids[a].cmp(&ids[b]));
        if semantic.len() > 32 {
            semantic.select_nth_unstable_by(32, by_dense);
            semantic.truncate(32);
        }
        semantic.sort_unstable_by(by_dense);
        let (z_jepa, dense_sharp) = shape(semantic.iter().map(|&i| f64::from(dense[i])));
        let leader = semantic.first().copied().filter(|&i| dense[i] > 0.);
        let channels_disagree = peak > 0. && leader.is_some_and(|i| i != lexical);
        let mut trace = GateTrace {
            regime,
            z_bm25,
            z_jepa,
            bm25_sharp,
            dense_sharp,
            channels_disagree,
            top2_diversified: false,
        };
        let min_bm = pool.last().map_or(0., |&i| bm[i]);
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for &i in &pool {
            if matched(i) {
                low = low.min(dense[i] as f64);
                high = high.max(dense[i] as f64);
            }
        }
        let norm = |x: f64, l: f64, h: f64| if h > l { (x - l) / (h - l) } else { 0. };
        let mut ranked: Vec<_> = pool
            .into_iter()
            .map(|i| {
                let d = if matched(i) {
                    norm(dense[i] as f64, low, high)
                } else {
                    0.
                };
                (i, w * norm(bm[i], min_bm, peak) + (1. - w) * d)
            })
            .collect();
        ranked.sort_unstable_by(|&(a, x), &(b, y)| y.total_cmp(&x).then(ids[a].cmp(&ids[b])));
        if self.diversify_top2_on_disagreement
            && regime != RetrievalRegime::Sharp
            && channels_disagree
            && dense_sharp
        {
            // Stable partition: retain fusion's preference between the leaders.
            let favored = |i| i == lexical || Some(i) == leader;
            trace.top2_diversified = ranked.iter().take(2).any(|&(i, _)| !favored(i));
            ranked.sort_by_key(|&(i, _)| !favored(i));
        }
        Ok(ranked
            .into_iter()
            .take(top_k)
            .map(|(i, score)| TracedSaturatedHit {
                trace,
                result: SaturatedHit {
                    hit: SearchHit {
                        pointer_id: ids[i],
                        hybrid_score: score as f32,
                        semantic_score: dense[i],
                        key_a2_score: bm[i] as f32,
                        dense_space_matched: matched(i),
                    },
                    regime,
                    matched_realized_alias: flags.is_some_and(|(_, a)| a[i]),
                },
            })
            .collect())
    }
}

fn decompose<T>(
    parts: &[T],
    cfg: GateOptions,
    k: usize,
    mut search: impl FnMut(&T) -> Result<Vec<TracedSaturatedHit>>,
) -> Result<Vec<TracedSaturatedHit>> {
    cfg.fusion.validate()?;
    if parts.len() > query::MAX_PARTS {
        return Err(Error::InvalidArg(
            "expected at most four sub-queries".into(),
        ));
    }
    let rows: Vec<_> = parts.iter().map(&mut search).collect::<Result<_>>()?;
    let mut seen = HashSet::new();
    let depth = rows.iter().map(Vec::len).max().unwrap_or_default();
    Ok((0..depth)
        .flat_map(|rank| rows.iter().filter_map(move |row| row.get(rank)))
        .filter(|h| seen.insert(h.hit.pointer_id))
        .take(k)
        .cloned()
        .collect())
}

impl PointerIndex {
    pub fn search_saturated(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        cfg: SaturationGateConfig,
        k: usize,
    ) -> Result<Vec<SaturatedHit>> {
        self.search_saturated_traced(text, wsig, projector, cfg.with_top2_diversity(false), k)
            .map(results)
    }
    pub fn search_saturated_traced(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        cfg: GateOptions,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        self.search_saturated_traced_with_mode(
            text,
            wsig,
            projector,
            cfg,
            RetrievalMode::Bm25Hybrid,
            k,
        )
    }
    pub fn search_saturated_with_options(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        options: ResearchGateOptions,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        self.search_saturated_traced_with_mode(
            text,
            wsig,
            projector,
            options.gate,
            options.retrieval_mode,
            k,
        )
    }
    pub fn search_saturated_traced_with_mode(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        cfg: GateOptions,
        mode: RetrievalMode,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        let wsig = wsig.filter(|_| mode != RetrievalMode::Bm25Only);
        if wsig.is_some_and(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(Error::InvalidArg("invalid query signature".into()));
        }
        let projected = wsig
            .filter(|v| !v.is_empty())
            .map(|v| project_signature(v, projector))
            .transpose()?;
        self.saturated_projected(text, projected.as_ref(), cfg, mode, k)
    }
    pub(crate) fn saturated_projected(
        &self,
        text: &str,
        projected: Option<&Projection>,
        cfg: GateOptions,
        mode: RetrievalMode,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        cfg.fusion.validate()?;
        if k == 0 {
            return Ok(Vec::new());
        }

        if mode != RetrievalMode::Bm25Hybrid {
            return self.research_hits(text, projected, mode, k);
        }
        self.hybrid_projected(text, projected, cfg, k, None)
    }

    /// Return saturated hits and full-corpus evidence from the same score rows.
    pub fn search_with_void(
        &self,
        text: &str,
        wsig: Option<&[f32]>,
        projector: Option<&JepaProjector>,
        k: usize,
    ) -> Result<(Vec<TracedSaturatedHit>, EpistemicVoidSignal)> {
        let projected = crate::index::projection(wsig, projector)?;
        self.hybrid_with_void(text, projected.as_ref(), k)
    }
    pub(crate) fn hybrid_with_void(
        &self,
        text: &str,
        projected: Option<&Projection>,
        k: usize,
    ) -> Result<(Vec<TracedSaturatedHit>, EpistemicVoidSignal)> {
        let mut signal = EpistemicVoidSignal::default();
        let hits = self.hybrid_projected(
            text,
            projected,
            GateOptions::default(),
            k,
            Some(&mut signal),
        )?;
        Ok((hits, signal))
    }
    fn hybrid_projected(
        &self,
        text: &str,
        projected: Option<&Projection>,
        cfg: GateOptions,
        k: usize,
        signal: Option<&mut EpistemicVoidSignal>,
    ) -> Result<Vec<TracedSaturatedHit>> {
        let live: Vec<_> = self.live().collect();
        let ids: Vec<_> = live.iter().map(|r| r.pointer_id).collect();
        let bank = self.bm25_index();
        let bm = bank.scores(text, Bm25Config::default())?;
        let query = projected.map(|(v, t, f)| (v, *t, *f));
        let (dense, matched, aliases) = self.compute_debiased_dense_scores(
            &live,
            query,
            &crate::index::query_sketch(text, projected),
        );
        let mut hits = cfg.fuse_with_coverage(
            &ids,
            &bm,
            &dense,
            Some((&matched, &aliases)),
            k.max(1),
            |i| Some(bank.coverage(i, text, None)),
        )?;
        if let Some(dest) = signal {
            *dest = EpistemicVoidSignal::from_rows(
                &bm,
                &dense,
                &matched,
                hits.first().map(|h| h.trace),
            )?;
            if let Some(i) = hits
                .first()
                .and_then(|h| ids.iter().position(|id| *id == h.hit.pointer_id))
            {
                dest.apply_identifier_coverage(bank.identifier_coverage(i, text, None));
            }
        }
        hits.truncate(k);
        Ok(hits)
    }
    fn research_hits(
        &self,
        text: &str,
        projected: Option<&Projection>,
        mode: RetrievalMode,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        let live: Vec<_> = self.live().collect();
        let mut rows = Vec::new();
        let mut z_bm25 = 0.;
        let mut bm25_sharp = false;
        let mut z_jepa = 0.;
        let mut dense_sharp = false;
        if mode == RetrievalMode::Bm25Only {
            let scores = self.bm25_index().scores(text, Bm25Config::default())?;
            let mut ranked: Vec<_> = live.iter().zip(scores).filter(|(_, s)| *s > 0.).collect();
            ranked.sort_by(|(a, x), (b, y)| y.total_cmp(x).then(a.pointer_id.cmp(&b.pointer_id)));
            (z_bm25, bm25_sharp) = shape(ranked.iter().map(|(_, s)| *s));
            rows.extend(ranked.into_iter().take(k).map(|(r, s)| DenseHit {
                hit: SearchHit {
                    pointer_id: r.pointer_id,
                    hybrid_score: s as f32,
                    semantic_score: 0.,
                    key_a2_score: s as f32,
                    dense_space_matched: false,
                },
                matched_realized_alias: false,
            }));
        } else {
            if mode == RetrievalMode::DenseOnly {
                let query = projected.map(|(v, t, f)| (v, *t, *f));
                let (scores, matched, aliases) = self.compute_debiased_dense_scores(
                    &live,
                    query,
                    &crate::index::query_sketch(text, projected),
                );
                rows.extend(
                    live.iter()
                        .enumerate()
                        .filter(|(i, _)| matched[*i])
                        .map(|(i, r)| DenseHit {
                            hit: SearchHit {
                                pointer_id: r.pointer_id,
                                hybrid_score: scores[i],
                                semantic_score: scores[i],
                                key_a2_score: 0.,
                                dense_space_matched: true,
                            },
                            matched_realized_alias: aliases[i],
                        }),
                );
                rows.sort_by(|a, b| {
                    b.hit
                        .hybrid_score
                        .total_cmp(&a.hit.hybrid_score)
                        .then(a.hit.pointer_id.cmp(&b.hit.pointer_id))
                });
            } else {
                rows = self.projected_detailed(
                    text,
                    projected,
                    projected.is_some_and(|(_, t, _)| *t == JepaSourceTag::GoodViewJepa512),
                    live.len(),
                );
            }
            let mut scores: Vec<_> = rows
                .iter()
                .map(|h| f64::from(h.hit.semantic_score))
                .collect();
            scores.sort_by(|a, b| b.total_cmp(a));
            (z_jepa, dense_sharp) = shape(scores.into_iter());
        }
        let regime = if bm25_sharp {
            RetrievalRegime::Sharp
        } else {
            RetrievalRegime::Blind
        };
        let trace = GateTrace {
            regime,
            z_bm25,
            bm25_sharp,
            z_jepa,
            dense_sharp,
            channels_disagree: false,
            top2_diversified: false,
        };
        Ok(rows
            .into_iter()
            .take(k)
            .map(|h| TracedSaturatedHit {
                trace,
                result: SaturatedHit {
                    hit: h.hit,
                    regime,
                    matched_realized_alias: h.matched_realized_alias,
                },
            })
            .collect())
    }
    pub fn search_saturated_decomposed(
        &self,
        parts: &[(&str, Option<&[f32]>)],
        projector: Option<&JepaProjector>,
        cfg: SaturationGateConfig,
        k: usize,
    ) -> Result<Vec<SaturatedHit>> {
        self.search_saturated_decomposed_traced(parts, projector, cfg.with_top2_diversity(false), k)
            .map(results)
    }
    pub fn search_saturated_decomposed_traced(
        &self,
        parts: &[(&str, Option<&[f32]>)],
        projector: Option<&JepaProjector>,
        cfg: GateOptions,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        decompose(parts, cfg, k, |&(text, sig)| {
            self.search_saturated_traced(text, sig, projector, cfg, k)
        })
    }
}
impl<B: crate::FoveaBackend> AnamnesisEngine<B> {
    pub fn search_saturated(
        &mut self,
        text: &str,
        capture: bool,
        cfg: SaturationGateConfig,
        k: usize,
    ) -> Result<Vec<SaturatedHit>> {
        self.search_saturated_traced(text, capture, cfg.with_top2_diversity(false), k)
            .map(results)
    }
    pub fn search_saturated_traced(
        &mut self,
        text: &str,
        capture: bool,
        cfg: GateOptions,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        self.search_saturated_traced_with_mode(
            text,
            capture,
            cfg,
            self.research_options().retrieval_mode,
            k,
        )
    }
    pub fn search_saturated_traced_with_mode(
        &mut self,
        text: &str,
        capture: bool,
        cfg: GateOptions,
        mode: RetrievalMode,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        cfg.fusion.validate()?;
        let projected =
            self.capture_projection(text, capture && mode != RetrievalMode::Bm25Only)?;
        self.index
            .saturated_projected(text, projected.as_ref(), cfg, mode, k)
    }
    pub fn search_saturated_decomposed(
        &mut self,
        text: &str,
        capture: bool,
        cfg: SaturationGateConfig,
        k: usize,
    ) -> Result<Vec<SaturatedHit>> {
        self.search_saturated_decomposed_traced(text, capture, cfg.with_top2_diversity(false), k)
            .map(results)
    }
    pub fn search_saturated_decomposed_traced(
        &mut self,
        text: &str,
        capture: bool,
        cfg: GateOptions,
        k: usize,
    ) -> Result<Vec<TracedSaturatedHit>> {
        let parts = split_compound_query(text);
        decompose(&parts, cfg, k, |part| {
            self.search_saturated_traced(part, capture, cfg, k)
        })
    }
}

#[cfg(test)]
mod lexical_evidence_tests {
    use super::*;

    #[test]
    fn explicit_blind_weight_applies_to_query_and_scalar_fusion() -> Result<()> {
        let ids = [PointerId([0; 16]), PointerId([1; 16])];
        for weight in [0.0, 0.15, 0.75, 1.0] {
            let mut options = GateOptions::default();
            options.fusion.blind_w_bm25 = weight;
            for coverage in [None, Some((1.0, false))] {
                let rows =
                    options.fuse_with_coverage(&ids, &[2.0, 0.0], &[0.0, 1.0], None, 2, |_| {
                        coverage
                    })?;
                for row in rows {
                    assert_eq!(row.regime, RetrievalRegime::Blind);
                    let expected = if row.hit.pointer_id == ids[0] {
                        weight
                    } else {
                        1.0 - weight
                    };
                    assert_eq!(row.hit.hybrid_score, expected as f32);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_lexical_needles_and_empty_bank_shape() -> Result<()> {
        let ids: Vec<_> = (0..32).map(|i| PointerId([i; 16])).collect();
        let mut scores = vec![0.; ids.len()];
        let dense = vec![0.; ids.len()];
        for hits in 1..=4 {
            scores[..hits].fill(0.1);
            scores[0] = 50.;
            let row = &GateOptions::default().fuse(&ids, &scores, &dense, None, 1)?[0];
            assert!(row.trace.bm25_sharp);
        }
        scores.fill(0.);
        let row =
            &GateOptions::default()
                .fuse_with_coverage(&ids, &scores, &dense, None, 1, |_| Some((1., false)))?[0];
        assert_eq!(row.regime, RetrievalRegime::Blind);
        Ok(())
    }

    #[test]
    fn dense_leader_survives_unrelated_lexical_pool_and_weak_peak() -> Result<()> {
        let ids: Vec<_> = (0..64).map(|i| PointerId([i; 16])).collect();
        let mut lexical = vec![0.; ids.len()];
        lexical[..32].fill(10.);
        let mut dense = vec![0.5; ids.len()];
        dense[63] = 0.51;
        let rank = |scores: &[f64], coverage| {
            GateOptions::default()
                .fuse_with_coverage(&ids, scores, &dense, None, 1, |_| Some((coverage, false)))
        };
        assert_eq!(rank(&lexical, 0.1)?[0].hit.pointer_id, ids[63]);
        assert_eq!(rank(&lexical, 0.8)?[0].regime, RetrievalRegime::Saturated);
        lexical.fill(0.);
        lexical[0] = 2.;
        let hit = &rank(&lexical, 1.)?[0];
        assert_eq!(hit.regime, RetrievalRegime::Blind);
        assert_eq!(hit.hit.pointer_id, ids[63]);
        Ok(())
    }

    #[test]
    fn inactive_dense_preserves_positive_key_a2_lexical_scores() -> Result<()> {
        // A1-H2: projector-mismatched KeyA2Hybrid packs with coverage = None and
        // scores in [0, 1] < tau_low must not be zeroed by blind_w_bm25 = 0.0.
        let ids = [
            PointerId([0; 16]),
            PointerId([1; 16]),
            PointerId([2; 16]),
            PointerId([3; 16]),
        ];
        let bm = [0.6, 0.0, 0.0, 0.0];
        let dense = [0.0; 4];
        let matched = [false; 4];
        let aliases = [false; 4];
        let rows = GateOptions::default().fuse_with_coverage(
            &ids,
            &bm,
            &dense,
            Some((&matched, &aliases)),
            4,
            |_| None,
        )?;
        assert_eq!(rows[0].hit.pointer_id, ids[0]);
        assert_eq!(rows[0].regime, RetrievalRegime::Sharp);
        assert!(rows[0].hit.hybrid_score > 0.99);
        assert_eq!(rows[1].hit.hybrid_score, 0.0);
        Ok(())
    }
}
