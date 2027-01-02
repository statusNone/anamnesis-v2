// SPDX-License-Identifier: MIT
//! Query-level evidence of missing knowledge. Scores do not filter search hits.
use crate::{Error, Result};

pub(crate) fn compound_ids(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_')))
        .map(|s| s.trim_matches(['.', '-', '_']))
        .filter(|s| s.contains(['.', '-', '_']) && s.bytes().any(|b| b.is_ascii_digit()))
}

/// Starting point for corpus-specific calibration. AUROC does not imply a fitted cutoff.
pub const DEFAULT_HEURISTIC_VOID_THRESHOLD: f32 = -2.0;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EpistemicVoidSignal {
    /// Top lexical score in the search corpus.
    pub bm25_peak: f32,
    /// Maximum dense similarity across all candidates, before saturation pooling.
    pub dense_peak: f32,
    pub z_bm25: f32,
    pub z_dense: f32,
    pub channels_disagree: bool,
    pub presence_score: f32,
    /// Negative presence score. Higher values indicate weaker evidence.
    pub void_score: f32,
}
impl EpistemicVoidSignal {
    /// Passing raw isolated lexical peaks reproduces the benchmark score definition.
    pub fn from_scores(
        bm25_peak: f32,
        dense_peak: f32,
        z_bm25: f32,
        z_dense: f32,
        channels_disagree: bool,
    ) -> Result<Self> {
        if bm25_peak < 0.
            || [bm25_peak, dense_peak, z_bm25, z_dense]
                .iter()
                .any(|x| !x.is_finite())
        {
            return Err(Error::InvalidArg("invalid evidence scores".into()));
        }
        let presence_score = (f64::from(bm25_peak) / 12. + 2. * f64::from(dense_peak.max(0.))
            - if channels_disagree { 0.5 } else { 0. }) as f32;
        if !presence_score.is_finite() {
            return Err(Error::InvalidArg("evidence score overflow".into()));
        }
        Ok(Self {
            bm25_peak,
            dense_peak,
            z_bm25,
            z_dense,
            channels_disagree,
            presence_score,
            void_score: -presence_score,
        })
    }
    pub(crate) fn apply_identifier_coverage(&mut self, coverage: f32) {
        // Missing all keys offsets a unit positive dense peak.
        let base = (f64::from(self.bm25_peak) / 12. + 2. * f64::from(self.dense_peak.max(0.))
            - if self.channels_disagree { 0.5 } else { 0. }) as f32;
        self.presence_score = base - 2. * (1. - coverage.clamp(0., 1.));
        self.void_score = -self.presence_score;
    }

    /// Refine a signal using an already verified source span. Legacy postings
    /// split punctuation and cannot distinguish all dotted version numbers.
    pub fn with_identifier_text(mut self, query: &str, evidence: &str) -> Self {
        self.apply_identifier_coverage(crate::Bm25Index::standalone_identifier_coverage(
            query, evidence,
        ));
        self
    }

    /// Refine a signal with an externally computed identifier coverage fraction in `[0, 1]`.
    pub fn with_identifier_coverage(mut self, coverage: f32) -> Self {
        self.apply_identifier_coverage(coverage);
        self
    }

    pub(crate) fn verify_compounds(
        mut self,
        query: &str,
        index: &crate::PointerIndex,
        id: crate::PointerId,
        policy: &crate::RootPolicy,
        corpus: Option<&crate::bm25::QueryStats>,
    ) -> Result<Self> {
        if compound_ids(query).next().is_some() {
            if let Some((doc, record)) = index.live().enumerate().find(|(_, r)| r.pointer_id == id)
            {
                let bytes = crate::bm25::verified_span(record, policy)?;
                self.apply_identifier_coverage(index.bm25_index().identifier_coverage_with_text(
                    doc,
                    query,
                    corpus,
                    Some(&String::from_utf8_lossy(&bytes)),
                    true,
                ));
            }
        }
        Ok(self)
    }

    pub fn is_void(&self, threshold: f32) -> bool {
        self.is_likely_void(threshold)
    }

    pub fn is_likely_void(&self, threshold: f32) -> bool {
        threshold.is_finite() && self.void_score >= threshold
    }
    pub(crate) fn from_rows(
        bm: &[f64],
        dense: &[f32],
        matched: &[bool],
        trace: Option<crate::GateTrace>,
    ) -> Result<Self> {
        let peak = bm.iter().copied().fold(0., f64::max) as f32;
        let semantic = dense
            .iter()
            .zip(matched)
            .filter(|(_, m)| **m)
            .map(|(&d, _)| d)
            .reduce(f32::max)
            .unwrap_or_default();
        Self::from_scores(
            peak,
            semantic,
            trace.map_or(0., |t| t.z_bm25 as f32),
            trace.map_or(0., |t| t.z_jepa as f32),
            trace.is_some_and(|t| t.channels_disagree),
        )
    }
}

#[derive(Debug, Clone, Default)]
pub enum VoidGatePolicy {
    #[default]
    Off,
    Advisory { threshold:f32 },
    AbstainOnVoid { threshold:f32, abstain_text:String },
}
