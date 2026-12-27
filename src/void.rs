// SPDX-License-Identifier: MIT
//! Query-level evidence of missing knowledge. Scores do not filter search hits.
use crate::{Error, Result};

fn compound_ids(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_')))
        .map(|s| s.trim_matches(['.', '-', '_']))
        .filter(|s| {
            s.rsplit_once(['.', '-', '_'])
                .is_some_and(|(_, tail)| tail.bytes().any(|b| b.is_ascii_digit()))
        })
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
        self.presence_score -= 2. * (1. - coverage);
        self.void_score = -self.presence_score;
    }

    /// Refine a signal using an already verified source span. Legacy postings
    /// split punctuation and cannot distinguish all dotted version numbers.
    pub fn with_identifier_text(mut self, query: &str, evidence: &str) -> Self {
        let keys: std::collections::BTreeSet<_> =
            compound_ids(query).map(str::to_ascii_lowercase).collect();
        if !keys.is_empty() {
            let mut missing = keys.clone();
            for value in compound_ids(evidence) {
                missing.remove(&value.to_ascii_lowercase());
            }
            self.apply_identifier_coverage(1. - missing.len() as f32 / keys.len() as f32);
        }
        self
    }

    pub(crate) fn verify_compounds(
        self,
        query: &str,
        record: &crate::PointerRecord,
        policy: &crate::RootPolicy,
    ) -> Result<Self> {
        if compound_ids(query).next().is_none() {
            return Ok(self);
        }
        let bytes = crate::bm25::verified_span(record, policy)?;
        Ok(self.with_identifier_text(query, &String::from_utf8_lossy(&bytes)))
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
