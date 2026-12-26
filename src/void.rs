// SPDX-License-Identifier: MIT
//! Query-level evidence of missing knowledge. Scores do not filter search hits.
use crate::{Error, Result};

/// Starting point for corpus-specific calibration. AUROC does not imply a fitted cutoff.
pub const DEFAULT_HEURISTIC_VOID_THRESHOLD: f32 = -2.0;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EpistemicVoidSignal {
    /// Top lexical score, IDF-scaled across the selected packs.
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
