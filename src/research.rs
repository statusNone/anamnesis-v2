// SPDX-License-Identifier: MIT
//! Opt-in retrieval and signature sampling controls.
use crate::{Error, Result};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RetrievalMode {
    #[default]
    Bm25Hybrid,
    DenseOnly,
    Bm25Only,
    KeyA2Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IngestWsigMode {
    #[default]
    ChunkMean,
    SubAnchors(u8),
    None,
}

impl IngestWsigMode {
    pub fn validate(self) -> Result<()> {
        if matches!(self, Self::SubAnchors(n) if !(1..=4).contains(&n)) {
            return Err(Error::InvalidArg("expected one to four sub-anchors".into()));
        }
        Ok(())
    }
}

/// Exactly `count` nonempty ranges, balanced by Unicode scalar count.
pub fn sub_anchor_ranges_utf8(text: &str, count: u8) -> Result<Vec<Range<usize>>> {
    IngestWsigMode::SubAnchors(count).validate()?;
    let count = usize::from(count);
    let len = text.chars().count();
    if len < count {
        return Err(Error::InvalidArg(
            "too few characters for sub-anchors".into(),
        ));
    }
    let mut chars = text.chars();
    let mut end = 0;
    Ok((0..count)
        .map(|i| {
            let start = end;
            let n = len / count + usize::from(i < len % count);
            end += chars.by_ref().take(n).map(char::len_utf8).sum::<usize>();
            start..end
        })
        .collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RecallWsigCapture {
    #[default]
    Off,
    OnEpistemicClick {
        min_lock_delta: f64,
        min_gap_drop: f64,
    },
    OnEntropyDrop {
        max_nats: f64,
    },
    AtTokenOffset(usize),
    OnEos,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WsigCapturePolicy {
    pub ingest: IngestWsigMode,
    pub recall: RecallWsigCapture,
    pub layer_override: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ResearchOptions {
    pub retrieval_mode: RetrievalMode,
    pub wsig_capture: WsigCapturePolicy,
}

/// One step of a generation. Absent probe readings cannot produce a click.
#[derive(Debug, Clone, Copy, Default)]
pub struct CaptureStepSample {
    pub step: usize,
    pub eog: bool,
    pub entropy_h: Option<f64>,
    /// (p_gap, p_lock) from a valid epistemic head.
    pub epistemic: Option<(f64, f64)>,
}

/// Per-answer latch. Reset to Pending at the start of generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaptureDecision {
    #[default]
    Pending,
    Captured,
}

impl WsigCapturePolicy {
    pub fn validate(&self) -> Result<()> {
        self.ingest.validate()?;
        let valid = |v: f64| v.is_finite() && v >= 0.;
        let ok = match self.recall {
            RecallWsigCapture::OnEpistemicClick {
                min_lock_delta,
                min_gap_drop,
            } => valid(min_lock_delta) && valid(min_gap_drop),
            RecallWsigCapture::OnEntropyDrop { max_nats } => valid(max_nats),
            _ => true,
        };
        if !ok || self.layer_override.is_some_and(|n| n > i32::MAX as u32) {
            return Err(Error::InvalidArg("invalid signature capture policy".into()));
        }
        Ok(())
    }

    pub fn should_capture_step(
        &self,
        prev: Option<&CaptureStepSample>,
        cur: &CaptureStepSample,
    ) -> Result<bool> {
        self.validate()?;
        Ok(match self.recall {
            RecallWsigCapture::Off => false,
            RecallWsigCapture::OnEos => cur.eog,
            RecallWsigCapture::AtTokenOffset(offset) => cur.step == offset,
            RecallWsigCapture::OnEntropyDrop { max_nats } => match cur.entropy_h {
                Some(h) if !h.is_finite() || h < 0. => {
                    return Err(Error::InvalidArg("invalid entropy".into()))
                }
                Some(h) => !cur.eog && h <= max_nats,
                None => false,
            },
            RecallWsigCapture::OnEpistemicClick {
                min_lock_delta,
                min_gap_drop,
            } => {
                let before = prev.and_then(|p| p.epistemic);
                for (gap, lock) in [before, cur.epistemic].into_iter().flatten() {
                    if !(0.0..=1.).contains(&gap) || !(0.0..=1.).contains(&lock) {
                        return Err(Error::InvalidArg("invalid epistemic probabilities".into()));
                    }
                }
                matches!((before, cur.epistemic), (Some((pg, pl)), Some((g, l)))
                    if !cur.eog && prev.is_some_and(|p| !p.eog && p.step.checked_add(1) == Some(cur.step))
                    && pg > pl && l > g && l - pl >= min_lock_delta && pg - g >= min_gap_drop)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use RecallWsigCapture::*;
    #[test]
    fn first_click_offset_entropy_and_terminal() {
        let prev = CaptureStepSample {
            step: 2,
            entropy_h: Some(4.),
            epistemic: Some((0.75, 0.25)),
            eog: false,
        };
        let mut cur = CaptureStepSample {
            step: 3,
            entropy_h: Some(1.),
            epistemic: Some((0.25, 0.75)),
            eog: false,
        };
        let trigger = |mode, prev, cur: &CaptureStepSample| {
            WsigCapturePolicy {
                recall: mode,
                ..Default::default()
            }
            .should_capture_step(prev, cur)
        };
        let click = OnEpistemicClick {
            min_lock_delta: 0.5,
            min_gap_drop: 0.5,
        };
        assert!(trigger(click, Some(&prev), &cur).unwrap());
        assert!(!trigger(click, None, &cur).unwrap());
        assert!(!trigger(
            OnEpistemicClick {
                min_lock_delta: 0.51,
                min_gap_drop: 0.5
            },
            Some(&prev),
            &cur
        )
        .unwrap());
        assert!(trigger(AtTokenOffset(3), None, &cur).unwrap());
        assert!(!trigger(AtTokenOffset(2), None, &cur).unwrap());
        assert!(trigger(OnEntropyDrop { max_nats: 1. }, None, &cur).unwrap());
        assert!(!trigger(Off, None, &cur).unwrap());
        assert!(!trigger(OnEos, None, &cur).unwrap());
        cur.eog = true;
        assert!(trigger(OnEos, None, &cur).unwrap());
        assert!(!trigger(click, Some(&prev), &cur).unwrap());
        assert!(!trigger(OnEntropyDrop { max_nats: 1. }, None, &cur).unwrap());
        cur.eog = false;
        for bad in [f64::NAN, f64::INFINITY, -0.1] {
            for recall in [
                OnEntropyDrop { max_nats: bad },
                OnEpistemicClick {
                    min_lock_delta: bad,
                    min_gap_drop: 0.,
                },
                OnEpistemicClick {
                    min_lock_delta: 0.,
                    min_gap_drop: bad,
                },
            ] {
                assert!(trigger(recall, None, &cur).is_err());
            }
            cur.entropy_h = Some(bad);
            cur.epistemic = Some((bad, 0.5));
            assert!(trigger(OnEntropyDrop { max_nats: 1. }, None, &cur).is_err());
            assert!(trigger(click, Some(&prev), &cur).is_err());
        }
    }

    #[test]
    fn contiguous_unicode_spans_and_preopen_validation() {
        let text = "一a🙂é𝄞z";
        for n in 1..=4 {
            let spans = sub_anchor_ranges_utf8(text, n).unwrap();
            assert_eq!(spans.len(), usize::from(n));
            assert!(spans.iter().all(|r| !r.is_empty()));
            assert_eq!(
                spans.into_iter().map(|r| &text[r]).collect::<String>(),
                text
            );
        }
        for (s, n) in [("", 1), ("x", 2), (text, 0), (text, 5)] {
            assert!(matches!(
                sub_anchor_ranges_utf8(s, n),
                Err(Error::InvalidArg(_))
            ));
        }
        for policy in [
            WsigCapturePolicy {
                ingest: IngestWsigMode::SubAnchors(0),
                ..Default::default()
            },
            WsigCapturePolicy {
                ingest: IngestWsigMode::SubAnchors(5),
                ..Default::default()
            },
            WsigCapturePolicy {
                layer_override: Some(u32::MAX),
                ..Default::default()
            },
        ] {
            let cfg =
                crate::EngineConfig::cpu_default(crate::fovea_kv::Config::new("absent"), "".into());
            assert!(matches!(
                cfg.open_with_research_options(ResearchOptions {
                    wsig_capture: policy,
                    ..Default::default()
                }),
                Err(Error::InvalidArg(_))
            ));
        }
    }
}
