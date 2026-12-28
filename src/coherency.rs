// SPDX-License-Identifier: MIT
//! `< 50 us` Cache Coherency (`dev/ino/size/mtime_ns` Dir-FD fast-path + exact `source_sha256`
//! verification) and Staleness classification.

use crate::error::{Error, Result};
use crate::pointer::{resolve_source_live, PointerRecord, SourceRef};
use crate::posix_io::{RootPolicy, StatHint};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoherencyStatus {
    FreshFastPath {
        elapsed_ns: u64,
    },
    FreshVerifiedHash {
        elapsed_ns: u64,
        updated_hint: Option<StatHint>,
    },
    Stale {
        old_sha256: [u8; 32],
        observed_sha256: [u8; 32],
        elapsed_ns: u64,
    },
    Missing {
        detail: String,
        elapsed_ns: u64,
    },
    Truncated {
        expected_end: u64,
        observed_size: u64,
        elapsed_ns: u64,
    },
    NotRegularFile {
        kind: String,
        elapsed_ns: u64,
    },
    OutsideAllowedRoot {
        elapsed_ns: u64,
    },
}

impl CoherencyStatus {
    pub fn is_fresh(&self) -> bool {
        matches!(
            self,
            CoherencyStatus::FreshFastPath { .. } | CoherencyStatus::FreshVerifiedHash { .. }
        )
    }

    pub fn variant_name(&self) -> &'static str {
        match self {
            CoherencyStatus::FreshFastPath { .. } => "FreshFastPath",
            CoherencyStatus::FreshVerifiedHash { .. } => "FreshVerifiedHash",
            CoherencyStatus::Stale { .. } => "Stale",
            CoherencyStatus::Missing { .. } => "Missing",
            CoherencyStatus::Truncated { .. } => "Truncated",
            CoherencyStatus::NotRegularFile { .. } => "NotRegularFile",
            CoherencyStatus::OutsideAllowedRoot { .. } => "OutsideAllowedRoot",
        }
    }

    pub fn elapsed_us(&self) -> f64 {
        let ns = match self {
            CoherencyStatus::FreshFastPath { elapsed_ns }
            | CoherencyStatus::FreshVerifiedHash { elapsed_ns, .. }
            | CoherencyStatus::Stale { elapsed_ns, .. }
            | CoherencyStatus::Missing { elapsed_ns, .. }
            | CoherencyStatus::Truncated { elapsed_ns, .. }
            | CoherencyStatus::NotRegularFile { elapsed_ns, .. }
            | CoherencyStatus::OutsideAllowedRoot { elapsed_ns } => *elapsed_ns,
        };
        (ns as f64) / 1_000.0
    }
}

/// Checks coherency of `record` strictly via Dir-FD anchored `openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`.
///
/// Confirmed source-state outcomes (`Fresh*`, `Stale`, `Missing`, `Truncated`, `NotRegularFile`,
/// `OutsideAllowedRoot`) are returned as `Ok(CoherencyStatus)`. Unclassified operational I/O or
/// storage errors (`EIO`, `EACCES`, `EMFILE`, etc.) are propagated as `Err(Error)` and NEVER
/// folded into `CoherencyStatus::Missing`.
pub fn check_coherency(
    record: &PointerRecord,
    policy: &RootPolicy,
    force_full_hash: bool,
) -> Result<CoherencyStatus> {
    let t0 = Instant::now();

    if !force_full_hash {
        if let Some(expected_hint) = record.stat_hint {
            let loc_opt = match &record.source {
                SourceRef::LocalFile {
                    root_id,
                    rel_path,
                    byte_end, whole_file,
                    ..
                } => Some((root_id.as_str(), rel_path.as_str(), (!whole_file).then_some(*byte_end))),
                SourceRef::EphemeralArtifact {
                    root_id, rel_path, ..
                } => Some((root_id.as_str(), rel_path.as_str(), None)),
                _ => None,
            };
            if let Some((root_id, rel_path, maybe_end)) = loc_opt {
                match policy.stat_regular_under_root(root_id, rel_path) {
                    Ok(obs_hint) => {
                        if let Some(end) = maybe_end {
                            if obs_hint.size < end {
                                return Ok(CoherencyStatus::Truncated {
                                    expected_end: end,
                                    observed_size: obs_hint.size,
                                    elapsed_ns: t0.elapsed().as_nanos() as u64,
                                });
                            }
                        }
                        if obs_hint == expected_hint {
                            return Ok(CoherencyStatus::FreshFastPath {
                                elapsed_ns: t0.elapsed().as_nanos() as u64,
                            });
                        }
                    }
                    Err(e) => return map_err_to_coherency(e, t0.elapsed().as_nanos() as u64),
                }
            }
        }
    }

    match resolve_source_live(&record.source, policy) {
        Ok(resolved) => {
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            if resolved.observed_sha256 == record.source_sha256 {
                Ok(CoherencyStatus::FreshVerifiedHash {
                    elapsed_ns,
                    updated_hint: resolved.stat_hint,
                })
            } else {
                Ok(CoherencyStatus::Stale {
                    old_sha256: record.source_sha256,
                    observed_sha256: resolved.observed_sha256,
                    elapsed_ns,
                })
            }
        }
        Err(e) => map_err_to_coherency(e, t0.elapsed().as_nanos() as u64),
    }
}

fn map_err_to_coherency(err: Error, elapsed_ns: u64) -> Result<CoherencyStatus> {
    match err {
        Error::SourceMissing { detail, .. } => Ok(CoherencyStatus::Missing { detail, elapsed_ns }),
        Error::SourceTruncated {
            expected_end,
            observed_size,
            ..
        } => Ok(CoherencyStatus::Truncated {
            expected_end,
            observed_size,
            elapsed_ns,
        }),
        Error::NotRegularFile { kind, .. } => Ok(CoherencyStatus::NotRegularFile { kind, elapsed_ns }),
        Error::PathOutsideAllowedRoot { .. } => Ok(CoherencyStatus::OutsideAllowedRoot { elapsed_ns }),
        // Operational I/O / storage failures (EIO, EACCES, EMFILE, etc.) MUST propagate so
        // callers never tombstone or compact a healthy pointer on transient read errors!
        other => Err(other),
    }
}

#[derive(Debug, Clone)]
pub struct LatencySummary {
    pub samples: usize,
    pub min_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub max_us: f64,
}

pub fn summarize_latencies_us(mut values_us: Vec<f64>) -> LatencySummary {
    if values_us.is_empty() {
        return LatencySummary {
            samples: 0,
            min_us: 0.0,
            p50_us: 0.0,
            p95_us: 0.0,
            max_us: 0.0,
        };
    }
    values_us.sort_by(|a, b| a.total_cmp(b));
    let n = values_us.len();
    let p50_idx = (n.saturating_sub(1)) / 2;
    let p95_idx = ((n.saturating_mul(95)) / 100).min(n.saturating_sub(1));
    LatencySummary {
        samples: n,
        min_us: values_us[0],
        p50_us: values_us[p50_idx],
        p95_us: values_us[p95_idx],
        max_us: values_us[n - 1],
    }
}
