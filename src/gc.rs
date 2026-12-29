// SPDX-License-Identifier: MIT
//! Lazy WeakRef Self-Healing Garbage Collection (`tombstone_pointer`, crash-safe
//! `promote_to_pinned_clipping`, and refcount-safe `gc_sweep` with configurable
//! `EphemeralArtifact` trial period & content-addressed `PinnedClipping` deduplication).

use crate::coherency::{check_coherency, CoherencyStatus};
use crate::error::{Error, Result};
use crate::hash::{hex_encode, sha256_bytes};
use crate::index::PointerIndex;
use crate::pointer::{
    encode_pinned_clipping_blob, parse_pinned_clipping, ArtifactLifecycle, PointerId, PointerState,
    SourceRef,
};
use crate::posix_io::{validate_bare_filename, RootPolicy, ROOT_CLIPPINGS};
use crate::tiers::WarmCacheManager;
use crate::FoveaBackend;
use std::collections::HashSet;
use std::path::PathBuf;

/// Configurable trial period & Ebbinghaus promotion thresholds for `EphemeralArtifact` pointers.
#[derive(Debug, Clone)]
pub struct EphemeralPolicy {
    pub clippings_dir: PathBuf,
    /// Number of logical engine steps before an unpinned ephemeral artifact expires (`0` disables step expiry).
    pub ephemeral_trial_steps: u64,
    /// Wall-clock TTL in nanoseconds before an unpinned ephemeral artifact expires (`0` disables TTL expiry).
    pub ephemeral_trial_ttl_ns: u64,
    /// Minimum `access_count` required for automatic Ebbinghaus promotion to `PinnedClipping`.
    pub promote_min_accesses: u32,
    /// Minimum `peak_gaze_mass` required for automatic Ebbinghaus promotion to `PinnedClipping`.
    pub promote_min_gaze: f32,
}

impl EphemeralPolicy {
    pub fn with_clippings_dir(clippings_dir: PathBuf) -> Self {
        Self {
            clippings_dir,
            ephemeral_trial_steps: 20,
            ephemeral_trial_ttl_ns: 3_600_000_000_000, // 1 hour
            promote_min_accesses: 3,
            promote_min_gaze: 0.15,
        }
    }

    pub fn earns_ebbinghaus_promotion(&self, access_count: u32, peak_gaze_mass: f32) -> bool {
        peak_gaze_mass.is_finite()
            && access_count >= self.promote_min_accesses
            && peak_gaze_mass >= self.promote_min_gaze
    }

    pub fn is_trial_expired(
        &self,
        created_step: u64,
        current_step: u64,
        captured_at_ns: u64,
        now_ns: u64,
    ) -> bool {
        let steps_expired = self.ephemeral_trial_steps > 0
            && current_step.saturating_sub(created_step) >= self.ephemeral_trial_steps;
        let ttl_expired = self.ephemeral_trial_ttl_ns > 0
            && now_ns.saturating_sub(captured_at_ns) >= self.ephemeral_trial_ttl_ns;
        steps_expired || ttl_expired
    }
}

#[derive(Debug, Clone, Default)]
pub struct GcStats {
    pub scanned: usize,
    pub tombstoned: usize,
    pub hot_evicted: usize,
    pub warm_removed: usize,
    pub compacted_tombstones: usize,
    pub reclaimed_bytes: u64,
    pub live_remaining: usize,
    pub ephemeral_protected: usize,
    pub promoted_to_clipping: usize,
    pub ephemeral_reaped: usize,
    pub clippings_pruned: usize,
}

#[derive(Debug, Clone, Default)]
pub struct TombstoneEffect {
    pub newly_tombstoned: bool,
    pub hot_evicted: usize,
    pub warm_removed: usize,
    pub reclaimed_bytes: u64,
}

/// Returns true iff two `(root_id, rel_path)` pairs refer to the same physical directory entry,
/// resolved by canonical `(parent_dev, parent_ino, leaf_name)` so aliased or overlapping logical
/// roots (e.g. `"workspace"` and `"ephemeral"` pointing to the same dir or parent/subdir) never
/// collide and unlink a shared file prematurely. Falls back safely if a parent is missing or
/// temporarily unreadable.
fn same_canonical_path_entry(
    policy: &RootPolicy,
    root_a: &str,
    rel_a: &str,
    ident_a: Option<&(u64, u64, String)>,
    root_b: &str,
    rel_b: &str,
) -> bool {
    if root_a == root_b && rel_a == rel_b {
        return true;
    }
    match (ident_a, policy.canonical_parent_leaf_identity(root_b, rel_b)) {
        (Some(ia), Ok(ib)) => return *ia == ib,
        (_, Err(Error::Io { .. })) => {
            // Operational read error resolving candidate parent: conservatively treat as shared
            // if leaf names match so a transient storage error cannot trigger premature unlink!
            let leaf_a = rel_a.rsplit('/').next().unwrap_or(rel_a);
            let leaf_b = rel_b.rsplit('/').next().unwrap_or(rel_b);
            if leaf_a == leaf_b {
                return true;
            }
        }
        _ => {}
    }
    // Fallback when a parent directory is absent: compare canonical root path + normalized rel_path
    if let (Some(pa), Some(pb)) = (policy.root_path(root_a), policy.root_path(root_b)) {
        if pa.join(rel_a) == pb.join(rel_b) {
            return true;
        }
    }
    false
}

/// Returns true iff ANY OTHER live (non-tombstoned) unpromoted `Ephemeral` pointer in `index`
/// still references the same physical `(parent_dev, parent_ino, leaf_name)` as
/// `(target_root, target_rel)` (accounting for aliased and overlapping logical root IDs!).
fn other_live_ephemeral_references_path(
    index: &PointerIndex,
    policy: &RootPolicy,
    exclude_id: PointerId,
    target_root: &str,
    target_rel: &str,
) -> bool {
    let target_ident = policy
        .canonical_parent_leaf_identity(target_root, target_rel)
        .ok();
    index.records().iter().any(|r| {
        if r.pointer_id == exclude_id || matches!(r.state, PointerState::Tombstoned) {
            return false;
        }
        match &r.source {
            SourceRef::EphemeralArtifact {
                root_id,
                rel_path,
                lifecycle: ArtifactLifecycle::Ephemeral,
                ..
            } => same_canonical_path_entry(
                policy,
                target_root,
                target_rel,
                target_ident.as_ref(),
                root_id,
                rel_path,
            ),
            _ => false,
        }
    })
}

/// Classifies whether an error from `promote_to_pinned_clipping` indicates a missing/corrupt source
/// (eligible for tombstoning) vs a transient storage/commit error (must preserve the healthy pointer!).
fn is_source_corruption_error(err: &Error) -> bool {
    matches!(
        err,
        Error::SourceMissing { .. }
            | Error::SourceTruncated { .. }
            | Error::NotRegularFile { .. }
            | Error::PathOutsideAllowedRoot { .. }
            | Error::IntegrityMismatch { .. }
            | Error::CorruptFormat(_)
    )
}

/// Tombstones a single pointer immediately, evicting any linked Hot Band-1 KV slot
/// and removing any Warm Disk CKVP file strictly inside `ROOT_WARM_CACHE`.
/// Checks warm `unlinkat` errors and preserves warm tracking if removal fails.
pub fn tombstone_pointer(
    fovea: &mut impl FoveaBackend,
    index: &mut PointerIndex,
    warm: &mut WarmCacheManager,
    policy: &RootPolicy,
    pointer_id: PointerId,
) -> Result<TombstoneEffect> {
    let mut eff = TombstoneEffect::default();
    let prev_state = match index.get(&pointer_id) {
        Some(rec) => {
            if matches!(rec.state, PointerState::Tombstoned) {
                return Ok(eff);
            }
            rec.state.clone()
        }
        None => return Ok(eff),
    };

    match &prev_state {
        PointerState::HotKv { page_id, .. } => {
            if fovea.pool_evict(page_id).is_ok() {
                eff.hot_evicted = 1;
            }
        }
        PointerState::WarmDiskKv { ckvp_filename, .. } => {
            let b = warm.remove_warm_by_filename(&pointer_id, ckvp_filename, policy)?;
            if b > 0 {
                eff.warm_removed = 1;
                eff.reclaimed_bytes = eff.reclaimed_bytes.saturating_add(b);
            }
        }
        _ => {}
    }

    let extra = warm.remove_warm(&pointer_id, policy)?;
    if extra > 0 {
        eff.warm_removed = eff.warm_removed.saturating_add(1);
        eff.reclaimed_bytes = eff.reclaimed_bytes.saturating_add(extra);
    }

    if let Some(rec) = index.get_mut(&pointer_id) {
        rec.state = PointerState::Tombstoned;
        eff.newly_tombstoned = true;
    }

    Ok(eff)
}

/// Crash-safe promotion of an `EphemeralArtifact` (`Ephemeral` -> `PinnedClipping`):
/// 1. Reads and verifies transient ephemeral file via Dir-FD `openat(O_NOFOLLOW)`.
/// 2. Deduplicates the immutable content-addressed `ANMC0001` body blob at
///    `clippings/<body_sha256>.clip` (without storing or clobbering any pointer's provenance;
///    atomic write with checked `fsync(parent_dir_fd)` only if not already verified on disk).
/// 3. Updates this pointer's `SourceRef` in memory (keeping its own `(origin_uri, captured_at_ns)`).
/// 4. If `index_loc` is configured, atomically commits the updated `ANMP0002` index BEFORE
///    removing the transient file (rolling back in-memory state if index commit fails!).
/// 5. ONLY when `index_loc.is_some()` AND ZERO other live unpromoted `Ephemeral` pointers still
///    reference `(old_root, old_rel)`, unlinks the transient ephemeral file via Dir-FD `unlinkat`!
///    (When `index_loc` is `None`, retains the transient file intact so provenance is never lost!)
pub fn promote_to_pinned_clipping(
    index: &mut PointerIndex,
    policy: &RootPolicy,
    pointer_id: PointerId,
    index_loc: Option<(&str, &str)>,
) -> Result<String> {
    let (old_root, old_rel, origin_uri, captured_at_ns, lifecycle, expected_sha256, old_stat_hint) =
        match index.get(&pointer_id) {
            Some(rec) => match &rec.source {
                SourceRef::EphemeralArtifact {
                    root_id,
                    rel_path,
                    origin_uri,
                    captured_at_ns,
                    lifecycle,
                    expected_sha256,
                } => (
                    root_id.clone(),
                    rel_path.clone(),
                    origin_uri.clone(),
                    *captured_at_ns,
                    *lifecycle,
                    *expected_sha256,
                    rec.stat_hint,
                ),
                _ => {
                    return Err(Error::InvalidArg(format!(
                        "pointer {} is not an EphemeralArtifact",
                        pointer_id.to_hex()
                    )));
                }
            },
            None => return Err(Error::NotFound(pointer_id.to_hex())),
        };

    if lifecycle == ArtifactLifecycle::PinnedClipping {
        return Ok(old_rel);
    }

    let (raw_bytes, _hint) = policy.read_all_under_root(&old_root, &old_rel)?;
    let actual_sha = sha256_bytes(&raw_bytes);
    if actual_sha != expected_sha256 {
        return Err(Error::IntegrityMismatch {
            context: format!("promote EphemeralArtifact {old_root}:{old_rel}"),
            expected: hex_encode(&expected_sha256),
            observed: hex_encode(&actual_sha),
        });
    }

    let clip_filename = format!("{}.clip", hex_encode(&expected_sha256));
    let _ = validate_bare_filename(&clip_filename)?;

    // Deduplicated immutable body blob: reuse if already present & cryptographically valid,
    // otherwise write atomically (with checked tmp + dir fsync) strictly inside ROOT_CLIPPINGS.
    // On clip reuse / retry after a prior failed dir sync, explicitly `fsync` ROOT_CLIPPINGS
    // BEFORE committing the index or unlinking the transient file!
    let existing_valid = match policy.read_all_under_root(ROOT_CLIPPINGS, &clip_filename) {
        Ok((b, _)) => parse_pinned_clipping(&b)
            .map(|p| p.source_sha256 == expected_sha256)
            .unwrap_or(false),
        Err(Error::SourceMissing { .. }) => false,
        Err(op_err) => return Err(op_err),
    };

    if existing_valid {
        policy.sync_root_dir(ROOT_CLIPPINGS)?;
    } else {
        let encoded = encode_pinned_clipping_blob(&expected_sha256, &raw_bytes);
        policy.atomic_write_under_root(ROOT_CLIPPINGS, &clip_filename, &encoded)?;
    }
    let clip_hint = policy.stat_regular_under_root(ROOT_CLIPPINGS, &clip_filename)?;

    let rollback_source = SourceRef::EphemeralArtifact {
        root_id: old_root.clone(),
        rel_path: old_rel.clone(),
        origin_uri: origin_uri.clone(),
        captured_at_ns,
        lifecycle: ArtifactLifecycle::Ephemeral,
        expected_sha256,
    };

    if let Some(rec) = index.get_mut(&pointer_id) {
        rec.source = SourceRef::EphemeralArtifact {
            root_id: ROOT_CLIPPINGS.to_string(),
            rel_path: clip_filename.clone(),
            origin_uri,
            captured_at_ns,
            lifecycle: ArtifactLifecycle::PinnedClipping,
            expected_sha256,
        };
        rec.stat_hint = Some(clip_hint);
    }

    // Commit updated ANMP0002 index BEFORE considering transient unlink!
    if let Some((idx_root, idx_rel)) = index_loc {
        if let Err(e) = index.save_atomic_under_root(policy, idx_root, idx_rel) {
            if let Some(rec) = index.get_mut(&pointer_id) {
                rec.source = rollback_source;
                rec.stat_hint = old_stat_hint;
            }
            return Err(e);
        }

        // Only unlink transient when durable index commit succeeded, no other live unpromoted
        // Ephemeral pointer still shares the canonical `(parent_dev, parent_ino, leaf_name)`,
        // and the transient does not alias the durable `.clip` file itself!
        let shared_by_other =
            other_live_ephemeral_references_path(index, policy, pointer_id, &old_root, &old_rel);
        let old_ident = policy
            .canonical_parent_leaf_identity(&old_root, &old_rel)
            .ok();
        let aliases_clip = same_canonical_path_entry(
            policy,
            &old_root,
            &old_rel,
            old_ident.as_ref(),
            ROOT_CLIPPINGS,
            &clip_filename,
        );
        if !shared_by_other && !aliases_clip {
            let _ = policy.unlink_under_root(&old_root, &old_rel);
        }
    }
    // When `index_loc` is `None` (persistence disabled), retain transient file intact!

    Ok(clip_filename)
}

/// Refcount-safe garbage collection for `ROOT_CLIPPINGS`: unlinks any `<sha256>.clip` blob
/// ONLY when ZERO live `PinnedClipping` pointers reference it (enumerated via `fdopendir`).
pub fn prune_unreferenced_clippings(
    index: &PointerIndex,
    policy: &RootPolicy,
) -> Result<(usize, u64)> {
    let mut referenced: HashSet<String> = HashSet::new();
    for rec in index.records() {
        if matches!(rec.state, PointerState::Tombstoned) {
            continue;
        }
        if let SourceRef::EphemeralArtifact {
            root_id,
            rel_path,
            lifecycle: ArtifactLifecycle::PinnedClipping,
            ..
        } = &rec.source
        {
            if root_id == ROOT_CLIPPINGS {
                referenced.insert(rel_path.clone());
            }
        }
    }

    let mut pruned = 0usize;
    let mut reclaimed = 0u64;
    let files = policy.list_regular_files_in_root(ROOT_CLIPPINGS)?;
    for (name, _sz) in files {
        if !name.ends_with(".clip") {
            continue;
        }
        if !referenced.contains(&name) {
            let bytes = policy.unlink_bare_in_root(ROOT_CLIPPINGS, &name)?;
            pruned = pruned.saturating_add(1);
            reclaimed = reclaimed.saturating_add(bytes);
        }
    }
    Ok((pruned, reclaimed))
}

/// Explicit full WeakRef GC sweep with `EphemeralArtifact` trial protection, crash-safe
/// Ebbinghaus `PinnedClipping` promotion (preserving healthy pointers on storage/commit errors!),
/// shared-transient refcount checks, refcount-safe clipping cleanup, and trial-expiry reaping.
#[allow(clippy::too_many_arguments)]
pub fn gc_sweep(
    fovea: &mut impl FoveaBackend,
    index: &mut PointerIndex,
    warm: &mut WarmCacheManager,
    policy: &RootPolicy,
    ep: &EphemeralPolicy,
    current_step: u64,
    now_ns: u64,
    index_loc: Option<(&str, &str)>,
) -> Result<GcStats> {
    gc_sweep_with_diff_sources(
        fovea, index, warm, policy, ep, current_step, now_ns, index_loc, &mut HashSet::new(),
    )
}

/// Remove invalidated diff inputs from the caller's set during the existing coherency pass.
/// Keep non-ephemeral stale pointers available to the normal revision refresh path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gc_sweep_with_diff_sources(
    fovea: &mut impl FoveaBackend,
    index: &mut PointerIndex,
    warm: &mut WarmCacheManager,
    policy: &RootPolicy,
    ep: &EphemeralPolicy,
    current_step: u64,
    now_ns: u64,
    index_loc: Option<(&str, &str)>,
    diff_sources: &mut HashSet<PointerId>,
) -> Result<GcStats> {
    let mut stats = GcStats::default();
    let ids: Vec<PointerId> = index.records().iter().map(|r| r.pointer_id).collect();
    stats.scanned = ids.len();

    for id in ids {
        let rec_snap = match index.get(&id) {
            Some(r) if !matches!(r.state, PointerState::Tombstoned) => r.clone(),
            _ => continue,
        };

        let is_ephemeral_src = matches!(rec_snap.source, SourceRef::EphemeralArtifact { .. });
        // Propagate operational I/O errors (EIO, EACCES, EMFILE, etc.) immediately WITHOUT
        // tombstoning or compacting a healthy pointer!
        let status = check_coherency(&rec_snap, policy, is_ephemeral_src || diff_sources.contains(&id))?;
        if !status.is_fresh() {
            diff_sources.remove(&id);
        }
        let is_dangling = matches!(
            status,
            CoherencyStatus::Missing { .. }
                | CoherencyStatus::Truncated { .. }
                | CoherencyStatus::NotRegularFile { .. }
                | CoherencyStatus::OutsideAllowedRoot { .. }
        ) || (is_ephemeral_src && matches!(status, CoherencyStatus::Stale { .. }));

        if is_dangling {
            let eff = tombstone_pointer(fovea, index, warm, policy, id)?;
            if eff.newly_tombstoned {
                stats.tombstoned = stats.tombstoned.saturating_add(1);
            }
            stats.hot_evicted = stats.hot_evicted.saturating_add(eff.hot_evicted);
            stats.warm_removed = stats.warm_removed.saturating_add(eff.warm_removed);
            stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(eff.reclaimed_bytes);
            continue;
        }

        if let SourceRef::EphemeralArtifact {
            root_id,
            rel_path,
            captured_at_ns,
            lifecycle: ArtifactLifecycle::Ephemeral,
            ..
        } = &rec_snap.source
        {
            if ep.earns_ebbinghaus_promotion(rec_snap.access_count, rec_snap.peak_gaze_mass) {
                match promote_to_pinned_clipping(index, policy, id, index_loc) {
                    Ok(_) => {
                        stats.promoted_to_clipping = stats.promoted_to_clipping.saturating_add(1);
                    }
                    Err(err) if is_source_corruption_error(&err) => {
                        let eff = tombstone_pointer(fovea, index, warm, policy, id)?;
                        if eff.newly_tombstoned {
                            stats.tombstoned = stats.tombstoned.saturating_add(1);
                        }
                        stats.hot_evicted = stats.hot_evicted.saturating_add(eff.hot_evicted);
                        stats.warm_removed = stats.warm_removed.saturating_add(eff.warm_removed);
                        stats.reclaimed_bytes =
                            stats.reclaimed_bytes.saturating_add(eff.reclaimed_bytes);
                    }
                    Err(storage_err) => {
                        // NEVER tombstone or compact a healthy pointer on storage/commit failure:
                        // `promote_to_pinned_clipping` already rolled back in-memory state and kept
                        // the transient intact — propagate so caller/next sweep can cleanly retry.
                        return Err(storage_err);
                    }
                }
            } else if ep.is_trial_expired(rec_snap.created_step, current_step, *captured_at_ns, now_ns) {
                let eff = tombstone_pointer(fovea, index, warm, policy, id)?;
                if eff.newly_tombstoned {
                    stats.tombstoned = stats.tombstoned.saturating_add(1);
                }
                stats.hot_evicted = stats.hot_evicted.saturating_add(eff.hot_evicted);
                stats.warm_removed = stats.warm_removed.saturating_add(eff.warm_removed);
                stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(eff.reclaimed_bytes);
                let shared_by_other =
                    other_live_ephemeral_references_path(index, policy, id, root_id, rel_path);
                if !shared_by_other {
                    let sz = policy.unlink_under_root(root_id, rel_path)?;
                    stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(sz);
                }
                stats.ephemeral_reaped = stats.ephemeral_reaped.saturating_add(1);
            } else {
                stats.ephemeral_protected = stats.ephemeral_protected.saturating_add(1);
            }
        }
    }

    let (orphan_cnt, orphan_bytes) = warm.prune_orphaned_files(index, policy)?;
    stats.warm_removed = stats.warm_removed.saturating_add(orphan_cnt as usize);
    stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(orphan_bytes);

    let (clip_pruned, clip_bytes) = prune_unreferenced_clippings(index, policy)?;
    stats.clippings_pruned = clip_pruned;
    stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(clip_bytes);

    stats.compacted_tombstones = index.compact_tombstones();
    stats.live_remaining = index.len();

    if let Some((idx_root, idx_rel)) = index_loc {
        let _ = index.save_atomic_under_root(policy, idx_root, idx_rel)?;
    }

    Ok(stats)
}
