// SPDX-License-Identifier: MIT
//! Three-Tier Bounded KV Cache Manager (Dir-FD Confined + Restart Reconciliation):
//! - Tier 0: Hot Band-1 KV in `fovea-kv` (bounded by `band1_pool_cap` & `band1_max_slots`).
//! - Tier 1: Bounded Warm Disk `CKVP0001` cache (`max_warm_bytes`, bare filenames strictly anchored
//!   to `ROOT_WARM_CACHE` dir FD via `/proc/self/fd/<warm_dir_fd>/<tmp>` save + `renameat`,
//!   single-FD verified `/proc/self/fd/<fd>` load, checked `unlinkat` accounting, and safe
//!   restart reconciliation).
//! - Tier 2: Cold Dormant Pointer (0 KV bytes in RAM AND 0 KV bytes on disk).

use crate::error::{Error, Result};
use crate::hash::{hex_encode, sha256_bytes};
use crate::index::PointerIndex;
use crate::pointer::{PointerId, PointerState};
use crate::posix_io::{path_to_strict_utf8, validate_bare_filename, RootPolicy, ROOT_WARM_CACHE};
use crate::FoveaBackend;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Hard upper bound for a single verified Warm `.ckvp` read (guards against unbounded allocation).
pub const MAX_CKVP_READ_BYTES: u64 = 256 * 1024 * 1024;

/// Explicit three-tier KV eviction & storage policy.
///
/// Setting `max_warm_bytes = 0` enables **Direct Tier-0 Hot <-> Tier-2 Cold Pointer mode**:
/// zero `.ckvp` files are ever written to disk, Hot pool evictions demote straight to
/// `ColdDormant`, and recall wakes up directly from `SourceRef` into Tier-0 Hot KV
/// (recommended for GPU deployments where live Tier-2 re-encode is faster than Warm CKVP I/O).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierPolicy {
    pub max_warm_bytes: u64,
}

impl TierPolicy {
    /// Bounded Tier-1 Warm Disk CKVP cache (`Tier-0 Hot <-> Tier-1 Warm <-> Tier-2 Cold`).
    pub const fn bounded_warm(max_warm_bytes: u64) -> Self {
        Self { max_warm_bytes }
    }

    /// Direct Tier-0 Hot <-> Tier-2 Cold Pointer mode (`max_warm_bytes = 0`; zero `.ckvp` files).
    pub const fn pointer_first_direct() -> Self {
        Self { max_warm_bytes: 0 }
    }

    pub const fn is_direct_tier0_tier2(&self) -> bool {
        self.max_warm_bytes == 0
    }
}

impl Default for TierPolicy {
    fn default() -> Self {
        Self {
            max_warm_bytes: 64 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WarmEntryInfo {
    pub pointer_id: PointerId,
    pub ckvp_filename: String,
    pub ckvp_sha256: [u8; 32],
    pub bytes: u64,
    pub n_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct TierAccounting {
    pub tier0_hot_slots: u32,
    pub tier0_hot_tokens: u32,
    pub tier0_mounted_tokens: u32,
    pub tier0_pool_cap: u32,
    pub tier1_warm_files: usize,
    pub tier1_warm_bytes: u64,
    pub tier1_tracked_bytes: u64,
    pub tier1_max_bytes: u64,
    pub tier2_cold_pointers: usize,
    pub stale_pointers: usize,
    pub tombstoned_pointers: usize,
    pub warm_evictions_to_cold: u64,
}

pub struct WarmCacheManager {
    cache_dir: PathBuf,
    max_warm_bytes: u64,
    entries: HashMap<PointerId, WarmEntryInfo>,
    used_bytes: u64,
    evictions_to_cold: u64,
}

impl WarmCacheManager {
    pub fn new(cache_dir: PathBuf, max_warm_bytes: u64) -> Result<Self> {
        let _ = path_to_strict_utf8(&cache_dir)?;
        fs::create_dir_all(&cache_dir).map_err(|e| Error::Io {
            context: format!("create warm cache dir {}", cache_dir.display()),
            detail: e.to_string(),
        })?;
        let canon = fs::canonicalize(&cache_dir).map_err(|e| Error::Io {
            context: format!("canonicalize warm cache dir {}", cache_dir.display()),
            detail: e.to_string(),
        })?;
        let _ = path_to_strict_utf8(&canon)?;
        Ok(Self {
            cache_dir: canon,
            max_warm_bytes,
            entries: HashMap::new(),
            used_bytes: 0,
            evictions_to_cold: 0,
        })
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    pub fn max_warm_bytes(&self) -> u64 {
        self.max_warm_bytes
    }

    pub fn set_max_warm_bytes(&mut self, cap: u64) {
        self.max_warm_bytes = cap;
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn evictions_to_cold(&self) -> u64 {
        self.evictions_to_cold
    }

    pub fn get(&self, id: &PointerId) -> Option<&WarmEntryInfo> {
        self.entries.get(id)
    }

    pub fn default_ckvp_filename(pointer_id: &PointerId) -> String {
        format!("ptr_{}.ckvp", pointer_id.to_hex())
    }

    /// Per-file CKVP read cap: strictly `<= MAX_CKVP_READ_BYTES` (`256 MiB`) and additionally
    /// bounded by `max_warm_bytes` when non-zero, so a large warm cache cap can never cause a
    /// single file read to allocate more than `MAX_CKVP_READ_BYTES`.
    fn per_file_read_cap(&self) -> u64 {
        if self.max_warm_bytes > 0 {
            self.max_warm_bytes.min(MAX_CKVP_READ_BYTES)
        } else {
            MAX_CKVP_READ_BYTES
        }
    }

    /// Safe restart reconciliation against actual fresh-engine resources (two-phase):
    /// 1. Phase 1 (Read-only validation):
    ///    - Persisted `HotKv` entries are queued to reconcile safely to `ColdDormant` (never blindly
    ///      trusting an unverified file on disk without an independently persisted warm digest).
    ///    - Persisted `WarmDiskKv` entries verify bare filename, regular-file presence inside
    ///      `ROOT_WARM_CACHE`, and exact SHA-256 against the persisted `ckvp_sha256`.
    ///      Confirmed `SourceMissing` (`ENOENT`), `NotRegularFile`, `PathOutsideAllowedRoot`,
    ///      invalid filename, or SHA-256/format mismatch queues a safe downgrade to `ColdDormant`.
    ///      Operational read errors (`EACCES`, `EIO`, `EMFILE`, etc.) propagate IMMEDIATELY BEFORE
    ///      mutating any pointer state or running orphan cleanup so a temporary read failure can
    ///      NEVER cause orphan deletion of a valid CKVP!
    /// 2. Phase 2 (Apply + Cleanup):
    ///    - Applies validated state transitions and exact disk byte tracking.
    ///    - Unlinks unreferenced orphan `.ckvp` files in `ROOT_WARM_CACHE` via Dir-FD `unlinkat`.
    ///    - Enforces `max_warm_bytes` across restart via Ebbinghaus eviction.
    pub fn reconcile_on_reopen(
        &mut self,
        index: &mut PointerIndex,
        policy: &RootPolicy,
        current_step: u64,
    ) -> Result<()> {
        let mut downgrade_to_cold: Vec<PointerId> = Vec::new();
        let mut valid_warm: Vec<(PointerId, WarmEntryInfo)> = Vec::new();
        let mut total_warm_bytes: u64 = 0;

        for rec in index.records() {
            let pid = rec.pointer_id;
            match &rec.state {
                PointerState::HotKv { .. } => {
                    // Never trust an unverified file on disk for HotKv; safely reconcile to ColdDormant.
                    downgrade_to_cold.push(pid);
                }
                PointerState::WarmDiskKv {
                    ckvp_filename,
                    ckvp_sha256,
                    n_tokens,
                } => {
                    let bare = match validate_bare_filename(ckvp_filename) {
                        Ok(b) => b,
                        Err(_) => {
                            downgrade_to_cold.push(pid);
                            continue;
                        }
                    };
                    match policy.read_all_under_root_bounded(
                        ROOT_WARM_CACHE,
                        bare,
                        self.per_file_read_cap(),
                    ) {
                        Ok((bytes, hint)) => {
                            if sha256_bytes(&bytes) == *ckvp_sha256 {
                                total_warm_bytes = total_warm_bytes
                                    .checked_add(hint.size)
                                    .ok_or(Error::ArithmeticOverflow("reconcile warm bytes"))?;
                                valid_warm.push((
                                    pid,
                                    WarmEntryInfo {
                                        pointer_id: pid,
                                        ckvp_filename: bare.to_string(),
                                        ckvp_sha256: *ckvp_sha256,
                                        bytes: hint.size,
                                        n_tokens: *n_tokens,
                                    },
                                ));
                            } else {
                                // Confirmed corrupt CKVP checksum -> downgrade to ColdDormant
                                downgrade_to_cold.push(pid);
                            }
                        }
                        Err(Error::SourceMissing { .. })
                        | Err(Error::NotRegularFile { .. })
                        | Err(Error::PathOutsideAllowedRoot { .. })
                        | Err(Error::InvalidArg(_)) => {
                            // Confirmed absent, oversized, or non-regular CKVP -> downgrade to ColdDormant
                            downgrade_to_cold.push(pid);
                        }
                        Err(op_err) => {
                            // Operational read error (EACCES, EIO, EMFILE, etc.): propagate BEFORE
                            // mutating any pointer state or running orphan cleanup!
                            return Err(op_err);
                        }
                    }
                }
                _ => {}
            }
        }

        // Phase 2: All WarmDiskKv entries validated with zero operational errors -> apply safely.
        self.entries.clear();
        self.used_bytes = total_warm_bytes;
        for (pid, info) in valid_warm {
            self.entries.insert(pid, info);
        }
        for pid in downgrade_to_cold {
            if let Some(rec) = index.get_mut(&pid) {
                rec.state = PointerState::ColdDormant;
            }
        }

        // Sweep unreferenced orphan .ckvp files in ROOT_WARM_CACHE via fdopendir + unlinkat
        let _ = self.prune_orphaned_files(index, policy)?;

        // Enforce `max_warm_bytes` across restart with checked unlink before accounting/state updates!
        while self.used_bytes > self.max_warm_bytes {
            let victim = self.select_eviction_victim(index, current_step, None);
            match victim {
                Some(vid) => {
                    let _ = self.remove_warm(&vid, policy)?;
                    if let Some(vrec) = index.get_mut(&vid) {
                        if matches!(vrec.state, PointerState::WarmDiskKv { .. }) {
                            vrec.state = PointerState::ColdDormant;
                        }
                    }
                    self.evictions_to_cold = self.evictions_to_cold.saturating_add(1);
                }
                None => break,
            }
        }
        Ok(())
    }

    /// Saves a Hot Band-1 page into the bounded Warm Disk CKVP cache strictly anchored to the
    /// registered `ROOT_WARM_CACHE` dir FD via `/proc/self/fd/<warm_dir_fd>/<tmp_name>` +
    /// Dir-FD `renameat` + checked `fsync(warm_dir_fd)` + checked eviction cleanup!
    #[allow(clippy::too_many_arguments)]
    pub fn save_hot_page_to_warm(
        &mut self,
        fovea: &impl FoveaBackend,
        index: &mut PointerIndex,
        pointer_id: PointerId,
        page_id: &str,
        n_tokens: u32,
        policy: &RootPolicy,
        current_step: u64,
    ) -> Result<PointerState> {
        if self.max_warm_bytes == 0 {
            return Ok(PointerState::ColdDormant);
        }

        let final_name = Self::default_ckvp_filename(&pointer_id);
        let tmp_name = format!(".ptr_{}.ckvp.tmp.{}", pointer_id.to_hex(), std::process::id());
        let warm_dfd = policy.root_fd_raw(ROOT_WARM_CACHE)?;
        let tmp_proc_path = format!("/proc/self/fd/{warm_dfd}/{tmp_name}");

        fovea.pool_save_ckvp(page_id, &tmp_proc_path)?;

        let (bytes, hint) =
            match policy.read_all_under_root_bounded(ROOT_WARM_CACHE, &tmp_name, MAX_CKVP_READ_BYTES)
            {
                Ok(res) => res,
                Err(e) => {
                    let _ = policy.unlink_bare_in_root(ROOT_WARM_CACHE, &tmp_name);
                    return Err(e);
                }
            };
        let ckvp_sha256 = sha256_bytes(&bytes);
        let ckvp_size = hint.size;

        if ckvp_size > self.max_warm_bytes {
            let _ = policy.unlink_bare_in_root(ROOT_WARM_CACHE, &tmp_name)?;
            return Ok(PointerState::ColdDormant);
        }

        let _ = self.remove_warm(&pointer_id, policy)?;

        while self
            .used_bytes
            .checked_add(ckvp_size)
            .ok_or(Error::ArithmeticOverflow("warm used_bytes"))?
            > self.max_warm_bytes
        {
            let victim = self.select_eviction_victim(index, current_step, Some(&pointer_id));
            match victim {
                Some(vid) => {
                    if let Err(e) = self.remove_warm(&vid, policy) {
                        let _ = policy.unlink_bare_in_root(ROOT_WARM_CACHE, &tmp_name);
                        return Err(e);
                    }
                    if let Some(vrec) = index.get_mut(&vid) {
                        if matches!(vrec.state, PointerState::WarmDiskKv { .. }) {
                            vrec.state = PointerState::ColdDormant;
                        }
                    }
                    self.evictions_to_cold = self.evictions_to_cold.saturating_add(1);
                }
                None => break,
            }
        }

        if let Err(e) = policy.rename_bare_in_root(ROOT_WARM_CACHE, &tmp_name, &final_name) {
            let _ = policy.unlink_bare_in_root(ROOT_WARM_CACHE, &tmp_name);
            return Err(e);
        }

        self.used_bytes = self
            .used_bytes
            .checked_add(ckvp_size)
            .ok_or(Error::ArithmeticOverflow("warm used_bytes add"))?;
        self.entries.insert(
            pointer_id,
            WarmEntryInfo {
                pointer_id,
                ckvp_filename: final_name.clone(),
                ckvp_sha256,
                bytes: ckvp_size,
                n_tokens,
            },
        );

        Ok(PointerState::WarmDiskKv {
            ckvp_filename: final_name,
            ckvp_sha256,
            n_tokens,
        })
    }

    fn select_eviction_victim(
        &self,
        index: &PointerIndex,
        current_step: u64,
        exclude: Option<&PointerId>,
    ) -> Option<PointerId> {
        let mut best: Option<(PointerId, f64)> = None;
        for pid in self.entries.keys() {
            if exclude == Some(pid) {
                continue;
            }
            let score = index
                .get(pid)
                .map(|r| r.retention_score(current_step))
                .unwrap_or(0.0);
            match best {
                None => best = Some((*pid, score)),
                Some((best_pid, best_score)) => {
                    if score < best_score || (score == best_score && pid < &best_pid) {
                        best = Some((*pid, score));
                    }
                }
            }
        }
        best.map(|(pid, _)| pid)
    }

    /// Single-FD Warm CKVP verification: opens the bare filename ONCE via
    /// `openat(warm_cache_dir_fd, filename, O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC)`, verifies
    /// `fstat S_ISREG` + exact SHA-256 on THAT open FD, seeks THAT SAME FD back to offset 0,
    /// and returns it so `fovea_kv_pool_load_ckvp("/proc/self/fd/<fd>")` loads the exact verified inode!
    pub fn verify_and_open_ckvp(
        &self,
        ckvp_filename: &str,
        expected_sha256: &[u8; 32],
        policy: &RootPolicy,
    ) -> Result<File> {
        let bare = validate_bare_filename(ckvp_filename)?;
        let (mut file, hint) = policy.open_regular_under_root(ROOT_WARM_CACHE, bare)?;
        let read_cap = self.per_file_read_cap();
        if hint.size > read_cap {
            return Err(Error::CorruptFormat(format!(
                "Warm CKVP {bare} size {} exceeds read cap {read_cap}",
                hint.size
            )));
        }
        let cap_usize = usize::try_from(hint.size).map_err(|_| Error::ArithmeticOverflow("ckvp size"))?;
        let mut bytes = Vec::with_capacity(cap_usize);
        file.by_ref()
            .take(read_cap.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|e| Error::Io {
                context: format!("read warm CKVP {bare}"),
                detail: e.to_string(),
            })?;
        if (bytes.len() as u64) > read_cap {
            return Err(Error::CorruptFormat(format!(
                "Warm CKVP {bare} grew beyond read cap {read_cap}"
            )));
        }
        let actual = sha256_bytes(&bytes);
        if &actual != expected_sha256 {
            return Err(Error::IntegrityMismatch {
                context: format!("Warm CKVP {bare}"),
                expected: hex_encode(expected_sha256),
                observed: hex_encode(&actual),
            });
        }
        file.seek(SeekFrom::Start(0)).map_err(|e| Error::Io {
            context: format!("seek warm CKVP {bare} to 0"),
            detail: e.to_string(),
        })?;
        Ok(file)
    }

    /// Removes a warm entry strictly after `unlinkat` confirms disk removal (`ENOENT` treated as already gone;
    /// any real I/O error propagates WITHOUT subtracting `used_bytes` or dropping tracking!).
    pub fn remove_warm(&mut self, pointer_id: &PointerId, policy: &RootPolicy) -> Result<u64> {
        let info = match self.entries.get(pointer_id) {
            Some(i) => i.clone(),
            None => return Ok(0),
        };
        let _ = policy.unlink_bare_in_root(ROOT_WARM_CACHE, &info.ckvp_filename)?;
        self.entries.remove(pointer_id);
        self.used_bytes = self.used_bytes.saturating_sub(info.bytes);
        Ok(info.bytes)
    }

    /// Removes a warm `.ckvp` bare filename strictly inside `ROOT_WARM_CACHE` with checked `unlinkat`.
    pub fn remove_warm_by_filename(
        &mut self,
        pointer_id: &PointerId,
        ckvp_filename: &str,
        policy: &RootPolicy,
    ) -> Result<u64> {
        if self.entries.contains_key(pointer_id) {
            return self.remove_warm(pointer_id, policy);
        }
        policy.unlink_bare_in_root(ROOT_WARM_CACHE, ckvp_filename)
    }

    /// Scans `ROOT_WARM_CACHE` via `fdopendir(dup(root_fd))` and unlinks any `.ckvp` files not
    /// referenced by a live `WarmDiskKv` pointer, propagating enumeration and unlink errors.
    pub fn prune_orphaned_files(
        &mut self,
        index: &PointerIndex,
        policy: &RootPolicy,
    ) -> Result<(u32, u64)> {
        let mut live_names: HashSet<String> = HashSet::new();
        let mut live_ids: HashSet<PointerId> = HashSet::new();
        for rec in index.records() {
            if let PointerState::WarmDiskKv { ckvp_filename, .. } = &rec.state {
                live_names.insert(ckvp_filename.clone());
                live_ids.insert(rec.pointer_id);
            }
        }

        let stale_ids: Vec<PointerId> = self
            .entries
            .keys()
            .filter(|id| !live_ids.contains(id))
            .copied()
            .collect();
        let mut removed_files = 0u32;
        let mut reclaimed_bytes = 0u64;
        for sid in stale_ids {
            let b = self.remove_warm(&sid, policy)?;
            removed_files = removed_files.saturating_add(1);
            reclaimed_bytes = reclaimed_bytes.saturating_add(b);
        }

        let files = policy.list_regular_files_in_root(ROOT_WARM_CACHE)?;
        for (name, _sz) in files {
            if !name.ends_with(".ckvp") {
                continue;
            }
            if !live_names.contains(&name) {
                let reclaimed = policy.unlink_bare_in_root(ROOT_WARM_CACHE, &name)?;
                removed_files = removed_files.saturating_add(1);
                reclaimed_bytes = reclaimed_bytes.saturating_add(reclaimed);
            }
        }
        Ok((removed_files, reclaimed_bytes))
    }

    /// Exact live `.ckvp` count & bytes currently stored on disk in `ROOT_WARM_CACHE` (via `fdopendir`).
    pub fn measure_disk_ckvp_bytes(&self, policy: &RootPolicy) -> Result<(usize, u64)> {
        let mut files = 0usize;
        let mut bytes = 0u64;
        let list = policy.list_regular_files_in_root(ROOT_WARM_CACHE)?;
        for (name, sz) in list {
            if name.ends_with(".ckvp") {
                files += 1;
                bytes = bytes.saturating_add(sz);
            }
        }
        Ok((files, bytes))
    }
}
