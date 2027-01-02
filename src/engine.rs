// SPDX-License-Identifier: MIT
//! `AnamnesisV2Engine`: wraps standalone `fovea_kv::FoveaKv` directly with:
//! - Portable logical-root `PointerIndex` (`ANMP0002`, zero duplicated source text),
//! - Three-tier bounded KV cache with full restart reconciliation (`reconcile_on_reopen`),
//! - Automatic Tier-2 cold wake-up (`StateDbTurn` `[turn_id - k ..= turn_id]`, `LocalFile`, `GitBlob`, `EphemeralArtifact`),
//! - `< 50 us` Dir-FD coherency & slice-preserving stale-file invalidation with `SHARP (Delta=0)` + `BOKEH (Delta=+1024)` `[compare]`,
//! - Crash-safe content-addressed `PinnedClipping` promotion & refcount-safe WeakRef GC.

use crate::coherency::{check_coherency, CoherencyStatus};
use crate::error::{Error, Result};
use crate::gc::{
    gc_sweep_with_diff_sources, promote_to_pinned_clipping, tombstone_pointer, EphemeralPolicy, GcStats,
    TombstoneEffect,
};
use crate::hash::{hex_encode, sha256_bytes};
use crate::index::{project_signature, rank_parts, PointerIndex, Projection, SearchHit};
use crate::jepa::{JepaProjector, DETERMINISTIC_PROJECTOR_FP};
use crate::paginate::{
    PagedSearchResult, PaginateDecision, PaginatePolicy, PaginateStepOutcome, Paginator, StopReason,
};
use crate::pointer::{
    classify_git_cat_file_failure, format_memory_page, resolve_source_live, validate_git_rel_path,
    validate_git_sha, ArtifactLifecycle, BirthRole, MountMode, PointerId, PointerRecord,
    PointerState, SourceRef,
};
use crate::posix_io::{
    count_open_nvidia_fds, normalize_rel_path, path_to_strict_utf8, validate_bare_filename,
    RootPolicy, ROOT_CLIPPINGS, ROOT_INDEX, ROOT_WARM_CACHE, ROOT_WORKSPACE,
};
use crate::semantic::{extract_key_a2, text_to_jepa512_sketch, JepaSourceTag};
use crate::tiers::{TierAccounting, TierPolicy, WarmCacheManager};
use crate::{
    CaptureDecision, CaptureStepSample, IngestWsigMode, ResearchOptions, SubAnchorSidecar,
    WsigCapturePolicy, JEPA_DIM,
};
use fovea_kv::{Config as FoveaConfig, FoveaKv, GenConfig, GenResult, ModelInfo, PageMeta};
use std::collections::{HashMap, HashSet};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Optional fovea calibration. Verify the model hash by default.
    pub profile_path: Option<PathBuf>,
    pub profile_strict_hash: bool,
    pub fovea_cfg: FoveaConfig,
    /// Number of transformer layers to offload to GPU (`0` = CPU-only default; e.g. `99` for GPU).
    /// When `0`, `AnamnesisV2Engine::open` strictly enforces `0` open `/dev/nvidia*` FDs.
    pub n_gpu_layers: i32,
    pub warm_cache_dir: PathBuf,
    /// Explicit three-tier eviction policy (`max_warm_bytes = 0` enables Direct Tier-0 <-> Tier-2
    /// pointer-first mode with zero `.ckvp` files ever written on disk).
    pub tier_policy: TierPolicy,
    pub index_path: Option<PathBuf>,
    pub clippings_dir: Option<PathBuf>,
    /// Optional pluggable Good-View JEPA projector weights (`.safetensors` or `ANMJ0001` `.bin`).
    /// `None` uses the zero-training deterministic `W_sig -> 512` projection.
    pub jepa_projector_path: Option<PathBuf>,
    /// Engine-level pagination policy (default: `PaginatePolicy::Off` so external orchestrators
    /// never encounter hidden background pagination).
    pub paginate_policy: PaginatePolicy,
    /// Explicit named logical store roots (e.g. `(ROOT_WORKSPACE, dir)`, `(ROOT_STATE_DB, dir)`, `(ROOT_REPO, dir)`).
    pub logical_roots: Vec<(String, PathBuf)>,
    /// Additional allowed root directories (registered as `workspace` if unset, or `root_<n>`).
    pub allowed_roots: Vec<PathBuf>,
}

impl EngineConfig {
    /// Open with explicit retrieval and capture settings.
    pub fn open_with_research_options(self, options: ResearchOptions) -> Result<AnamnesisV2Engine> {
        AnamnesisV2Engine::open_with_research_options(self, options)
    }

    /// CPU-safe default configuration (`n_gpu_layers = 0`, bounded Warm cache, deterministic `W_sig -> 512`).
    pub fn cpu_default(fovea_cfg: FoveaConfig, warm_cache_dir: PathBuf) -> Self {
        Self {
            fovea_cfg,
            n_gpu_layers: 0,
            warm_cache_dir,
            tier_policy: TierPolicy::default(),
            index_path: None,
            clippings_dir: None,
            profile_path: None,
            profile_strict_hash: true,
            jepa_projector_path: None,
            paginate_policy: PaginatePolicy::Off,
            logical_roots: Vec::new(),
            allowed_roots: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeupTier {
    Tier0HotHit,
    Tier1WarmCkvpLoad,
    Tier2ColdReencode,
}

#[derive(Debug, Clone)]
pub struct RecallOutcome {
    pub pointer_id: PointerId,
    pub page_id: String,
    pub source_tier: WakeupTier,
    pub page_meta: PageMeta,
    pub coherency_us: f64,
}

#[derive(Debug, Clone)]
pub struct RefreshResult {
    pub old_pointer_id: PointerId,
    pub new_pointer_id: PointerId,
    pub old_sha256: [u8; 32],
    pub new_sha256: [u8; 32],
    pub new_page_id: String,
    pub old_bokeh_page_id: Option<String>,
    pub old_bokeh_delta: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct GazeReinforcement {
    pub pointer_id: PointerId,
    pub page_id: String,
    pub norm_mass: f64,
    pub updated_peak_gaze_mass: f32,
    pub access_count: u32,
}

pub(crate) struct DiffPageEntry {
    pub(crate) label: String,
    pub(crate) sources: (PointerId, PointerId),
}

/// Pages already selected for the operation currently assembling a viewport.
#[derive(Default)]
pub(crate) struct ProtectedPages {
    pub(crate) pointers: HashSet<PointerId>,
    pub(crate) diffs: HashSet<String>,
}

pub struct AnamnesisV2Engine<B = FoveaKv> {
    research: ResearchOptions,
    anchor_rows: HashMap<PointerId, Vec<[f32; JEPA_DIM]>>,
    pub(crate) fovea: B,
    model_info: ModelInfo,
    n_gpu_layers: i32,
    pub(crate) index: PointerIndex,
    arch: fovea_kv::ArchInfo,
    bokeh_delta: i32,
    layers: (i32, i32),
    warm: WarmCacheManager,
    policy: RootPolicy,
    ephemeral_policy: EphemeralPolicy,
    paginate_policy: PaginatePolicy,
    jepa_projector: Option<JepaProjector>,
    fail_next_wsig_projection: AtomicBool,
    index_filename: Option<String>,
    step_counter: u64,
    band1_pool_cap: u32,
    pub(crate) band1_max_slots: u32,
    stale_pages: HashMap<PointerId, String>,
    pub(crate) diff_pages: Vec<DiffPageEntry>,
    pub(crate) next_diff_seq: u64,
    tier0_hits: u64,
    tier1_loads: u64,
    tier2_wakeups: u64,
}

impl AnamnesisV2Engine {
    pub fn open(cfg: EngineConfig) -> Result<Self> {
        Self::open_with_research_options(cfg, ResearchOptions::default())
    }

    pub fn open_with_research_options(
        cfg: EngineConfig,
        research: ResearchOptions,
    ) -> Result<Self> {
        Self::initialize(cfg, research, |cfg| Ok(FoveaKv::open(cfg)?))
    }
}

impl<B: crate::FoveaBackend> AnamnesisV2Engine<B> {
    pub fn with_backend(cfg: EngineConfig, mut backend: B) -> Result<Self> {
        Self::initialize(cfg, ResearchOptions::default(), |resolved| {
            backend.configure_layers(resolved.gaze_layer, resolved.wsig_layer)?;
            Ok(backend)
        })
    }

    fn initialize(mut cfg: EngineConfig, research: ResearchOptions,
                  open: impl FnOnce(&FoveaConfig) -> Result<B>) -> Result<Self> {
        research.wsig_capture.validate()?;
        if cfg.n_gpu_layers < 0 {
            return Err(Error::InvalidArg(format!(
                "n_gpu_layers must be >= 0, got {}",
                cfg.n_gpu_layers
            )));
        }
        if cfg.n_gpu_layers == 0 && cfg.fovea_cfg.ngl != 0 {
            return Err(Error::InvalidArg(format!(
                "CPU-only invariant violated: fovea_cfg.ngl={} while n_gpu_layers=0",
                cfg.fovea_cfg.ngl
            )));
        }
        cfg.paginate_policy.validate()?;
        cfg.fovea_cfg.ngl = cfg.n_gpu_layers;

        // The native reader opens with O_NOFOLLOW | O_NONBLOCK and checks fstat.
        let delta = match &cfg.profile_path {
            Some(path) => cfg
                .fovea_cfg
                .load_profile(path_to_strict_utf8(path)?, cfg.profile_strict_hash)?,
            None => 1024,
        };

        if let Some(layer) = research.wsig_capture.layer_override {
            cfg.fovea_cfg.wsig_layer = layer as i32;
        }

        // Fail-fast on corrupt/NaN/FIFO JEPA projector weights before loading the LLM.
        let jepa_projector = match &cfg.jepa_projector_path {
            Some(p) => Some(JepaProjector::load_from_path(p)?),
            None => None,
        };

        let mut warm =
            WarmCacheManager::new(cfg.warm_cache_dir.clone(), cfg.tier_policy.max_warm_bytes)?;
        let clip_dir = cfg.clippings_dir.clone().unwrap_or_else(|| {
            warm.cache_dir()
                .parent()
                .map(|p| p.join("clippings"))
                .unwrap_or_else(|| warm.cache_dir().join("clippings"))
        });
        let _ = path_to_strict_utf8(&clip_dir)?;
        std::fs::create_dir_all(&clip_dir).map_err(|e| Error::Io {
            context: format!("create clippings dir {}", clip_dir.display()),
            detail: e.to_string(),
        })?;

        let mut policy = RootPolicy::new();
        policy.register_root(ROOT_WARM_CACHE, warm.cache_dir())?;
        let canon_clippings = policy.register_root(ROOT_CLIPPINGS, &clip_dir)?;
        let ephemeral_policy = EphemeralPolicy::with_clippings_dir(canon_clippings);

        for (rid, rpath) in &cfg.logical_roots {
            policy.register_root(rid.clone(), rpath)?;
        }
        let mut auto_idx = 0usize;
        for root in &cfg.allowed_roots {
            let rid = if policy.root_path(ROOT_WORKSPACE).is_none() {
                ROOT_WORKSPACE.to_string()
            } else {
                auto_idx += 1;
                format!("root_{auto_idx}")
            };
            policy.register_root(rid, root)?;
        }

        let index_filename = if let Some(ip) = &cfg.index_path {
            let _ = path_to_strict_utf8(ip)?;
            let parent = ip
                .parent()
                .ok_or_else(|| Error::InvalidArg("index_path has no parent directory".into()))?;
            std::fs::create_dir_all(parent).map_err(|e| Error::Io {
                context: format!("create index parent dir {}", parent.display()),
                detail: e.to_string(),
            })?;
            policy.register_root(ROOT_INDEX, parent)?;
            let fname = ip
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| Error::InvalidArg("index_path has non-UTF8 filename".into()))?;
            Some(validate_bare_filename(fname)?.to_string())
        } else {
            None
        };

        let fovea = open(&cfg.fovea_cfg)?;
        let model_info = fovea.model_info()?;
        let arch = fovea.arch_info()?;
        let caps = fovea.capabilities();
        if !caps.page_table || (caps.early_abort && !caps.wsig_tap) {
            return Err(Error::InvalidArg("inconsistent backend capabilities".into()));
        }
        if caps.rope_bokeh != arch.rope_bokeh_supported {
            return Err(Error::InvalidArg(
                "backend rope_bokeh capability disagrees with architecture".into(),
            ));
        }
        if cfg.profile_path.is_some() && !arch.rope_bokeh_supported && delta > 0 {
            return Err(Error::InvalidArg(
                "profile bokeh mode disagrees with model".into(),
            ));
        }
        if cfg.n_gpu_layers == 0
            && (model_info.open_nvidia_fds != 0 || count_open_nvidia_fds() != 0)
        {
            return Err(Error::InvalidArg(format!(
                "GPU FD violation in CPU-only mode: model_info.open_nvidia_fds={} proc_fds={}",
                model_info.open_nvidia_fds,
                count_open_nvidia_fds()
            )));
        }

        if let Some(ref jepa) = jepa_projector {
            let n_embd = model_info.n_embd as usize;
            if jepa.in_dim() != n_embd {
                return Err(Error::InvalidArg(format!(
                    "JEPA projector in_dim ({}) does not match model n_embd ({n_embd})",
                    jepa.in_dim()
                )));
            }
        }

        let mut index = match &index_filename {
            Some(fname) => match policy.stat_regular_under_root(ROOT_INDEX, fname) {
                Ok(_) => PointerIndex::load_verified_under_root(&policy, ROOT_INDEX, fname)?,
                Err(Error::SourceMissing { .. }) => PointerIndex::new(),
                Err(e) => return Err(e),
            },
            None => PointerIndex::new(),
        };

        // Recompute logical step_counter from loaded records so Ebbinghaus ages remain monotonic across restart
        let restored_step = index
            .records()
            .iter()
            .map(|r| r.last_access_step.max(r.created_step))
            .max()
            .unwrap_or(0);

        // Two-phase restart reconciliation propagating operational errors BEFORE mutating
        // pointer states or running orphan cleanup.
        warm.reconcile_on_reopen(&mut index, &policy, restored_step)?;

        Ok(Self {
            research,
            anchor_rows: HashMap::new(),
            bokeh_delta: if arch.rope_bokeh_supported { delta } else { 0 },
            arch,
            layers: (model_info.resolved_gaze_layer as i32, model_info.resolved_wsig_layer as i32),
            fovea,
            model_info,
            n_gpu_layers: cfg.n_gpu_layers,
            index,
            warm,
            policy,
            ephemeral_policy,
            paginate_policy: cfg.paginate_policy,
            jepa_projector,
            fail_next_wsig_projection: AtomicBool::new(false),
            index_filename,
            step_counter: restored_step,
            band1_pool_cap: cfg.fovea_cfg.band1_pool_cap,
            band1_max_slots: cfg.fovea_cfg.band1_max_slots,
            stale_pages: HashMap::new(),
            diff_pages: Vec::new(),
            next_diff_seq: 0,
            tier0_hits: 0,
            tier1_loads: 0,
            tier2_wakeups: 0,
        })
    }

    pub fn research_options(&self) -> ResearchOptions {
        self.research
    }

    pub fn wsig_capture_policy(&self) -> WsigCapturePolicy {
        self.research.wsig_capture
    }

    /// Call for each generated step with a fresh latch per answer. Returns true
    /// if this sample inserted an alias. A duplicate still consumes the trigger.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_recall_step(
        &mut self,
        decision: &mut CaptureDecision,
        id: PointerId,
        prev: Option<&CaptureStepSample>,
        cur: &CaptureStepSample,
        wsig: &[f32],
        captured_at_ns: u64,
        peak_gaze_mass: f32,
    ) -> Result<bool> {
        if *decision == CaptureDecision::Captured
            || !self.wsig_capture_policy().should_capture_step(prev, cur)?
        {
            return Ok(false);
        }
        let entropy = cur
            .entropy_h
            .filter(|h| (0.0..=f64::from(f32::MAX)).contains(h))
            .ok_or_else(|| Error::InvalidArg("alias requires measured entropy".into()))?;
        let added =
            self.attach_realized_concept(id, wsig, captured_at_ns, peak_gaze_mass, entropy as f32)?;
        *decision = CaptureDecision::Captured;
        Ok(added)
    }

    fn capture_anchor_row(&mut self, text: &str, count: u8) -> Result<Vec<[f32; JEPA_DIM]>> {
        let ranges = crate::sub_anchor_ranges_utf8(text, count)?;
        let scratch = "anamnesis-sub-anchor";
        match self.fovea.pool_get_page_meta(scratch) {
            Ok(_) => return Err(Error::InvalidArg("scratch page is in use".into())),
            Err(e) if e.status == fovea_kv::Status::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        let mut row = Vec::with_capacity(ranges.len());
        for span in ranges {
            let text = &text[span];
            let tokens = self.fovea.tokenize(text, false)?.len() as u32;
            self.ensure_hot_capacity(tokens, &ProtectedPages::default())?;
            self.fovea.pool_encode_page(scratch, text)?;
            let sig = self.fovea.pool_get_wsig(scratch);
            self.fovea.pool_evict(scratch)?;
            let sig = sig?;
            if sig.is_empty() || sig.iter().any(|x| !x.is_finite()) {
                return Err(Error::InvalidArg("invalid sub-anchor signature".into()));
            }
            row.push(crate::index::decode_unit_f32(&self.project_wsig(&sig)?.0));
        }
        Ok(row)
    }

    pub fn sub_anchor_sidecar(&self) -> Option<&SubAnchorSidecar> {
        self.index
            .anchors
            .as_deref()
            .filter(|b| b.matches_index(&self.index))
    }

    pub fn arch_info(&self) -> &fovea_kv::ArchInfo {
        &self.arch
    }

    pub fn bokeh_delta(&self) -> i32 {
        self.bokeh_delta
    }

    /// Configured gaze and signature layers, in that order.
    pub fn capture_layers(&self) -> (i32, i32) {
        self.layers
    }

    pub fn n_gpu_layers(&self) -> i32 {
        self.n_gpu_layers
    }

    pub fn jepa_projector(&self) -> Option<&JepaProjector> {
        self.jepa_projector.as_ref()
    }

    /// Fault-injection hook used by tests to verify Band-1 hot slot eviction on post-encode error.
    pub fn set_fail_next_wsig_projection(&self, fail: bool) {
        self.fail_next_wsig_projection.store(fail, Ordering::SeqCst);
    }

    pub fn tier_policy(&self) -> TierPolicy {
        TierPolicy::bounded_warm(self.warm.max_warm_bytes())
    }

    pub fn set_tier_policy(&mut self, tp: TierPolicy) {
        self.warm.set_max_warm_bytes(tp.max_warm_bytes);
    }

    pub fn paginate_policy(&self) -> PaginatePolicy {
        self.paginate_policy
    }

    pub fn set_paginate_policy(&mut self, policy: PaginatePolicy) -> Result<()> {
        policy.validate()?;
        self.paginate_policy = policy;
        Ok(())
    }

    pub fn create_paginator(&self, initial_candidates: Vec<String>) -> Paginator {
        Paginator::new(self.paginate_policy, initial_candidates)
    }

    /// Step standalone pagination using the model's answer as the abstention signal.
    pub fn paginate_step_for_response(
        &mut self,
        paginator: &mut Paginator,
        current_pointer: &str,
        band1_gaze: f32,
        response: &str,
        mount_mode: MountMode,
        rope_delta: i32,
    ) -> Result<PaginateStepOutcome> {
        self.paginate_step(
            paginator,
            current_pointer,
            band1_gaze,
            crate::paginate::is_abstention_response(response),
            mount_mode,
            rope_delta,
        )
    }

    /// Advances `paginator` by one bounded step and, if `PaginatePolicy::Auto` is active and a
    /// next unvisited candidate is selected, wakes and mounts it into Band-1 KV cleanly.
    /// Always returns `PaginateDecision::Stop(StopReason::Disabled)` when `paginate_policy` is `Off`.
    pub fn paginate_step(
        &mut self,
        paginator: &mut Paginator,
        current_pointer: &str,
        band1_gaze: f32,
        seam_or_abstain: bool,
        mount_mode: MountMode,
        rope_delta: i32,
    ) -> Result<PaginateStepOutcome> {
        if !self.paginate_policy.is_enabled() {
            let _ = paginator.mark_visited_in(&self.index, current_pointer);
            return Ok(PaginateStepOutcome {
                decision: PaginateDecision::Stop(StopReason::Disabled),
                mounted: None,
            });
        }
        let decision = paginator.step(&self.index, current_pointer, band1_gaze, seam_or_abstain);
        match decision {
            PaginateDecision::Mount {
                ref pointer_id, ..
            } => {
                let pid = self
                    .index
                    .resolve_pointer_id(pointer_id)
                    .ok_or_else(|| Error::NotFound(pointer_id.clone()))?;
                let recall = self.recall_and_mount(pid, mount_mode, rope_delta)?;
                Ok(PaginateStepOutcome {
                    decision,
                    mounted: Some(recall),
                })
            }
            PaginateDecision::Stop(_) => Ok(PaginateStepOutcome {
                decision,
                mounted: None,
            }),
        }
    }

    fn project_wsig(&self, wsig: &[f32]) -> Result<Projection> {
        if self.fail_next_wsig_projection.swap(false, Ordering::SeqCst) {
            return Err(Error::CorruptFormat(
                "injected W_sig projection failure".into(),
            ));
        }
        project_signature(wsig, self.jepa_projector.as_ref())
    }

    pub fn fovea(&self) -> &B {
        &self.fovea
    }

    pub fn fovea_mut(&mut self) -> &mut B {
        &mut self.fovea
    }

    pub fn model_info(&self) -> ModelInfo {
        self.model_info
    }

    pub fn index(&self) -> &PointerIndex {
        &self.index
    }

    pub fn policy(&self) -> &RootPolicy {
        &self.policy
    }

    pub fn warm_manager(&self) -> &WarmCacheManager {
        &self.warm
    }

    pub fn set_max_warm_bytes(&mut self, cap: u64) {
        self.warm.set_max_warm_bytes(cap);
    }

    pub fn ephemeral_policy(&self) -> &EphemeralPolicy {
        &self.ephemeral_policy
    }

    pub fn set_ephemeral_policy(&mut self, mut ep: EphemeralPolicy) -> Result<()> {
        let _ = path_to_strict_utf8(&ep.clippings_dir)?;
        std::fs::create_dir_all(&ep.clippings_dir).map_err(|e| Error::Io {
            context: format!("create clippings dir {}", ep.clippings_dir.display()),
            detail: e.to_string(),
        })?;
        ep.clippings_dir = self.policy.register_root(ROOT_CLIPPINGS, &ep.clippings_dir)?;
        self.ephemeral_policy = ep;
        Ok(())
    }

    pub fn advance_steps(&mut self, delta: u64) {
        self.step_counter = self.step_counter.saturating_add(delta);
    }

    fn index_loc(&self) -> Option<(&str, &str)> {
        self.index_filename
            .as_deref()
            .map(|fname| (ROOT_INDEX, fname))
    }

    /// Explicitly pins an `EphemeralArtifact`, promoting it durably to `clippings/<body_sha256>.clip`
    /// and committing the updated `ANMP0002` index BEFORE removing the transient source file.
    pub fn pin_pointer(&mut self, pointer_id: PointerId) -> Result<PathBuf> {
        let idx_loc = self
            .index_filename
            .as_deref()
            .map(|fname| (ROOT_INDEX, fname));
        let clip_filename =
            promote_to_pinned_clipping(&mut self.index, &self.policy, pointer_id, idx_loc)?;
        let clip_root = self
            .policy
            .root_path(ROOT_CLIPPINGS)
            .ok_or_else(|| Error::NotFound("clippings root".into()))?;
        Ok(clip_root.join(clip_filename))
    }

    /// Explicitly tombstones a pointer, evicting its Hot Band-1 slot and Warm CKVP file.
    pub fn tombstone_pointer(&mut self, pointer_id: PointerId) -> Result<TombstoneEffect> {
        self.release_stale_page(pointer_id)?;
        self.release_diff_pages_for(pointer_id)?;
        tombstone_pointer(
            &mut self.fovea,
            &mut self.index,
            &mut self.warm,
            &self.policy,
            pointer_id,
        )
    }

    pub fn step_counter(&self) -> u64 {
        self.step_counter
    }

    pub fn tier_counters(&self) -> (u64, u64, u64) {
        (self.tier0_hits, self.tier1_loads, self.tier2_wakeups)
    }

    pub fn set_sinks_text(&mut self, text: &str) -> Result<u32> {
        Ok(self.fovea.set_sinks_text(text)?)
    }

    pub fn save_index(&self) -> Result<usize> {
        let (root_id, fname) = self
            .index_loc()
            .ok_or_else(|| Error::InvalidArg("no index_path configured".into()))?;
        self.index.save_atomic_under_root(&self.policy, root_id, fname)
    }

    /// Ingests a `LocalFile` by logical `(root_id, rel_path)` and optional `[byte_start..byte_end)`.
    pub fn ingest_local_file_rel(
        &mut self,
        root_id: &str,
        rel_path: &str,
        range: Option<(u64, u64)>,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        let norm = normalize_rel_path(rel_path)?;
        let (byte_start, byte_end, bytes) = match range {
            Some((s, e)) => {
                let (b, _) = self.policy.read_slice_under_root(root_id, &norm, s, e)?;
                (s, e, b)
            }
            None => {
                let (b, hint) = self.policy.read_all_under_root(root_id, &norm)?;
                (0u64, hint.size, b)
            }
        };
        let expected_sha256 = sha256_bytes(&bytes);
        let source = SourceRef::LocalFile {
            root_id: root_id.to_string(),
            rel_path: norm,
            byte_start,
            byte_end,
            whole_file: range.is_none(),
            expected_sha256,
        };
        self.ingest_source(source, birth_role, encode_immediately)
    }

    /// Convenience helper resolving a host path into its registered logical `(root_id, rel_path)`.
    pub fn ingest_local_file(
        &mut self,
        path: &Path,
        range: Option<(u64, u64)>,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        let (root_id, rel_path) = self.policy.resolve_host_path_to_root(path)?;
        self.ingest_local_file_rel(&root_id, &rel_path, range, birth_role, encode_immediately)
    }

    /// Ingests an `EphemeralArtifact` by logical `(root_id, rel_path)`.
    pub fn ingest_ephemeral_artifact_rel(
        &mut self,
        root_id: &str,
        rel_path: &str,
        origin_uri: Option<String>,
        captured_at_ns: u64,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        let norm = normalize_rel_path(rel_path)?;
        let (bytes, _) = self.policy.read_all_under_root(root_id, &norm)?;
        let expected_sha256 = sha256_bytes(&bytes);
        let source = SourceRef::EphemeralArtifact {
            root_id: root_id.to_string(),
            rel_path: norm,
            origin_uri,
            captured_at_ns,
            lifecycle: ArtifactLifecycle::Ephemeral,
            expected_sha256,
        };
        self.ingest_source(source, birth_role, encode_immediately)
    }

    /// Convenience helper resolving a host artifact path into its registered logical `(root_id, rel_path)`.
    pub fn ingest_ephemeral_artifact(
        &mut self,
        artifact_path: &Path,
        origin_uri: Option<String>,
        captured_at_ns: u64,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        let (root_id, rel_path) = self.policy.resolve_host_path_to_root(artifact_path)?;
        self.ingest_ephemeral_artifact_rel(
            &root_id,
            &rel_path,
            origin_uri,
            captured_at_ns,
            birth_role,
            encode_immediately,
        )
    }

    /// Ingests a `GitBlob` slice under logical `root_id`.
    pub fn ingest_git_blob_rel(
        &mut self,
        root_id: &str,
        git_sha: &str,
        rel_path: &str,
        range: Option<(u64, u64)>,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        validate_git_sha(git_sha)?;
        validate_git_rel_path(rel_path)?;
        let repo_root = self
            .policy
            .root_path(root_id)
            .ok_or_else(|| Error::PathOutsideAllowedRoot {
                path: format!("unregistered git root_id={root_id}"),
            })?
            .to_path_buf();
        let (byte_start, byte_end, expected_sha256) = match range {
            Some((s, e)) => {
                let probe = SourceRef::GitBlob {
                    root_id: root_id.to_string(),
                    git_sha: git_sha.to_string(),
                    rel_path: rel_path.to_string(),
                    byte_start: s,
                    byte_end: e,
                    expected_sha256: [0u8; 32],
                };
                let res = resolve_source_live(&probe, &self.policy)?;
                (s, e, res.observed_sha256)
            }
            None => {
                let spec = if rel_path.is_empty() {
                    git_sha.to_string()
                } else {
                    format!("{git_sha}:{rel_path}")
                };
                let sz_out = std::process::Command::new("git")
                    .arg("-C")
                    .arg(&repo_root)
                    .arg("cat-file")
                    .arg("-s")
                    .arg(&spec)
                    .output()
                    .map_err(|e| Error::Git {
                        detail: format!("git cat-file -s failed: {e}"),
                    })?;
                if !sz_out.status.success() {
                    let stderr = String::from_utf8_lossy(&sz_out.stderr);
                    return Err(classify_git_cat_file_failure(&spec, &stderr));
                }
                let sz_str = String::from_utf8_lossy(&sz_out.stdout).trim().to_string();
                let full_sz: u64 = sz_str.parse().map_err(|_| Error::Git {
                    detail: format!("invalid git blob size: {sz_str}"),
                })?;
                let probe = SourceRef::GitBlob {
                    root_id: root_id.to_string(),
                    git_sha: git_sha.to_string(),
                    rel_path: rel_path.to_string(),
                    byte_start: 0,
                    byte_end: full_sz,
                    expected_sha256: [0u8; 32],
                };
                let res = resolve_source_live(&probe, &self.policy)?;
                (0u64, full_sz, res.observed_sha256)
            }
        };

        let source = SourceRef::GitBlob {
            root_id: root_id.to_string(),
            git_sha: git_sha.to_string(),
            rel_path: rel_path.to_string(),
            byte_start,
            byte_end,
            expected_sha256,
        };
        self.ingest_source(source, birth_role, encode_immediately)
    }

    pub fn ingest_git_blob(
        &mut self,
        repo_root: &Path,
        git_sha: &str,
        rel_path: &str,
        range: Option<(u64, u64)>,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        let root_id = self.policy.resolve_host_dir_to_root_id(repo_root)?;
        self.ingest_git_blob_rel(&root_id, git_sha, rel_path, range, birth_role, encode_immediately)
    }

    /// Ingests a `StateDbTurn` coordinate under logical `(root_id, db_rel_path)`.
    pub fn ingest_state_db_turn_rel(
        &mut self,
        root_id: &str,
        db_rel_path: &str,
        turn_id: u64,
        lead_in_k: u32,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        let norm = normalize_rel_path(db_rel_path)?;
        let probe = SourceRef::StateDbTurn {
            root_id: root_id.to_string(),
            db_rel_path: norm.clone(),
            turn_id,
            lead_in_k,
            expected_sha256: [0u8; 32],
        };
        let res = resolve_source_live(&probe, &self.policy)?;
        let source = SourceRef::StateDbTurn {
            root_id: root_id.to_string(),
            db_rel_path: norm,
            turn_id,
            lead_in_k,
            expected_sha256: res.observed_sha256,
        };
        self.ingest_source(source, birth_role, encode_immediately)
    }

    pub fn ingest_state_db_turn(
        &mut self,
        db_path: &Path,
        turn_id: u64,
        lead_in_k: u32,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        let (root_id, rel_path) = self.policy.resolve_host_path_to_root(db_path)?;
        self.ingest_state_db_turn_rel(&root_id, &rel_path, turn_id, lead_in_k, birth_role, encode_immediately)
    }

    /// Core ingestion routine: resolves live bytes via Dir-FD confinement, verifies `expected_sha256`,
    /// extracts zero-text semantic + Key A2 signatures, and optionally encodes into Tier 0 Hot KV.
    pub fn ingest_source(
        &mut self,
        source: SourceRef,
        birth_role: BirthRole,
        encode_immediately: bool,
    ) -> Result<PointerId> {
        self.step_counter = self.step_counter.saturating_add(1);
        let resolved = resolve_source_live(&source, &self.policy)?;
        let expected = source.expected_sha256();
        if resolved.observed_sha256 != expected {
            return Err(Error::IntegrityMismatch {
                context: format!("ingest {}", source.descriptor()),
                expected: hex_encode(&expected),
                observed: hex_encode(&resolved.observed_sha256),
            });
        }

        let pointer_id = PointerId::derive(&source, birth_role);
        self.release_stale_page(pointer_id)?;
        self.release_diff_pages_for(pointer_id)?;
        let text_view = String::from_utf8_lossy(&resolved.bytes);
        let key_a2 = extract_key_a2(&text_view);
        let mut jepa_512 = text_to_jepa512_sketch(&text_view);
        let mut jepa_tag = JepaSourceTag::TextSketch512;
        let mut projector_fp = DETERMINISTIC_PROJECTOR_FP;
        let mut state = PointerState::ColdDormant;
        let mut encoded_page_id: Option<String> = None;

        let ingest = self.wsig_capture_policy().ingest;
        let mut new_rows = HashMap::new();
        if let IngestWsigMode::SubAnchors(count) = ingest {
            let text = std::str::from_utf8(&resolved.bytes)
                .map_err(|_| Error::InvalidArg("sub-anchors require UTF-8".into()))?;
            new_rows.insert(pointer_id, self.capture_anchor_row(text, count)?);
            // Backfill verified rows when starting from an existing pointer index.
            let missing: Vec<_> = self
                .index
                .live()
                .filter(|r| {
                    r.pointer_id != pointer_id && !self.anchor_rows.contains_key(&r.pointer_id)
                })
                .cloned()
                .collect();
            for r in missing {
                let bytes = crate::bm25::verified_span(&r, &self.policy)?;
                let text = std::str::from_utf8(&bytes)
                    .map_err(|_| Error::InvalidArg("sub-anchors require UTF-8".into()))?;
                new_rows.insert(r.pointer_id, self.capture_anchor_row(text, count)?);
            }
        }
        if encode_immediately && ingest != IngestWsigMode::None {
            let page_id = pointer_id.to_page_id();
            let formatted = format_memory_page(birth_role, &source, &resolved.bytes);
            let est_tokens = self.fovea.tokenize(&formatted, false)?.len() as u32;
            self.ensure_hot_capacity(est_tokens, &ProtectedPages::default())?;
            let meta = self.fovea.pool_encode_page(&page_id, &formatted)?;
            encoded_page_id = Some(page_id.clone());
            if let Ok(wsig) = self.fovea.pool_get_wsig(&page_id) {
                if !wsig.is_empty() {
                    match self.project_wsig(&wsig) {
                        Ok((vec512, tag, fp)) => {
                            jepa_512 = vec512;
                            jepa_tag = tag;
                            projector_fp = fp;
                        }
                        Err(e) => {
                            let _ = self.fovea.pool_evict(&page_id);
                            return Err(e);
                        }
                    }
                }
            }
            state = PointerState::HotKv {
                page_id,
                mode: MountMode::Inactive,
                rope_delta: 0,
                n_tokens: meta.n_tokens,
            };
        }

        let rec = PointerRecord {
            pointer_id,
            source,
            birth_role,
            source_sha256: expected,
            stat_hint: resolved.stat_hint,
            created_at_ns: now_ns(),
            created_step: self.step_counter,
            last_access_step: self.step_counter,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: jepa_tag,
            projector_fp,
            jepa_512,
            key_a2,
            state,
        };
        let inserted = if new_rows.is_empty() {
            self.index.insert(rec)
        } else {
            (|| {
                let mut next = self.index.clone();
                next.insert(rec)?;
                let rows: Vec<_> = next
                    .live()
                    .map(|r| {
                        new_rows
                            .get(&r.pointer_id)
                            .or_else(|| self.anchor_rows.get(&r.pointer_id))
                            .cloned()
                            .ok_or_else(|| Error::InvalidArg("missing anchor row".into()))
                    })
                    .collect::<Result<_>>()?;
                let fp = self
                    .jepa_projector
                    .as_ref()
                    .map_or(DETERMINISTIC_PROJECTOR_FP, JepaProjector::fingerprint);
                let bank = SubAnchorSidecar::build(&next, fp, &rows, false)?;
                next.set_sub_anchors(Some(bank));
                self.anchor_rows
                    .retain(|id, _| next.get(id).is_some_and(crate::bm25::active));
                self.anchor_rows.extend(new_rows);
                self.index = next;
                Ok(pointer_id)
            })()
        };
        if let Err(e) = inserted {
            if let Some(pid_str) = encoded_page_id {
                let _ = self.fovea.pool_evict(&pid_str);
            }
            return Err(e);
        }
        Ok(pointer_id)
    }

    /// Demotes a Tier-0 Hot KV pointer to Tier-1 Warm Disk CKVP (or Tier-2 Cold if warm cap = 0).
    pub fn demote_to_warm(&mut self, pointer_id: PointerId) -> Result<PointerState> {
        let page_id = match self.index.get(&pointer_id) {
            Some(rec) => match &rec.state {
                PointerState::HotKv { page_id, .. } => page_id.clone(),
                other => return Ok(other.clone()),
            },
            None => return Err(Error::NotFound(pointer_id.to_hex())),
        };
        let n_tokens = self
            .fovea
            .pool_get_page_meta(&page_id)
            .map(|m| m.n_tokens)
            .unwrap_or(0);
        let new_state = self.warm.save_hot_page_to_warm(
            &self.fovea,
            &mut self.index,
            pointer_id,
            &page_id,
            n_tokens,
            &self.policy,
            self.step_counter,
        )?;
        self.fovea.pool_evict(&page_id)?;
        if let Some(rec) = self.index.get_mut(&pointer_id) {
            rec.state = new_state.clone();
        }
        Ok(new_state)
    }

    fn evict_diff_at(&mut self, slot: usize) -> Result<bool> {
        let evicted = match self.fovea.pool_evict(&self.diff_pages[slot].label) {
            Ok(()) => true,
            Err(e) if e.status == fovea_kv::Status::NotFound => false,
            Err(e) => return Err(e.into()),
        };
        self.diff_pages.remove(slot);
        Ok(evicted)
    }

    fn release_matching_diffs(
        &mut self,
        matches: impl Fn(&DiffPageEntry, &PointerIndex) -> bool,
    ) -> Result<usize> {
        let mut evicted = 0;
        for i in (0..self.diff_pages.len()).rev() {
            if matches(&self.diff_pages[i], &self.index) {
                evicted += usize::from(self.evict_diff_at(i)?);
            }
        }
        Ok(evicted)
    }

    /// Evict resident comparisons derived from this pointer and return the number evicted.
    pub fn release_diff_pages_for(&mut self, id: PointerId) -> Result<usize> {
        self.release_matching_diffs(|page, _| page.sources.0 == id || page.sources.1 == id)
    }

    pub(crate) fn clear_diff_pages(&mut self) -> Result<usize> {
        self.release_matching_diffs(|_, _| true)
    }

    fn release_stale_page(&mut self, id: PointerId) -> Result<()> {
        if let Some(page) = self.stale_pages.get(&id) {
            match self.fovea.pool_evict(page) {
                Ok(()) => (),
                Err(e) if e.status == fovea_kv::Status::NotFound => (),
                Err(e) => return Err(e.into()),
            }
            self.stale_pages.remove(&id);
        }
        Ok(())
    }

    /// Demotes a pointer from Tier 0 or Tier 1 all the way to Tier 2 `ColdDormant`
    /// (0 KV bytes in RAM AND 0 KV bytes on disk).
    pub fn demote_to_cold(&mut self, pointer_id: PointerId) -> Result<u64> {
        self.release_stale_page(pointer_id)?;
        self.release_diff_pages_for(pointer_id)?;
        let prev = match self.index.get(&pointer_id) {
            Some(r) => r.state.clone(),
            None => return Err(Error::NotFound(pointer_id.to_hex())),
        };
        let mut reclaimed = 0u64;
        match prev {
            PointerState::HotKv { page_id, .. } => {
                let _ = self.fovea.pool_evict(&page_id);
            }
            PointerState::WarmDiskKv { ckvp_filename, .. } => {
                reclaimed = self
                    .warm
                    .remove_warm_by_filename(&pointer_id, &ckvp_filename, &self.policy)?;
            }
            PointerState::Tombstoned | PointerState::Stale { .. } => return Ok(0),
            PointerState::ColdDormant => return Ok(0),
        }
        if let Some(rec) = self.index.get_mut(&pointer_id) {
            rec.state = PointerState::ColdDormant;
        }
        Ok(reclaimed)
    }

    /// Demotes every live pointer to Tier 2 `ColdDormant` and clears the Hot Band-1 pool & Warm disk cache.
    pub fn demote_all_to_cold(&mut self) -> Result<u64> {
        let ids: Vec<PointerId> = self.index.records().iter().map(|r| r.pointer_id).collect();
        let mut total_reclaimed = 0u64;
        for id in ids {
            total_reclaimed = total_reclaimed.saturating_add(self.demote_to_cold(id)?);
        }
        self.fovea.pool_clear()?;
        self.diff_pages.clear();
        let (_cnt, orphan_bytes) = self.warm.prune_orphaned_files(&self.index, &self.policy)?;
        Ok(total_reclaimed.saturating_add(orphan_bytes))
    }

    pub fn unmount_all_hot(&mut self) -> Result<()> {
        self.clear_diff_pages()?;
        for id in self.stale_pages.keys().copied().collect::<Vec<_>>() {
            if let Some(page) = self.stale_pages.get(&id) {
                match self.fovea.pool_set_state(page, fovea_kv::PageMode::Inactive, 0) {
                    Ok(_) => (),
                    Err(e) if e.status == fovea_kv::Status::NotFound => {
                        self.stale_pages.remove(&id);
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        }
        let hot_ids: Vec<(PointerId, String, u32)> = self
            .index
            .records()
            .iter()
            .filter_map(|r| match &r.state {
                PointerState::HotKv {
                    page_id,
                    mode,
                    n_tokens,
                    ..
                } if *mode != MountMode::Inactive => Some((r.pointer_id, page_id.clone(), *n_tokens)),
                _ => None,
            })
            .collect();
        for (pid, page_id, n_tokens) in hot_ids {
            self.fovea
                .pool_set_state(&page_id, fovea_kv::PageMode::Inactive, 0)?;
            if let Some(rec) = self.index.get_mut(&pid) {
                rec.state = PointerState::HotKv {
                    page_id,
                    mode: MountMode::Inactive,
                    rope_delta: 0,
                    n_tokens,
                };
            }
        }
        Ok(())
    }

    /// Recalls a pointer from Tier 0 (Hot), Tier 1 (Warm CKVP via Dir-FD `/proc/self/fd/<fd>`),
    /// or Tier 2 (Cold Dormant wake-up), verifying coherency first and mounting at `(mode, rope_delta)`.
    pub fn recall_and_mount(
        &mut self,
        pointer_id: PointerId,
        mode: MountMode,
        rope_delta: i32,
    ) -> Result<RecallOutcome> {
        self.recall_protected(pointer_id, mode, rope_delta, &mut ProtectedPages::default())
    }

    pub(crate) fn recall_protected(
        &mut self,
        pointer_id: PointerId,
        mode: MountMode,
        rope_delta: i32,
        protected: &mut ProtectedPages,
    ) -> Result<RecallOutcome> {
        self.recall_with_focus(pointer_id, mode, rope_delta, None, protected)
    }

    pub(crate) fn recall_with_focus(
        &mut self, pointer_id: PointerId, mode: MountMode, rope_delta: i32,
        beta: Option<f32>, protected: &mut ProtectedPages,
    ) -> Result<RecallOutcome> {
        self.step_counter = self.step_counter.saturating_add(1);
        let rec_clone = self
            .index
            .get(&pointer_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(pointer_id.to_hex()))?;

        if matches!(rec_clone.state, PointerState::Tombstoned) {
            return Err(Error::PointerTombstoned {
                pointer_id: pointer_id.to_hex(),
            });
        }
        if let PointerState::Stale {
            old_sha256,
            observed_sha256,
        } = rec_clone.state
        {
            return Err(Error::PointerStale {
                pointer_id: pointer_id.to_hex(),
                old_sha256: hex_encode(&old_sha256),
                observed_sha256: hex_encode(&observed_sha256),
            });
        }

        // 1. Live Dir-FD coherency check (full hash for slices <= 64 KiB eliminates Linux 4 ms coarse-mtime races)
        let force_full = match &rec_clone.source {
            SourceRef::LocalFile {
                byte_start,
                byte_end,
                ..
            } => byte_end.saturating_sub(*byte_start) <= 65_536,
            SourceRef::EphemeralArtifact { .. } => rec_clone
                .stat_hint
                .map(|h| h.size <= 65_536)
                .unwrap_or(true),
            _ => true,
        };
        let coh = check_coherency(&rec_clone, &self.policy, force_full)?;
        let coherency_us = coh.elapsed_us();
        match coh {
            CoherencyStatus::FreshFastPath { .. } => {}
            CoherencyStatus::FreshVerifiedHash { updated_hint, .. } => {
                if let Some(h) = updated_hint {
                    if let Some(rec) = self.index.get_mut(&pointer_id) {
                        rec.stat_hint = Some(h);
                    }
                }
            }
            CoherencyStatus::Stale {
                old_sha256,
                observed_sha256,
                ..
            } => {
                self.release_diff_pages_for(pointer_id)?;
                if let PointerState::HotKv { ref page_id, .. } = rec_clone.state {
                    self.fovea.pool_set_state(page_id, fovea_kv::PageMode::Inactive, 0)?;
                    self.stale_pages.insert(pointer_id, page_id.clone());
                }
                if let Some(rec) = self.index.get_mut(&pointer_id) {
                    rec.state = PointerState::Stale {
                        old_sha256,
                        observed_sha256,
                    };
                }
                return Err(Error::PointerStale {
                    pointer_id: pointer_id.to_hex(),
                    old_sha256: hex_encode(&old_sha256),
                    observed_sha256: hex_encode(&observed_sha256),
                });
            }
            CoherencyStatus::Missing { detail, .. } => {
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::SourceMissing {
                    pointer_id: pointer_id.to_hex(),
                    detail,
                });
            }
            CoherencyStatus::Truncated {
                expected_end,
                observed_size,
                ..
            } => {
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::SourceTruncated {
                    path: rec_clone.source.descriptor(),
                    expected_end,
                    observed_size,
                });
            }
            CoherencyStatus::NotRegularFile { kind, .. } => {
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::NotRegularFile {
                    path: rec_clone.source.descriptor(),
                    kind,
                });
            }
            CoherencyStatus::OutsideAllowedRoot { .. } => {
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::PathOutsideAllowedRoot {
                    path: rec_clone.source.descriptor(),
                });
            }
        }

        // 2. Tier-specific load/wake-up
        let page_id = pointer_id.to_page_id();
        protected.pointers.insert(pointer_id);

        let (source_tier, updated_wsig, warm_to_remove, newly_loaded_hot) = match rec_clone.state {
            PointerState::HotKv {
                page_id: ref existing_pid,
                ..
            } if self.fovea.pool_get_page_meta(existing_pid).is_ok() => {
                self.tier0_hits = self.tier0_hits.saturating_add(1);
                (WakeupTier::Tier0HotHit, None, None, false)
            }
            PointerState::WarmDiskKv {
                ckvp_filename,
                ckvp_sha256,
                n_tokens,
            } => {
                let verified_file = self.warm.verify_and_open_ckvp(
                    &ckvp_filename,
                    &ckvp_sha256,
                    &self.policy,
                )?;
                self.ensure_hot_capacity(n_tokens, protected)?;
                let fd_path = format!("/proc/self/fd/{}", verified_file.as_raw_fd());
                let _meta = self.fovea.pool_load_ckvp(&page_id, &fd_path)?;
                drop(verified_file);
                let wsig = self.fovea.pool_get_wsig(&page_id).ok();
                (
                    WakeupTier::Tier1WarmCkvpLoad,
                    wsig,
                    Some(ckvp_filename),
                    true,
                )
            }
            PointerState::ColdDormant | PointerState::HotKv { .. } => {
                let resolved = resolve_source_live(&rec_clone.source, &self.policy)?;
                if resolved.observed_sha256 != rec_clone.source_sha256 {
                    self.release_diff_pages_for(pointer_id)?;
                    if let Some(rec) = self.index.get_mut(&pointer_id) {
                        rec.state = PointerState::Stale {
                            old_sha256: rec_clone.source_sha256,
                            observed_sha256: resolved.observed_sha256,
                        };
                    }
                    return Err(Error::PointerStale {
                        pointer_id: pointer_id.to_hex(),
                        old_sha256: hex_encode(&rec_clone.source_sha256),
                        observed_sha256: hex_encode(&resolved.observed_sha256),
                    });
                }
                let formatted =
                    format_memory_page(rec_clone.birth_role, &rec_clone.source, &resolved.bytes);
                let est_tokens = self.fovea.tokenize(&formatted, false)?.len() as u32;
                self.ensure_hot_capacity(est_tokens, protected)?;
                let _meta = self.fovea.pool_encode_page(&page_id, &formatted)?;
                let wsig = self.fovea.pool_get_wsig(&page_id).ok();
                (WakeupTier::Tier2ColdReencode, wsig, None, true)
            }
            PointerState::Stale { .. } | PointerState::Tombstoned => {
                return Err(Error::PointerTombstoned {
                    pointer_id: pointer_id.to_hex(),
                });
            }
        };

        // 3. Project W_sig BEFORE mounting so any projection/mount failure evicts freshly
        //    allocated Band-1 slots cleanly without leaking slots or deleting Warm CKVPs!
        let projected_wsig = match updated_wsig {
            Some(wsig) if !wsig.is_empty() => match self.project_wsig(&wsig) {
                Ok(p) => Some(p),
                Err(e) => {
                    if newly_loaded_hot {
                        let _ = self.fovea.pool_evict(&page_id);
                    }
                    return Err(e);
                }
            },
            _ => None,
        };

        let mount = match beta {
            Some(value) => self.fovea.focus(&page_id, crate::OpticalFocus::NopeDimmer(value))
                .and_then(|()| self.fovea.pool_get_page_meta(&page_id)),
            None => self.fovea.pool_set_state(&page_id, mode.to_fovea(), rope_delta),
        };
        let page_meta = match mount {
            Ok(m) => m,
            Err(e) => {
                if newly_loaded_hot {
                    let _ = self.fovea.pool_evict(&page_id);
                }
                return Err(e.into());
            }
        };

        if let Some(ref ckvp_filename) = warm_to_remove {
            if let Err(e) = self
                .warm
                .remove_warm_by_filename(&pointer_id, ckvp_filename, &self.policy)
            {
                let _ = self.fovea.pool_evict(&page_id);
                return Err(e);
            }
            self.tier1_loads = self.tier1_loads.saturating_add(1);
        } else if source_tier == WakeupTier::Tier2ColdReencode {
            self.tier2_wakeups = self.tier2_wakeups.saturating_add(1);
        }

        if let Some(rec) = self.index.get_mut(&pointer_id) {
            rec.state = PointerState::HotKv {
                page_id: page_id.clone(),
                mode,
                rope_delta,
                n_tokens: page_meta.n_tokens,
            };
            rec.last_access_step = self.step_counter;
            rec.access_count = rec.access_count.saturating_add(1);
            if let Some((vec512, tag, fp)) = projected_wsig {
                rec.jepa_512 = vec512;
                rec.jepa_source_tag = tag;
                rec.projector_fp = fp;
            }
        }

        Ok(RecallOutcome {
            pointer_id,
            page_id,
            source_tier,
            page_meta,
            coherency_us,
        })
    }

    /// Detects stale `LocalFile` / `EphemeralArtifact`, transitions old pointer to `Stale`,
    /// optionally keeps old KV mounted at calibrated `BOKEH` on RoPE for `[compare]` history,
    /// and ingests + mounts the fresh content at `SHARP (Delta = 0)` **strictly preserving
    /// `[byte_start, byte_end)` slice coordinates** (never silently widening a byte slice!).
    pub fn refresh_if_stale(
        &mut self,
        pointer_id: PointerId,
        keep_old_as_bokeh_compare: bool,
    ) -> Result<Option<RefreshResult>> {
        self.step_counter = self.step_counter.saturating_add(1);
        let old_rec = self
            .index
            .get(&pointer_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(pointer_id.to_hex()))?;

        let coh = check_coherency(&old_rec, &self.policy, true)?;
        let observed_sha256 = match coh {
            CoherencyStatus::FreshFastPath { .. } | CoherencyStatus::FreshVerifiedHash { .. } => {
                return Ok(None);
            }
            CoherencyStatus::Stale {
                observed_sha256, ..
            } => observed_sha256,
            CoherencyStatus::Truncated {
                expected_end,
                observed_size,
                ..
            } => {
                // Never silently expand or truncate an indexed byte slice — tombstone cleanly.
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::SourceTruncated {
                    path: old_rec.source.descriptor(),
                    expected_end,
                    observed_size,
                });
            }
            CoherencyStatus::Missing { detail, .. } => {
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::SourceMissing {
                    pointer_id: pointer_id.to_hex(),
                    detail,
                });
            }
            CoherencyStatus::NotRegularFile { kind, .. } => {
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::NotRegularFile {
                    path: old_rec.source.descriptor(),
                    kind,
                });
            }
            CoherencyStatus::OutsideAllowedRoot { .. } => {
                self.tombstone_pointer(pointer_id)?;
                return Err(Error::PathOutsideAllowedRoot {
                    path: old_rec.source.descriptor(),
                });
            }
        };

        self.release_diff_pages_for(pointer_id)?;
        let old_sha256 = old_rec.source_sha256;
        if let Some(r) = self.index.get_mut(&pointer_id) {
            r.state = PointerState::Stale {
                old_sha256,
                observed_sha256,
            };
        }

        let mut old_bokeh_page_id: Option<String> = None;
        let default_old_pid = pointer_id.to_page_id();
        let existing_hot_pid = match &old_rec.state {
            PointerState::HotKv { page_id, .. }
                if self.fovea.pool_get_page_meta(page_id).is_ok() =>
            {
                Some(page_id.clone())
            }
            _ if self.fovea.pool_get_page_meta(&default_old_pid).is_ok() => Some(default_old_pid),
            _ => None,
        };

        let caps = self.fovea.capabilities();
        let compare_focus = if !keep_old_as_bokeh_compare { None }
            else if self.bokeh_delta > 0 && self.fovea.arch_info()?.rope_bokeh_supported { Some(crate::OpticalFocus::RopeBokeh(self.bokeh_delta as u32)) }
            else if caps.nope_dimmer { Some(crate::OpticalFocus::NopeDimmer(1.0)) }
            else { None };
        let old_bokeh_delta = match compare_focus {
            Some(crate::OpticalFocus::RopeBokeh(delta)) => Some(delta as i32),
            _ => None,
        };
        if let Some(page_id) = existing_hot_pid {
            self.stale_pages.insert(pointer_id, page_id.clone());
            if let Some(focus) = compare_focus {
                if matches!(focus, crate::OpticalFocus::NopeDimmer(_)) {
                    self.fovea.pool_set_state(&page_id, fovea_kv::PageMode::Inactive, 0)?;
                }
                self.fovea.focus(&page_id, focus)?;
                old_bokeh_page_id = Some(page_id);
            } else {
                self.release_stale_page(pointer_id)?;
            }
        } else if let Some(warm_info) = self.warm.get(&pointer_id).cloned() {
            if let Some(focus) = compare_focus {
                let verified_file = self.warm.verify_and_open_ckvp(
                    &warm_info.ckvp_filename,
                    &warm_info.ckvp_sha256,
                    &self.policy,
                )?;
                self.ensure_hot_capacity(warm_info.n_tokens, &ProtectedPages::default())?;
                let old_pid = pointer_id.to_page_id();
                let fd_path = format!("/proc/self/fd/{}", verified_file.as_raw_fd());
                let _ = self.fovea.pool_load_ckvp(&old_pid, &fd_path)?;
                drop(verified_file);
                self.stale_pages.insert(pointer_id, old_pid.clone());
                self.fovea
                    .focus(&old_pid, focus)?;
                let _ = self.warm.remove_warm(&pointer_id, &self.policy)?;
                old_bokeh_page_id = Some(old_pid);
            } else {
                let _ = self.warm.remove_warm(&pointer_id, &self.policy)?;
            }
        }

        // Fixed slices retain their bounds. Whole files follow the current end of file.
        let new_pointer_id = match &old_rec.source {
            SourceRef::LocalFile {
                root_id,
                rel_path,
                byte_start,
                byte_end,
                whole_file,
                ..
            } => self.ingest_local_file_rel(
                root_id,
                rel_path,
                (!whole_file).then_some((*byte_start, *byte_end)),
                old_rec.birth_role,
                true,
            )?,
            SourceRef::EphemeralArtifact {
                root_id,
                rel_path,
                origin_uri,
                captured_at_ns,
                ..
            } => self.ingest_ephemeral_artifact_rel(
                root_id,
                rel_path,
                origin_uri.clone(),
                *captured_at_ns,
                old_rec.birth_role,
                true,
            )?,
            _ => {
                return Err(Error::InvalidArg(
                    "refresh_if_stale supports mutable LocalFile / EphemeralArtifact sources".into(),
                ));
            }
        };

        let new_rec_sha = self
            .index
            .get(&new_pointer_id)
            .map(|r| r.source_sha256)
            .unwrap_or(observed_sha256);
        let outcome = self.recall_and_mount(new_pointer_id, MountMode::Sharp, 0)?;

        Ok(Some(RefreshResult {
            old_pointer_id: pointer_id,
            new_pointer_id,
            old_sha256,
            new_sha256: new_rec_sha,
            new_page_id: outcome.page_id,
            old_bokeh_page_id: old_bokeh_page_id.filter(|_| self.stale_pages.contains_key(&pointer_id)),
            old_bokeh_delta: old_bokeh_delta.filter(|_| self.stale_pages.contains_key(&pointer_id)),
        }))
    }

    pub(crate) fn capture_projection(&mut self, text: &str, capture: bool) -> Result<Option<Projection>> {
        if !capture {
            return Ok(None);
        }
        let ids = self.fovea.tokenize(text, false)?;
        if ids.is_empty() || !self.fovea.capabilities().wsig_tap { return Ok(None); }
        let sig = self.fovea.query_wsig(&ids)?;
        self.project_wsig(&sig).map(Some)
    }

    pub fn hybrid_retrieve(
        &mut self,
        query_text: &str,
        capture_query_wsig: bool,
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        let projection = self.capture_projection(query_text, capture_query_wsig)?;
        Ok(self.index.search_projected(
            query_text,
            projection.as_ref(),
            self.jepa_projector.is_some(),
            top_k,
        ))
    }

    pub fn hybrid_retrieve_detailed(
        &mut self,
        query_text: &str,
        capture_query_wsig: bool,
        top_k: usize,
    ) -> Result<Vec<crate::DenseHit>> {
        let projection = self.capture_projection(query_text, capture_query_wsig)?;
        Ok(self.index.projected_detailed(
            query_text,
            projection.as_ref(),
            self.jepa_projector.is_some(),
            top_k,
        ))
    }

    /// Automatically split compound prompts. Each part gets its own query
    /// signature when capture is enabled. Single queries follow hybrid_retrieve.
    pub fn search_decomposed(
        &mut self,
        query_text: &str,
        capture_query_wsig: bool,
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        let Some(parts) = crate::query::compound_parts(query_text) else {
            return self.hybrid_retrieve(query_text, capture_query_wsig, top_k);
        };
        rank_parts(&parts, top_k, |part| {
            self.hybrid_retrieve(part, capture_query_wsig, top_k)
        })
    }

    /// Search with caller-supplied per-part signatures, without running the model.
    pub fn search_hybrid_decomposed(
        &self,
        sub_queries: &[(&str, Option<&[f32]>)],
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        self.index
            .search_decomposed(sub_queries, self.jepa_projector.as_ref(), top_k)
    }

    /// Search and mount in interleaved order. As with successive recall_and_mount
    /// calls, a later error leaves any earlier successful mounts in place.
    pub fn recall_decomposed(
        &mut self,
        query_text: &str,
        capture_query_wsig: bool,
        top_k: usize,
        mode: MountMode,
        rope_delta: i32,
    ) -> Result<Vec<RecallOutcome>> {
        self.search_decomposed(query_text, capture_query_wsig, top_k)?
            .into_iter()
            .map(|hit| self.recall_and_mount(hit.pointer_id, mode, rope_delta))
            .collect()
    }

    /// 1-indexed paginated hybrid retrieval (`page >= 1`, `page_size` in `1..=64`).
    pub fn search_paged(
        &mut self,
        query_text: &str,
        capture_query_wsig: bool,
        page: usize,
        page_size: usize,
    ) -> Result<PagedSearchResult> {
        let query_jepa_text = text_to_jepa512_sketch(query_text);
        let query_key_a2 = extract_key_a2(query_text);
        let query_jepa_wsig = self.capture_projection(query_text, capture_query_wsig)?;
        let query_proj_ref = query_jepa_wsig
            .as_ref()
            .map(|(vec512, tag, fp)| (vec512, *tag, *fp));

        self.index.search_paged(
            query_proj_ref,
            &query_jepa_text,
            &query_key_a2,
            self.jepa_projector.is_some(),
            page,
            page_size,
        )
    }

    pub fn generate_and_reinforce(
        &mut self,
        prompt: &str,
        gen_cfg: &GenConfig,
    ) -> Result<(GenResult, Vec<GazeReinforcement>)> {
        self.step_counter = self.step_counter.saturating_add(1);
        self.fovea.stream_reset()?;
        let _ = self.fovea.stream_begin(prompt)?;
        let res = self.fovea.stream_generate(gen_cfg)?;

        let mut reinforcements = Vec::new();
        let mut promote_candidates = Vec::new();
        for g in &res.page_gaze {
            if let Some(rec) = self.index.find_by_page_id_mut(&g.label) {
                let gm = g.raw_mass as f32;
                if gm.is_finite() && gm > rec.peak_gaze_mass {
                    rec.peak_gaze_mass = gm;
                }
                rec.access_count = rec.access_count.saturating_add(1);
                rec.last_access_step = self.step_counter;
                if matches!(
                    rec.source,
                    SourceRef::EphemeralArtifact {
                        lifecycle: ArtifactLifecycle::Ephemeral,
                        ..
                    }
                ) && self
                    .ephemeral_policy
                    .earns_ebbinghaus_promotion(rec.access_count, rec.peak_gaze_mass)
                {
                    promote_candidates.push(rec.pointer_id);
                }
                reinforcements.push(GazeReinforcement {
                    pointer_id: rec.pointer_id,
                    page_id: g.label.clone(),
                    norm_mass: g.norm_mass,
                    updated_peak_gaze_mass: rec.peak_gaze_mass,
                    access_count: rec.access_count,
                });
            }
        }
        let idx_loc = self
            .index_filename
            .as_deref()
            .map(|fname| (ROOT_INDEX, fname));
        for pid in promote_candidates {
            let _ = promote_to_pinned_clipping(&mut self.index, &self.policy, pid, idx_loc);
        }
        Ok((res, reinforcements))
    }

    pub fn gc_sweep(&mut self) -> Result<GcStats> {
        self.gc_sweep_at(now_ns())
    }

    pub fn gc_sweep_at(&mut self, observed_now_ns: u64) -> Result<GcStats> {
        let idx_loc = self
            .index_filename
            .as_deref()
            .map(|fname| (ROOT_INDEX, fname));
        let mut diff_sources: HashSet<_> = self.diff_pages.iter()
            .flat_map(|p| [p.sources.0, p.sources.1])
            .collect();
        let result = gc_sweep_with_diff_sources(
            &mut self.fovea,
            &mut self.index,
            &mut self.warm,
            &self.policy,
            &self.ephemeral_policy,
            self.step_counter,
            observed_now_ns,
            idx_loc,
            &mut diff_sources,
        );
        // A sweep can compact a stale record or return an I/O error after tombstoning it.
        let detached: Vec<_> = self.stale_pages.keys().copied().filter(|id| {
            self.index.get(id).is_none_or(|r| matches!(r.state, PointerState::Tombstoned))
        }).collect();
        let mut released = self.release_matching_diffs(|page, index| {
            [page.sources.0, page.sources.1]
                .iter()
                .any(|id| !diff_sources.contains(id)
                    || index.get(id).is_none_or(|record| !crate::bm25::active(record)))
        })?;
        for id in detached {
            self.release_stale_page(id)?;
            released += 1;
        }
        result.map(|mut stats| {
            stats.hot_evicted += released;
            stats
        })
    }

    pub fn tier_accounting(&self) -> Result<TierAccounting> {
        let st = self.fovea.pool_stats()?;
        let (warm_files, warm_disk_bytes) = self.warm.measure_disk_ckvp_bytes(&self.policy)?;
        let mut cold = 0usize;
        let mut stale = 0usize;
        let mut tomb = 0usize;
        for r in self.index.records() {
            match r.state {
                PointerState::ColdDormant => cold += 1,
                PointerState::Stale { .. } => stale += 1,
                PointerState::Tombstoned => tomb += 1,
                _ => {}
            }
        }
        Ok(TierAccounting {
            tier0_hot_slots: st.slots_used,
            tier0_hot_tokens: st.band1_pinned_tokens,
            tier0_mounted_tokens: st.band1_mounted_tokens,
            tier0_pool_cap: st.band1_pool_cap,
            tier1_warm_files: warm_files,
            tier1_warm_bytes: warm_disk_bytes,
            tier1_tracked_bytes: self.warm.used_bytes(),
            tier1_max_bytes: self.warm.max_warm_bytes(),
            tier2_cold_pointers: cold,
            stale_pointers: stale,
            tombstoned_pointers: tomb,
            warm_evictions_to_cold: self.warm.evictions_to_cold(),
        })
    }

    pub(crate) fn hot_slot_limit(&self, backend_slots: u32) -> u32 {
        if backend_slots > 0 {
            backend_slots.min(self.band1_max_slots)
        } else {
            self.band1_max_slots
        }
    }

    pub(crate) fn ensure_hot_capacity(
        &mut self,
        needed_tokens: u32,
        protected: &ProtectedPages,
    ) -> Result<()> {
        loop {
            let st = self.fovea.pool_stats()?;
            let hot_tokens = st.band1_pinned_tokens;
            let slot_limit = self.hot_slot_limit(st.slots_max);
            let slot_ok = st.slots_used < slot_limit;
            let cap_ok = hot_tokens
                .checked_add(needed_tokens)
                .map(|tot| tot <= self.band1_pool_cap)
                .unwrap_or(false);
            if slot_ok && cap_ok {
                return Ok(());
            }
            if let Some(id) = self.stale_pages.keys().filter(|id| !protected.pointers.contains(id)).min().copied() {
                self.release_stale_page(id)?;
                continue;
            }
            if let Some(i) = self.diff_pages.iter().position(|p| !protected.diffs.contains(&p.label)) {
                self.evict_diff_at(i)?;
                continue;
            }
            let victim = self.select_hot_victim(&protected.pointers);
            match victim {
                Some(vid) => {
                    let _ = self.demote_to_warm(vid)?;
                }
                None => {
                    return Err(Error::InvalidArg(format!(
                        "Band-1 hot pool exhausted (slots={}/{}, tokens={}/{}, needed={})",
                        st.slots_used,
                        slot_limit,
                        hot_tokens,
                        self.band1_pool_cap,
                        needed_tokens
                    )));
                }
            }
        }
    }

    fn select_hot_victim(&self, protected: &HashSet<PointerId>) -> Option<PointerId> {
        let mut best: Option<(PointerId, u8, f64)> = None;
        for rec in self.index.records() {
            if protected.contains(&rec.pointer_id) {
                continue;
            }
            let mount_priority = match rec.state {
                PointerState::HotKv {
                    mode: MountMode::Inactive,
                    ..
                } => 0u8,
                PointerState::HotKv {
                    mode: MountMode::Bokeh,
                    ..
                } => 1u8,
                PointerState::HotKv {
                    mode: MountMode::Sharp,
                    ..
                } => 2u8,
                _ => continue,
            };
            let score = rec.retention_score(self.step_counter);
            match best {
                None => best = Some((rec.pointer_id, mount_priority, score)),
                Some((bpid, bprio, bscore)) => {
                    if mount_priority < bprio
                        || (mount_priority == bprio
                            && (score < bscore || (score == bscore && rec.pointer_id < bpid)))
                    {
                        best = Some((rec.pointer_id, mount_priority, score));
                    }
                }
            }
        }
        best.map(|(pid, _, _)| pid)
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}
