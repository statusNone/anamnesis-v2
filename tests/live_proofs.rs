// SPDX-License-Identifier: MIT
//! Offline integration & regression tests for Anamnesis v2 Pointer Architecture (100% CPU-only, `ngl=0`).
//! Covers core architecture features, durability barriers, and security invariants:
//! 1. Compact ANMP0002 zero-duplication persistence, field-by-field reload parity, `Some("")` vs `None` URI.
//! 2. Mixed-tier save/reopen reconciliation, cross-restart cap enforcement, and warm->cold 0-byte cleanup.
//! 3. Byte-slice `[7, 11)` refresh preservation on an edited 18-byte file (zero prefix/suffix expansion).
//! 4. Identical-body multi-capture deduplication preserving distinct `(origin_uri, captured_at_ns)` + refcount GC.
//! 5. Dir-FD root confinement, non-blocking FIFO rejection, and crafted non-bare warm path rejection.
//! 6. Crash-safe promotion commit rollback, clip-reuse dir sync, and aliased/overlapping root refcounts.
//! 7. Operational I/O error preservation (local, warm reopen, git objects) and Git CLI arg validation.
//! 8. Good-View JEPA strict validation, header+payload CRC-32, slot-leak rollback, and embedding-space isolation.
//! 9. Portable logical store-root relocation across host directories for all 4 `SourceRef` variants.

use anamnesis_v2::{
    check_coherency, count_open_nvidia_fds, crc32_ieee_parts, extract_key_a2, parse_pinned_clipping,
    resolve_source_live, sha256_bytes, sha256_parts, summarize_latencies_us, text_to_jepa512_sketch,
    AnamnesisV2Engine, ArtifactLifecycle, BirthRole, CoherencyStatus, EngineConfig, EphemeralPolicy,
    Error, JepaProjector, JepaSourceTag, MountMode, PaginatePolicy, PointerId, PointerIndex,
    PointerRecord, PointerState, RootPolicy, SourceRef, StateDb, TierPolicy, WakeupTier,
    DETERMINISTIC_PROJECTOR_FP, JEPA_DIM, ROOT_CLIPPINGS, ROOT_EPHEMERAL, ROOT_INDEX, ROOT_REPO,
    ROOT_STATE_DB, ROOT_WORKSPACE,
};
use fovea_kv::{Config as FoveaConfig, GenConfig, PageMode};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "anamnesis_v2_it_{name}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).ok();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TmpGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn model_06b() -> PathBuf {
    std::env::var_os("ANAMNESIS_TEST_MODEL_06B").map(PathBuf::from).unwrap_or_default()
}

fn model_4b() -> PathBuf {
    std::env::var_os("ANAMNESIS_TEST_MODEL_4B").map(PathBuf::from).unwrap_or_default()
}

fn make_fovea_06b_cfg() -> FoveaConfig {
    let mut fcfg = FoveaConfig::new(model_06b().to_string_lossy().into_owned());
    fcfg.n_ctx = 2048;
    fcfg.band0_sink_cap = 128;
    fcfg.band1_pool_cap = 1024;
    fcfg.band1_max_slots = 6;
    fcfg.band2_ring_cap = 512;
    fcfg.ngl = 0;
    fcfg.threads = 8;
    fcfg
}

fn make_fovea_4b_cfg() -> FoveaConfig {
    let mut fcfg = FoveaConfig::new(model_4b().to_string_lossy().into_owned());
    fcfg.n_ctx = 2048;
    fcfg.band0_sink_cap = 128;
    fcfg.band1_pool_cap = 1024;
    fcfg.band1_max_slots = 6;
    fcfg.band2_ring_cap = 512;
    fcfg.ngl = 0;
    fcfg.threads = 8;
    fcfg.enable_taps = true;
    fcfg
}

fn make_engine_cfg(
    fovea_cfg: FoveaConfig,
    warm_cache_dir: PathBuf,
    max_warm_bytes: u64,
    index_path: Option<PathBuf>,
    clippings_dir: Option<PathBuf>,
    logical_roots: Vec<(String, PathBuf)>,
) -> EngineConfig {
    EngineConfig {
        fovea_cfg,
        n_gpu_layers: 0,
        warm_cache_dir,
        tier_policy: TierPolicy::bounded_warm(max_warm_bytes),
        index_path,
        clippings_dir,
        profile_path: None,
        profile_strict_hash: true,
        jepa_projector_path: None,
        paginate_policy: PaginatePolicy::Off,
        logical_roots,
        allowed_roots: Vec::new(),
    }
}

#[test]
fn integration_compact_index_zero_duplication_and_tamper() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = TmpGuard::new("compact_idx");
    let ws = tmp.path().join("ws");
    let idx_dir = tmp.path().join("idx");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&idx_dir)?;

    let mut policy = RootPolicy::new();
    policy.register_root(ROOT_WORKSPACE, &ws)?;
    policy.register_root(ROOT_INDEX, &idx_dir)?;

    let mut idx = PointerIndex::new();
    let mut canaries = Vec::new();
    for i in 0..24usize {
        let canary = format!("UNIQUE_BODY_CANARY_{i:02}_Q9W8E7");
        let text = format!("Document {i}: secret body string {canary} with diagnostic values {i}00.\n");
        let rel = format!("doc_{i:02}.txt");
        fs::write(ws.join(&rel), text.as_bytes())?;
        let sha = sha256_bytes(text.as_bytes());
        let src = SourceRef::LocalFile {
            root_id: ROOT_WORKSPACE.to_string(),
            rel_path: rel,
            byte_start: 0,
            byte_end: text.len() as u64,
            whole_file: false,
            expected_sha256: sha,
        };
        let pid = PointerId::derive(&src, BirthRole::External);
        idx.insert(PointerRecord {
            pointer_id: pid,
            source: src,
            birth_role: BirthRole::External,
            source_sha256: sha,
            stat_hint: None,
            created_at_ns: 100 + i as u64,
            created_step: 1,
            last_access_step: 1,
            access_count: 1,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::TextSketch512,
            projector_fp: DETERMINISTIC_PROJECTOR_FP,
            jepa_512: text_to_jepa512_sketch(&text),
            key_a2: extract_key_a2(&text),
            state: PointerState::ColdDormant,
        })?;
        canaries.push(canary);
    }

    let total_bytes = idx.save_atomic_under_root(&policy, ROOT_INDEX, "test.anmp")?;
    let avg = (total_bytes as f64) / (idx.len() as f64);
    assert!(avg <= 2048.0, "avg_bytes_per_entry={avg} > 2048");

    let (raw, _) = policy.read_all_under_root(ROOT_INDEX, "test.anmp")?;
    for c in &canaries {
        assert!(
            !raw.windows(c.len()).any(|w| w == c.as_bytes()),
            "canary leaked into persisted index: {c}"
        );
    }

    let reloaded = PointerIndex::load_verified_under_root(&policy, ROOT_INDEX, "test.anmp")?;
    assert_eq!(reloaded.records(), idx.records());
    assert_eq!(reloaded.to_bytes()?, raw);

    let mut bad = raw;
    bad[70] ^= 0x55;
    assert!(matches!(
        PointerIndex::from_bytes(&bad),
        Err(Error::IntegrityMismatch { .. })
    ));
    Ok(())
}

#[test]
fn integration_live_cpu_three_tier_coherency_bokeh_and_gc() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("live_06b");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let idx_dir = tmp.path().join("idx");
    let outside = tmp.path().join("outside");
    for d in [&ws, &warm, &idx_dir, &outside] {
        fs::create_dir_all(d)?;
    }

    let mut pol = RootPolicy::new();
    pol.register_root(ROOT_STATE_DB, &ws)?;
    let db = StateDb::open_or_create_under_root(&pol, ROOT_STATE_DB, "state.db")?;
    db.append_turn(1, "user", "Lead-in context for Station Vega.", 10)?;
    db.append_turn(2, "assistant", "Lead-in confirmed.", 20)?;
    db.append_turn(3, "user", "Station Vega docking beacon code is FALCON-5521.", 30)?;
    drop(db);

    let f_cfg = ws.join("policy.cfg");
    fs::write(&f_cfg, "LIMIT_MV = 1450\n")?;
    let f_fifo = ws.join("pipe_target.txt");
    fs::write(&f_fifo, "Will become FIFO.\n")?;
    let f_out = outside.join("secret.txt");
    fs::write(&f_out, "SECRET")?;
    let f_link = ws.join("escape.txt");
    std::os::unix::fs::symlink(&f_out, &f_link)?;

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        32 * 1024 * 1024,
        Some(idx_dir.join("index.anmp")),
        None,
        vec![
            (ROOT_WORKSPACE.into(), ws.clone()),
            (ROOT_STATE_DB.into(), ws.clone()),
        ],
    ))?;
    eng.set_sinks_text("<|im_start|>system\nAnswer concisely from memory pages.<|im_end|>\n")?;

    assert!(matches!(
        eng.ingest_local_file(&f_link, None, BirthRole::External, false),
        Err(Error::PathOutsideAllowedRoot { .. })
    ));

    let p_turn = eng.ingest_state_db_turn_rel(ROOT_STATE_DB, "state.db", 3, 2, BirthRole::Internal, true)?;
    let _ = eng.demote_to_warm(p_turn)?;
    assert_eq!(eng.tier_accounting()?.tier1_warm_files, 1);
    let _ = eng.demote_all_to_cold()?;
    let cold = eng.tier_accounting()?;
    assert_eq!(cold.tier0_hot_slots, 0);
    assert_eq!(cold.tier1_warm_bytes, 0);

    let out = eng.recall_and_mount(p_turn, MountMode::Sharp, 0)?;
    assert_eq!(out.source_tier, WakeupTier::Tier2ColdReencode);

    let gcfg = GenConfig {
        max_tokens: 24,
        temperature: 0.0,
        capture_gaze: true,
        capture_wsig: false,
        capture_eplh: false,
        ..Default::default()
    };
    let (gen, reinf) = eng.generate_and_reinforce(
        "<|im_start|>user\nWhat is the Station Vega docking beacon code?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        &gcfg,
    )?;
    assert!(gen.gaze_mass_sum > 0.99 && gen.gaze_mass_sum < 1.01);
    assert!(!reinf.is_empty() && reinf[0].updated_peak_gaze_mass > 0.0);

    let p_cfg = eng.ingest_local_file(&f_cfg, None, BirthRole::External, true)?;
    let _ = eng.recall_and_mount(p_cfg, MountMode::Sharp, 0)?;
    let snap = eng.index().get(&p_cfg).unwrap().clone();
    let mut lats = Vec::with_capacity(200);
    for _ in 0..200 {
        let st = check_coherency(&snap, eng.policy(), false)?;
        assert!(matches!(st, CoherencyStatus::FreshFastPath { .. }));
        lats.push(st.elapsed_us());
    }
    let summary = summarize_latencies_us(lats);
    assert!(summary.p95_us < 50.0, "p95={}", summary.p95_us);

    fs::write(&f_cfg, "LIMIT_MV = 2500\n")?;
    assert!(matches!(
        eng.recall_and_mount(p_cfg, MountMode::Sharp, 0),
        Err(Error::PointerStale { .. })
    ));
    let ref_res = eng.refresh_if_stale(p_cfg, true)?.unwrap();
    let old_pid = ref_res.old_bokeh_page_id.unwrap();
    let old_m = eng.fovea().pool_get_page_meta(&old_pid)?;
    let new_m = eng.fovea().pool_get_page_meta(&ref_res.new_page_id)?;
    assert_eq!(old_m.mode, PageMode::Bokeh);
    assert_eq!(old_m.rope_delta, 1024);
    assert_eq!(new_m.mode, PageMode::Sharp);
    assert_eq!(new_m.rope_delta, 0);

    let p_fifo = eng.ingest_local_file(&f_fifo, None, BirthRole::External, true)?;
    fs::remove_file(&f_fifo)?;
    assert!(Command::new("mkfifo").arg(&f_fifo).status()?.success());
    let t0 = Instant::now();
    assert!(matches!(
        eng.recall_and_mount(p_fifo, MountMode::Sharp, 0),
        Err(Error::NotRegularFile { .. })
    ));
    assert!(t0.elapsed().as_secs_f64() * 1000.0 < 200.0);
    let gc = eng.gc_sweep()?;
    assert!(gc.compacted_tombstones >= 1);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

#[test]
fn integration_ephemeral_artifact_trial_promotion_and_expiry() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("eph_lifecycle");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &clips, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let f_trial_ok = ws.join("trial_keep.txt");
    let f_trial_corrupt = ws.join("trial_corrupt.txt");
    let f_auto_promote = ws.join("auto_promote.txt");
    let f_explicit_pin = ws.join("explicit_pin.txt");
    let f_expire_steps = ws.join("expire_steps.txt");
    let f_expire_ttl = ws.join("expire_ttl.txt");

    fs::write(&f_trial_ok, "Trial artifact A: transient web result alpha.\n")?;
    fs::write(&f_trial_corrupt, "Trial artifact B: will be corrupted mid-trial.\n")?;
    fs::write(
        &f_auto_promote,
        "Important web spec: Station Orion shield resonant frequency is 88.4 kHz.\n",
    )?;
    fs::write(
        &f_explicit_pin,
        "Explicitly pinned command output: kernel build tag v6.19-lts.\n",
    )?;
    fs::write(&f_expire_steps, "Step-expiring ephemeral output.\n")?;
    fs::write(&f_expire_ttl, "TTL-expiring ephemeral output.\n")?;

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        32 * 1024 * 1024,
        Some(idx_dir.join("index.anmp")),
        Some(clips.clone()),
        vec![(ROOT_WORKSPACE.into(), ws.clone())],
    ))?;
    eng.set_sinks_text("<|im_start|>system\nAnswer concisely from memory pages.<|im_end|>\n")?;

    let t0: u64 = 1_700_800_000_000_000_000;
    eng.set_ephemeral_policy(EphemeralPolicy {
        clippings_dir: clips.clone(),
        ephemeral_trial_steps: 10,
        ephemeral_trial_ttl_ns: 100_000_000_000,
        promote_min_accesses: 2,
        promote_min_gaze: 0.15,
    })?;

    let p_trial_ok = eng.ingest_ephemeral_artifact(
        &f_trial_ok,
        Some("https://example.org/trial-a".into()),
        t0,
        BirthRole::External,
        false,
    )?;
    let p_trial_corrupt = eng.ingest_ephemeral_artifact(
        &f_trial_corrupt,
        Some("https://example.org/trial-b".into()),
        t0 + 1,
        BirthRole::External,
        false,
    )?;
    let p_auto = eng.ingest_ephemeral_artifact(
        &f_auto_promote,
        Some("https://docs.orion.local/shields".into()),
        t0 + 2,
        BirthRole::External,
        true,
    )?;
    let p_pin = eng.ingest_ephemeral_artifact(
        &f_explicit_pin,
        Some("cmd:uname -r".into()),
        t0 + 3,
        BirthRole::External,
        false,
    )?;
    let p_exp_steps = eng.ingest_ephemeral_artifact(
        &f_expire_steps,
        Some("cmd:echo step-scratch".into()),
        t0 + 4,
        BirthRole::External,
        false,
    )?;

    fs::write(&f_trial_corrupt, "CORRUPTED_BYTES_MID_TRIAL")?;

    let gc1 = eng.gc_sweep_at(t0 + 10_000_000_000)?;
    assert!(eng.index().get(&p_trial_corrupt).is_none());
    assert!(eng.index().get(&p_trial_ok).is_some() && f_trial_ok.exists());
    assert!(eng.index().get(&p_exp_steps).is_some() && f_expire_steps.exists());
    assert!(gc1.ephemeral_protected >= 3);

    let pin_clip_path = eng.pin_pointer(p_pin)?;
    assert!(pin_clip_path.starts_with(&clips) && pin_clip_path.exists());
    assert!(!f_explicit_pin.exists());
    let pin_parsed = parse_pinned_clipping(&fs::read(&pin_clip_path)?)?;
    assert_eq!(pin_parsed.source_sha256, eng.index().get(&p_pin).unwrap().source_sha256);

    let _ = eng.recall_and_mount(p_auto, MountMode::Sharp, 0)?;
    let gcfg = GenConfig {
        max_tokens: 8,
        temperature: 0.0,
        capture_gaze: true,
        capture_wsig: false,
        capture_eplh: false,
        ..Default::default()
    };
    let (_, _) = eng.generate_and_reinforce(
        "<|im_start|>user\nWhat is the Station Orion shield resonant frequency?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        &gcfg,
    )?;

    match eng.index().get(&p_auto).map(|r| &r.source) {
        Some(SourceRef::EphemeralArtifact {
            root_id,
            rel_path,
            origin_uri,
            captured_at_ns,
            lifecycle: ArtifactLifecycle::PinnedClipping,
            expected_sha256,
        }) => {
            assert_eq!(root_id, ROOT_CLIPPINGS);
            assert_eq!(origin_uri.as_deref(), Some("https://docs.orion.local/shields"));
            assert_eq!(*captured_at_ns, t0 + 2);
            let (raw, _) = eng.policy().read_all_under_root(root_id, rel_path)?;
            let parsed = parse_pinned_clipping(&raw)?;
            assert_eq!(parsed.source_sha256, *expected_sha256);
        }
        other => return Err(format!("expected auto-promoted PinnedClipping, got {other:?}").into()),
    }
    assert!(!f_auto_promote.exists());

    let _ = eng.demote_all_to_cold()?;
    assert_eq!(eng.tier_accounting()?.tier0_hot_slots, 0);
    assert_eq!(eng.tier_accounting()?.tier1_warm_bytes, 0);

    eng.advance_steps(20);
    let gc2 = eng.gc_sweep_at(t0 + 15_000_000_000)?;
    assert_eq!(gc2.ephemeral_reaped, 2);
    assert!(eng.index().get(&p_trial_ok).is_none() && !f_trial_ok.exists());
    assert!(eng.index().get(&p_exp_steps).is_none() && !f_expire_steps.exists());
    assert!(eng.index().get(&p_auto).is_some());
    assert!(eng.index().get(&p_pin).is_some() && pin_clip_path.exists());

    let p_exp_ttl = eng.ingest_ephemeral_artifact(
        &f_expire_ttl,
        Some("https://ttl.local/ephemeral".into()),
        t0 + 20_000_000_000,
        BirthRole::External,
        false,
    )?;
    let gc3 = eng.gc_sweep_at(t0 + 250_000_000_000)?;
    assert_eq!(gc3.ephemeral_reaped, 1);
    assert!(eng.index().get(&p_exp_ttl).is_none() && !f_expire_ttl.exists());

    let woke = eng.recall_and_mount(p_auto, MountMode::Sharp, 0)?;
    assert_eq!(woke.source_tier, WakeupTier::Tier2ColdReencode);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Reconcile persisted HotKv + WarmDiskKv + ColdDormant across restart,
/// verify exact tracked warm bytes == disk bytes, enforce max_warm_bytes across restart, recall
/// cleanly without NotFound, and verify warm->cold demotion leaves 0 files and 0 bytes on disk.
#[test]
fn integration_reopen_reconciles_mixed_tiers_and_enforces_cap() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("reopen_tiers");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    fs::write(ws.join("hot_doc.txt"), "Hot pointer document alpha-111.\n")?;
    fs::write(ws.join("warm_a.txt"), "Warm pointer document beta-222.\n")?;
    fs::write(ws.join("warm_b.txt"), "Warm pointer document gamma-333.\n")?;
    fs::write(ws.join("cold_doc.txt"), "Cold dormant pointer delta-444.\n")?;

    let idx_path = idx_dir.join("index.anmp");
    let (p_hot, p_warm_a, p_warm_b, p_cold, one_warm_bytes) = {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            64 * 1024 * 1024,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        eng.set_sinks_text("System anchor.\n")?;

        let p_hot = eng.ingest_local_file_rel(ROOT_WORKSPACE, "hot_doc.txt", None, BirthRole::External, true)?;
        let p_warm_a = eng.ingest_local_file_rel(ROOT_WORKSPACE, "warm_a.txt", None, BirthRole::External, true)?;
        let p_warm_b = eng.ingest_local_file_rel(ROOT_WORKSPACE, "warm_b.txt", None, BirthRole::External, true)?;
        let p_cold = eng.ingest_local_file_rel(ROOT_WORKSPACE, "cold_doc.txt", None, BirthRole::External, false)?;

        let _ = eng.recall_and_mount(p_hot, MountMode::Sharp, 0)?;
        let _ = eng.demote_to_warm(p_warm_a)?;
        let one_sz = eng.warm_manager().get(&p_warm_a).unwrap().bytes;
        let _ = eng.demote_to_warm(p_warm_b)?;
        // Drop an unreferenced orphan .ckvp AND a spoofed default-named .ckvp for p_hot:
        // Reopen must NOT trust the unverified file for HotKv — it must reconcile HotKv -> ColdDormant and sweep both!
        fs::write(warm.join("stray_orphan.ckvp"), vec![0xCDu8; 2048])?;
        fs::write(warm.join(format!("ptr_{}.ckvp", p_hot.to_hex())), vec![0xEEu8; 2048])?;

        eng.save_index()?;
        (p_hot, p_warm_a, p_warm_b, p_cold, one_sz)
    };

    // Reopen #1: generous cap -> Hot reconciled safely to ColdDormant (spoofed unverified CKVP swept!),
    // BOTH valid Warm files tracked with exact disk bytes, orphan removed!
    {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            64 * 1024 * 1024,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        eng.set_sinks_text("System anchor.\n")?;

        assert!(!warm.join("stray_orphan.ckvp").exists());
        assert!(!warm.join(format!("ptr_{}.ckvp", p_hot.to_hex())).exists());
        assert!(matches!(eng.index().get(&p_hot).unwrap().state, PointerState::ColdDormant));
        let acc = eng.tier_accounting()?;
        assert_eq!(acc.tier1_warm_files, 2);
        assert!(acc.tier1_warm_bytes > 0);
        assert_eq!(acc.tier1_tracked_bytes, acc.tier1_warm_bytes);

        // Recall formerly-Hot pointer cleanly (wakes from Tier 2 without NotFound!)
        let r_hot = eng.recall_and_mount(p_hot, MountMode::Sharp, 0)?;
        assert_eq!(r_hot.source_tier, WakeupTier::Tier2ColdReencode);

        // Recall Warm pointer A cleanly from Tier 1 CKVP!
        let r_wa = eng.recall_and_mount(p_warm_a, MountMode::Sharp, 0)?;
        assert_eq!(r_wa.source_tier, WakeupTier::Tier1WarmCkvpLoad);

        // Demote remaining Warm pointer B -> Cold leaves ZERO CKVP files and ZERO bytes on disk!
        let reclaimed = eng.demote_to_cold(p_warm_b)?;
        assert!(reclaimed > 0);
        let acc2 = eng.tier_accounting()?;
        assert_eq!(acc2.tier1_warm_files, 0);
        assert_eq!(acc2.tier1_warm_bytes, 0);
        assert_eq!(acc2.tier1_tracked_bytes, 0);

        // Also re-create 2 warm files & save for Reopen #2 cap test
        let _ = eng.demote_to_warm(p_hot)?;
        let _ = eng.demote_to_warm(p_warm_a)?;
        let _ = eng.recall_and_mount(p_cold, MountMode::Sharp, 0)?;
        eng.save_index()?;
    }

    // Reopen #2: tight cap (fits only 1 warm CKVP!) -> enforces max_warm_bytes immediately across restart!
    {
        let tight_cap = one_warm_bytes + one_warm_bytes / 2;
        let eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            tight_cap,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        let acc = eng.tier_accounting()?;
        assert_eq!(acc.tier1_warm_files, 1);
        assert!(acc.tier1_warm_bytes <= tight_cap);
        assert_eq!(acc.tier1_tracked_bytes, acc.tier1_warm_bytes);
    }

    Ok(())
}

/// Preserve `[7, 11)` byte-slice coordinates on `refresh_if_stale`
/// for an 18-byte file with unrelated prefix and suffix bytes.
#[test]
fn integration_slice_refresh_preserves_coordinates() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("slice_refresh");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&warm)?;

    // Exact 18 bytes: "PREFIX_" (7) + "1450" (4) + "_SUFFIX" (7) = 18 bytes
    let f = ws.join("sliced.txt");
    fs::write(&f, b"PREFIX_1450_SUFFIX")?;
    assert_eq!(fs::metadata(&f)?.len(), 18);

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        None,
        None,
        vec![(ROOT_WORKSPACE.into(), ws.clone())],
    ))?;
    eng.set_sinks_text("Anchor.\n")?;

    let p_old = eng.ingest_local_file_rel(ROOT_WORKSPACE, "sliced.txt", Some((7, 11)), BirthRole::External, true)?;
    let _ = eng.recall_and_mount(p_old, MountMode::Sharp, 0)?;
    assert_eq!(eng.index().get(&p_old).unwrap().source_sha256, sha256_bytes(b"1450"));

    // Edit strictly bytes [7, 11): "1450" -> "2500", keeping prefix & suffix unchanged!
    fs::write(&f, b"PREFIX_2500_SUFFIX")?;
    let ref_res = eng.refresh_if_stale(p_old, true)?.unwrap();
    let new_rec = eng.index().get(&ref_res.new_pointer_id).unwrap();
    assert_eq!(new_rec.source_sha256, sha256_bytes(b"2500"));
    match &new_rec.source {
        SourceRef::LocalFile {
            byte_start,
            byte_end,
            expected_sha256,
            ..
        } => {
            assert_eq!((*byte_start, *byte_end), (7, 11));
            assert_eq!(*expected_sha256, sha256_bytes(b"2500"));
        }
        other => return Err(format!("unexpected source: {other:?}").into()),
    }
    let live = resolve_source_live(&new_rec.source, eng.policy())?;
    assert_eq!(live.bytes.as_slice(), b"2500");

    // Truncating below byte_end (11) returns SourceTruncated instead of silently expanding!
    fs::write(&f, b"SHORT")?;
    assert!(matches!(
        eng.refresh_if_stale(ref_res.new_pointer_id, false),
        Err(Error::SourceTruncated { .. })
    ));
    Ok(())
}

/// Identical-body multi-capture deduplication preserves distinct
/// `(origin_uri, captured_at_ns)` across pin, GC, restart, Cold Tier-2 wake-up, and refcount-safe unlink.
#[test]
fn integration_identical_body_dedup_preserves_provenance_and_refcount() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("dedup_prov");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &clips, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let shared_body = b"Identical captured documentation snippet: flux limiter = 990.\n";
    let body_sha = sha256_bytes(shared_body);
    fs::write(ws.join("cap_a.txt"), shared_body)?;
    fs::write(ws.join("cap_b.txt"), shared_body)?;

    let idx_path = idx_dir.join("index.anmp");
    let (p_a, p_b) = {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            16 * 1024 * 1024,
            Some(idx_path.clone()),
            Some(clips.clone()),
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        eng.set_sinks_text("Anchor.\n")?;

        let p_a = eng.ingest_ephemeral_artifact_rel(
            ROOT_WORKSPACE,
            "cap_a.txt",
            Some("https://origin-a.example/doc".into()),
            1_000_000_001,
            BirthRole::External,
            false,
        )?;
        let p_b = eng.ingest_ephemeral_artifact_rel(
            ROOT_WORKSPACE,
            "cap_b.txt",
            Some("https://origin-b.example/doc".into()),
            2_000_000_002,
            BirthRole::External,
            false,
        )?;
        assert_ne!(p_a, p_b);

        let clip_a = eng.pin_pointer(p_a)?;
        let clip_b = eng.pin_pointer(p_b)?;
        assert_eq!(clip_a, clip_b);

        // Exactly ONE deduplicated .clip blob on disk!
        let clip_files: Vec<_> = fs::read_dir(&clips)?.flatten().collect();
        assert_eq!(clip_files.len(), 1);
        let parsed = parse_pinned_clipping(&fs::read(&clip_a)?)?;
        assert_eq!(parsed.source_sha256, body_sha);

        // Run GC and confirm BOTH pointers keep distinct provenance!
        let _ = eng.gc_sweep()?;
        eng.save_index()?;
        (p_a, p_b)
    };

    // Reopen across restart and verify BOTH distinct origins + timestamps + Cold Tier-2 wake-up + refcount GC!
    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_path),
        Some(clips.clone()),
        vec![(ROOT_WORKSPACE.into(), ws)],
    ))?;
    eng.set_sinks_text("Anchor.\n")?;

    match &eng.index().get(&p_a).unwrap().source {
        SourceRef::EphemeralArtifact {
            origin_uri,
            captured_at_ns,
            lifecycle,
            ..
        } => {
            assert_eq!(origin_uri.as_deref(), Some("https://origin-a.example/doc"));
            assert_eq!(*captured_at_ns, 1_000_000_001);
            assert_eq!(*lifecycle, ArtifactLifecycle::PinnedClipping);
        }
        other => return Err(format!("unexpected p_a: {other:?}").into()),
    }
    match &eng.index().get(&p_b).unwrap().source {
        SourceRef::EphemeralArtifact {
            origin_uri,
            captured_at_ns,
            lifecycle,
            ..
        } => {
            assert_eq!(origin_uri.as_deref(), Some("https://origin-b.example/doc"));
            assert_eq!(*captured_at_ns, 2_000_000_002);
            assert_eq!(*lifecycle, ArtifactLifecycle::PinnedClipping);
        }
        other => return Err(format!("unexpected p_b: {other:?}").into()),
    }

    // Both wake cleanly from Cold Tier-2!
    assert_eq!(eng.recall_and_mount(p_a, MountMode::Sharp, 0)?.source_tier, WakeupTier::Tier2ColdReencode);
    assert_eq!(eng.recall_and_mount(p_b, MountMode::Sharp, 0)?.source_tier, WakeupTier::Tier2ColdReencode);

    // Tombstone pointer A + gc_sweep -> shared .clip blob MUST survive because pointer B still references it!
    let _ = eng.tombstone_pointer(p_a)?;
    let gc1 = eng.gc_sweep()?;
    assert_eq!(gc1.clippings_pruned, 0);
    assert_eq!(fs::read_dir(&clips)?.flatten().count(), 1);
    assert!(eng.index().get(&p_b).is_some());

    // Now tombstone pointer B + gc_sweep -> refcount reaches 0, shared .clip blob is cleanly pruned!
    let _ = eng.tombstone_pointer(p_b)?;
    let gc2 = eng.gc_sweep()?;
    assert_eq!(gc2.clippings_pruned, 1);
    assert_eq!(fs::read_dir(&clips)?.flatten().count(), 0);
    Ok(())
}

/// Crash-safe promotion commit rolls back cleanly on index write failure,
/// leaving the transient ephemeral source file intact and recoverable.
#[test]
fn integration_promotion_commit_rollback_on_index_failure() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("promo_rollback");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &clips, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let transient = ws.join("ephemeral_src.txt");
    fs::write(&transient, b"Recoverable transient artifact payload.\n")?;

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_dir.join("index.anmp")),
        Some(clips.clone()),
        vec![(ROOT_WORKSPACE.into(), ws.clone())],
    ))?;
    let p = eng.ingest_ephemeral_artifact_rel(
        ROOT_WORKSPACE,
        "ephemeral_src.txt",
        Some("https://resilient.example/item".into()),
        42,
        BirthRole::External,
        false,
    )?;
    eng.save_index()?;

    // Pre-create valid clipping so the NEXT atomic write is specifically the index commit!
    let body_sha = sha256_bytes(b"Recoverable transient artifact payload.\n");
    let clip_name = format!("{}.clip", anamnesis_v2::hex_encode(&body_sha));
    let encoded = anamnesis_v2::encode_pinned_clipping_blob(&body_sha, b"Recoverable transient artifact payload.\n");
    eng.policy().atomic_write_under_root(ROOT_CLIPPINGS, &clip_name, &encoded)?;

    // Inject failure on the index commit step of pin_pointer()
    eng.policy().set_fail_next_atomic_write(true);
    let pin_err = eng.pin_pointer(p);
    assert!(pin_err.is_err(), "expected index commit failure");

    // Transient ephemeral file MUST remain intact and pointer MUST have rolled back to Ephemeral!
    assert!(transient.exists(), "transient file must NOT be deleted on failed index commit");
    match &eng.index().get(&p).unwrap().source {
        SourceRef::EphemeralArtifact {
            lifecycle,
            rel_path,
            ..
        } => {
            assert_eq!(*lifecycle, ArtifactLifecycle::Ephemeral);
            assert_eq!(rel_path, "ephemeral_src.txt");
        }
        other => return Err(format!("unexpected rolled-back source: {other:?}").into()),
    }

    // Retry succeeds cleanly once storage recovers!
    let clip_path = eng.pin_pointer(p)?;
    assert!(clip_path.exists());
    assert!(!transient.exists());
    Ok(())
}

/// Logical store-root portability: moving workspace + git repo + state.db + clippings + index
/// to a brand-new host directory (and deleting the original directory) resolves ALL 4 SourceRef variants cleanly.
#[test]
fn integration_workspace_relocation_logical_roots() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("relocation");
    let loc_a = tmp.path().join("host_mount_alpha");
    let loc_b = tmp.path().join("host_mount_beta");
    for sub in ["ws", "repo", "db", "warm", "clips", "idx"] {
        fs::create_dir_all(loc_a.join(sub))?;
    }

    // Populate LocalFile, GitBlob, StateDbTurn, and PinnedClipping under loc_a
    fs::write(loc_a.join("ws/config.toml"), "PORTABLE_KEY = 777\n")?;
    fs::write(loc_a.join("ws/clip_src.txt"), "Portable web clipping body.\n")?;

    let repo_a = loc_a.join("repo");
    assert!(Command::new("git").arg("-C").arg(&repo_a).args(["init", "-q"]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo_a).args(["config", "user.email", "t@t"]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo_a).args(["config", "user.name", "t"]).status()?.success());
    fs::write(repo_a.join("lib.rs"), "pub const RELOC: u32 = 99;\n")?;
    assert!(Command::new("git").arg("-C").arg(&repo_a).args(["add", "."]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo_a).args(["commit", "-q", "-m", "init"]).status()?.success());
    let git_sha = String::from_utf8(
        Command::new("git").arg("-C").arg(&repo_a).args(["rev-parse", "HEAD"]).output()?.stdout,
    )?.trim().to_string();

    let mut pol_a = RootPolicy::new();
    pol_a.register_root(ROOT_STATE_DB, loc_a.join("db"))?;
    let db = StateDb::open_or_create_under_root(&pol_a, ROOT_STATE_DB, "state.db")?;
    db.append_turn(1, "user", "Relocated session turn alpha.", 10)?;
    db.append_turn(2, "assistant", "Relocated session turn beta: TOKEN-RELOC-42.", 20)?;
    drop(db);

    let (p_local, p_git, p_db, p_clip) = {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            loc_a.join("warm"),
            16 * 1024 * 1024,
            Some(loc_a.join("idx/index.anmp")),
            Some(loc_a.join("clips")),
            vec![
                (ROOT_WORKSPACE.into(), loc_a.join("ws")),
                (ROOT_REPO.into(), loc_a.join("repo")),
                (ROOT_STATE_DB.into(), loc_a.join("db")),
                (ROOT_EPHEMERAL.into(), loc_a.join("ws")),
            ],
        ))?;
        let p_local = eng.ingest_local_file_rel(ROOT_WORKSPACE, "config.toml", None, BirthRole::External, false)?;
        let p_git = eng.ingest_git_blob_rel(ROOT_REPO, &git_sha, "lib.rs", None, BirthRole::External, false)?;
        let p_db = eng.ingest_state_db_turn_rel(ROOT_STATE_DB, "state.db", 2, 1, BirthRole::Internal, false)?;
        let p_clip = eng.ingest_ephemeral_artifact_rel(
            ROOT_EPHEMERAL,
            "clip_src.txt",
            Some("https://portable.example/clip".into()),
            999,
            BirthRole::External,
            false,
        )?;
        let _ = eng.pin_pointer(p_clip)?;
        eng.save_index()?;
        (p_local, p_git, p_db, p_clip)
    };

    // Relocate entire tree from loc_a -> loc_b (loc_a ceases to exist!)
    fs::rename(&loc_a, &loc_b)?;
    assert!(!loc_a.exists());

    let mut eng_b = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        loc_b.join("warm"),
        16 * 1024 * 1024,
        Some(loc_b.join("idx/index.anmp")),
        Some(loc_b.join("clips")),
        vec![
            (ROOT_WORKSPACE.into(), loc_b.join("ws")),
            (ROOT_REPO.into(), loc_b.join("repo")),
            (ROOT_STATE_DB.into(), loc_b.join("db")),
            (ROOT_EPHEMERAL.into(), loc_b.join("ws")),
        ],
    ))?;
    eng_b.set_sinks_text("Anchor.\n")?;

    // Every single pointer (LocalFile, GitBlob, StateDbTurn, PinnedClipping) recalls cleanly at loc_b!
    for pid in [p_local, p_git, p_db, p_clip] {
        let out = eng_b.recall_and_mount(pid, MountMode::Sharp, 0)?;
        assert_eq!(out.source_tier, WakeupTier::Tier2ColdReencode);
    }
    Ok(())
}

/// Crafted ANMP0002 with non-bare WarmDiskKv path is rejected on decode,
/// and symlinked state.db outside root is rejected by Dir-FD `openat(O_NOFOLLOW)`.
#[test]
fn integration_dirfd_confinement_and_crafted_warm_path_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = TmpGuard::new("dirfd_crafted");
    let db_dir = tmp.path().join("db");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(&db_dir)?;
    fs::create_dir_all(&outside)?;

    // Create a valid state.db outside root, symlink into db_dir -> must be rejected by O_NOFOLLOW!
    let mut out_pol = RootPolicy::new();
    out_pol.register_root("out", &outside)?;
    let out_db = StateDb::open_or_create_under_root(&out_pol, "out", "secret.db")?;
    out_db.append_turn(1, "user", "SECRET_OUTSIDE_DB", 1)?;
    drop(out_db);
    std::os::unix::fs::symlink(outside.join("secret.db"), db_dir.join("escape.db"))?;

    let mut pol = RootPolicy::new();
    pol.register_root(ROOT_STATE_DB, &db_dir)?;
    assert!(matches!(
        StateDb::open_readonly_under_root(&pol, ROOT_STATE_DB, "escape.db"),
        Err(Error::PathOutsideAllowedRoot { .. })
    ));

    // Craft a raw valid-checksum ANMP0002 index whose WarmDiskKv filename is "../escape.ckvp"
    let sha = sha256_bytes(b"hello");
    let src = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.into(),
        rel_path: "a.txt".into(),
        byte_start: 0,
        byte_end: 5,
        whole_file: false,
        expected_sha256: sha,
    };
    let mut idx = PointerIndex::new();
    idx.insert(PointerRecord {
        pointer_id: PointerId::derive(&src, BirthRole::External),
        source: src,
        birth_role: BirthRole::External,
        source_sha256: sha,
        stat_hint: None,
        created_at_ns: 1,
        created_step: 1,
        last_access_step: 1,
        access_count: 1,
        peak_gaze_mass: 0.0,
        jepa_source_tag: JepaSourceTag::TextSketch512,
        projector_fp: DETERMINISTIC_PROJECTOR_FP,
        jepa_512: [0u16; 512],
        key_a2: Vec::new(),
        state: PointerState::WarmDiskKv {
            ckvp_filename: "safe_0001.ckvp".into(),
            ckvp_sha256: sha,
            n_tokens: 4,
        },
    })?;
    let mut raw = idx.to_bytes()?;
    let needle = b"safe_0001.ckvp";
    let pos = raw.windows(needle.len()).position(|w| w == needle).unwrap();
    // Replace same-length bare filename with path-traversal "../escape.ckvp" and recompute header+payload CRC32+SHA256!
    raw[pos..pos + needle.len()].copy_from_slice(b"../escape.ckvp");
    let hdr_prefix = raw[0..28].to_vec();
    let payload = raw[64..].to_vec();
    let new_crc = crc32_ieee_parts(&[&hdr_prefix, &payload]);
    let new_sha = sha256_parts(&[&hdr_prefix, &payload]);
    raw[28..32].copy_from_slice(&new_crc.to_le_bytes());
    raw[32..64].copy_from_slice(&new_sha);

    assert!(matches!(
        PointerIndex::from_bytes(&raw),
        Err(Error::CorruptFormat(_))
    ));
    Ok(())
}

/// Automatic Ebbinghaus promotion storage/commit failure inside `gc_sweep()`
/// MUST preserve the healthy pointer in memory, on disk, and in the saved index, and succeed on retry.
#[test]
fn integration_auto_promotion_storage_error_preserves_pointer() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("auto_promo_err");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &clips, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let body = b"Auto-promoted web spec: orbital relay key is SOLARIS-812.\n";
    let transient = ws.join("auto_resilient.txt");
    fs::write(&transient, body)?;

    let idx_path = idx_dir.join("index.anmp");
    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_path.clone()),
        Some(clips.clone()),
        vec![(ROOT_WORKSPACE.into(), ws.clone())],
    ))?;
    eng.set_sinks_text("<|im_start|>system\nAnswer concisely from memory pages.<|im_end|>\n")?;

    // Set a high promote_min_accesses initially so generate_and_reinforce reinforces gaze without
    // promoting yet, then lower it so `gc_sweep()` itself runs the automatic Ebbinghaus promotion!
    eng.set_ephemeral_policy(EphemeralPolicy {
        clippings_dir: clips.clone(),
        ephemeral_trial_steps: 100,
        ephemeral_trial_ttl_ns: 3_600_000_000_000,
        promote_min_accesses: 99,
        promote_min_gaze: 0.15,
    })?;

    let p = eng.ingest_ephemeral_artifact_rel(
        ROOT_WORKSPACE,
        "auto_resilient.txt",
        Some("https://solaris.example/relay".into()),
        1_700_900_000_000_000_000,
        BirthRole::External,
        true,
    )?;
    let _ = eng.recall_and_mount(p, MountMode::Sharp, 0)?;
    let gcfg = GenConfig {
        max_tokens: 8,
        temperature: 0.0,
        capture_gaze: true,
        capture_wsig: false,
        capture_eplh: false,
        ..Default::default()
    };
    let (_, _) = eng.generate_and_reinforce(
        "<|im_start|>user\nWhat is the orbital relay key?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        &gcfg,
    )?;
    assert!(eng.index().get(&p).unwrap().peak_gaze_mass >= 0.15);
    eng.save_index()?;

    // Lower threshold so gc_sweep() triggers automatic Ebbinghaus promotion
    eng.set_ephemeral_policy(EphemeralPolicy {
        clippings_dir: clips.clone(),
        ephemeral_trial_steps: 100,
        ephemeral_trial_ttl_ns: 3_600_000_000_000,
        promote_min_accesses: 2,
        promote_min_gaze: 0.15,
    })?;

    // Pre-create verified clip so the injected next-write failure hits the index commit inside gc_sweep!
    let sha = sha256_bytes(body);
    let clip_name = format!("{}.clip", anamnesis_v2::hex_encode(&sha));
    let encoded = anamnesis_v2::encode_pinned_clipping_blob(&sha, body);
    eng.policy().atomic_write_under_root(ROOT_CLIPPINGS, &clip_name, &encoded)?;

    eng.policy().set_fail_next_atomic_write(true);
    let sweep_err = eng.gc_sweep_at(1_700_900_010_000_000_000);
    assert!(sweep_err.is_err(), "gc_sweep must propagate storage/commit failure");

    // Healthy pointer MUST still be present in memory, on disk, and in the saved ANMP0002 index!
    assert!(transient.exists(), "transient file must survive failed auto-promotion");
    assert!(matches!(
        eng.index().get(&p).map(|r| &r.source),
        Some(SourceRef::EphemeralArtifact { lifecycle: ArtifactLifecycle::Ephemeral, .. })
    ));
    let disk_idx = PointerIndex::load_verified_under_root(eng.policy(), ROOT_INDEX, "index.anmp")?;
    assert!(disk_idx.get(&p).is_some(), "saved disk index must still contain healthy pointer");

    // Retry succeeds cleanly and promotes to PinnedClipping!
    let gc_ok = eng.gc_sweep_at(1_700_900_020_000_000_000)?;
    assert_eq!(gc_ok.promoted_to_clipping, 1);
    assert!(matches!(
        eng.index().get(&p).map(|r| &r.source),
        Some(SourceRef::EphemeralArtifact { lifecycle: ArtifactLifecycle::PinnedClipping, .. })
    ));
    assert!(!transient.exists());
    Ok(())
}

/// Two distinct captures sharing the EXACT SAME transient pathname and body
/// (distinct URI/timestamp) both pin cleanly, survive GC + reopen, and wake from Cold Tier-2.
#[test]
fn integration_shared_transient_pathname_both_pinned() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("shared_transient");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &clips, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let shared_file = ws.join("shared_capture.txt");
    fs::write(&shared_file, b"Shared transient capture payload: beacon=VORTEX-33.\n")?;
    let idx_path = idx_dir.join("index.anmp");

    let (p1, p2) = {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            16 * 1024 * 1024,
            Some(idx_path.clone()),
            Some(clips.clone()),
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        let p1 = eng.ingest_ephemeral_artifact_rel(
            ROOT_WORKSPACE,
            "shared_capture.txt",
            Some("https://capture-one.example/page".into()),
            10_000_001,
            BirthRole::External,
            false,
        )?;
        let p2 = eng.ingest_ephemeral_artifact_rel(
            ROOT_WORKSPACE,
            "shared_capture.txt",
            Some("https://capture-two.example/page".into()),
            20_000_002,
            BirthRole::External,
            false,
        )?;
        assert_ne!(p1, p2);

        // Pin #1 MUST keep shared_capture.txt alive because p2 still references it!
        let c1 = eng.pin_pointer(p1)?;
        assert!(c1.exists());
        assert!(shared_file.exists(), "shared transient must NOT be unlinked while p2 still references it");

        // Pin #2 succeeds and now unlinks shared_capture.txt since refcount of transient reached 0!
        let c2 = eng.pin_pointer(p2)?;
        assert_eq!(c1, c2);
        assert!(!shared_file.exists(), "shared transient should be unlinked once last reference migrated");
        (p1, p2)
    };

    // Reopen across restart, run GC, verify both captures preserve distinct provenance & wake from Cold!
    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_path),
        Some(clips),
        vec![(ROOT_WORKSPACE.into(), ws)],
    ))?;
    eng.set_sinks_text("Anchor.\n")?;
    let _ = eng.gc_sweep()?;
    assert!(eng.index().get(&p1).is_some());
    assert!(eng.index().get(&p2).is_some());
    assert_eq!(eng.recall_and_mount(p1, MountMode::Sharp, 0)?.source_tier, WakeupTier::Tier2ColdReencode);
    assert_eq!(eng.recall_and_mount(p2, MountMode::Sharp, 0)?.source_tier, WakeupTier::Tier2ColdReencode);
    Ok(())
}

/// When `index_path` is `None` (no durable index persistence configured),
/// `pin_pointer()` creates the durable clip AND retains the transient ephemeral file intact.
#[test]
fn integration_no_index_pin_retains_transient() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("no_index_pin");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    for d in [&ws, &warm, &clips] {
        fs::create_dir_all(d)?;
    }

    let transient = ws.join("transient_no_idx.txt");
    fs::write(&transient, b"Transient payload without durable index_path.\n")?;

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        None,
        Some(clips),
        vec![(ROOT_WORKSPACE.into(), ws)],
    ))?;
    let p = eng.ingest_ephemeral_artifact_rel(
        ROOT_WORKSPACE,
        "transient_no_idx.txt",
        Some("https://ephemeral-only.example/doc".into()),
        555,
        BirthRole::External,
        false,
    )?;
    let clip_path = eng.pin_pointer(p)?;
    assert!(clip_path.exists(), "durable clip should be created");
    assert!(
        transient.exists(),
        "transient file MUST be retained when index_path is None"
    );
    Ok(())
}

/// Aliased logical root IDs (two distinct root IDs naming the EXACT SAME
/// directory, AND overlapping parent/subdir roots) MUST share canonical `(parent_dev, parent_ino,
/// leaf_name)` refcounts during BOTH `pin_pointer` and trial-expiry `gc_sweep`.
#[test]
fn integration_aliased_and_overlapping_roots_transient_refcount() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("aliased_roots");
    let shared_dir = tmp.path().join("shared_root");
    let nested_dir = shared_dir.join("nested");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&shared_dir, &nested_dir, &warm, &clips, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let alias_file = shared_dir.join("alias_cap.txt");
    let overlap_file = nested_dir.join("overlap_cap.txt");
    let exp_overlap_file = nested_dir.join("exp_overlap.txt");
    fs::write(&alias_file, b"Aliased root capture: beacon=AURORA-701.\n")?;
    fs::write(&overlap_file, b"Overlapping root capture: beacon=BOREALIS-802.\n")?;
    fs::write(&exp_overlap_file, b"Expiry overlap capture: beacon=ZENITH-903.\n")?;

    let idx_path = idx_dir.join("index.anmp");
    let (p_alias_1, p_alias_2, p_ov_1, p_ov_2) = {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            16 * 1024 * 1024,
            Some(idx_path.clone()),
            Some(clips.clone()),
            vec![
                (ROOT_WORKSPACE.into(), shared_dir.clone()),
                (ROOT_EPHEMERAL.into(), shared_dir.clone()),
                ("sub_ephemeral".into(), nested_dir.clone()),
            ],
        ))?;
        // Verify RootPolicy recorded identical (dev, ino) for aliased roots!
        assert_eq!(
            eng.policy().root_dev_ino(ROOT_WORKSPACE),
            eng.policy().root_dev_ino(ROOT_EPHEMERAL)
        );
        assert_eq!(
            eng.policy()
                .canonical_parent_leaf_identity(ROOT_WORKSPACE, "nested/overlap_cap.txt")?,
            eng.policy()
                .canonical_parent_leaf_identity("sub_ephemeral", "overlap_cap.txt")?
        );

        // Case 1: Exact directory alias ("workspace" vs "ephemeral")
        let p_alias_1 = eng.ingest_ephemeral_artifact_rel(
            ROOT_WORKSPACE,
            "alias_cap.txt",
            Some("https://alias.example/one".into()),
            1001,
            BirthRole::External,
            false,
        )?;
        let p_alias_2 = eng.ingest_ephemeral_artifact_rel(
            ROOT_EPHEMERAL,
            "alias_cap.txt",
            Some("https://alias.example/two".into()),
            1002,
            BirthRole::External,
            false,
        )?;
        let c1 = eng.pin_pointer(p_alias_1)?;
        assert!(c1.exists());
        assert!(
            alias_file.exists(),
            "pinning capture #1 under workspace MUST NOT unlink transient still referenced under aliased ephemeral root"
        );
        let c2 = eng.pin_pointer(p_alias_2)?;
        assert_eq!(c1, c2);
        assert!(!alias_file.exists(), "transient unlinked once both aliased captures pinned");

        // Case 2: Overlapping parent/subdir ("workspace:nested/overlap_cap.txt" vs "sub_ephemeral:overlap_cap.txt")
        let p_ov_1 = eng.ingest_ephemeral_artifact_rel(
            ROOT_WORKSPACE,
            "nested/overlap_cap.txt",
            Some("https://overlap.example/parent".into()),
            2001,
            BirthRole::External,
            false,
        )?;
        let p_ov_2 = eng.ingest_ephemeral_artifact_rel(
            "sub_ephemeral",
            "overlap_cap.txt",
            Some("https://overlap.example/subdir".into()),
            2002,
            BirthRole::External,
            false,
        )?;
        let co1 = eng.pin_pointer(p_ov_1)?;
        assert!(co1.exists());
        assert!(
            overlap_file.exists(),
            "pinning capture under parent root MUST NOT unlink file still referenced under nested subdir root"
        );
        let co2 = eng.pin_pointer(p_ov_2)?;
        assert_eq!(co1, co2);
        assert!(!overlap_file.exists());

        // Case 3: Expiry path under overlapping roots: expiring #1 MUST NOT unlink while #2 is still in trial!
        let t_old: u64 = 1_000_000_000;
        let t_fresh: u64 = 9_000_000_000;
        eng.set_ephemeral_policy(EphemeralPolicy {
            clippings_dir: clips.clone(),
            ephemeral_trial_steps: 0,
            ephemeral_trial_ttl_ns: 5_000_000_000,
            promote_min_accesses: 99,
            promote_min_gaze: 0.99,
        })?;
        let p_exp_1 = eng.ingest_ephemeral_artifact_rel(
            ROOT_WORKSPACE,
            "nested/exp_overlap.txt",
            Some("https://expiry.example/old".into()),
            t_old,
            BirthRole::External,
            false,
        )?;
        let p_exp_2 = eng.ingest_ephemeral_artifact_rel(
            "sub_ephemeral",
            "exp_overlap.txt",
            Some("https://expiry.example/fresh".into()),
            t_fresh,
            BirthRole::External,
            false,
        )?;
        let gc = eng.gc_sweep_at(t_fresh + 1_000_000_000)?;
        assert_eq!(gc.ephemeral_reaped, 1);
        assert!(eng.index().get(&p_exp_1).is_none());
        assert!(eng.index().get(&p_exp_2).is_some());
        assert!(
            exp_overlap_file.exists(),
            "expiring capture #1 MUST NOT unlink file still referenced by live capture #2 under nested root"
        );

        (p_alias_1, p_alias_2, p_ov_1, p_ov_2)
    };

    // Reopen across restart and verify ALL 4 pinned captures survive and wake cleanly from Cold Tier-2!
    let mut eng2 = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_path),
        Some(clips),
        vec![
            (ROOT_WORKSPACE.into(), shared_dir),
            (ROOT_EPHEMERAL.into(), nested_dir),
        ],
    ))?;
    eng2.set_sinks_text("Anchor.\n")?;
    for pid in [p_alias_1, p_alias_2, p_ov_1, p_ov_2] {
        let out = eng2.recall_and_mount(pid, MountMode::Sharp, 0)?;
        assert_eq!(out.source_tier, WakeupTier::Tier2ColdReencode);
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Operational I/O errors (`EACCES` via `chmod 000`) during coherency check,
/// recall, or `gc_sweep` MUST propagate as `Err(Error::Io { .. })` WITHOUT tombstoning or
/// compacting the healthy pointer, and succeed cleanly once readable again.
#[test]
fn integration_operational_io_error_coherency_gc_preserves_pointer() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("op_io_gc");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let doc = ws.join("protected_doc.txt");
    fs::write(&doc, b"Critical calibration constant: ALPHA_OMEGA = 4096.\n")?;
    let idx_path = idx_dir.join("index.anmp");

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_path),
        None,
        vec![(ROOT_WORKSPACE.into(), ws)],
    ))?;
    eng.set_sinks_text("Anchor.\n")?;
    let p = eng.ingest_local_file_rel(ROOT_WORKSPACE, "protected_doc.txt", None, BirthRole::External, false)?;
    eng.save_index()?;

    // Simulate temporary operational read failure (`chmod 000` -> EACCES)
    fs::set_permissions(&doc, fs::Permissions::from_mode(0o000))?;
    let snap = eng.index().get(&p).unwrap().clone();
    let coh_res = check_coherency(&snap, eng.policy(), true);
    let recall_res = eng.recall_and_mount(p, MountMode::Sharp, 0);
    let gc_res = eng.gc_sweep();
    // Always restore permissions immediately before asserting so TmpGuard can clean up!
    fs::set_permissions(&doc, fs::Permissions::from_mode(0o644))?;

    assert!(
        matches!(coh_res, Err(Error::Io { .. })),
        "check_coherency must return Err(Error::Io), not Missing; got {coh_res:?}"
    );
    assert!(
        matches!(recall_res, Err(Error::Io { .. })),
        "recall_and_mount must propagate Err(Error::Io); got {recall_res:?}"
    );
    assert!(
        matches!(gc_res, Err(Error::Io { .. })),
        "gc_sweep must propagate Err(Error::Io); got {gc_res:?}"
    );

    // Healthy pointer MUST survive untouched in memory AND in the persisted ANMP0002 index!
    assert!(
        matches!(eng.index().get(&p).map(|r| &r.state), Some(PointerState::ColdDormant)),
        "healthy pointer must NOT be tombstoned on operational I/O error"
    );
    let disk_idx = PointerIndex::load_verified_under_root(eng.policy(), ROOT_INDEX, "index.anmp")?;
    assert!(disk_idx.get(&p).is_some(), "persisted index must still retain healthy pointer");

    // Retry succeeds cleanly once storage is readable again!
    let gc_ok = eng.gc_sweep()?;
    assert_eq!(gc_ok.tombstoned, 0);
    assert_eq!(gc_ok.live_remaining, 1);
    let woke = eng.recall_and_mount(p, MountMode::Sharp, 0)?;
    assert_eq!(woke.source_tier, WakeupTier::Tier2ColdReencode);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Operational read errors (`EACCES` via `chmod 000`) during warm restart
/// `reconcile_on_reopen` MUST propagate BEFORE downgrading state to `ColdDormant` or running
/// orphan cleanup so a valid `.ckvp` is NEVER deleted on a temporary read failure.
#[test]
fn integration_operational_io_error_warm_reopen_preserves_ckvp() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("op_io_warm_reopen");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    fs::write(ws.join("warm_target.txt"), b"Warm restart target payload: CODE-7711.\n")?;
    let idx_path = idx_dir.join("index.anmp");

    let (p, ckvp_path) = {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            32 * 1024 * 1024,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        eng.set_sinks_text("Anchor.\n")?;
        let p = eng.ingest_local_file_rel(ROOT_WORKSPACE, "warm_target.txt", None, BirthRole::External, true)?;
        let st = eng.demote_to_warm(p)?;
        let fname = match st {
            PointerState::WarmDiskKv { ckvp_filename, .. } => ckvp_filename,
            other => return Err(format!("expected WarmDiskKv, got {other:?}").into()),
        };
        eng.save_index()?;
        (p, warm.join(fname))
    };
    assert!(ckvp_path.exists());

    // Simulate temporary EACCES on the valid CKVP file during reopen
    fs::set_permissions(&ckvp_path, fs::Permissions::from_mode(0o000))?;
    let reopen_res = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm.clone(),
        32 * 1024 * 1024,
        Some(idx_path.clone()),
        None,
        vec![(ROOT_WORKSPACE.into(), ws.clone())],
    ));
    let survived_on_disk = ckvp_path.exists();
    // Always restore permissions immediately
    fs::set_permissions(&ckvp_path, fs::Permissions::from_mode(0o600))?;

    assert!(
        matches!(reopen_res, Err(Error::Io { .. })),
        "warm reopen must propagate Err(Error::Io) on unreadable CKVP"
    );
    assert!(
        survived_on_disk,
        "valid CKVP file MUST NOT be unlinked as an orphan during temporary read error"
    );

    // Retry reopen once readable -> succeeds and loads from Tier-1 Warm CKVP!
    let mut eng2 = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        32 * 1024 * 1024,
        Some(idx_path),
        None,
        vec![(ROOT_WORKSPACE.into(), ws)],
    ))?;
    eng2.set_sinks_text("Anchor.\n")?;
    assert_eq!(eng2.tier_accounting()?.tier1_warm_files, 1);
    let out = eng2.recall_and_mount(p, MountMode::Sharp, 0)?;
    assert_eq!(out.source_tier, WakeupTier::Tier1WarmCkvpLoad);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// When a prior attempt wrote + renamed `<sha>.clip` but failed its
/// clipping-directory `fsync`, retrying `pin_pointer` (clip-reuse path) MUST explicitly
/// `fsync` `ROOT_CLIPPINGS` BEFORE committing the index or unlinking the transient file.
#[test]
fn integration_clip_reuse_retry_enforces_clip_dir_sync() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("clip_reuse_sync");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let clips = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &clips, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    let body = b"Clip-reuse durability barrier test payload: BARRIER-44.\n";
    let transient = ws.join("barrier_src.txt");
    fs::write(&transient, body)?;
    let sha = sha256_bytes(body);
    let expected_clip = clips.join(format!("{}.clip", anamnesis_v2::hex_encode(&sha)));

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_dir.join("index.anmp")),
        Some(clips),
        vec![(ROOT_WORKSPACE.into(), ws)],
    ))?;
    eng.set_sinks_text("Anchor.\n")?;
    let p = eng.ingest_ephemeral_artifact_rel(
        ROOT_WORKSPACE,
        "barrier_src.txt",
        Some("https://durability.example/barrier".into()),
        7777,
        BirthRole::External,
        false,
    )?;
    eng.save_index()?;

    // Attempt #1: post-rename dir sync fails -> clip is visible on disk, transient retained, state still Ephemeral!
    eng.policy().set_fail_next_dir_sync(true);
    assert!(matches!(eng.pin_pointer(p), Err(Error::Io { .. })));
    assert!(expected_clip.exists(), "renamed clip exists on disk after post-rename dir sync failure");
    assert!(transient.exists(), "transient must survive post-rename dir sync failure");
    assert!(matches!(
        eng.index().get(&p).map(|r| &r.source),
        Some(SourceRef::EphemeralArtifact { lifecycle: ArtifactLifecycle::Ephemeral, .. })
    ));

    // Attempt #2 (Clip-reuse retry!): inject dir-sync failure AGAIN -> MUST fail on ROOT_CLIPPINGS fsync
    // and retain the transient file!
    eng.policy().set_fail_next_dir_sync(true);
    assert!(
        matches!(eng.pin_pointer(p), Err(Error::Io { .. })),
        "clip reuse MUST fsync ROOT_CLIPPINGS before committing index or unlinking transient"
    );
    assert!(transient.exists(), "transient must survive failed clip-reuse dir sync");
    assert!(matches!(
        eng.index().get(&p).map(|r| &r.source),
        Some(SourceRef::EphemeralArtifact { lifecycle: ArtifactLifecycle::Ephemeral, .. })
    ));

    // Attempt #3 (healthy retry): clip-reuse sync succeeds, index commits, transient unlinked!
    let clip_path = eng.pin_pointer(p)?;
    assert_eq!(clip_path, expected_clip);
    assert!(!transient.exists());
    assert!(matches!(
        eng.index().get(&p).map(|r| &r.source),
        Some(SourceRef::EphemeralArtifact { lifecycle: ArtifactLifecycle::PinnedClipping, .. })
    ));
    let woke = eng.recall_and_mount(p, MountMode::Sharp, 0)?;
    assert_eq!(woke.source_tier, WakeupTier::Tier2ColdReencode);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// GPU Pointer-First Policy (`TierPolicy::pointer_first_direct()`, `max_warm_bytes = 0`):
/// Verifies direct Tier-0 Hot <-> Tier-2 Cold operation with ZERO `.ckvp` files ever created
/// on disk (under both automatic Hot eviction and explicit `demote_to_warm`), clean Tier-2
/// wake-up, and causal recall!
#[test]
fn integration_pointer_first_direct_tier0_tier2_zero_ckvp() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("direct_t0_t2");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    for d in [&ws, &warm] {
        fs::create_dir_all(d)?;
    }

    fs::write(
        ws.join("doc_a.txt"),
        "Station Polaris primary telemetry token is POLARIS-8842.\n",
    )?;
    fs::write(ws.join("doc_b.txt"), "Auxiliary thermal note beta-204.\n")?;
    fs::write(ws.join("doc_c.txt"), "Auxiliary coolant note gamma-309.\n")?;

    let mut fcfg = make_fovea_06b_cfg();
    fcfg.band1_max_slots = 2; // Tight Hot slot cap forces eviction on 3rd ingest!

    let mut eng = AnamnesisV2Engine::open(EngineConfig {
        fovea_cfg: fcfg,
        n_gpu_layers: 0,
        warm_cache_dir: warm.clone(),
        tier_policy: TierPolicy::pointer_first_direct(),
        index_path: None,
        clippings_dir: None,
        profile_path: None,
        profile_strict_hash: true,
        jepa_projector_path: None,
        paginate_policy: PaginatePolicy::Off,
        logical_roots: vec![(ROOT_WORKSPACE.into(), ws)],
        allowed_roots: Vec::new(),
    })?;
    assert!(eng.tier_policy().is_direct_tier0_tier2());
    assert_eq!(eng.tier_policy().max_warm_bytes, 0);
    eng.set_sinks_text("<|im_start|>system\nAnswer concisely from memory pages.<|im_end|>\n")?;

    let p_a = eng.ingest_local_file_rel(ROOT_WORKSPACE, "doc_a.txt", None, BirthRole::External, true)?;
    let _p_b = eng.ingest_local_file_rel(ROOT_WORKSPACE, "doc_b.txt", None, BirthRole::External, true)?;
    // 3rd Hot ingest exceeds band1_max_slots=2 -> automatic eviction demotes straight to ColdDormant!
    let p_c = eng.ingest_local_file_rel(ROOT_WORKSPACE, "doc_c.txt", None, BirthRole::External, true)?;

    // Explicit demote_to_warm also goes straight to ColdDormant with ZERO .ckvp files on disk!
    let st_c = eng.demote_to_warm(p_c)?;
    assert_eq!(st_c, PointerState::ColdDormant);

    let acc = eng.tier_accounting()?;
    assert_eq!(acc.tier1_warm_files, 0);
    assert_eq!(acc.tier1_warm_bytes, 0);
    assert_eq!(acc.tier1_max_bytes, 0);
    assert_eq!(fs::read_dir(&warm)?.flatten().count(), 0, "0 .ckvp files must ever be written");

    // Ensure p_a is ColdDormant, then wake directly from Tier-2 and verify causal recall!
    let _ = eng.demote_to_cold(p_a)?;
    let woke = eng.recall_and_mount(p_a, MountMode::Sharp, 0)?;
    assert_eq!(woke.source_tier, WakeupTier::Tier2ColdReencode);

    let gcfg = GenConfig {
        max_tokens: 24,
        temperature: 0.0,
        capture_gaze: true,
        capture_wsig: false,
        capture_eplh: false,
        ..Default::default()
    };
    let (gen, reinf) = eng.generate_and_reinforce(
        "<|im_start|>user\nWhat is the Station Polaris primary telemetry token?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        &gcfg,
    )?;
    assert!(
        gen.text.contains("POLARIS-8842"),
        "expected POLARIS-8842 in direct Tier-2 wake-up output, got: {}",
        gen.text
    );
    assert!(!reinf.is_empty() && reinf[0].updated_peak_gaze_mass > 0.0);
    assert_eq!(fs::read_dir(&warm)?.flatten().count(), 0);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Good-View JEPA Fail-Closed Engine Loading & Synthetic `ANMJ0001` Integration:
/// Rejects corrupt, truncated, FIFO, and wrong-`in_dim` projector files fail-closed,
/// and runs cleanly with a matching `in_dim` projector using `GoodViewJepa512` + Lex-Gated fusion!
#[test]
fn integration_jepa_projector_fail_closed_and_synthetic_engine() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("jepa_engine_fc");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    for d in [&ws, &warm] {
        fs::create_dir_all(d)?;
    }
    fs::write(ws.join("alpha.txt"), "Alpha thermal containment loop pressure sensor.\n")?;
    fs::write(ws.join("beta.txt"), "Beta cryptographic stream cipher nonce rotation.\n")?;

    // 1. Corrupt bytes rejected
    let bad_path = tmp.path().join("corrupt.bin");
    fs::write(&bad_path, b"NOT_A_VALID_JEPA_FILE")?;
    let mut cfg = make_engine_cfg(make_fovea_06b_cfg(), warm.clone(), 0, None, None, vec![]);
    cfg.jepa_projector_path = Some(bad_path);
    assert!(matches!(AnamnesisV2Engine::open(cfg), Err(Error::CorruptFormat(_))));

    // 2. FIFO rejected non-blockingly
    let fifo_path = tmp.path().join("jepa_pipe.bin");
    assert!(Command::new("mkfifo").arg(&fifo_path).status()?.success());
    let mut cfg_fifo = make_engine_cfg(make_fovea_06b_cfg(), warm.clone(), 0, None, None, vec![]);
    cfg_fifo.jepa_projector_path = Some(fifo_path);
    assert!(matches!(AnamnesisV2Engine::open(cfg_fifo), Err(Error::NotRegularFile { .. })));

    // 3. Wrong in_dim (2560 vs 0.6B n_embd=1024) rejected fail-closed!
    let wrong_proj = JepaProjector::from_parts(
        64,
        16,
        JEPA_DIM,
        1e-6,
        0.1,
        vec![1.0; 64],
        vec![0.01; JEPA_DIM * 64],
        vec![0.01; 16 * 64],
        vec![0.01; JEPA_DIM * 16],
    )?;
    let wrong_path = tmp.path().join("wrong_dim.bin");
    fs::write(&wrong_path, wrong_proj.to_anmj_bytes(true)?)?;
    let mut cfg_wrong = make_engine_cfg(make_fovea_06b_cfg(), warm.clone(), 0, None, None, vec![]);
    cfg_wrong.jepa_projector_path = Some(wrong_path);
    assert!(matches!(AnamnesisV2Engine::open(cfg_wrong), Err(Error::InvalidArg(_))));

    // 4. Valid synthetic ANMJ0001 projector matching Qwen3-0.6B n_embd=1024 loads & runs Lex-Gated search!
    let in_dim = 1024usize;
    let hid_dim = 32usize;
    let in_norm_w = vec![1.0f32; in_dim];
    let w_lin: Vec<f32> = (0..JEPA_DIM * in_dim)
        .map(|i| (((i * 31) % 97) as f32 - 48.0) * 0.001)
        .collect();
    let w_fc1: Vec<f32> = (0..hid_dim * in_dim)
        .map(|i| (((i * 19) % 83) as f32 - 41.0) * 0.001)
        .collect();
    let w_fc2: Vec<f32> = (0..JEPA_DIM * hid_dim)
        .map(|i| (((i * 43) % 89) as f32 - 44.0) * 0.001)
        .collect();
    let valid_proj = JepaProjector::from_parts(
        in_dim,
        hid_dim,
        JEPA_DIM,
        1e-6,
        0.1,
        in_norm_w,
        w_lin,
        w_fc1,
        w_fc2,
    )?;
    let valid_path = tmp.path().join("valid_1024.bin");
    fs::write(&valid_path, valid_proj.to_anmj_bytes(true)?)?;

    let mut fcfg = make_fovea_06b_cfg();
    fcfg.enable_taps = true;
    let mut cfg_ok = make_engine_cfg(
        fcfg,
        warm,
        0,
        None,
        None,
        vec![(ROOT_WORKSPACE.into(), ws)],
    );
    cfg_ok.jepa_projector_path = Some(valid_path);
    let mut eng = AnamnesisV2Engine::open(cfg_ok)?;
    eng.set_sinks_text("Anchor.\n")?;
    let p_a = eng.ingest_local_file_rel(ROOT_WORKSPACE, "alpha.txt", None, BirthRole::External, true)?;
    let _p_b = eng.ingest_local_file_rel(ROOT_WORKSPACE, "beta.txt", None, BirthRole::External, true)?;
    assert_eq!(eng.index().get(&p_a).unwrap().jepa_source_tag, JepaSourceTag::GoodViewJepa512);

    let hits = eng.hybrid_retrieve("thermal containment loop pressure sensor", true, 2)?;
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].pointer_id, p_a);
    assert!(hits[0].semantic_score.is_finite() && hits[0].hybrid_score.is_finite());
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Optional Live Good-View JEPA Binary Test (runs when `ANAMNESIS_TEST_JEPA_PATH` is set;
/// skips cleanly when unset so standalone clones without trained weights stay 100% green).
#[test]
fn integration_live_good_view_jepa_optional() -> Result<(), Box<dyn std::error::Error>> {
    if !model_4b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_4B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let jepa_path = match std::env::var("ANAMNESIS_TEST_JEPA_PATH") {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => {
            eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_JEPA_PATH not set");
            return Ok(());
        }
    };

    // 1. Load trained Good-View JEPA weights & verify dimensions, unit norm, and ANMJ0001 parity
    let proj = JepaProjector::load_from_path(&jepa_path)?;
    assert_eq!(proj.in_dim(), 2560);
    assert_eq!(proj.hidden_dim(), 512);
    assert_eq!(proj.out_dim(), JEPA_DIM);

    let probe_x: Vec<f32> = (0..2560).map(|i| ((i as f32) * 0.037).sin()).collect();
    let z_st = proj.project_f32(&probe_x)?;
    let norm_sq: f32 = z_st.iter().map(|v| v * v).sum();
    assert!((norm_sq - 1.0).abs() < 1e-4, "expected unit norm, got {norm_sq}");

    let anmj_bytes = proj.to_anmj_bytes(true)?;
    let proj_rt = JepaProjector::from_bytes(&anmj_bytes)?;
    assert_eq!(proj_rt.fingerprint(), proj.fingerprint());
    let z_rt = proj_rt.project_f32(&probe_x)?;
    let max_diff = z_st
        .iter()
        .zip(z_rt.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff <= 1e-5, "ANMJ0001 round-trip max_abs_diff={max_diff} > 1e-5");

    // 2. Live Qwen3-4B CPU conceptual retrieval with Good-View JEPA + Lex-Gated fusion (`ngl=0`)
    let tmp = TmpGuard::new("live_jepa_4b");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    for d in [&ws, &warm] {
        fs::create_dir_all(d)?;
    }

    fs::write(
        ws.join("landauer.txt"),
        "Landauer's principle establishes that erasing a single bit of information dissipates at least k_B T ln(2) of heat into the thermal bath.\n",
    )?;
    fs::write(
        ws.join("cipher.txt"),
        "ChaCha20 mixes 32-bit state words across twenty quarter-rounds using modular addition, bitwise XOR, and fixed left rotations.\n",
    )?;
    fs::write(
        ws.join("graph.txt"),
        "Dijkstra's priority queue relaxes outgoing weighted edges greedily to compute single-source shortest paths on non-negative graphs.\n",
    )?;
    fs::write(
        ws.join("optics.txt"),
        "Chromatic dispersion in silica glass spreads optical pulses because refractive index varies with wavelength across the spectrum.\n",
    )?;

    let mut cfg = make_engine_cfg(
        make_fovea_4b_cfg(),
        warm,
        0, // GPU Pointer-First direct mode (0 .ckvp files)
        None,
        None,
        vec![(ROOT_WORKSPACE.into(), ws)],
    );
    cfg.jepa_projector_path = Some(jepa_path);

    let mut eng = AnamnesisV2Engine::open(cfg)?;
    eng.set_sinks_text("<|im_start|>system\nRetrieve conceptually relevant memory pages.<|im_end|>\n")?;

    let p_landauer = eng.ingest_local_file_rel(ROOT_WORKSPACE, "landauer.txt", None, BirthRole::External, true)?;
    let _p_cipher = eng.ingest_local_file_rel(ROOT_WORKSPACE, "cipher.txt", None, BirthRole::External, true)?;
    let _p_graph = eng.ingest_local_file_rel(ROOT_WORKSPACE, "graph.txt", None, BirthRole::External, true)?;
    let _p_optics = eng.ingest_local_file_rel(ROOT_WORKSPACE, "optics.txt", None, BirthRole::External, true)?;
    assert_eq!(
        eng.index().get(&p_landauer).unwrap().jepa_source_tag,
        JepaSourceTag::GoodViewJepa512
    );

    // Entity-free conceptual paraphrase (zero shared rare words like "Landauer", "k_B", "erasing", "bit")!
    let entity_free_query = "<|im_start|>user\nWhat physical law sets the minimum energy lost as warmth whenever a computer irreversibly wipes memory state?<|im_end|>\n<|im_start|>assistant\n<think>\n";
    let hits = eng.hybrid_retrieve(entity_free_query, true, 4)?;
    assert_eq!(hits.len(), 4);
    assert!(hits.iter().all(|h| h.dense_space_matched));
    assert_eq!(
        hits[0].pointer_id, p_landauer,
        "Good-View JEPA Lex-Gated search should rank Landauer page Top-1 on entity-free conceptual paraphrase; hits={hits:?}"
    );
    assert!(hits[0].semantic_score > hits[1].semantic_score);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Temporary permission failure on `.git/objects` during `gc_sweep` MUST propagate `Error::Io`
/// WITHOUT tombstoning the healthy `GitBlob` pointer, and recover cleanly once permissions are restored.
#[test]
fn integration_git_permission_error_preserves_pointer_across_gc() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("git_perm_gc");
    let repo = tmp.path().join("repo");
    let warm = tmp.path().join("warm");
    let idx_dir = tmp.path().join("idx");
    for d in [&repo, &warm, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    assert!(Command::new("git").arg("-C").arg(&repo).args(["init", "-q"]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo).args(["config", "user.email", "t@t"]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo).args(["config", "user.name", "t"]).status()?.success());
    fs::write(repo.join("module.rs"), "pub const GIT_GUARD: u32 = 31415;\n")?;
    assert!(Command::new("git").arg("-C").arg(&repo).args(["add", "."]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo).args(["commit", "-q", "-m", "init"]).status()?.success());
    let head_sha = String::from_utf8(
        Command::new("git").arg("-C").arg(&repo).args(["rev-parse", "HEAD"]).output()?.stdout,
    )?.trim().to_string();

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        16 * 1024 * 1024,
        Some(idx_dir.join("index.anmp")),
        None,
        vec![(ROOT_REPO.into(), repo.clone())],
    ))?;
    eng.set_sinks_text("Anchor.\n")?;
    let p_git = eng.ingest_git_blob_rel(ROOT_REPO, &head_sha, "module.rs", None, BirthRole::External, false)?;
    eng.save_index()?;

    // 1. Deny permissions on `.git/objects` -> GC must propagate Error::Io and keep p_git alive!
    let objects_dir = repo.join(".git/objects");
    fs::set_permissions(&objects_dir, fs::Permissions::from_mode(0o000))?;
    let gc_err_1 = eng.gc_sweep();
    fs::set_permissions(&objects_dir, fs::Permissions::from_mode(0o755))?;

    assert!(
        matches!(gc_err_1, Err(Error::Io { .. })),
        "expected Error::Io on unreadable .git/objects, got {gc_err_1:?}"
    );
    assert!(
        matches!(eng.index().get(&p_git).map(|r| &r.state), Some(PointerState::ColdDormant)),
        "healthy git pointer must NOT be tombstoned when .git/objects is temporarily unreadable"
    );

    // 2. Deny permissions on loose object bucket `.git/objects/<aa>` -> also propagates Error::Io!
    let bucket_dir = objects_dir.join(&head_sha[..2]);
    if bucket_dir.is_dir() {
        fs::set_permissions(&bucket_dir, fs::Permissions::from_mode(0o000))?;
        let gc_err_2 = eng.gc_sweep();
        fs::set_permissions(&bucket_dir, fs::Permissions::from_mode(0o755))?;
        assert!(
            matches!(gc_err_2, Err(Error::Io { .. })),
            "expected Error::Io on unreadable loose object subdir, got {gc_err_2:?}"
        );
        assert!(eng.index().get(&p_git).is_some());
    }

    // 3. Recovery succeeds cleanly once permissions are restored!
    let gc_ok = eng.gc_sweep()?;
    assert_eq!(gc_ok.tombstoned, 0);
    assert_eq!(gc_ok.live_remaining, 1);
    let woke = eng.recall_and_mount(p_git, MountMode::Sharp, 0)?;
    assert_eq!(woke.source_tier, WakeupTier::Tier2ColdReencode);

    // 4. Genuinely missing git object IS still classified as SourceMissing!
    let missing_res = eng.ingest_git_blob_rel(
        ROOT_REPO,
        "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        "module.rs",
        None,
        BirthRole::External,
        false,
    );
    assert!(matches!(missing_res, Err(Error::SourceMissing { .. })));
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Enabling, disabling, or replacing a JEPA projector on a reopened index MUST NEVER mix
/// incompatible dense embedding spaces: compatible records use dense+lexical while incompatible
/// records cleanly fall back to lexical Key A2 (`dense_space_matched == false`, `semantic_score == 0.0`).
#[test]
fn integration_reopen_incompatible_projector_space_lexical_fallback() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("proj_space_compat");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &idx_dir] {
        fs::create_dir_all(d)?;
    }

    fs::write(ws.join("det_doc.txt"), "Deterministic baseline sensor_alpha_901 coolant curve.\n")?;
    fs::write(ws.join("proj_a_doc.txt"), "Projector A telemetry_beta_902 pressure regulator.\n")?;
    fs::write(ws.join("proj_b_doc.txt"), "Projector B calibration_gamma_903 optical mirror.\n")?;

    let make_proj_file = |name: &str, seed_mul: usize| -> Result<PathBuf, Box<dyn std::error::Error>> {
        let in_dim = 1024usize;
        let hid_dim = 16usize;
        let proj = JepaProjector::from_parts(
            in_dim,
            hid_dim,
            JEPA_DIM,
            1e-6,
            0.12,
            vec![1.0f32; in_dim],
            (0..JEPA_DIM * in_dim)
                .map(|i| (((i * seed_mul) % 97) as f32 - 48.0) * 0.001)
                .collect(),
            (0..hid_dim * in_dim)
                .map(|i| (((i * (seed_mul + 6)) % 83) as f32 - 41.0) * 0.001)
                .collect(),
            (0..JEPA_DIM * hid_dim)
                .map(|i| (((i * (seed_mul + 12)) % 89) as f32 - 44.0) * 0.001)
                .collect(),
        )?;
        let p = tmp.path().join(name);
        fs::write(&p, proj.to_anmj_bytes(true)?)?;
        Ok(p)
    };
    let proj_a_path = make_proj_file("proj_a.bin", 31)?;
    let proj_b_path = make_proj_file("proj_b.bin", 47)?;
    let idx_path = idx_dir.join("index.anmp");

    // Step 1: Ingest det_doc under deterministic mode (no JEPA projector)
    let p_det = {
        let mut fcfg = make_fovea_06b_cfg();
        fcfg.enable_taps = true;
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            fcfg,
            warm.clone(),
            0,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        eng.set_sinks_text("Anchor.\n")?;
        let p_det = eng.ingest_local_file_rel(ROOT_WORKSPACE, "det_doc.txt", None, BirthRole::External, true)?;
        assert_eq!(eng.index().get(&p_det).unwrap().projector_fp, DETERMINISTIC_PROJECTOR_FP);
        eng.save_index()?;
        p_det
    };

    // Step 2: Reopen WITH projector A enabled -> det_doc MUST fall back to lexical (dense_space_matched=false);
    // ingest proj_a_doc under projector A -> proj_a_doc matches densely!
    let p_a = {
        let mut fcfg = make_fovea_06b_cfg();
        fcfg.enable_taps = true;
        let mut cfg = make_engine_cfg(
            fcfg,
            warm.clone(),
            0,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        );
        cfg.jepa_projector_path = Some(proj_a_path.clone());
        let mut eng = AnamnesisV2Engine::open(cfg)?;
        eng.set_sinks_text("Anchor.\n")?;

        let p_a = eng.ingest_local_file_rel(ROOT_WORKSPACE, "proj_a_doc.txt", None, BirthRole::External, true)?;
        let hits = eng.hybrid_retrieve("sensor_alpha_901 coolant curve", true, 2)?;
        let h_det = hits.iter().find(|h| h.pointer_id == p_det).unwrap();
        let h_a = hits.iter().find(|h| h.pointer_id == p_a).unwrap();
        assert!(!h_det.dense_space_matched && h_det.semantic_score == 0.0);
        assert!(h_a.dense_space_matched);
        assert_eq!(hits[0].pointer_id, p_det, "strong Key A2 lexical fallback still retrieves p_det");
        eng.save_index()?;
        p_a
    };

    // Step 3: Reopen WITH projector B (replaced!) -> BOTH p_det and p_a fall back to lexical; p_b matches densely!
    let p_b = {
        let mut fcfg = make_fovea_06b_cfg();
        fcfg.enable_taps = true;
        let mut cfg = make_engine_cfg(
            fcfg,
            warm.clone(),
            0,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        );
        cfg.jepa_projector_path = Some(proj_b_path);
        let mut eng = AnamnesisV2Engine::open(cfg)?;
        eng.set_sinks_text("Anchor.\n")?;

        let p_b = eng.ingest_local_file_rel(ROOT_WORKSPACE, "proj_b_doc.txt", None, BirthRole::External, true)?;
        let hits = eng.hybrid_retrieve("telemetry_beta_902 pressure regulator", true, 3)?;
        let h_det = hits.iter().find(|h| h.pointer_id == p_det).unwrap();
        let h_a = hits.iter().find(|h| h.pointer_id == p_a).unwrap();
        let h_b = hits.iter().find(|h| h.pointer_id == p_b).unwrap();
        assert!(!h_det.dense_space_matched && h_det.semantic_score == 0.0);
        assert!(!h_a.dense_space_matched && h_a.semantic_score == 0.0);
        assert!(h_b.dense_space_matched);
        assert_eq!(hits[0].pointer_id, p_a, "lexical fallback retrieves p_a across replaced projector");
        eng.save_index()?;
        p_b
    };

    // Step 4: Reopen WITH projector disabled -> p_det matches densely again, while p_a & p_b fall back to lexical!
    {
        let mut fcfg = make_fovea_06b_cfg();
        fcfg.enable_taps = true;
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            fcfg,
            warm,
            0,
            Some(idx_path),
            None,
            vec![(ROOT_WORKSPACE.into(), ws)],
        ))?;
        eng.set_sinks_text("Anchor.\n")?;
        let hits = eng.hybrid_retrieve("calibration_gamma_903 optical mirror", true, 3)?;
        let h_det = hits.iter().find(|h| h.pointer_id == p_det).unwrap();
        let h_a = hits.iter().find(|h| h.pointer_id == p_a).unwrap();
        let h_b = hits.iter().find(|h| h.pointer_id == p_b).unwrap();
        assert!(h_det.dense_space_matched);
        assert!(!h_a.dense_space_matched && h_a.semantic_score == 0.0);
        assert!(!h_b.dense_space_matched && h_b.semantic_score == 0.0);
        assert_eq!(hits[0].pointer_id, p_b, "lexical fallback retrieves p_b when projector is disabled");
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Git CLI argument injection defense: flag-shaped `git_sha` (`--help`, `-e`, `--filters`,
/// `--batch-all-objects`) and flag-shaped `rel_path` (`--textconv`) MUST be rejected with
/// `Error::InvalidArg` BEFORE spawning `git` on BOTH `range = None` and `range = Some(...)`.
#[test]
fn integration_git_cli_argument_injection_rejected() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("git_arg_inject");
    let repo = tmp.path().join("repo");
    let warm = tmp.path().join("warm");
    fs::create_dir_all(&repo)?;
    fs::create_dir_all(&warm)?;

    assert!(Command::new("git").arg("-C").arg(&repo).args(["init", "-q"]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo).args(["config", "user.email", "t@t"]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo).args(["config", "user.name", "t"]).status()?.success());
    fs::write(repo.join("ok.txt"), "safe content\n")?;
    assert!(Command::new("git").arg("-C").arg(&repo).args(["add", "."]).status()?.success());
    assert!(Command::new("git").arg("-C").arg(&repo).args(["commit", "-q", "-m", "init"]).status()?.success());
    let valid_sha = String::from_utf8(
        Command::new("git").arg("-C").arg(&repo).args(["rev-parse", "HEAD"]).output()?.stdout,
    )?.trim().to_string();

    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        0,
        None,
        None,
        vec![(ROOT_REPO.into(), repo)],
    ))?;

    for bad_sha in ["--help", "-e", "--filters", "--batch-all-objects", "-p"] {
        assert!(
            matches!(
                eng.ingest_git_blob_rel(ROOT_REPO, bad_sha, "", None, BirthRole::External, false),
                Err(Error::InvalidArg(_))
            ),
            "flag-shaped git_sha '{bad_sha}' with range=None must return Error::InvalidArg"
        );
        assert!(
            matches!(
                eng.ingest_git_blob_rel(ROOT_REPO, bad_sha, "", Some((0, 1)), BirthRole::External, false),
                Err(Error::InvalidArg(_))
            ),
            "flag-shaped git_sha '{bad_sha}' with range=Some must return Error::InvalidArg"
        );
    }
    for bad_path in ["--textconv", "../escape.txt", "/etc/passwd"] {
        assert!(
            matches!(
                eng.ingest_git_blob_rel(ROOT_REPO, &valid_sha, bad_path, None, BirthRole::External, false),
                Err(Error::InvalidArg(_))
            ),
            "unsafe git rel_path '{bad_path}' must return Error::InvalidArg"
        );
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// All-zero degenerate JEPA projectors (`.safetensors` and `ANMJ0001`) MUST be rejected at `open()`,
/// and any post-encode projection error inside `ingest_source` or `recall_and_mount` MUST evict
/// the Band-1 hot slot so `slots_used == 0` and `index.len() == 0` (zero leaked slots).
#[test]
fn integration_all_zero_jepa_rejected_at_open_and_no_hot_slot_leak() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("jepa_zero_slot_leak");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&warm)?;
    fs::write(ws.join("doc.txt"), "Hot slot leak guard test payload: GUARD-77.\n")?;

    // 1. All-zero .safetensors (matching Qwen3-0.6B in_dim=1024) rejected immediately at open()!
    let in_dim = 1024usize;
    let hid_dim = 16usize;
    let n_scale = 4usize;
    let n_norm = in_dim * 4;
    let n_lin = JEPA_DIM * in_dim * 4;
    let n_fc1 = hid_dim * in_dim * 4;
    let n_fc2 = JEPA_DIM * hid_dim * 4;
    let p1 = n_scale;
    let p2 = p1 + n_norm;
    let p3 = p2 + n_lin;
    let p4 = p3 + n_fc1;
    let p5 = p4 + n_fc2;
    let hdr = format!(
        "{{\"resid_scale\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,{p1}]}},\
         \"in_norm.weight\":{{\"dtype\":\"F32\",\"shape\":[{in_dim}],\"data_offsets\":[{p1},{p2}]}},\
         \"linear.weight\":{{\"dtype\":\"F32\",\"shape\":[{JEPA_DIM},{in_dim}],\"data_offsets\":[{p2},{p3}]}},\
         \"mlp_fc1.weight\":{{\"dtype\":\"F32\",\"shape\":[{hid_dim},{in_dim}],\"data_offsets\":[{p3},{p4}]}},\
         \"mlp_fc2.weight\":{{\"dtype\":\"F32\",\"shape\":[{JEPA_DIM},{hid_dim}],\"data_offsets\":[{p4},{p5}]}}}}"
    );
    let mut zero_st = Vec::with_capacity(8 + hdr.len() + p5);
    zero_st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    zero_st.extend_from_slice(hdr.as_bytes());
    zero_st.resize(8 + hdr.len() + p5, 0u8);
    let zero_st_path = tmp.path().join("all_zero.safetensors");
    fs::write(&zero_st_path, &zero_st)?;

    let mut cfg_zst = make_engine_cfg(make_fovea_06b_cfg(), warm.clone(), 0, None, None, vec![]);
    cfg_zst.jepa_projector_path = Some(zero_st_path);
    assert!(matches!(
        AnamnesisV2Engine::open(cfg_zst),
        Err(Error::CorruptFormat(_))
    ));

    // 2. All-zero ANMJ0001 with valid header+payload CRC32 rejected immediately at open()!
    let payload_len = (in_dim + JEPA_DIM * in_dim + hid_dim * in_dim + JEPA_DIM * hid_dim) * 4;
    let mut hdr_prefix = Vec::with_capacity(36);
    hdr_prefix.extend_from_slice(anamnesis_v2::ANMJ_MAGIC);
    hdr_prefix.extend_from_slice(&anamnesis_v2::ANMJ_VERSION.to_le_bytes());
    hdr_prefix.extend_from_slice(&anamnesis_v2::ANMJ_DTYPE_F32.to_le_bytes());
    hdr_prefix.extend_from_slice(&(in_dim as u32).to_le_bytes());
    hdr_prefix.extend_from_slice(&(hid_dim as u32).to_le_bytes());
    hdr_prefix.extend_from_slice(&(JEPA_DIM as u32).to_le_bytes());
    hdr_prefix.extend_from_slice(&1e-6f32.to_le_bytes());
    hdr_prefix.extend_from_slice(&0.1f32.to_le_bytes());
    let zero_payload = vec![0u8; payload_len];
    let crc = crc32_ieee_parts(&[&hdr_prefix, &zero_payload]);
    let mut zero_anmj = Vec::with_capacity(40 + payload_len);
    zero_anmj.extend_from_slice(&hdr_prefix);
    zero_anmj.extend_from_slice(&crc.to_le_bytes());
    zero_anmj.extend_from_slice(&zero_payload);
    let zero_anmj_path = tmp.path().join("all_zero.bin");
    fs::write(&zero_anmj_path, &zero_anmj)?;

    let mut cfg_zanmj = make_engine_cfg(make_fovea_06b_cfg(), warm.clone(), 0, None, None, vec![]);
    cfg_zanmj.jepa_projector_path = Some(zero_anmj_path);
    assert!(matches!(
        AnamnesisV2Engine::open(cfg_zanmj),
        Err(Error::CorruptFormat(_))
    ));

    // 3. Injected post-encode projection error in ingest_source evicts Band-1 slot cleanly (0 leaks!)
    let mut fcfg = make_fovea_06b_cfg();
    fcfg.enable_taps = true;
    let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
        fcfg,
        warm,
        0,
        None,
        None,
        vec![(ROOT_WORKSPACE.into(), ws)],
    ))?;
    eng.set_sinks_text("Anchor.\n")?;
    eng.set_fail_next_wsig_projection(true);
    let ing_err = eng.ingest_local_file_rel(ROOT_WORKSPACE, "doc.txt", None, BirthRole::External, true);
    assert!(matches!(ing_err, Err(Error::CorruptFormat(_))));
    assert_eq!(eng.fovea().pool_stats()?.slots_used, 0, "Band-1 hot slot must NOT leak on post-encode error");
    assert_eq!(eng.index().len(), 0);

    // 4. Injected post-encode projection error during Cold Tier-2 recall also evicts Band-1 slot cleanly!
    let p_cold = eng.ingest_local_file_rel(ROOT_WORKSPACE, "doc.txt", None, BirthRole::External, false)?;
    eng.set_fail_next_wsig_projection(true);
    let rec_err = eng.recall_and_mount(p_cold, MountMode::Sharp, 0);
    assert!(matches!(rec_err, Err(Error::CorruptFormat(_))));
    assert_eq!(eng.fovea().pool_stats()?.slots_used, 0, "Band-1 hot slot must NOT leak on recall error");
    assert_eq!(eng.index().get(&p_cold).unwrap().state, PointerState::ColdDormant);

    // Healthy retry succeeds!
    let woke = eng.recall_and_mount(p_cold, MountMode::Sharp, 0)?;
    assert_eq!(woke.source_tier, WakeupTier::Tier2ColdReencode);
    assert_eq!(eng.fovea().pool_stats()?.slots_used, 1);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// Strict JEPA container enforcement at engine open: rejects `.safetensors` trailing garbage,
/// overlapping `data_offsets`, malformed `__metadata__`, duplicate tensor names, and tampered
/// `ANMJ0001` header parameters (`resid_scale` / `rms_eps`) fail-closed before loading the LLM.
#[test]
fn integration_strict_jepa_containers_and_header_crc_rejected_at_open() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("jepa_strict_open");
    let warm = tmp.path().join("warm");
    fs::create_dir_all(&warm)?;

    // Build a valid ANMJ0001 projector, then tamper resid_scale while keeping old CRC
    let in_dim = 1024usize;
    let hid_dim = 16usize;
    let proj = JepaProjector::from_parts(
        in_dim,
        hid_dim,
        JEPA_DIM,
        1e-6,
        0.15,
        vec![1.0f32; in_dim],
        (0..JEPA_DIM * in_dim).map(|i| (((i * 23) % 97) as f32 - 48.0) * 0.001).collect(),
        (0..hid_dim * in_dim).map(|i| (((i * 19) % 83) as f32 - 41.0) * 0.001).collect(),
        (0..JEPA_DIM * hid_dim).map(|i| (((i * 41) % 89) as f32 - 44.0) * 0.001).collect(),
    )?;
    let mut tampered = proj.to_anmj_bytes(false)?;
    tampered[32..36].copy_from_slice(&(-0.15f32).to_le_bytes());
    let tamper_path = tmp.path().join("resid_tamper.bin");
    fs::write(&tamper_path, &tampered)?;

    let mut cfg_t = make_engine_cfg(make_fovea_06b_cfg(), warm.clone(), 0, None, None, vec![]);
    cfg_t.jepa_projector_path = Some(tamper_path);
    assert!(matches!(
        AnamnesisV2Engine::open(cfg_t),
        Err(Error::IntegrityMismatch { .. })
    ));

    // Overlapping safetensors offsets rejected at open()
    let max_body = JEPA_DIM * in_dim * 4;
    let overlap_hdr = format!(
        "{{\"resid_scale\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}},\
         \"in_norm.weight\":{{\"dtype\":\"F32\",\"shape\":[{in_dim}],\"data_offsets\":[0,{}]}},\
         \"linear.weight\":{{\"dtype\":\"F32\",\"shape\":[{JEPA_DIM},{in_dim}],\"data_offsets\":[0,{max_body}]}},\
         \"mlp_fc1.weight\":{{\"dtype\":\"F32\",\"shape\":[{hid_dim},{in_dim}],\"data_offsets\":[0,{}]}},\
         \"mlp_fc2.weight\":{{\"dtype\":\"F32\",\"shape\":[{JEPA_DIM},{hid_dim}],\"data_offsets\":[0,{}]}}}}"
        , in_dim * 4, hid_dim * in_dim * 4, JEPA_DIM * hid_dim * 4
    );
    let mut overlap_buf = Vec::with_capacity(8 + overlap_hdr.len() + max_body);
    overlap_buf.extend_from_slice(&(overlap_hdr.len() as u64).to_le_bytes());
    overlap_buf.extend_from_slice(overlap_hdr.as_bytes());
    overlap_buf.resize(8 + overlap_hdr.len() + max_body, 0x3fu8);
    let overlap_path = tmp.path().join("overlap.safetensors");
    fs::write(&overlap_path, &overlap_buf)?;

    let mut cfg_ov = make_engine_cfg(make_fovea_06b_cfg(), warm, 0, None, None, vec![]);
    cfg_ov.jepa_projector_path = Some(overlap_path);
    assert!(matches!(
        AnamnesisV2Engine::open(cfg_ov),
        Err(Error::CorruptFormat(_))
    ));
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

/// `ANMP0002` header authentication: non-zero unknown header flags and header field tampering
/// are rejected fail-closed during index load and engine reopen.
#[test]
fn integration_anmp_header_flags_and_tamper_rejected() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("anmp_hdr_flags");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws, &warm, &idx_dir] {
        fs::create_dir_all(d)?;
    }
    fs::write(ws.join("a.txt"), "Header integrity payload.\n")?;
    let idx_path = idx_dir.join("index.anmp");

    {
        let mut eng = AnamnesisV2Engine::open(make_engine_cfg(
            make_fovea_06b_cfg(),
            warm.clone(),
            0,
            Some(idx_path.clone()),
            None,
            vec![(ROOT_WORKSPACE.into(), ws.clone())],
        ))?;
        let _ = eng.ingest_local_file_rel(ROOT_WORKSPACE, "a.txt", None, BirthRole::External, false)?;
        eng.save_index()?;
    }

    let orig = fs::read(&idx_path)?;
    // Set unknown header flag bit (bytes 12..16) even WITH recomputed CRC+SHA -> rejected!
    let mut bad_flags = orig.clone();
    bad_flags[12..16].copy_from_slice(&0x0000_0001u32.to_le_bytes());
    let hp = bad_flags[0..28].to_vec();
    let pl = bad_flags[64..].to_vec();
    let c = crc32_ieee_parts(&[&hp, &pl]);
    let s = sha256_parts(&[&hp, &pl]);
    bad_flags[28..32].copy_from_slice(&c.to_le_bytes());
    bad_flags[32..64].copy_from_slice(&s);
    fs::write(&idx_path, &bad_flags)?;

    let reopen_flags = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm.clone(),
        0,
        Some(idx_path.clone()),
        None,
        vec![(ROOT_WORKSPACE.into(), ws.clone())],
    ));
    assert!(matches!(reopen_flags, Err(Error::CorruptFormat(_))));

    // Flip flags back to 0, tamper rec_count without updating checksum -> rejected by IntegrityMismatch!
    let mut bad_cnt = orig;
    bad_cnt[16..20].copy_from_slice(&2u32.to_le_bytes());
    fs::write(&idx_path, &bad_cnt)?;
    let reopen_cnt = AnamnesisV2Engine::open(make_engine_cfg(
        make_fovea_06b_cfg(),
        warm,
        0,
        Some(idx_path),
        None,
        vec![(ROOT_WORKSPACE.into(), ws)],
    ));
    assert!(matches!(reopen_cnt, Err(Error::IntegrityMismatch { .. })));
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

#[test]
fn integration_dense_compound_recall() -> Result<(), Box<dyn std::error::Error>> {
    if !model_4b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_4B not set or missing");
        return Ok(());
    }
    let Some(path) = std::env::var_os("ANAMNESIS_TEST_DENSE_JEPA_V2_PATH") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_DENSE_JEPA_V2_PATH not set");
        return Ok(());
    };
    if !model_4b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_4B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("dense_recall");
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let a = "Kovrin orchard gardener";
    let b = "Emma village Highbury";
    fs::write(ws.join("a.txt"), a)?;
    fs::write(ws.join("b.txt"), b)?;
    let mut cfg = make_engine_cfg(
        make_fovea_4b_cfg(),
        tmp.path().join("warm"),
        0,
        None,
        None,
        vec![(ROOT_WORKSPACE.into(), ws)],
    );
    cfg.jepa_projector_path = Some(path.into());
    cfg.paginate_policy = PaginatePolicy::auto_default();
    let mut eng = AnamnesisV2Engine::open(cfg)?;
    eng.set_sinks_text("Anchor.\n")?;
    let first =
        eng.ingest_local_file_rel(ROOT_WORKSPACE, "a.txt", None, BirthRole::External, true)?;
    let second =
        eng.ingest_local_file_rel(ROOT_WORKSPACE, "b.txt", None, BirthRole::External, true)?;
    let fp = eng.jepa_projector().unwrap().fingerprint();
    for id in [first, second] {
        assert_eq!(eng.index().get(&id).unwrap().projector_fp, fp);
    }
    let original = eng.hybrid_retrieve(a, false, 2)?;
    let single = eng.search_decomposed(a, false, 2)?;
    let supplied = eng.search_hybrid_decomposed(&[(a, None)], 2)?;
    for hits in [single, supplied] {
        assert_eq!(hits.len(), 2);
        for (old, new) in original.iter().zip(hits) {
            assert_eq!(old.pointer_id, new.pointer_id);
            assert_eq!(old.hybrid_score, new.hybrid_score);
        }
    }
    let query = format!("Across two books in the library: (1) {a}? (2) {b}?");
    let hits = eng.search_decomposed(&query, true, 2)?;
    assert_eq!([hits[0].pointer_id, hits[1].pointer_id], [first, second]);
    assert!(hits.iter().all(|h| h.dense_space_matched));
    for (text, hit) in [(a, &hits[0]), (b, &hits[1])] {
        let separate = eng.hybrid_retrieve(&format!("{text}?"), true, 1)?;
        assert_eq!(hit.pointer_id, separate[0].pointer_id);
        assert!((hit.semantic_score - separate[0].semantic_score).abs() < 1e-5);
    }
    let mounted = eng.recall_decomposed(&query, true, 2, MountMode::Sharp, 0)?;
    assert_eq!(
        [mounted[0].pointer_id, mounted[1].pointer_id],
        [first, second]
    );
    for id in [first, second] {
        assert!(matches!(
            eng.index().get(&id).unwrap().state,
            PointerState::HotKv {
                mode: MountMode::Sharp,
                ..
            }
        ));
    }
    let mut pag = eng.create_paginator(vec![second.to_hex()]);
    let step = eng.paginate_step_for_response(
        &mut pag,
        &first.to_hex(),
        0.95,
        "The provided text does not explicitly name the gardener.",
        MountMode::Sharp,
        0,
    )?;
    assert_eq!(step.mounted.unwrap().pointer_id, second);
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

#[test]
fn integration_content_revert_survives_pool_pressure() -> Result<(), Box<dyn std::error::Error>> {
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("content_revert");
    let mut cfg = EngineConfig::cpu_default(make_fovea_06b_cfg(), tmp.path().join("warm"));
    cfg.fovea_cfg.n_ctx = 4096;
    cfg.fovea_cfg.band1_max_slots = 3;
    cfg.tier_policy = TierPolicy::pointer_first_direct();
    cfg.allowed_roots.push(tmp.path().to_path_buf());
    let mut engine = AnamnesisV2Engine::open(cfg)?;
    let path = tmp.path().join("color");
    fs::write(&path, "red")?;
    let first =
        engine.ingest_local_file_rel(ROOT_WORKSPACE, "color", None, BirthRole::External, true)?;
    engine.recall_and_mount(first, MountMode::Sharp, 0)?;
    fs::write(&path, "blue")?;
    let second = engine
        .refresh_if_stale(first, true)?
        .ok_or("expected edit")?;
    assert_eq!(second.old_bokeh_delta, Some(engine.bokeh_delta()));
    fs::write(&path, "red")?;
    let restored = engine
        .refresh_if_stale(second.new_pointer_id, true)?
        .ok_or("expected revert")?;
    assert_eq!(restored.new_pointer_id, first);
    engine.demote_to_cold(second.new_pointer_id)?;
    for name in ["one", "two", "three"] {
        fs::write(tmp.path().join(name), name)?;
        engine.ingest_local_file_rel(ROOT_WORKSPACE, name, None, BirthRole::External, true)?;
    }
    assert!(matches!(
        engine.index().get(&first).map(|r| &r.state),
        Some(PointerState::HotKv {
            mode: MountMode::Sharp,
            ..
        })
    ));
    assert_eq!(
        engine
            .fovea()
            .pool_get_page_meta(&restored.new_page_id)?
            .mode,
        PageMode::Sharp
    );
    Ok(())
}

#[test]
fn live_optical_policy_and_void_gate() -> Result<(), Box<dyn std::error::Error>> {
    use anamnesis_v2::{MountAction, NearDupAction, RecallMountOptions, VoidGatePolicy};
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
    let tmp = TmpGuard::new("optical_policy");
    let mut cfg = EngineConfig::cpu_default(make_fovea_06b_cfg(), tmp.path().join("warm"));
    cfg.logical_roots
        .push((ROOT_WORKSPACE.into(), tmp.path().into()));
    let mut eng = AnamnesisV2Engine::open(cfg)?;
    assert_eq!(eng.model_info().open_nvidia_fds, 0);
    eng.set_sinks_text("<|im_start|>system\nRead the reference and answer the question with the value only.<|im_end|>\n<|im_start|>user\nReference documents follow.\n")?;
    let mut add = |name: &str, text: String| -> Result<PointerId, Box<dyn std::error::Error>> {
        fs::write(tmp.path().join(name), text)?;
        Ok(eng.ingest_local_file_rel(ROOT_WORKSPACE, name, None, BirthRole::External, false)?)
    };
    let manual = "The harbor registry records commissioned vessels and specifies hull plating for each ship.\nInspection records are signed by the duty officer after the annual review.\nThe hull plating of vessel Kestrel-7 is Steel.";
    let old = add("earlier manual", manual.into())?;
    let new = add("updated manual", manual.replace("Steel", "Copper"))?;
    let other = add(
        "orchard report",
        "Pear trees need winter chilling for reliable fruit production.".into(),
    )?;
    let mut opts = RecallMountOptions::default();
    let query = "What is the updated hull plating of vessel Kestrel-7?";
    let prompt = |q: &str| {
        format!("\nQuestion: {q} Give the material only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    };
    let gen = GenConfig {
        max_tokens: eng.fovea().tokenize(" Copper", false)?.len() as u32 + 5,
        ..Default::default()
    };
    let hit = |id| anamnesis_v2::SearchHit {
        pointer_id: id,
        hybrid_score: 1.,
        semantic_score: 0.,
        key_a2_score: 1.,
        dense_space_matched: false,
    };
    let twins = eng.plan_and_mount(&[hit(new), hit(old)], opts.policy)?;
    assert_eq!(twins.decisions[0].action, MountAction::MountedSharp);
    assert_eq!(twins.decisions[1].action, MountAction::DemotedBokeh);
    let distinct = eng.plan_and_mount(&[hit(new), hit(other)], opts.policy)?;
    assert!(distinct
        .decisions
        .iter()
        .all(|d| d.action == MountAction::MountedSharp));
    opts.policy.near_dup_action = NearDupAction::OpticalDiff;
    opts.revision_pairs.push((old, new));
    let result = eng.generate_with_mount_policy(query, &prompt(query), 2, &opts, &gen)?;
    assert_eq!(result.plan.diffs.len(), 1);
    let emitted = result.generation.as_ref().unwrap().token_ids.len();
    let prompt_tokens = eng.fovea().tokenize(&prompt(query), false)?.len();
    assert_eq!(
        eng.fovea().pool_stats()?.band2_tokens as usize,
        prompt_tokens + emitted
    );
    println!("Band 2 excerpt tokens 0, prompt tokens {prompt_tokens}, generated tokens {emitted}");
    assert_eq!(
        result
            .plan
            .decisions
            .iter()
            .filter(|d| d.optical_focus.is_some())
            .count(),
        1
    );
    assert!(
        result
            .text
            .trim()
            .trim_end_matches('.')
            .eq_ignore_ascii_case("Copper"),
        "{:?}",
        result.text
    );
    println!(
        "Twin focus {:?}, distinct {:?}, diff answer {:?}, diff rows {:?}",
        twins.decisions[1].optical_focus,
        distinct
            .decisions
            .iter()
            .map(|d| d.action)
            .collect::<Vec<_>>(),
        result.text,
        result.plan.diffs[0].text
    );
    eng.fovea_mut().stream_reset()?;
    for i in 0..10 {
        let path = format!("registry-{i}");
        let material = if i == 3 { "Bronze" } else { "Iron" };
        fs::write(tmp.path().join(&path),format!("Harbor registry inspection record. All ferry inspections follow the standard annual review by the port engineering office. Hull plating for ferry RAVEN-{i} is {material}. The signed registry entry supersedes all preliminary reports."))?;
        eng.ingest_local_file_rel(ROOT_WORKSPACE, &path, None, BirthRole::External, false)?;
    }
    opts.policy.near_dup_action = NearDupAction::DemoteOptical;
    opts.policy.max_sharp_slots = 1;
    opts.void_gate = VoidGatePolicy::AbstainOnVoid {
        threshold: 0.,
        abstain_text: "Insufficient evidence.".into(),
    };
    let grounded = "What is the hull plating for ferry RAVEN-3?";
    let cousin = "What is the hull plating for ferry RAVEN-99?";
    let evidence = eng.generate_with_mount_policy(grounded, &prompt(grounded), 13, &opts, &gen)?;
    assert!(!evidence.plan.void_gated, "{:?}", evidence.plan.void_signal);
    assert!(
        evidence
            .text
            .trim()
            .trim_end_matches('.')
            .eq_ignore_ascii_case("Bronze"),
        "{:?}",
        evidence.text
    );
    let band2 = eng.fovea().pool_stats()?.band2_tokens;
    let blocked = eng.generate_with_mount_policy(cousin, &prompt(cousin), 4, &opts, &gen)?;
    assert!(blocked.plan.void_gated, "{:?}", blocked.plan.void_signal);
    assert!(blocked.generation.is_none());
    assert_eq!(blocked.text, "Insufficient evidence.");
    assert_eq!(eng.fovea().pool_stats()?.band2_tokens, band2);
    assert_eq!(eng.fovea().pool_stats()?.band1_mounted_tokens, 0);
    assert_eq!(count_open_nvidia_fds(), 0);
    println!("Grounded {:?} signal {:?}; cousin {:?} signal {:?}, speculative tokens 0, open_nvidia_fds=0", evidence.text,evidence.plan.void_signal,blocked.text,blocked.plan.void_signal);
    Ok(())
}
