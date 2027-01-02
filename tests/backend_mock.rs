// SPDX-License-Identifier: MIT
use anamnesis_v2::{fovea_kv::*, *};
use std::{collections::HashMap, fs};

#[derive(Default)]
struct Mock {
    slot_limit: u32,
    pages: HashMap<String, (PageMeta, f32)>,
    dimmer: bool,
    rope_cap: bool,
    rope_arch: bool,
    stream_len: u32,
    reads: usize,
    layers: (u32, u32),
}
fn missing() -> FoveaKvError {
    FoveaKvError {
        status: Status::NotFound,
        message: "missing page".into(),
    }
}
impl FoveaBackend for Mock {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            wsig_tap: true,
            page_table: true,
            rope_bokeh: self.rope_cap,
            nope_dimmer: self.dimmer,
            ..Default::default()
        }
    }
    fn configure_layers(&mut self, gaze: i32, wsig: i32) -> ResultModel<()> {
        if gaze >= 0 {
            self.layers.0 = gaze as u32;
        }
        if wsig >= 0 {
            self.layers.1 = wsig as u32;
        }
        Ok(())
    }
    fn model_info(&self) -> ResultModel<ModelInfo> {
        Ok(ModelInfo {
            n_layer: 4,
            n_embd: 2,
            resolved_gaze_layer: self.layers.0,
            resolved_wsig_layer: self.layers.1,
            ..Default::default()
        })
    }
    fn arch_info(&self) -> ResultModel<ArchInfo> {
        Ok(ArchInfo {
            arch_kind: 2,
            n_layer: 4,
            n_global_attn_layers: 1,
            is_hybrid: true,
            is_nope: true,
            rope_bokeh_supported: self.rope_arch,
            kv_bytes_per_token: 16,
            global_attn_mask: [0; 64],
        })
    }
    fn tokenize(&self, text: &str, _: bool) -> ResultModel<Vec<i32>> {
        Ok(text.bytes().map(i32::from).collect())
    }
    fn pool_encode_page(&mut self, id: &str, text: &str) -> ResultModel<PageMeta> {
        if self.pages.contains_key(id) {
            return Err(FoveaKvError {
                status: Status::InvalidArg,
                message: "duplicate page id".into(),
            });
        }
        if self.slot_limit > 0 && self.pages.len() >= self.slot_limit as usize {
            return Err(FoveaKvError {
                status: Status::PoolFull,
                message: "callback pool full".into(),
            });
        }
        let meta = PageMeta {
            n_tokens: text.len() as u32,
            seq_id: 1,
            mode: PageMode::Inactive,
            rope_delta: 0,
            pos_min: -1,
            pos_max: -1,
            wsig_dim: 0,
            content_sha256: hex_encode(&sha256_bytes(text.as_bytes())),
        };
        self.pages.insert(id.into(), (meta.clone(), 0.0));
        Ok(meta)
    }
    fn pool_get_page_meta(&self, id: &str) -> ResultModel<PageMeta> {
        self.pages
            .get(id)
            .map(|(m, _)| m.clone())
            .ok_or_else(missing)
    }
    fn pool_set_state(&mut self, id: &str, mode: PageMode, delta: i32) -> ResultModel<PageMeta> {
        let (meta, beta) = self.pages.get_mut(id).ok_or_else(missing)?;
        meta.mode = mode;
        meta.rope_delta = delta;
        *beta = 0.0;
        Ok(meta.clone())
    }
    fn pool_set_beta(&mut self, id: &str, beta: f32) -> ResultModel<()> {
        if !self.dimmer || !beta.is_finite() || beta < 0.0 {
            return Err(FoveaKvError {
                status: Status::InvalidArg,
                message: "invalid beta".into(),
            });
        }
        let p = self.pages.get_mut(id).ok_or_else(missing)?;
        p.0.mode = PageMode::Sharp;
        p.1 = beta;
        Ok(())
    }
    fn pool_evict(&mut self, id: &str) -> ResultModel<()> {
        self.pages.remove(id).ok_or_else(missing)?;
        Ok(())
    }
    fn pool_clear(&mut self) -> ResultModel<()> {
        self.pages.clear();
        Ok(())
    }
    fn read_wsig(&mut self, ids: &[i32], _: u32, _: bool, _: u32) -> ResultModel<Vec<f32>> {
        assert!(!ids.is_empty());
        self.reads += 1;
        Ok(vec![0.6, 0.8])
    }
    fn stream_reset(&mut self) -> ResultModel<()> {
        self.stream_len = 0;
        Ok(())
    }
    fn stream_begin(&mut self, s: &str) -> ResultModel<u32> {
        self.stream_len = s.len() as u32;
        Ok(self.stream_len)
    }
    fn stream_generate(&mut self, _: &GenConfig) -> ResultModel<GenResult> {
        self.stream_len += 1;
        let page_gaze = self
            .pages
            .iter()
            .filter(|(_, p)| p.0.mode != PageMode::Inactive)
            .map(|(id, p)| GazeEntry {
                label: id.clone(),
                raw_mass: 0.25,
                norm_mass: 0.75,
                n_tokens: p.0.n_tokens,
            })
            .collect();
        Ok(GenResult {
            token_ids: vec![1],
            text: "x".into(),
            stop_reason: fovea_kv::StopReason::MaxTokens,
            matched_stop: None,
            kv_active: self.stream_len,
            logical_pos: self.stream_len,
            page_gaze,
            hud_gaze: vec![],
            gaze_mass_sum: 1.,
            gaze_max_head_err: 0.,
            gaze_pad_mass: 0.,
            query_wsig: vec![],
            eplh: Default::default(),
            elapsed_ms: 0.,
        })
    }
    fn pool_stats(&self) -> ResultModel<PoolStats> {
        Ok(PoolStats {
            slots_max: self.slot_limit,
            slots_used: self.pages.len() as u32,
            band1_mounted_tokens: self
                .pages
                .values()
                .filter(|p| p.0.mode != PageMode::Inactive)
                .map(|p| p.0.n_tokens)
                .sum(),
            band1_pinned_tokens: self.pages.values().map(|p| p.0.n_tokens).sum(),
            ..Default::default()
        })
    }
}
type ResultModel<T> = std::result::Result<T, FoveaKvError>;
#[test]
fn mock_file_retrieval_and_temporal_focus() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let base = std::env::temp_dir().join(format!("anamnesis-backend-mock-{}", std::process::id()));
    fs::create_dir(&base)?;
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(base.clone());
    let mut cfg = EngineConfig::cpu_default(Config::new(""), base.join("warm"));
    cfg.allowed_roots.push(base.clone());
    let mut engine = AnamnesisV2Engine::with_backend(
        cfg,
        Mock {
            rope_cap: true,
            rope_arch: true,
            dimmer: true,
            ..Default::default()
        },
    )?;
    fs::write(base.join("color"), "marina color blue")?;
    let id =
        engine.ingest_local_file_rel(ROOT_WORKSPACE, "color", None, BirthRole::External, true)?;
    assert_eq!(
        engine.search_saturated("marina color", false, Default::default(), 1)?[0]
            .hit
            .pointer_id,
        id
    );
    let old = engine.recall_and_mount(id, MountMode::Sharp, 0)?;
    let (_, reinforcement) = engine.generate_and_reinforce("marina", &Default::default())?;
    assert_eq!(reinforcement[0].norm_mass, 0.75);
    assert_eq!(reinforcement[0].updated_peak_gaze_mass, 0.25);
    let length = engine.fovea().stream_len;
    let reads = engine.fovea().reads;
    engine.hybrid_retrieve("marina", true, 1)?;
    assert_eq!(engine.fovea().reads, reads + 1);
    assert_eq!(engine.fovea().stream_len, length);
    assert_eq!(engine.fovea().pages[&old.page_id].0.mode, PageMode::Sharp);
    assert!(engine
        .fovea_mut()
        .focus(&old.page_id, OpticalFocus::NopeDimmer(f32::NAN))
        .is_err());
    fs::write(base.join("color"), "marina color pink")?;
    assert!(matches!(
        check_coherency(engine.index().get(&id).unwrap(), engine.policy(), true)?,
        CoherencyStatus::Stale { .. }
    ));
    // The live model switched to dimming while the backend still advertises RoPE.
    engine.fovea_mut().rope_arch = false;
    let fresh = engine.refresh_if_stale(id, true)?.unwrap();
    assert_eq!(fresh.old_bokeh_delta, None);
    assert_eq!(engine.fovea().pages[&old.page_id].1, 1.0);
    assert_eq!(engine.fovea().pages[&fresh.new_page_id].1, 0.0);
    assert!(engine.recall_and_mount(id, MountMode::Sharp, 0).is_err());
    fs::write(base.join("revision"), "marina color gold")?;
    let revision = engine.ingest_local_file_rel(
        ROOT_WORKSPACE,
        "revision",
        None,
        BirthRole::External,
        true,
    )?;
    let previous = fresh.new_pointer_id;
    engine.register_revision(
        previous,
        Revision {
            lineage_id: "marina".into(),
            supersedes: None,
            captured_at_ns: 1,
        },
    )?;
    engine.register_revision(
        revision,
        Revision {
            lineage_id: "marina".into(),
            supersedes: Some(previous),
            captured_at_ns: 2,
        },
    )?;
    let (plan, _) = engine.recall_with_supersession(&[previous])?;
    assert_eq!(plan.sharp, vec![revision]);
    assert_eq!(engine.fovea().pages[&fresh.new_page_id].1, 1.0);
    engine.fovea_mut().dimmer = false;
    let (plan, _) = engine.recall_with_supersession(&[previous])?;
    assert_eq!(plan.offstage_superseded, vec![previous]);
    assert_eq!(
        engine.fovea().pages[&fresh.new_page_id].0.mode,
        PageMode::Inactive
    );
    engine.fovea_mut().dimmer = true;
    fs::write(base.join("color"), "marina color blue")?;
    assert!(engine.fovea().pages.contains_key(&old.page_id));
    let reverted = engine
        .refresh_if_stale(previous, true)?
        .ok_or("expected revert")?;
    assert_eq!(reverted.new_pointer_id, id);
    assert_eq!(
        engine.fovea().pool_get_page_meta(&old.page_id)?.mode,
        PageMode::Sharp
    );
    Ok(())
}

#[test]
fn reject_mismatched_rope_capability() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let base = std::env::temp_dir().join(format!("anamnesis-backend-caps-{}", std::process::id()));
    fs::create_dir(&base)?;
    let matches = [(true, false), (false, true)].map(|(rope_cap, rope_arch)| {
        let cfg = EngineConfig::cpu_default(Config::new(""), base.join("warm"));
        let backend = Mock { rope_cap, rope_arch, ..Default::default() };
        matches!(AnamnesisV2Engine::with_backend(cfg, backend), Err(Error::InvalidArg(msg)) if msg.contains("rope_bokeh"))
    });
    let mut cfg = EngineConfig::cpu_default(Config::new(""), base.join("warm"));
    cfg.profile_path = Some(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/sharp-only.fovea.json"),
    );
    cfg.profile_strict_hash = false;
    let backend = Mock {
        rope_arch: true,
        rope_cap: true,
        ..Default::default()
    };
    let engine = AnamnesisV2Engine::with_backend(cfg, backend)?;
    assert_eq!(engine.bokeh_delta(), 0);
    assert_eq!(engine.capture_layers(), (1, 2));
    fs::remove_dir_all(base)?;
    assert_eq!(matches, [true, true]);
    Ok(())
}

#[test]
fn whole_file_and_fixed_slice_roundtrip_and_refresh(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("anm-refresh-range-{}", std::process::id()));
    fs::create_dir(&dir)?;
    struct Guard(std::path::PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = Guard(dir.clone());
    let path = dir.join("code");
    fs::write(&path, "old")?;
    let open = || {
        let mut cfg = EngineConfig::cpu_default(Config::new(""), dir.join("warm"));
        cfg.fovea_cfg.band1_pool_cap = 200;
        cfg.allowed_roots.push(dir.clone());
        cfg.index_path = Some(dir.join("index.anmp"));
        AnamnesisV2Engine::with_backend(
            cfg,
            Mock {
                dimmer: true,
                ..Default::default()
            },
        )
    };
    // This fixture was written by the v1.9.0 codec. Its stat_hint.size equals
    // byte_end, just as it could for an explicitly bounded full-length slice.
    fs::write(
        dir.join("index.anmp"),
        include_bytes!("fixtures/legacy-local-slice.anmp"),
    )?;
    let mut engine = open()?;
    let legacy = engine.index().records()[0].pointer_id;
    assert_eq!(legacy.to_hex(), "a266fff45ea6599302cbee70dcfd012a");
    let fixed = engine.ingest_local_file_rel(
        ROOT_WORKSPACE,
        "code",
        Some((0, 3)),
        BirthRole::External,
        false,
    )?;
    let whole =
        engine.ingest_local_file_rel(ROOT_WORKSPACE, "code", None, BirthRole::External, false)?;
    assert_eq!(fixed, legacy);
    assert_ne!(fixed, whole);
    engine.save_index()?;
    drop(engine);
    let mut engine = open()?;
    assert!(matches!(
        engine.index().get(&fixed).unwrap().source,
        SourceRef::LocalFile {
            whole_file: false,
            ..
        }
    ));
    assert!(matches!(
        engine.index().get(&whole).unwrap().source,
        SourceRef::LocalFile {
            whole_file: true,
            ..
        }
    ));
    let old = engine.recall_and_mount(whole, MountMode::Sharp, 0)?;
    let stats = engine.fovea().pool_stats()?;
    assert!(stats.band1_mounted_tokens > 0);
    assert_eq!(
        engine.tier_accounting()?.tier0_hot_tokens,
        stats.band1_pinned_tokens
    );
    fs::write(&path, "old and growing")?;
    assert!(engine.refresh_if_stale(fixed, false)?.is_none());
    let grown = engine.refresh_if_stale(whole, true)?.unwrap();
    assert_eq!(grown.new_sha256, sha256_bytes(b"old and growing"));
    let occupied = engine.fovea().pool_stats()?.band1_pinned_tokens;
    assert!(occupied <= 200 && occupied + stats.band1_mounted_tokens > 200);
    assert_eq!(
        grown.old_bokeh_page_id.as_deref(),
        Some(old.page_id.as_str())
    );
    engine.unmount_all_hot()?;
    assert_eq!(
        engine.fovea().pool_get_page_meta(&old.page_id)?.mode,
        PageMode::Inactive
    );
    engine.demote_to_cold(whole)?;
    assert!(!engine.fovea().pages.contains_key(&old.page_id));
    fs::write(&path, "x")?;
    let shrunk = engine
        .refresh_if_stale(grown.new_pointer_id, true)?
        .unwrap();
    assert_eq!(shrunk.new_sha256, sha256_bytes(b"x"));
    engine.tombstone_pointer(grown.new_pointer_id)?;
    assert!(!engine.fovea().pages.contains_key(&grown.new_page_id));
    assert!(matches!(
        engine.refresh_if_stale(fixed, false),
        Err(Error::SourceTruncated { .. })
    ));
    Ok(())
}

#[test]
fn gate_blocks_generation_and_unmounts_previous_evidence(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let base = std::env::temp_dir().join(format!("anamnesis-gate-{}", std::process::id()));
    fs::create_dir(&base)?;
    let mut cfg = EngineConfig::cpu_default(Config::new(""), base.join("warm"));
    cfg.allowed_roots.push(base.clone());
    let mut engine = AnamnesisV2Engine::with_backend(cfg, Mock::default())?;
    fs::write(base.join("manual"), "Registry TR-103 hull plating Copper.")?;
    engine.ingest_local_file_rel(ROOT_WORKSPACE, "manual", None, BirthRole::External, false)?;
    let mut opts = RecallMountOptions {
        void_gate: VoidGatePolicy::Advisory { threshold: 0. },
        ..Default::default()
    };
    let advice = engine.plan_and_mount_with_void("TR-999", 1, &opts)?;
    assert!(advice.void_signal.unwrap().is_likely_void(0.));
    assert!(!advice.void_gated);
    assert_eq!(advice.decisions[0].action, MountAction::MountedSharp);
    opts.void_gate = VoidGatePolicy::AbstainOnVoid {
        threshold: 0.,
        abstain_text: "Unknown".into(),
    };
    let pass =
        engine.generate_with_mount_policy("TR-103", "question", 1, &opts, &Default::default())?;
    assert!(pass.generation.is_some() && !pass.plan.void_gated);
    let before = engine.fovea().stream_len;
    let result = engine.generate_with_mount_policy(
        "TR-999",
        "absent question",
        1,
        &opts,
        &Default::default(),
    )?;
    assert!(result.generation.is_none() && result.plan.void_gated);
    assert_eq!(
        result.plan.decisions[0].action,
        MountAction::BlockedByEpistemicVoid
    );
    assert_eq!(engine.fovea().stream_len, before);
    assert_eq!(engine.fovea().pool_stats()?.band1_mounted_tokens, 0);
    drop(engine);
    fs::remove_dir_all(base)?;
    Ok(())
}

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

struct DiffWorkspace(std::path::PathBuf);
impl DiffWorkspace {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("anamnesis-diff-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn config(&self, model: &str, slots: u32, cap: u32) -> EngineConfig {
        let mut kv = Config::new(model);
        kv.ngl = 0;
        kv.threads = 4;
        kv.n_ctx = 2048;
        kv.band1_max_slots = slots;
        kv.band1_pool_cap = cap;
        kv.band0_sink_cap = 128;
        kv.band2_ring_cap = 512;
        let mut cfg = EngineConfig::cpu_default(kv, self.0.join("warm"));
        cfg.allowed_roots.push(self.0.clone());
        cfg.tier_policy = TierPolicy::pointer_first_direct();
        cfg
    }
    fn add<B: FoveaBackend>(
        &self,
        e: &mut AnamnesisEngine<B>,
        name: &str,
        body: &str,
        hot: bool,
    ) -> PointerId {
        fs::write(self.0.join(name), body).unwrap();
        e.ingest_local_file_rel(ROOT_WORKSPACE, name, None, BirthRole::External, hot)
            .unwrap()
    }
}
impl Drop for DiffWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pressure<B: FoveaBackend>(ws: &DiffWorkspace, e: &mut AnamnesisEngine<B>) -> TestResult {
    let a = ws.add(e, "a", "Material blue.", false);
    let b = ws.add(e, "b", "Material gold.", false);
    let c = ws.add(e, "c", "Unrelated passage.", false);
    e.mount_optical_diff(a, b, Default::default())?;
    e.recall_and_mount(c, MountMode::Sharp, 0)?;
    assert!(e.fovea().pool_get_page_meta("diff_0").is_err());
    e.mount_optical_diff(a, b, Default::default())?;
    let new = ws.add(e, "d", "Another passage.", true);
    assert!(e.fovea().pool_get_page_meta(&new.to_page_id()).is_ok());
    assert!(e.fovea().pool_get_page_meta("diff_1").is_err());
    assert!(e.mount_diff_sandwich(a, b, Default::default()).is_err());
    assert_eq!(e.fovea().pool_stats()?.band1_mounted_tokens, 0);
    Ok(())
}

fn invalidation<B: FoveaBackend>(ws: &DiffWorkspace, e: &mut AnamnesisEngine<B>) -> TestResult {
    let a = ws.add(e, "a", "The material is blue.", false);
    for op in [
        "cold",
        "reingest",
        "supersession",
        "refresh",
        "tombstone",
        "changed file at gc",
        "gc",
    ] {
        let b = ws.add(e, "b", "The material is gold.", false);
        e.mount_optical_diff(a, b, Default::default())?;
        match op {
            "cold" => {
                e.demote_to_cold(b)?;
            }
            "reingest" => {
                ws.add(e, "b", "The material is gold.", false);
            }
            "supersession" => {
                e.recall_with_supersession(&[])?;
            }
            "refresh" => {
                fs::write(ws.0.join("b"), "The material is iron.")?;
                let fresh = e.refresh_if_stale(b, false)?.unwrap();
                assert_eq!(e.fovea().pool_stats()?.slots_used, 1);
                e.demote_to_cold(fresh.new_pointer_id)?;
            }
            "tombstone" => {
                e.tombstone_pointer(b)?;
            }
            "changed file at gc" => {
                fs::write(ws.0.join("b"), "The material changed after inspection.")?;
                assert_eq!(e.gc_sweep()?.hot_evicted, 1);
            }
            _ => {
                fs::remove_file(ws.0.join("b"))?;
                assert_eq!(e.gc_sweep()?.hot_evicted, 1);
            }
        }
        let stats = e.fovea().pool_stats()?;
        assert_eq!(
            (stats.slots_used, stats.band1_mounted_tokens),
            (0, 0),
            "{op}"
        );
    }
    let gen = GenConfig {
        max_tokens: 1,
        capture_gaze: true,
        ..Default::default()
    };
    let (result, _) = e.generate_and_reinforce("What is the material?", &gen)?;
    assert!(result.page_gaze.is_empty());
    Ok(())
}

#[test]
fn mock_diff_pressure() -> TestResult {
    let ws = DiffWorkspace::new("mock-pressure");
    let mut e = AnamnesisEngine::with_backend(
        ws.config("", 1, 256),
        Mock {
            slot_limit: 1,
            ..Default::default()
        },
    )?;
    pressure(&ws, &mut e)
}
#[test]
fn mock_diff_invalidation() -> TestResult {
    let ws = DiffWorkspace::new("mock-invalidation");
    let mut e = AnamnesisEngine::with_backend(
        ws.config("", 3, 1024),
        Mock {
            slot_limit: 3,
            ..Default::default()
        },
    )?;
    invalidation(&ws, &mut e)
}
#[test]
fn live_diff_pressure() -> TestResult {
    let Ok(model) = std::env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let ws = DiffWorkspace::new("live-pressure");
    let mut e = AnamnesisEngine::open(ws.config(&model, 1, 64))?;
    e.set_sinks_text("Reference documents.\n")?;
    pressure(&ws, &mut e)?;
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}
#[test]
fn live_diff_invalidation() -> TestResult {
    let Ok(model) = std::env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let ws = DiffWorkspace::new("live-invalidation");
    let mut e = AnamnesisEngine::open(ws.config(&model, 3, 256))?;
    e.set_sinks_text("Reference documents.\n")?;
    invalidation(&ws, &mut e)?;
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

fn hit(id: PointerId) -> SearchHit {
    SearchHit {
        pointer_id: id,
        hybrid_score: 1.,
        semantic_score: 0.,
        key_a2_score: 1.,
        dense_space_matched: false,
    }
}
#[test]
fn policy_preflight_preserves_hot_view() -> TestResult {
    let ws = DiffWorkspace::new("preflight");
    let mut e = AnamnesisEngine::with_backend(ws.config("", 3, 1024), Mock::default())?;
    let id = ws.add(&mut e, "a", "Registry RT-10.", false);
    e.recall_and_mount(id, MountMode::Sharp, 0)?;
    let mut opts = RecallMountOptions::default();
    opts.policy.mmr_lambda = f32::NAN;
    opts.void_gate = VoidGatePolicy::AbstainOnVoid {
        threshold: f32::MIN,
        abstain_text: "unknown".into(),
    };
    assert!(matches!(
        e.plan_and_mount_with_void("RT-99", 1, &opts),
        Err(Error::InvalidArg(_))
    ));
    assert!(matches!(
        e.plan_and_mount(&[hit(id)], opts.policy),
        Err(Error::InvalidArg(_))
    ));
    assert!(matches!(
        e.plan_and_mount(&[hit(PointerId([0; 16]))], Default::default()),
        Err(Error::NotFound(_))
    ));
    assert_eq!(
        e.fovea().pool_get_page_meta(&id.to_page_id())?.mode,
        PageMode::Sharp
    );
    Ok(())
}

#[test]
fn policy_smaller_backend_slot_limit() -> TestResult {
    let ws = DiffWorkspace::new("smaller");
    let mut e = AnamnesisEngine::with_backend(
        ws.config("", 3, 1024),
        Mock {
            slot_limit: 1,
            ..Default::default()
        },
    )?;
    let a = ws.add(&mut e, "a", "Material blue.", true);
    let b = ws.add(&mut e, "b", "Material gold.", false);
    e.mount_optical_diff(a, b, Default::default())?;
    assert_eq!(e.fovea().pool_stats()?.slots_used, 1);
    Ok(())
}

#[test]
fn selective_eviction_preserves_peer_and_never_recycles_labels() -> TestResult {
    let ws = DiffWorkspace::new("selective");
    let mut e = AnamnesisEngine::with_backend(
        ws.config("", 3, 1024),
        Mock {
            slot_limit: 3,
            ..Default::default()
        },
    )?;
    let mut hits = vec![];
    for (i, t) in ["red blue", "red blue", "iron gold", "iron gold"]
        .iter()
        .enumerate()
    {
        hits.push(hit(ws.add(&mut e, &i.to_string(), t, false)));
    }
    let cfg = MountPolicyConfig {
        near_dup_action: NearDupAction::OpticalDiff,
        ..Default::default()
    };
    e.plan_and_mount(&hits, cfg)?;
    assert_eq!(e.fovea().pool_stats()?.slots_used, 2);
    e.demote_to_cold(hits[0].pointer_id)?;
    assert!(!e.fovea().pages.contains_key("diff_0"));
    assert_eq!(e.fovea().pages["diff_1"].0.mode, PageMode::Sharp);
    e.mount_optical_diff(hits[0].pointer_id, hits[1].pointer_id, Default::default())?;
    assert_eq!(e.fovea().pages["diff_2"].0.mode, PageMode::Sharp);
    Ok(())
}

#[test]
fn diff_token_pressure_protects_only_active_plan() -> TestResult {
    let ws = DiffWorkspace::new("token-pressure");
    let mut e = AnamnesisEngine::with_backend(
        ws.config("", 3, 150),
        Mock {
            slot_limit: 3,
            ..Default::default()
        },
    )?;
    let a = ws.add(&mut e, "a", "Material blue.", false);
    let b = ws.add(&mut e, "b", "Material gold.", false);
    let c = ws.add(&mut e, "c", "Unrelated passage.", false);
    let policy = MountPolicyConfig {
        near_dup_action: NearDupAction::OpticalDiff,
        near_dup_jaccard_threshold: 0.3,
        ..Default::default()
    };
    // The individual pages fit; the combined viewport exceeds the token budget.
    assert!(matches!(
        e.plan_and_mount(&[hit(a), hit(b), hit(c)], policy),
        Err(Error::InvalidArg(_))
    ));
    assert_eq!(e.fovea().pool_stats()?.slots_used, 0);
    e.mount_optical_diff(a, b, Default::default())?;
    e.recall_and_mount(c, MountMode::Sharp, 0)?;
    assert_eq!(e.fovea().pool_stats()?.slots_used, 1);
    assert_eq!(
        e.fovea().pool_get_page_meta(&c.to_page_id())?.mode,
        PageMode::Sharp
    );
    Ok(())
}

#[test]
fn cold_wakeup_hash_mismatch_evicts_mounted_diff() -> TestResult {
    let ws = DiffWorkspace::new("cold-hash-mismatch");
    let mut engine = AnamnesisEngine::with_backend(ws.config("", 3, 8192), Mock::default())?;
    // Above the full-hash cutoff, identical metadata takes the stat fast path.
    let body = "water level normal.\n".repeat(3500);
    let old = ws.add(&mut engine, "earlier", &body, false);
    let new = ws.add(&mut engine, "updated", "water level high.", false);
    engine.mount_optical_diff(old, new, Default::default())?;
    let path = ws.0.join("earlier");
    let mtime = fs::metadata(&path)?.modified()?;
    fs::write(&path, body.replacen("normal", "raised", 1))?;
    fs::File::options().write(true).open(&path)?.set_modified(mtime)?;
    assert!(matches!(
        check_coherency(engine.index().get(&old).unwrap(), engine.policy(), false)?,
        CoherencyStatus::FreshFastPath { .. }
    ));
    assert!(matches!(engine.recall_and_mount(old, MountMode::Sharp, 0),
                     Err(Error::PointerStale { .. })));
    assert!(engine.fovea().pool_get_page_meta("diff_0").is_err());
    assert_eq!(engine.fovea().pool_stats()?.band1_mounted_tokens, 0);
    Ok(())
}
