// SPDX-License-Identifier: MIT
use anamnesis_v2::{
    fovea_kv::{Config, PageMode},
    *,
};
use std::{env, fs, os::unix::fs::symlink, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let dir = env::temp_dir().join(format!("profile-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn config(&self, model: String, profile: PathBuf) -> EngineConfig {
        let mut cfg = EngineConfig::cpu_default(Config::new(model), self.0.join("warm"));
        cfg.profile_path = Some(profile);
        cfg.logical_roots
            .push((ROOT_WORKSPACE.into(), self.0.clone()));
        cfg
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn profile_symlink_and_fifo() {
    let tmp = Scratch::new("reject");
    let path = tmp.0.join("bad");
    fs::write(tmp.0.join("profile"), "{}").unwrap();
    symlink("profile", &path).unwrap();
    for i in 0..2 {
        if i == 1 {
            fs::remove_file(&path).unwrap();
            assert!(Command::new("mkfifo")
                .arg(&path)
                .status()
                .unwrap()
                .success());
        }
        let result = AnamnesisEngine::open(tmp.config("missing".into(), path.clone()));
        assert!(matches!(
            result,
            Err(Error::Fovea(fovea_kv::FoveaKvError {
                status: fovea_kv::Status::Io,
                ..
            }))
        ));
        assert!(!tmp.0.join("warm").exists());
    }
}
fn live(name: &str, model_var: &str, profile_var: &str, legacy: bool, rope: bool) -> Result<()> {
    let (Ok(model), Some(path)) = (env::var(model_var), env::var_os(profile_var)) else {
        eprintln!("[SKIPPED: missing model fixture] {model_var} or {profile_var} not set");
        return Ok(());
    };
    let tmp = Scratch::new(name);
    let mut text = fs::read_to_string(path).unwrap();
    if legacy {
        text = text.replace("fovea_calibration_v2", "fovea_calibration_v1");
    }
    let path = tmp.0.join("model.fovea.json");
    fs::write(&path, &text).unwrap();
    let mut reference = Config::new(&model);
    let delta = reference.load_profile(path.to_str().unwrap(), false)?;
    let cfg = tmp.config(model, path.clone());
    let mut eng = AnamnesisEngine::open(cfg.clone())?;
    assert_eq!(
        eng.capture_layers(),
        (reference.gaze_layer, reference.wsig_layer)
    );
    let info = eng.model_info();
    assert_eq!(info.resolved_gaze_layer, reference.gaze_layer as u32);
    assert_eq!(info.resolved_wsig_layer, reference.wsig_layer as u32);
    assert_eq!(info.open_nvidia_fds, 0);
    assert_eq!(eng.bokeh_delta(), delta);
    let arch = eng.arch_info();
    assert_eq!(arch.rope_bokeh_supported, rope);
    assert_eq!(arch.is_nope, !rope);
    assert!(arch.n_global_attn_layers > 0);
    assert_eq!(count_open_nvidia_fds(), 0);
    eprintln!(
        "{name} layers={:?} global={} hybrid={} rope={rope} delta={delta}",
        eng.capture_layers(),
        arch.n_global_attn_layers,
        arch.is_hybrid
    );
    eng.set_sinks_text("System anchor.\n")?;
    let mut old = None;
    let mut ids = vec![];
    for i in 0..2 {
        let file = format!("revision{i}");
        fs::write(
            tmp.0.join(&file),
            format!("In revision {i}, the sky is blue.\n"),
        )
        .unwrap();
        let id =
            eng.ingest_local_file_rel(ROOT_WORKSPACE, &file, None, BirthRole::External, true)?;
        eng.register_revision(
            id,
            Revision {
                lineage_id: "doc".into(),
                supersedes: old,
                captured_at_ns: i,
            },
        )?;
        old = Some(id);
        ids.push(id);
    }
    eng.recall_and_mount(ids[0], MountMode::Sharp, 0)?;
    let (plan, out) = eng.recall_with_supersession(&[ids[0], ids[1], ids[0]])?;
    assert_eq!(plan.sharp, [ids[1]]);
    assert_eq!(out.len(), if rope { 2 } else { 1 });
    assert_eq!(out[0].page_meta.mode, PageMode::Sharp);
    assert_eq!(out[0].page_meta.rope_delta, 0);
    let old = eng.fovea().pool_get_page_meta(&ids[0].to_page_id())?;
    if rope {
        assert_eq!(plan.bokeh, [ids[0]]);
        assert!(delta > 0);
        assert_eq!((old.mode, old.rope_delta), (PageMode::Bokeh, delta));
    } else {
        assert_eq!(plan.offstage_superseded, [ids[0]]);
        assert_eq!(old.mode, PageMode::Inactive);
    }
    assert_eq!(count_open_nvidia_fds(), 0);
    drop(eng);
    let hash = text
        .split("gguf_sha256")
        .nth(1)
        .unwrap()
        .split('"')
        .nth(2)
        .unwrap();
    fs::write(path, text.replace(hash, &"0".repeat(64))).unwrap();
    assert!(matches!(
        AnamnesisEngine::open(cfg.clone()),
        Err(Error::Fovea(fovea_kv::FoveaKvError {
            status: fovea_kv::Status::Corrupt,
            ..
        }))
    ));
    if legacy {
        let mut unchecked = cfg;
        unchecked.profile_strict_hash = false;
        let reopened = AnamnesisEngine::open(unchecked)?;
        assert_eq!(reopened.bokeh_delta(), delta);
    }
    Ok(())
}

#[test]
fn live_rope_v1() -> Result<()> {
    live(
        "v1",
        "ANAMNESIS_TEST_MODEL_06B",
        "ANAMNESIS_TEST_PROFILE",
        true,
        true,
    )
}
#[test]
fn live_rope_v2() -> Result<()> {
    live(
        "v2",
        "ANAMNESIS_TEST_MODEL_06B",
        "ANAMNESIS_TEST_PROFILE",
        false,
        true,
    )
}
#[test]
fn live_partial_rope_v2() -> Result<()> {
    live(
        "partial",
        "ANAMNESIS_TEST_MODEL_PARTIAL",
        "ANAMNESIS_TEST_PROFILE_PARTIAL",
        false,
        true,
    )
}
#[test]
fn live_nope_v2() -> Result<()> {
    live(
        "nope",
        "ANAMNESIS_TEST_MODEL_NOPE",
        "ANAMNESIS_TEST_PROFILE_NOPE",
        false,
        false,
    )
}

#[test]
fn live_calibrated_maxsim_alias_rescue() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (Ok(model), Some(profile), Some(weights)) = (
        env::var("ANAMNESIS_TEST_MODEL_4B"),
        env::var_os("ANAMNESIS_TEST_PROFILE_4B"),
        env::var_os("ANAMNESIS_TEST_MAXSIM_DIR"),
    ) else {
        eprintln!(
            "[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_4B / PROFILE_4B / MAXSIM_DIR not set"
        );
        return Ok(());
    };
    let tmp = Scratch::new("alias");
    let mut cfg = tmp.config(model, profile.into());
    cfg.jepa_projector_path = Some(PathBuf::from(weights).join("v31_maxsim_std.safetensors"));
    let mut eng = AnamnesisEngine::open(cfg)?;
    eprintln!(
        "layers {:?} delta {} gpu fds {}",
        eng.capture_layers(),
        eng.bokeh_delta(),
        count_open_nvidia_fds()
    );
    assert_eq!(eng.model_info().resolved_wsig_layer, 30);
    eng.set_sinks_text("System anchor.\n")?;
    for (i, s) in [
        "Oceans contain water.",
        "Copper is conductive.",
        "Motor engines rotate.",
    ]
    .iter()
    .enumerate()
    {
        let f = format!("doc{i}");
        fs::write(tmp.0.join(&f), s)?;
        eng.ingest_local_file_rel(ROOT_WORKSPACE, &f, None, BirthRole::External, true)?;
    }
    let q = "Calculate irreversible bit erasure heat.";
    // Reuse the engine's single-step signature capture settings for the alias.
    let initial = eng.search_saturated(q, true, Default::default(), 3)?;
    let target = initial[2].hit.pointer_id;
    let base = eng.index().to_bytes()?;
    let f = eng.fovea_mut();
    f.stream_reset()?;
    f.stream_begin(q)?;
    let res = f.stream_generate(&fovea_kv::GenConfig {
        max_tokens: 1,
        temperature: 0.,
        capture_gaze: false,
        capture_wsig: true,
        capture_eplh: false,
        ..Default::default()
    })?;
    f.stream_reset()?;
    assert!(eng.attach_realized_concept(target, &res.query_wsig, 1, 0.9, 0.1)?);
    assert_eq!(eng.index().to_bytes()?, base);
    let after = eng.search_saturated(q, true, Default::default(), 3)?;
    assert_eq!(after[0].hit.pointer_id, target);
    assert!(after[0].matched_realized_alias);
    let rrf = eng.search_rrf_detailed(q, true, Default::default(), 3)?;
    let hybrid = eng.hybrid_retrieve_detailed(q, true, 3)?;
    assert_eq!(rrf[0].hit.pointer_id, target);
    assert_eq!(hybrid[0].hit.pointer_id, target);
    assert!(rrf[0].matched_realized_alias && hybrid[0].matched_realized_alias);
    eprintln!(
        "live L30 + v3.1 {:?} alias rank 3 -> 1 sem {} rrf/hybrid #1 gpu fds {}",
        after[0].regime,
        after[0].hit.semantic_score,
        count_open_nvidia_fds()
    );
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}
