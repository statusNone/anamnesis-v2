// SPDX-License-Identifier: MIT
use anamnesis_v2::{fovea_kv::*, *};
use std::{collections::HashMap, fs};

#[derive(Default)]
struct Mock {
    pages: HashMap<String, (PageMeta, f32)>,
    dimmer: bool,
    rope_cap: bool,
    rope_arch: bool,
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
            page_table: true,
            rope_bokeh: self.rope_cap,
            nope_dimmer: self.dimmer,
            ..Default::default()
        }
    }
    fn model_info(&self) -> ResultModel<ModelInfo> {
        Ok(ModelInfo {
            n_layer: 4,
            n_embd: 2,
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
    fn pool_stats(&self) -> ResultModel<PoolStats> {
        Ok(PoolStats {
            slots_used: self.pages.len() as u32,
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
    assert!(engine
        .fovea_mut()
        .focus(&old.page_id, OpticalFocus::NopeDimmer(f32::NAN))
        .is_err());
    fs::write(base.join("color"), "marina color pink")?;
    assert!(matches!(
        check_coherency(engine.index().get(&id).unwrap(), engine.policy(), true)?,
        CoherencyStatus::Stale { .. }
    ));
    let fresh = engine.refresh_if_stale(id, true)?.unwrap();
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
    fs::remove_dir_all(base)?;
    assert_eq!(matches, [true, true]);
    Ok(())
}
