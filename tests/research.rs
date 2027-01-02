// SPDX-License-Identifier: MIT
use anamnesis_v2::*;
use std::{fs, path::PathBuf};

struct Shelf(PathBuf);
impl Shelf {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("research-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Shelf {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn independent_channels_and_portable_packs() -> Result<()> {
    use RetrievalMode::*;
    let shelf = Shelf::new("pack");
    let mut policy = RootPolicy::new();
    policy.register_root(ROOT_WORKSPACE, &shelf.0)?;
    let mut index = PointerIndex::new();
    let mut ids = Vec::new();
    for (path, text, sketch) in [("a", "turquoise", "balloon"), ("b", "balloon", "turquoise")] {
        fs::write(shelf.0.join(path), text).unwrap();
        let digest = sha256_bytes(text.as_bytes());
        let source = SourceRef::LocalFile {
            root_id: ROOT_WORKSPACE.into(),
            rel_path: path.into(),
            byte_start: 0,
            byte_end: text.len() as u64,
            whole_file: false,
            expected_sha256: digest,
        };
        let id = PointerId::derive(&source, BirthRole::External);
        index.insert(PointerRecord {
            pointer_id: id,
            source,
            birth_role: BirthRole::External,
            source_sha256: digest,
            stat_hint: Some(policy.stat_regular_under_root(ROOT_WORKSPACE, path)?),
            created_at_ns: 0,
            created_step: 0,
            last_access_step: 0,
            access_count: 0,
            peak_gaze_mass: 0.,
            jepa_source_tag: JepaSourceTag::TextSketch512,
            projector_fp: [0; 8],
            jepa_512: text_to_jepa512_sketch(sketch),
            key_a2: extract_key_a2(text),
            state: PointerState::ColdDormant,
        })?;
        ids.push(id);
    }
    index.save_atomic_under_root(&policy, ROOT_WORKSPACE, "pointers.anmp")?;
    let options = GateOptions::default();
    let legacy = index.search_saturated_traced("turquoise", None, None, options, 4)?;
    for mode in [DenseOnly, KeyA2Hybrid, Bm25Only, Bm25Hybrid] {
        let sig: Option<&[f32]> = (mode == Bm25Only).then_some(&[f32::NAN]);
        let hits =
            index.search_saturated_traced_with_mode("turquoise", sig, None, options, mode, 4)?;
        let from_options = index.search_saturated_with_options(
            "turquoise",
            sig,
            None,
            options.with_retrieval_mode(mode),
            4,
        )?;
        assert_eq!(hits[0].hit.pointer_id, from_options[0].hit.pointer_id);
        let mut catalog = PackCatalog::new();
        if mode == Bm25Only {
            Bm25Sidecar::build(&index, &policy)?.save_atomic_under_root(
                &policy,
                ROOT_WORKSPACE,
                "terms.anmb",
            )?;
        }
        catalog.mount_pack_with_mode(PackSpec::new("shelf", &shelf.0), mode)?;
        let pack = catalog.search_packs_with_mode("turquoise", None, sig, None, mode, 4)?;
        match mode {
            DenseOnly => {
                assert_eq!(hits[0].hit.pointer_id, ids[1]);
                assert!(hits.iter().all(|r| r.trace.z_bm25 == 0.
                    && !r.trace.bm25_sharp
                    && r.hit.key_a2_score == 0.));
                assert_eq!(pack[0].id.pointer_id, ids[1]);
                assert!(pack.iter().all(|r| r.bm25_score == 0.));
                let sketch = text_to_jepa512_sketch("balloon");
                let projected = catalog.search_packs_with_mode(
                    "turquoise",
                    Some((&sketch, JepaSourceTag::TextSketch512, [0; 8])),
                    None,
                    None,
                    DenseOnly,
                    1,
                )?;
                assert_eq!(projected[0].id.pointer_id, ids[0]);
            }
            Bm25Only => {
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].hit.pointer_id, ids[0]);
                assert!(
                    !hits[0].trace.dense_sharp
                        && hits[0].trace.z_jepa == 0.
                        && !hits[0].hit.dense_space_matched
                );
                assert_eq!(pack.len(), 1);
                assert_eq!(pack[0].id.pointer_id, ids[0]);
                assert_eq!(pack[0].dense_score, 0.);
            }
            KeyA2Hybrid => {
                assert!(hits.iter().any(|r| r.hit.key_a2_score > 0.));
                assert!(hits.iter().any(|r| r.hit.semantic_score > 0.));
                assert_eq!(pack.len(), 2);
            }
            Bm25Hybrid => {
                assert_eq!(hits.len(), legacy.len());
                for (a, b) in hits.iter().zip(&legacy) {
                    assert_eq!(a.hit.pointer_id, b.hit.pointer_id);
                    assert_eq!(a.hit.hybrid_score.to_bits(), b.hit.hybrid_score.to_bits());
                }
                let original = catalog.search_packs("turquoise", None, None, None, 4)?;
                assert_eq!(pack.len(), original.len());
                for (a, b) in pack.iter().zip(original) {
                    assert_eq!(a.id, b.id);
                    assert_eq!(a.z_score.to_bits(), b.z_score.to_bits());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn live_ingest_and_capture_into_realized_sidecar() -> Result<()> {
    let Ok(model) = std::env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    for (i, ingest) in [
        IngestWsigMode::ChunkMean,
        IngestWsigMode::SubAnchors(2),
        IngestWsigMode::None,
    ]
    .into_iter()
    .enumerate()
    {
        let shelf = Shelf::new(&format!("ingest{i}"));
        fs::write(shelf.0.join("note"), "The café opens early. 銀 is silver.").unwrap();
        let mut cfg =
            EngineConfig::cpu_default(fovea_kv::Config::new(&model), shelf.0.join("warm"));
        cfg.logical_roots
            .push((ROOT_WORKSPACE.into(), shelf.0.clone()));
        let policy = WsigCapturePolicy {
            ingest,
            recall: RecallWsigCapture::OnEntropyDrop { max_nats: 1. },
            layer_override: Some(15),
        };
        let mut engine = cfg.open_with_research_options(ResearchOptions {
            retrieval_mode: RetrievalMode::Bm25Only,
            wsig_capture: policy,
        })?;
        assert_eq!(engine.capture_layers().1, 15);
        assert_eq!(engine.model_info().open_nvidia_fds, 0);
        let id = engine.ingest_local_file_rel(
            ROOT_WORKSPACE,
            "note",
            None,
            BirthRole::External,
            true,
        )?;
        let rec = engine.index().get(&id).unwrap();
        assert_eq!(
            rec.jepa_source_tag == JepaSourceTag::TextSketch512,
            ingest == IngestWsigMode::None
        );
        assert_eq!(engine.sub_anchor_sidecar().is_some(), i == 1);
        if let Some(bank) = engine.sub_anchor_sidecar() {
            bank.save_atomic_under_root(engine.policy(), ROOT_WORKSPACE, "anchors.anms")?;
            assert!(SubAnchorSidecar::load_verified_under_root(
                engine.policy(),
                ROOT_WORKSPACE,
                "anchors.anms",
                engine.index(),
                DETERMINISTIC_PROJECTOR_FP,
                false
            )?
            .is_some());
        }
        if ingest == IngestWsigMode::SubAnchors(2) {
            let before = engine.index().to_bytes()?;
            fs::write(shelf.0.join("short"), "x").unwrap();
            assert!(matches!(
                engine.ingest_local_file_rel(
                    ROOT_WORKSPACE,
                    "short",
                    None,
                    BirthRole::External,
                    false
                ),
                Err(Error::InvalidArg(_))
            ));
            fs::write(shelf.0.join("more"), "Two contiguous spans").unwrap();
            engine.set_fail_next_wsig_projection(true);
            assert!(engine
                .ingest_local_file_rel(ROOT_WORKSPACE, "more", None, BirthRole::External, false)
                .is_err());
            assert_eq!(engine.index().to_bytes()?, before);
            assert_eq!(engine.fovea().pool_stats()?.slots_used, 1);
            engine.ingest_local_file_rel(
                ROOT_WORKSPACE,
                "more",
                None,
                BirthRole::External,
                false,
            )?;
            assert!(engine.sub_anchor_sidecar().is_some());
        }
        let ranked = engine.search_saturated_traced("silver", true, Default::default(), 1)?;
        assert_eq!(ranked[0].hit.pointer_id, id);
        assert!(!ranked[0].hit.dense_space_matched);
        let mut latch = CaptureDecision::Pending;
        let mut sample = CaptureStepSample {
            entropy_h: Some(2.),
            ..Default::default()
        };
        let sig = vec![1.; engine.model_info().n_embd as usize];
        assert!(!engine.capture_recall_step(&mut latch, id, None, &sample, &sig, 1, 0.8)?);
        sample.step += 1;
        sample.entropy_h = Some(1.);
        assert!(engine.capture_recall_step(&mut latch, id, None, &sample, &sig, 2, 0.8)?);
        assert!(!engine.capture_recall_step(&mut latch, id, None, &sample, &sig, 3, 0.9)?);
        assert_eq!(engine.realized_aliases(id).len(), 1);
        assert_eq!(engine.realized_aliases(id)[0].captured_at_ns, 2);
        assert_eq!(count_open_nvidia_fds(), 0);
    }
    Ok(())
}

#[test]
fn projected_pack_query_validates_raw_half_bits() -> Result<()> {
    let catalog = PackCatalog::new();
    for mode in [RetrievalMode::DenseOnly, RetrievalMode::Bm25Hybrid] {
        let search = |bits| {
            let mut vector = [0; JEPA_DIM];
            vector[JEPA_DIM - 1] = bits;
            catalog.search_packs_with_mode(
                "query",
                Some((&vector, JepaSourceTag::GoodViewJepa512, [0; 8])),
                None,
                None,
                mode,
                1,
            )
        };
        search(0x7bff)?;
        for bits in [0x7e00, 0x7c00, 0xfc00] {
            assert!(
                matches!(search(bits), Err(Error::InvalidArg(_))),
                "{mode:?} accepted {bits:#06x}"
            );
        }
    }
    Ok(())
}
