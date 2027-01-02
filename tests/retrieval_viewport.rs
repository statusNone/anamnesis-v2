// SPDX-License-Identifier: MIT
use anamnesis_v2::*;
use std::{fs, os::unix::fs::symlink, path::PathBuf, sync::Arc};

struct Fixture {
    dir: PathBuf,
    policy: RootPolicy,
    index: PointerIndex,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("anmv13-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mut policy = RootPolicy::new();
        policy.register_root(ROOT_WORKSPACE, &dir).unwrap();
        Self {
            dir,
            policy,
            index: PointerIndex::new(),
        }
    }

    fn add(&mut self, name: &str, text: &str) -> PointerId {
        fs::write(self.dir.join(name), text).unwrap();
        self.span(name, 0, text.len())
    }

    fn span(&mut self, name: &str, start: usize, end: usize) -> PointerId {
        let (bytes, hint) = self
            .policy
            .read_slice_under_root(ROOT_WORKSPACE, name, start as u64, end as u64)
            .unwrap();
        let source_sha256 = sha256_bytes(&bytes);
        let text = String::from_utf8_lossy(&bytes);
        let source = SourceRef::LocalFile {
            root_id: ROOT_WORKSPACE.into(),
            rel_path: name.into(),
            byte_start: start as u64,
            byte_end: end as u64,
            whole_file: false,
            expected_sha256: source_sha256,
        };
        let birth_role = BirthRole::External;
        let pointer_id = PointerId::derive(&source, birth_role);
        self.index
            .insert(PointerRecord {
                source,
                birth_role,
                pointer_id,
                source_sha256,
                stat_hint: Some(hint),
                created_at_ns: 0,
                created_step: 0,
                last_access_step: 0,
                access_count: 0,
                peak_gaze_mass: 0.,
                jepa_source_tag: JepaSourceTag::TextSketch512,
                projector_fp: [0; 8],
                jepa_512: text_to_jepa512_sketch(&text),
                key_a2: extract_key_a2(&text),
                state: PointerState::ColdDormant,
            })
            .unwrap()
    }

    fn view(&self, id: PointerId, q: &str, cfg: ViewportConfig) -> Result<MaterializedViewport> {
        self.index
            .materialize_viewport(&self.policy, id, q, None, cfg)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn exact_bm25_query_tf_and_live_revision() {
    let mut f = Fixture::new("tf");
    let a = f.add("a", "Common rare RARE");
    let rare = hash_term_64("rare");
    let old = f.index.bm25_index();
    assert!(Arc::ptr_eq(&old, &f.index.bm25_index()));
    let b = f.add("b", "common");
    f.add("c", "COMMON");
    let stats = f.index.bm25_index();
    assert_eq!(old.document_count(), 1);
    assert_eq!(stats.document_count(), 3);
    assert_eq!(stats.df(rare), 1);
    assert_eq!(stats.avgdl(), 5. / 3.);
    assert!((stats.idf(rare) - (4f64 / 1.5).ln()).abs() < 1e-12);
    let scores = stats.scores("the rare RARE", Default::default()).unwrap();
    let expected = 2. * (4f64 / 1.5).ln() * 5. / (2. + 1.5 * (0.25 + 0.75 * 3. * 3. / 5.));
    assert!((scores[0] - expected).abs() < 1e-12);
    assert!(scores[0] > 5. * stats.scores("common", Default::default()).unwrap()[1]);
    f.index.get_mut(&b).unwrap().state = PointerState::Tombstoned;
    assert_eq!(f.index.bm25_index().document_count(), 2);
    f.index.get_mut(&a).unwrap().key_a2 = extract_key_a2("changed");
    assert_eq!(f.index.bm25_index().df(rare), 0);
    f.index.records_mut()[0].state = PointerState::Stale {
        old_sha256: [0; 32],
        observed_sha256: [1; 32],
    };
    assert_eq!(f.index.compact_tombstones(), 1);
    assert_eq!(f.index.bm25_index().document_count(), 1);
}

#[test]
fn rrf_only_rewards_positive_matches_and_orders_ties() {
    let mut f = Fixture::new("rrf");
    let lexical = f.add("a", "Bezaleel");
    let b = f.add("b", "other");
    let c = f.add("c", "other");
    for r in f.index.records_mut() {
        r.jepa_512 = if r.pointer_id == lexical {
            [0; 512]
        } else {
            text_to_jepa512_sketch("bezaleel")
        };
    }
    let cfg = RrfConfig::default();
    let hits = f.index.search_rrf("Bezaleel", None, None, cfg, 3).unwrap();
    assert_eq!(hits[0].pointer_id, lexical);
    assert!((hits[0].hybrid_score - (1. / 63. + 1. / 61.)).abs() < 1e-7);
    assert_eq!(hits[1].pointer_id, b.min(c));
    assert_eq!(hits[2].pointer_id, b.max(c));
    assert_eq!(hits[1].key_a2_score, 0.);
    assert_eq!(hits[1].hybrid_score, 1. / 61.);
    assert_eq!(hits[2].hybrid_score, 1. / 62.);
    let parts = f
        .index
        .search_rrf_decomposed(&[("Bezaleel", None), ("other", None)], None, cfg, 3)
        .unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[0].pointer_id, lexical);
    assert_ne!(parts[1].pointer_id, lexical);
    for bad in [f32::NAN, f32::INFINITY, -1.] {
        assert!(f
            .index
            .search_rrf(
                "x",
                None,
                None,
                RrfConfig {
                    w_dense: bad,
                    ..cfg
                },
                1
            )
            .is_err());
        assert!(f
            .index
            .bm25_index()
            .scores("x", Bm25Config { k1: bad, b: 0.75 })
            .is_err());
    }
    let huge = RrfConfig {
        w_dense: f32::MAX,
        w_bm25: f32::MAX,
        k_rrf: 0.,
        ..cfg
    };
    assert!(f
        .index
        .search_rrf("Bezaleel", None, None, huge, 3)
        .unwrap()
        .iter()
        .all(|h| h.hybrid_score.is_finite()));
}

#[test]
fn raw_wsig_dense_order_survives_no_lexical_hits() {
    let mut f = Fixture::new("dense");
    for i in 0..12 {
        let id = f.add(&i.to_string(), "entity");
        let r = f.index.get_mut(&id).unwrap();
        r.jepa_source_tag = JepaSourceTag::WsigProjected512;
        let mut x = [0.; 64];
        x[i] = 1.;
        r.jepa_512 = project_wsig_to_jepa512(&x);
    }
    let mut q = [0.; 64];
    q[7] = 1.;
    let v = project_wsig_to_jepa512(&q);
    let dense = f.index.search_hybrid(
        Some((&v, JepaSourceTag::WsigProjected512, [0; 8])),
        &[0; 512],
        &[],
        1.,
        0.,
        12,
    );
    let hits = f
        .index
        .search_rrf(
            "unseen conceptual question",
            Some(&q),
            None,
            Default::default(),
            12,
        )
        .unwrap();
    assert_eq!(hits.len(), dense.len());
    for (a, b) in dense.iter().zip(hits) {
        assert_eq!(a.pointer_id, b.pointer_id);
        assert_eq!(a.semantic_score, b.semantic_score);
        assert_eq!(b.key_a2_score, 0.);
    }
}

#[test]
fn sidecar_preserves_rare_terms_and_rejects_corruption_and_wrong_corpus() {
    let mut f = Fixture::new("sidecar");
    let mut text = String::from("Bezaleel ");
    for n in 0..40 {
        text.push_str(&format!("term{n} term{n} "));
    }
    let id = f.add("a", &text);
    let h = hash_term_64("bezaleel");
    let idx = PointerIndex::from_bytes(&f.index.to_bytes().unwrap()).unwrap();
    assert_eq!(idx.bm25_index().df(h), 0);
    let sc = Bm25Sidecar::build(&idx, &f.policy).unwrap();
    sc.save_atomic_under_root(&f.policy, ROOT_WORKSPACE, "terms")
        .unwrap();
    let bytes = sc.to_bytes();
    assert!(!bytes
        .windows(8)
        .any(|w| w.eq_ignore_ascii_case(b"bezaleel")));
    assert_eq!(bytes, Bm25Sidecar::from_bytes(&bytes).unwrap().to_bytes());
    for n in 0..bytes.len() {
        assert!(Bm25Sidecar::from_bytes(&bytes[..n]).is_err());
    }
    for i in [0, 40, bytes.len() - 36, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[i] ^= 1;
        assert!(Bm25Sidecar::from_bytes(&bad).is_err());
    }
    symlink("terms", f.dir.join("link")).unwrap();
    assert!(Bm25Sidecar::load_verified_under_root(&f.policy, ROOT_WORKSPACE, "link").is_err());
    assert!(sc
        .save_atomic_under_root(&f.policy, ROOT_WORKSPACE, "link")
        .is_err());
    let loaded = Bm25Sidecar::load_verified_under_root(&f.policy, ROOT_WORKSPACE, "terms").unwrap();
    f.index.set_bm25_sidecar(Some(loaded)).unwrap();
    assert_eq!(f.index.bm25_index().df(h), 1);
    assert_eq!(f.index.bm25_index().avgdl(), 81.);
    f.index.get_mut(&id).unwrap().access_count += 1;
    assert_eq!(f.index.bm25_index().df(h), 1);
    f.add("b", "extra");
    assert!(f.index.set_bm25_sidecar(Some(sc)).is_err());
    assert_eq!(f.index.bm25_index().df(h), 0);
    fs::write(f.dir.join("a"), "wrong").unwrap();
    assert!(Bm25Sidecar::build(&idx, &f.policy).is_err());
}

fn check(v: &MaterializedViewport, text: &str, cfg: ViewportConfig) {
    let s = &v.state;
    assert_eq!(
        v.center_text,
        &text[s.center_start as usize..s.center_end as usize]
    );
    assert!(v.center_text.len() <= cfg.max_bytes);
    assert!(s.center_start <= s.anchor_byte && s.anchor_byte <= s.center_end);
    assert!(text.is_char_boundary(s.anchor_byte as usize));
    assert_eq!(v.has_left, s.center_start > 0);
    assert_eq!(v.has_right, s.center_end < s.file_len);
    if let Some(l) = &v.left_flank {
        assert_eq!(l.end, s.center_start);
    }
    if let Some(r) = &v.right_flank {
        assert_eq!(r.start, s.center_end);
    }
    for x in [&v.left_flank, &v.right_flank].into_iter().flatten() {
        assert_eq!(x.text, &text[x.start as usize..x.end as usize]);
        assert!(x.text.len() <= cfg.flank_bytes);
    }
}

#[test]
fn first_shot_crosses_seam_and_navigation_clamps() {
    let mut f = Fixture::new("seam");
    let text = format!(
        "{} Bezaleel found the tablet. {}",
        "x".repeat(200),
        "y".repeat(200)
    );
    fs::write(f.dir.join("book"), &text).unwrap();
    let id = f.span("book", 70, 210);
    let next = f.span("book", 210, 285);
    let cfg = ViewportConfig {
        target_bytes: 64,
        max_bytes: 104,
        snap_to_sentence: false,
        flank_bytes: 22,
        pan_step_bytes: 50,
    };
    let v = f.view(id, "bezaleel", cfg).unwrap();
    check(&v, &text, cfg);
    assert_eq!(v.state.anchor_byte, 201);
    assert_eq!(v.state.center_start, 169);
    assert!(v.center_text.contains("Bezaleel found the tablet."));
    assert!(v.left_flank.is_some() && v.right_flank.is_some());
    assert_eq!(f.view(id, "unmatched", cfg).unwrap().state.anchor_byte, 140);
    let adjust = |s: &ViewportState, a| f.index.adjust_viewport(&f.policy, s, a, cfg).unwrap();
    let mut wide = adjust(&v.state, ViewportAction::Widen);
    assert_eq!(wide.center_text.len(), 104);
    assert_eq!(wide.state.center_start, 149);
    for (action, edge) in [
        (ViewportAction::PanRight, true),
        (ViewportAction::PanLeft, false),
    ] {
        for _ in 0..12 {
            wide = adjust(&wide.state, action);
            check(&wide, &text, cfg);
        }
        assert_eq!(wide.has_left, edge);
        assert_eq!(wide.has_right, !edge);
    }
    let second = f
        .index
        .materialize_viewport(&f.policy, next, "", Some(227), cfg)
        .unwrap();
    let merged = f
        .index
        .merge_or_dedup_viewports(&f.policy, &v.state, &second.state, cfg)
        .unwrap();
    assert_eq!(merged.len(), 1);
    check(&merged[0], &text, cfg);
    assert_eq!(merged[0].state.center_start, v.state.center_start);
    assert_eq!(merged[0].state.center_end, second.state.center_end);
    assert_eq!(
        f.index
            .merge_or_dedup_viewports(&f.policy, &v.state, &wide.state, cfg)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn utf8_every_byte_tiny_empty_and_sentence_snapping() {
    let mut f = Fixture::new("unicode");
    for (n, text) in ["", "🪐", "“天地”—— 😄. 未来\n\nHello! Who? Foo. 🪐“字” 🪐"]
        .iter()
        .enumerate()
    {
        let id = f.add(&n.to_string(), text);
        for offset in 0..=text.len() + 1 {
            for width in [1, 4, 8, 15, 32] {
                let cfg = ViewportConfig {
                    target_bytes: width,
                    max_bytes: width.max(4) + 3,
                    flank_bytes: 9,
                    pan_step_bytes: usize::MAX,
                    snap_to_sentence: true,
                };
                let view = f
                    .index
                    .materialize_viewport(&f.policy, id, "", Some(offset as u64), cfg)
                    .unwrap();
                check(&view, text, cfg);
                for action in [
                    ViewportAction::PanLeft,
                    ViewportAction::PanRight,
                    ViewportAction::Widen,
                ] {
                    let moved = f
                        .index
                        .adjust_viewport(&f.policy, &view.state, action, cfg)
                        .unwrap();
                    check(&moved, text, cfg);
                }
            }
        }
    }
    let id = f.add("snap", "Outside. Center text! End.");
    let v = f
        .index
        .materialize_viewport(
            &f.policy,
            id,
            "",
            Some(15),
            ViewportConfig {
                target_bytes: 14,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(v.center_text, "Center text! ");
}

#[test]
fn stale_missing_symlink_and_nonlocal() {
    let mut f = Fixture::new("stale");
    let id = f.add("a", "unabridged original");
    let cfg = ViewportConfig {
        target_bytes: 4,
        max_bytes: 8,
        ..Default::default()
    };
    let mut r = f.index.get(&id).unwrap().clone();
    r.source = SourceRef::EphemeralArtifact {
        root_id: ROOT_WORKSPACE.into(),
        rel_path: "a".into(),
        origin_uri: None,
        captured_at_ns: 0,
        lifecycle: ArtifactLifecycle::Ephemeral,
        expected_sha256: r.source_sha256,
    };
    r.pointer_id = PointerId::derive(&r.source, r.birth_role);
    let artifact = f.index.insert(r).unwrap();
    let v = f.view(artifact, "", cfg).unwrap();
    assert_eq!(v.center_text, "unabridged original");
    assert_eq!(
        v,
        f.index
            .adjust_viewport(&f.policy, &v.state, ViewportAction::PanRight, cfg)
            .unwrap()
    );
    let old = f.view(id, "", cfg).unwrap();
    fs::write(f.dir.join("a"), "changed").unwrap();
    assert!(matches!(
        f.view(id, "", cfg),
        Err(Error::PointerStale { .. })
    ));
    assert!(f
        .index
        .adjust_viewport(&f.policy, &old.state, ViewportAction::Widen, cfg)
        .is_err());
    fs::remove_file(f.dir.join("a")).unwrap();
    assert!(matches!(
        f.view(id, "", cfg),
        Err(Error::SourceMissing { .. })
    ));
    symlink("elsewhere", f.dir.join("a")).unwrap();
    assert!(matches!(
        f.view(id, "", cfg),
        Err(Error::PathOutsideAllowedRoot { .. })
    ));
}

#[test]
fn single_byte_pan_advances_across_emoji_and_cjk() {
    let mut f = Fixture::new("pan");
    let text = "a字“🪐”天地🪐";
    let id = f.add("a", text);
    let cfg = ViewportConfig {
        target_bytes: 1,
        max_bytes: 4,
        flank_bytes: 0,
        pan_step_bytes: 1,
        snap_to_sentence: false,
    };
    let mut v = f
        .index
        .materialize_viewport(&f.policy, id, "", Some(0), cfg)
        .unwrap();
    for action in [ViewportAction::PanRight, ViewportAction::PanLeft] {
        for _ in 0..text.len() {
            let before = v.state.center_start;
            let has_more = if action == ViewportAction::PanLeft {
                v.has_left
            } else {
                v.has_right
            };
            v = f
                .index
                .adjust_viewport(&f.policy, &v.state, action, cfg)
                .unwrap();
            check(&v, text, cfg);
            assert!(!v.center_text.is_empty());
            if has_more {
                assert_ne!(before, v.state.center_start);
            }
        }
        if action == ViewportAction::PanLeft {
            assert!(!v.has_left);
        } else {
            assert!(!v.has_right);
        }
    }
}

#[test]
fn bounded_merge_and_idf_density() {
    let mut f = Fixture::new("merge");
    let text = format!(
        "common {} Thule {} common",
        "x".repeat(180),
        "x".repeat(180)
    );
    let id = f.add("a", &text);
    f.add("b", "common");
    f.add("c", "common");
    let cfg = ViewportConfig {
        target_bytes: 80,
        max_bytes: 90,
        snap_to_sentence: false,
        ..Default::default()
    };
    let a = f.view(id, "common Thule", cfg).unwrap();
    assert_eq!(a.state.anchor_byte, text.find("Thule").unwrap() as u64);
    let b = f
        .index
        .materialize_viewport(&f.policy, id, "", Some(a.state.anchor_byte + 50), cfg)
        .unwrap();
    let merged = f
        .index
        .merge_or_dedup_viewports(&f.policy, &a.state, &b.state, cfg)
        .unwrap();
    assert_eq!(merged.len(), 1);
    check(&merged[0], &text, cfg);
    assert_eq!(merged[0].center_text.len(), 90);
    assert!(merged[0].center_text.contains(&a.center_text));
    let mut bad = a.state;
    bad.center_start = u64::MAX;
    assert!(f
        .index
        .adjust_viewport(&f.policy, &bad, ViewportAction::PanLeft, cfg)
        .is_err());
}

#[test]
fn cpu_engine_rrf_and_viewport() {
    let Some(model) = std::env::var_os("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return;
    };
    let f = Fixture::new("engine");
    let mut model = fovea_kv::Config::new(model.to_string_lossy());
    model.ngl = 0;
    model.n_ctx = 2048;
    model.band0_sink_cap = 128;
    model.band1_pool_cap = 1024;
    model.band1_max_slots = 6;
    model.band2_ring_cap = 512;
    let mut config = EngineConfig::cpu_default(model, f.dir.join("warm"));
    config
        .logical_roots
        .push((ROOT_WORKSPACE.into(), f.dir.clone()));
    let mut engine = AnamnesisEngine::open(config).unwrap();
    fs::write(f.dir.join("book"), "Thule lies across the sea").unwrap();
    let id = engine
        .ingest_local_file_rel(
            ROOT_WORKSPACE,
            "book",
            Some((0, 5)),
            BirthRole::External,
            false,
        )
        .unwrap();
    let hits = engine
        .search_rrf("Thule", false, Default::default(), 1)
        .unwrap();
    assert_eq!(hits[0].pointer_id, id);
    let v = engine
        .materialize_viewport(id, "Thule", Default::default())
        .unwrap();
    assert_eq!(v.center_text, "Thule lies across the sea");
    assert_eq!(count_open_nvidia_fds(), 0);
}

impl Fixture {
    fn pack_spec(&self, id: &str) -> PackSpec {
        let spec = PackSpec::new(id, &self.dir);
        self.index
            .save_atomic_under_root(&self.policy, ROOT_WORKSPACE, &spec.index_path)
            .unwrap();
        Bm25Sidecar::build(&self.index, &self.policy)
            .unwrap()
            .save_atomic_under_root(&self.policy, ROOT_WORKSPACE, &spec.bm25_path)
            .unwrap();
        spec
    }
}

#[test]
fn isolated_packs_merge_identical_peaks_and_resolve_collisions() {
    let mut small = Fixture::new("small-pack");
    let mut large = Fixture::new("large-pack");
    let mut ids = Vec::new();
    for (f, n, label) in [(&mut small, 10, "library"), (&mut large, 500, "compiler")] {
        fs::create_dir(f.dir.join("src")).unwrap();
        fs::write(f.dir.join("src/config.rs"), format!("needle {label}")).unwrap();
        ids.push(f.span("src/config.rs", 0, 6));
        for i in 1..n {
            f.add(&format!("noise{i}"), "quartz");
        }
    }
    assert_eq!(ids[0], ids[1]);
    let mut c = PackCatalog::new();
    c.mount_pack(small.pack_spec("small")).unwrap();
    let score = |c: &PackCatalog| {
        c.search_packs("needle", Some(&[1., 2.]), None, None, 510)
            .unwrap()
            .into_iter()
            .filter(|h| h.id.pack_id == "small")
            .map(|h| (h.id, h.bm25_score, h.dense_score, h.z_score))
            .collect::<Vec<_>>()
    };
    let prior = score(&c);
    c.mount_pack(large.pack_spec("large")).unwrap();
    assert!(prior.iter().any(|h| h.2 > 0.));
    let merged = score(&c);
    let single_needle = prior.iter().find(|h| h.0.pointer_id == ids[0]).unwrap();
    let merged_needle = merged.iter().find(|h| h.0.pointer_id == ids[0]).unwrap();
    assert!(merged_needle.1 > single_needle.1);
    assert_eq!(merged_needle.2, single_needle.2);
    let scoped = c
        .search_packs("needle", None, None, Some(&["small", "small"]), 10)
        .unwrap();
    assert_eq!(scoped.len(), 10);
    assert_eq!(scoped[0].id.pack_id, "small");
    assert_eq!(scoped[0].bm25_score, merged_needle.1);
    let mut dense_only = Fixture::new("dense-only-fallback");
    dense_only.add("extra", "needle");
    c.mount_pack_with_mode(dense_only.pack_spec("dense"), RetrievalMode::DenseOnly)
        .unwrap();
    let after_dense = c
        .search_packs("needle", None, None, Some(&["small"]), 1)
        .unwrap();
    assert_eq!(after_dense[0].bm25_score, merged_needle.1);
    c.unmount_pack("dense");
    let hits = c.search_packs("needle", None, None, None, 2).unwrap();
    assert_eq!(hits.len(), 2);
    assert!((hits[0].bm25_score - hits[1].bm25_score).abs() < 1e-12);
    assert!((hits[0].z_score - hits[1].z_score).abs() < 1e-12);
    assert_ne!(hits[0].id, hits[1].id);
    for h in hits {
        let view = c
            .materialize_viewport(&h.id, "needle", None, Default::default())
            .unwrap();
        assert!(view.center_text.contains(if h.id.pack_id == "small" {
            "library"
        } else {
            "compiler"
        }));
    }
    assert!(c
        .search_packs("", None, None, Some(&["missing"]), 1)
        .is_err());
    assert!(c
        .search_packs("needle", None, None, Some(&[]), 2)
        .unwrap()
        .is_empty());
    assert!(c.unmount_pack("small").is_some());
    assert_eq!(c.mounted_packs().count(), 1);
    assert!(c.pack("small").is_none());
    assert_eq!(count_open_nvidia_fds(), 0);
}

#[test]
fn pack_mount_is_atomic_and_confined() {
    let mut f = Fixture::new("invalid-pack");
    f.add("doc", "words");
    let spec = f.pack_spec("library");
    let mut c = PackCatalog::new();
    c.mount_pack(spec.clone()).unwrap();
    assert!(c.mount_pack(spec.clone()).is_err());
    for id in ["", "..", "x/y", "bad\0id"] {
        assert!(c
            .mount_pack(PackSpec {
                pack_id: id.into(),
                ..spec.clone()
            })
            .is_err());
    }
    let other = PackSpec {
        pack_id: "other".into(),
        ..spec.clone()
    };
    symlink(&f.dir, f.dir.join("linked")).unwrap();
    assert!(c
        .mount_pack(PackSpec {
            root: f.dir.join("linked"),
            ..other.clone()
        })
        .is_err());
    symlink("terms.anmb", f.dir.join("link")).unwrap();
    assert!(c
        .mount_pack(PackSpec {
            bm25_path: "link".into(),
            ..other.clone()
        })
        .is_err());
    assert!(std::process::Command::new("mkfifo")
        .arg(f.dir.join("pipe"))
        .status()
        .unwrap()
        .success());
    assert!(c
        .mount_pack(PackSpec {
            aliases: Some("pipe".into()),
            ..other.clone()
        })
        .is_err());
    assert!(c
        .mount_pack(PackSpec {
            sub_anchors: Some(("terms.anmb".into(), [0; 8])),
            ..other.clone()
        })
        .is_err());
    fs::write(f.dir.join("terms.anmb"), b"broken").unwrap();
    assert!(c.mount_pack(other).is_err());
    assert_eq!(c.mounted_packs().count(), 1);
}

#[test]
fn pack_card_routes_by_terms_and_compatible_centroid() {
    use std::{hint::black_box, time::Instant};
    let mut catalog = PackCatalog::new();
    let mut fixtures = Vec::new();
    let mut query = Vec::new();
    for i in 0..12 {
        let name = format!("shelf{i}");
        let mut f = Fixture::new(&name);
        let common = (0..63)
            .map(|n| format!("shared{n}"))
            .collect::<Vec<_>>()
            .join(" ");
        let id = f.add("doc", &format!("subject{i} {common}"));
        let sig: Vec<f32> = (0..2560)
            .map(|j| ((j + 1) as f32 * (i + 1) as f32).sin())
            .collect();
        let r = f.index.get_mut(&id).unwrap();
        r.jepa_source_tag = JepaSourceTag::WsigProjected512;
        r.projector_fp = DETERMINISTIC_PROJECTOR_FP;
        r.jepa_512 = project_wsig_to_jepa512(&sig);
        if i == 7 {
            query = sig;
        }
        catalog.mount_pack(f.pack_spec(&name)).unwrap();
        fixtures.push(f);
    }
    for (text, sig) in [("subject7", None), ("shared0", Some(query.as_slice()))] {
        let mut ns = Vec::new();
        for _ in 0..301 {
            let start = Instant::now();
            let routes = catalog
                .route_packs(black_box(text), black_box(sig), 2)
                .unwrap();
            ns.push(start.elapsed().as_nanos());
            assert_eq!(routes[0], "shelf7");
        }
        ns.sort_unstable();
        eprintln!(
            "12 cards, signature={} median={} ns p95={} ns",
            sig.is_some(),
            ns[150],
            ns[285]
        );
        if !cfg!(debug_assertions) {
            assert!(ns[150] < 100_000);
        }
    }
    assert!(catalog.route_packs("", Some(&[f32::NAN]), 2).is_err());
    assert_eq!(count_open_nvidia_fds(), 0);
}

#[test]
fn copied_pack_rebinds_hints_and_keeps_verified_sidecars() {
    let mut f = Fixture::new("portable-original");
    let id = f.add("page", "original body");
    let mut axis = [0.; JEPA_DIM];
    axis[0] = 1.;
    let mut spec = f.pack_spec("copy");
    let fp = [3; 8];
    SubAnchorSidecar::build(&f.index, fp, &[vec![axis]], true)
        .unwrap()
        .save_atomic_under_root(&f.policy, ROOT_WORKSPACE, "sub.anms")
        .unwrap();
    f.index
        .attach_realized_concept(id, &axis, 1, 0.9, 0.2)
        .unwrap();
    f.index
        .realized
        .save_atomic_under_root(&f.policy, ROOT_WORKSPACE, "aliases.anmr", &f.index)
        .unwrap();
    let dest = Fixture::new("portable-copy");
    for path in [
        "page",
        "pointers.anmp",
        "terms.anmb",
        "sub.anms",
        "aliases.anmr",
    ] {
        fs::copy(f.dir.join(path), dest.dir.join(path)).unwrap();
    }
    spec.root = dest.dir.clone();
    spec.sub_anchors = Some(("sub.anms".into(), fp));
    spec.aliases = Some("aliases.anmr".into());
    let mut c = PackCatalog::new();
    c.mount_pack(spec.clone()).unwrap();
    assert_eq!(
        c.pack("copy").unwrap().index().realized_aliases(id).len(),
        1
    );
    let qualified = PackPointerId {
        pack_id: "copy".into(),
        pointer_id: id,
    };
    assert_eq!(
        c.materialize_viewport(&qualified, "", None, Default::default())
            .unwrap()
            .center_text,
        "original body"
    );
    fs::write(dest.dir.join("page"), "modified body").unwrap();
    assert!(c
        .materialize_viewport(&qualified, "", None, Default::default())
        .is_err());
    c.unmount_pack("copy");
    assert!(c.mount_pack(spec).is_err());
}

#[test]
fn weak_isolated_pack_hit_does_not_win() -> Result<()> {
    let mut strong = Fixture::new("multiple");
    let mut weak = Fixture::new("isolated");
    strong.add("best", "anchor meadow willow");
    for i in 1..32 {
        strong.add(
            &i.to_string(),
            if i < 6 {
                "meadow willow"
            } else {
                "quartz granite"
            },
        );
    }
    weak.add("stray", "anchor granite quartz");
    for i in 1..32 {
        weak.add(&i.to_string(), "quartz granite");
    }
    let mut catalog = PackCatalog::new();
    catalog.mount_pack(strong.pack_spec("strong"))?;
    catalog.mount_pack(weak.pack_spec("incidental"))?;
    let (hits, present) =
        catalog.search_packs_with_void("anchor meadow willow", None, None, None, 32)?;
    assert_eq!(hits[0].id.pack_id, "strong");
    assert!(hits.iter().any(|h| h.id.pack_id == "incidental"));
    let (none, missing) = catalog.search_packs_with_void("unrepresented", None, None, None, 32)?;
    assert!(none.is_empty());
    assert!(present.void_score < missing.void_score);
    let boosted = catalog.search_packs_with_options(
        "anchor meadow willow",
        None,
        None,
        None,
        32,
        PackSearchOptions {
            pack_affinity_weight: 0.15,
        },
    )?;
    assert_eq!(boosted.len(), hits.len());
    assert!(boosted[0].z_score > hits[0].z_score);
    Ok(())
}

#[test]
fn heterogeneous_pack_size_recovers_unique_needle() -> Result<()> {
    let mut tiny = Fixture::new("tiny");
    let mut large = Fixture::new("volume");
    for (f, n, text) in [
        (&mut tiny, 14, "needle meadow"),
        (&mut large, 4515, "needle quartz"),
    ] {
        f.add("first", text);
        for i in 1..n {
            f.add(&i.to_string(), "quartz granite");
        }
    }
    let mut catalog = PackCatalog::new();
    catalog.mount_pack(tiny.pack_spec("tiny"))?;
    catalog.mount_pack(large.pack_spec("volume"))?;
    let query = "needle meadow";
    let raw = |name: &str| {
        catalog
            .pack(name)
            .unwrap()
            .index()
            .bm25_index()
            .scores(query, Default::default())
            .unwrap()
            .into_iter()
            .fold(0., f64::max)
    };
    assert!(raw("volume") > raw("tiny"));
    let hits =
        catalog.search_packs_with_mode(query, None, None, None, RetrievalMode::Bm25Only, 2)?;
    assert_eq!(hits[0].id.pack_id, "tiny");
    let corpus_idf = |df: f64| ((4529. - df + 0.5) / (df + 0.5)).ln_1p();
    assert!((hits[0].bm25_score - corpus_idf(2.) - corpus_idf(1.)).abs() < 1e-12);
    assert_eq!(
        catalog.search_packs(query, None, None, None, 1)?[0]
            .id
            .pack_id,
        "tiny"
    );
    assert_eq!(count_open_nvidia_fds(), 0);
    Ok(())
}

#[test]
fn single_pack_scores_and_void_match_index() -> Result<()> {
    let mut shelf = Fixture::new("direct");
    shelf.add("first", "willow");
    shelf.add("second", "stone");
    let mut catalog = PackCatalog::new();
    catalog.mount_pack(shelf.pack_spec("corpus"))?;
    let index = catalog.pack("corpus").unwrap().index();
    for mode in [
        RetrievalMode::Bm25Hybrid,
        RetrievalMode::KeyA2Hybrid,
        RetrievalMode::DenseOnly,
        RetrievalMode::Bm25Only,
    ] {
        let direct = index.search_saturated_traced_with_mode(
            "willow",
            None,
            None,
            Default::default(),
            mode,
            2,
        )?;
        let hits = catalog.search_packs_with_mode("willow", None, None, None, mode, 2)?;
        assert_eq!(hits.len(), direct.len());
        for (p, d) in hits.iter().zip(direct) {
            assert_eq!(p.id.pointer_id, d.hit.pointer_id);
            assert_eq!(p.z_score.to_bits(), f64::from(d.hit.hybrid_score).to_bits());
            assert_eq!(p.dense_score.to_bits(), d.hit.semantic_score.to_bits());
        }
    }
    let (_, direct) = index.search_with_void("willow", None, None, 0)?;
    let (empty, signal) = catalog.search_packs_with_void("willow", None, None, None, 0)?;
    assert!(empty.is_empty());
    assert!(signal.bm25_peak > 0.);
    assert_eq!(direct, signal);
    Ok(())
}

#[test]
fn routing_aligns_queries_in_either_direction() -> Result<()> {
    let mut shelf = Fixture::new("routing");
    shelf.add("ptr", "needle");
    let mut catalog = PackCatalog::new();
    // Quarter-turn in every two-dimensional coordinate plane.
    let dim = 256;
    let mut rotation = vec![0.; dim * dim];
    for i in (0..dim).step_by(2) {
        rotation[i * dim + i + 1] = -1.;
        rotation[(i + 1) * dim + i] = 1.;
    }
    let map = ProcrustesMap::new(dim, "source".into(), "target".into(), rotation)?;
    for (from, to, forward) in [("source", "target", true), ("target", "source", false)] {
        let mut samples = Vec::new();
        for i in 0..4 {
            let mut q = vec![0.; dim];
            q[i / 2] = if i % 2 == 0 { 1. } else { -1. };
            let aligned = if forward {
                map.map_forward(&q)?
            } else {
                map.map_inverse(&q)?
            };
            let name = i.to_string();
            catalog.mount_pack(shelf.pack_spec(&name))?;
            let c = if i % 2 == 0 {
                WpkCentroid::F16(aligned.into_iter().map(f32_to_f16).collect())
            } else {
                WpkCentroid::I8(WpkQuantI8::quantize(&aligned)?)
            };
            catalog.set_wpk_centroid(&name, to, c)?;
            samples.push((name, q));
        }
        for (name, q) in samples {
            assert!(catalog.route_wpk("unknown", &q, Some(&map), 1).is_err());
            assert_eq!(catalog.route_wpk(from, &q, Some(&map), 1)?, [name.as_str()]);
            assert_ne!(catalog.route_wpk(to, &q, None, 1)?, [name.as_str()]);
        }
        for i in 0..4 {
            catalog.unmount_pack(&i.to_string());
        }
    }
    Ok(())
}

#[test]
fn corpus_postings_survive_pack_swaps_and_distinguish_neighboring_records() -> Result<()> {
    let mut ledger = Fixture::new("ledger");
    let target = ledger.add("first", "inventory cabinet slip 12489 version v1.8.0");
    ledger.add("second", "inventory cabinet slip 78364 version v1.8.1");
    let mut shelf = Fixture::new("shelf");
    shelf.add("a", "cabinet");
    shelf.add("b", "other");
    let mut packs = PackCatalog::new();
    packs.mount_pack(ledger.pack_spec("ledger"))?;
    packs.mount_pack(shelf.pack_spec("shelf"))?;
    let present = "inventory cabinet slip 12489";
    let (hits, exists) = packs.search_packs_with_void(present, None, None, None, 2)?;
    assert_eq!(hits[0].id.pointer_id, target);
    let (_, cousin) =
        packs.search_packs_with_void("inventory cabinet slip 98462", None, None, None, 0)?;
    assert!(cousin.void_score > exists.void_score + 1.);
    let (_, missing) =
        packs.search_packs_with_void("intergalactic chlorophyll", None, None, None, 0)?;
    assert!(missing.void_score > exists.void_score);
    packs.unmount_pack("shelf");
    let q = "inventory slip 12489 v1.8.9";
    let (_, pack) = packs.search_packs_with_void(q, None, None, None, 0)?;
    let (_, direct) = ledger
        .index
        .search_with_void_under_root(&ledger.policy, q, None, None, 0)?;
    assert_eq!(pack, direct);
    let exact = "inventory slip 12489 v1.8.0";
    assert!(
        packs
            .search_packs_with_void(exact, None, None, None, 0)?
            .1
            .void_score
            < pack.void_score
    );
    Ok(())
}

#[test]
fn external_dense_scores_rescue_an_uncorroborated_incidental_match() -> Result<()> {
    let mut shelf = Fixture::new("external-dense");
    let mut ids = Vec::new();
    for i in 0..16 {
        let text = if i == 0 { "mercury" } else { "orchard" };
        ids.push(shelf.add(&i.to_string(), text));
    }
    let bank = shelf.index.bm25_index();
    let mut dense = vec![0.5; ids.len()];
    dense[15] = 0.51;
    let q = "mercury mercury mercury mercury shipment departure parcel missing";
    let opts = GateOptions::default();
    let hits = opts.rank_with_query(q, std::slice::from_ref(&bank), &ids, &dense, 2)?;
    assert_eq!(hits[0].hit.pointer_id, ids[15]);
    assert_eq!(hits[0].regime, RetrievalRegime::Blind);
    assert!(opts
        .rank_with_query(q, &[bank], &ids, &dense[1..], 2)
        .is_err());
    Ok(())
}

#[test]
fn text_sketch_cosine_survives_second_pack_without_wsig() -> Result<()> {
    let mut first = Fixture::new("sketch-first");
    let mut second = Fixture::new("sketch-second");
    let id = first.add("quantum", "quantum entanglement photons");
    second.add("other", "quartz granite");
    let mut catalog = PackCatalog::new();
    catalog.mount_pack(first.pack_spec("physics"))?;
    let score = |c: &PackCatalog| -> Result<f32> {
        let hits = c.search_packs("quantumz entanglem photonss", None, None, None, 2)?;
        Ok(hits
            .iter()
            .find(|h| h.id.pointer_id == id)
            .unwrap()
            .dense_score)
    };
    let before = score(&catalog)?;
    assert!(before > 0.);
    catalog.mount_pack(second.pack_spec("rocks"))?;
    assert_eq!(score(&catalog)?, before);
    Ok(())
}

#[test]
fn void_penalty_counts_each_verified_identifier_once() -> Result<()> {
    let mut f = Fixture::new("joint-coverage");
    f.add("a", "Alice quartz Q2-report v2-alpha 2024-summary SLIP-48219 deployment code limestone formation");
    for (query, penalty) in [
        ("Alice Q2-report v2-alpha 2024-summary", 0.),
        ("Show SLIP-48219", 0.),
        ("Find the deployment code", 0.),
        ("List Alice Q2-report", 0.),
        ("Explain limestone formation", 0.),
        ("Show SLIP-48219. Explain limestone formation", 0.),
        ("SLIP-99999", 2.),
        ("Report Alice Q2-paper v2-other 2024-detail", 1.5),
        ("Report Joseph Q2-paper v2-other 2024-detail", 2.),
        ("ammonite fossils pterodactyl", 0.),
    ] {
        let (_, score) = f
            .index
            .search_with_void_under_root(&f.policy, query, None, None, 1)?;
        let raw = EpistemicVoidSignal::from_scores(
            score.bm25_peak,
            score.dense_peak,
            score.z_bm25,
            score.z_dense,
            score.channels_disagree,
        )?;
        assert!(
            (raw.presence_score - score.presence_score - penalty).abs() < 1e-5,
            "{query}"
        );
    }
    Ok(())
}

#[test]
fn viewport_accepts_identical_file_replacement(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut f = Fixture::new("same-bytes");
    let id = f.add("a", "replacement has identical bytes");
    fs::write(f.dir.join("copy"), fs::read(f.dir.join("a"))?)?;
    fs::rename(f.dir.join("copy"), f.dir.join("a"))?;
    assert_eq!(
        f.view(id, "", Default::default())?.center_text,
        "replacement has identical bytes"
    );
    Ok(())
}

#[test]
fn mount_pack_via_parent_alias_and_dotdot() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut pack = Fixture::new("pack-target");
    let staging = Fixture::new("alias-root");
    let mut spec = pack.pack_spec("alias");
    let id = pack.add("a", "Orion telescope");
    pack.pack_spec("alias");
    symlink(pack.dir.parent().unwrap(), staging.dir.join("parent"))?;
    fs::create_dir(staging.dir.join("sub"))?;
    spec.root = staging
        .dir
        .join("sub/../parent")
        .join(pack.dir.file_name().unwrap());
    let mut catalog = PackCatalog::new();
    catalog.mount_pack(spec)?;
    let (hits, _) = catalog.search_packs_with_void("Orion", None, None, None, 1)?;
    assert_eq!(hits[0].id.pointer_id, id);
    Ok(())
}

#[test]
fn unseen_identifiers_separate_forty_synthetic_pairs() -> Result<()> {
    let mut f = Fixture::new("paired-identifiers");
    let domains = [
        "medical lot",
        "git revision",
        "CVE record",
        "flight",
        "firmware",
    ];
    let mut pairs = Vec::new();
    for (d, domain) in domains.iter().enumerate() {
        for i in 0..8 {
            let serial = 78132 + d * 823 + i * 31;
            let key = match d {
                0 => format!("MD-{serial}"),
                1 => format!("{:08x}", serial * 103),
                2 => format!("CVE-2021-{serial}"),
                3 => format!("KT{serial}"),
                _ => format!("v2.7.{serial}"),
            };
            let exact = format!("{domain} {key}");
            pairs.push((exact.clone(), format!("{domain} {key}9")));
            f.add(&serial.to_string(), &exact);
        }
    }
    let score = |query| {
        f.index
            .search_with_void_under_root(&f.policy, query, None, None, 1)
            .map(|(_, s)| s.void_score)
    };
    let positives: Vec<_> = pairs.iter().map(|(q, _)| score(q)).collect::<Result<_>>()?;
    let negatives: Vec<_> = pairs.iter().map(|(_, q)| score(q)).collect::<Result<_>>()?;
    assert!(negatives.iter().all(|n| positives.iter().all(|p| n > p)));
    Ok(())
}

#[test]
fn policy_similarity_mmr_and_optical_capabilities() {
    let mut f = Fixture::new("policy");
    let texts = [
        "service hull plating mission status registry inspection officer bronze",
        "service hull plating mission status registry inspection officer copper",
        "service hull inspection radar",
        "pear tree orchard",
    ];
    let ids: Vec<_> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| f.add(&i.to_string(), t))
        .collect();
    for id in &ids {
        let rec = f.index.get_mut(id).unwrap();
        rec.jepa_source_tag = JepaSourceTag::WsigProjected512;
        rec.jepa_512[0] = f32_to_f16(1.);
        rec.jepa_512[1..].fill(0);
    }
    let rows: Vec<_> = ids
        .iter()
        .zip(texts)
        .zip([1., 0.9, 0.7, 0.69])
        .map(|((id, t), score)| MountCandidate::new(f.index.get(id).unwrap(), score, t))
        .collect();
    let mut cfg = MountPolicyConfig {
        mmr_lambda: 0.1,
        near_dup_jaccard_threshold: 0.9,
        ..Default::default()
    };
    for (focus, action) in [
        (None, MountAction::Offstage),
        (
            Some(OpticalFocus::NopeDimmer(1.)),
            MountAction::DemotedNopeDimmer,
        ),
        (
            Some(OpticalFocus::RopeBokeh(512)),
            MountAction::DemotedBokeh,
        ),
    ] {
        let p = plan_mounts(&rows, cfg, focus, 4).unwrap();
        assert_eq!(p.decisions[1].action, action);
        assert!(p.decisions[1].lexical_jaccard < cfg.near_dup_jaccard_threshold);
        assert_eq!(p.decisions[1].vector_cos, Some(1.));
        assert_eq!(p.decisions[2].action, MountAction::MountedSharp);
    }
    cfg.near_dup_action = NearDupAction::SwapMmr;
    let p = plan_mounts(&rows, cfg, None, 2).unwrap();
    assert_eq!(p.decisions[1].action, MountAction::SwappedForDiversity);
    assert_eq!(p.decisions[3].action, MountAction::MountedSharp);
    cfg.near_dup_action = NearDupAction::OpticalDiff;
    let p = plan_mounts(&rows, cfg, None, 2).unwrap();
    assert_eq!(p.decisions[1].action, MountAction::MountedOpticalDiff);
    assert_eq!(p.decisions[0].optical_focus, None);
    let axes = [[f32_to_f16(1.),0],[0,f32_to_f16(1.)]];
    let projected = (0..2).map(|i| MountCandidate::new(f.index.get(&ids[i]).unwrap(),1.,texts[i])
        .with_wpk("chart",&axes[i]).unwrap()).collect::<Vec<_>>();
    let p = plan_mounts(&projected,cfg,None,2).unwrap();
    assert_eq!(p.decisions[1].vector_cos,Some(0.));
    assert_eq!(p.decisions[1].action,MountAction::MountedSharp);
    let mut times = Vec::new();
    for _ in 0..201 {
        let now = std::time::Instant::now();
        std::hint::black_box(plan_mounts(&rows, cfg, None, 2).unwrap());
        times.push(now.elapsed().as_nanos());
    }
    times.sort_unstable();
    println!("Prepared scheduler median {} ns", times[100]);
    if !cfg!(debug_assertions) {
        assert!(times[100] < 50_000);
    }
}
