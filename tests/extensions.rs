// SPDX-License-Identifier: MIT
use anamnesis_v2::*;
use std::{fs, os::unix::fs::symlink, path::PathBuf, process::Command};

fn axis(i: usize) -> [f32; JEPA_DIM] {
    let mut v = [0.; JEPA_DIM];
    v[i] = 1.;
    v
}
fn dataset() -> (PointerIndex, [PointerId; 3]) {
    let mut idx = PointerIndex::new();
    let ids = std::array::from_fn(|i| {
        let digest = sha256_bytes(&[i as u8]);
        let source = SourceRef::LocalFile {
            root_id: "root".into(),
            rel_path: i.to_string(),
            byte_start: 0,
            byte_end: 1,
            whole_file: false,
            expected_sha256: digest,
        };
        let birth_role = BirthRole::External;
        let pointer_id = PointerId::derive(&source, birth_role);
        idx.insert(PointerRecord {
            source,
            birth_role,
            pointer_id,
            source_sha256: digest,
            stat_hint: None,
            created_at_ns: 0,
            created_step: 0,
            last_access_step: 0,
            access_count: 0,
            peak_gaze_mass: 0.,
            jepa_source_tag: JepaSourceTag::WsigProjected512,
            projector_fp: [0; 8],
            jepa_512: axis(i).map(f32_to_f16),
            key_a2: vec![],
            state: PointerState::ColdDormant,
        })
        .unwrap()
    });
    (idx, ids)
}
fn rev(t: u64, prev: Option<PointerId>) -> Revision {
    Revision {
        lineage_id: "doc".into(),
        supersedes: prev,
        captured_at_ns: t,
    }
}
#[test]
fn lineage_cycles_and_inactive_links() {
    let (mut idx, [a, b, c]) = dataset();
    let original = idx.to_bytes().unwrap();
    let l = &mut idx.lineage;
    assert!(matches!(
        l.append(a, rev(1, Some(a))),
        Err(Error::InvalidArg(_))
    ));
    l.append(a, rev(1, None)).unwrap();
    l.append(b, rev(2, Some(a))).unwrap();
    l.append(c, rev(3, Some(b))).unwrap();
    assert!(matches!(
        l.append(a, rev(4, Some(c))),
        Err(Error::InvalidArg(_))
    ));
    assert_eq!(
        l.revisions().map(|(id, _)| id).collect::<Vec<_>>(),
        [a, b, c]
    );
    assert_eq!(original, idx.to_bytes().unwrap());
    let hits = [a, c, b, a];
    let plan = idx.lineage.resolve(&idx, &hits, true);
    assert_eq!(plan.sharp, [c]);
    assert_eq!(plan.bokeh, [b, a]);
    let limited = idx.lineage.resolve_with_capacity(&idx, &hits, true, 2);
    assert_eq!(limited.sharp, [c]);
    assert_eq!(limited.bokeh, [b]);
    assert_eq!(limited.offstage_superseded, [a]);
    let plan = idx.lineage.resolve(&idx, &hits, false);
    assert_eq!(plan.sharp, [c]);
    assert_eq!(plan.offstage_superseded, [b, a]);
    assert!(plan.bokeh.is_empty());
    idx.get_mut(&b).unwrap().state = PointerState::Stale {
        old_sha256: [0; 32],
        observed_sha256: [1; 32],
    };
    assert_eq!(idx.lineage.resolve(&idx, &[b], true).sharp, [c]);
    idx.get_mut(&c).unwrap().state = PointerState::Tombstoned;
    assert_eq!(idx.lineage.resolve(&idx, &hits, true).sharp, [a]);
}
#[test]
fn regimes_pool_ties_and_validation() {
    use RetrievalRegime::*;
    let ids = [
        PointerId([4; 16]),
        PointerId([2; 16]),
        PointerId([3; 16]),
        PointerId([1; 16]),
    ];
    let cfg = SaturationGateConfig {
        sat_pool_k: 3,
        ..Default::default()
    };
    let run = |bm: &[f64]| cfg.rank(&ids, bm, &[0., 0., 1., 100.], 4).unwrap();
    let blind = run(&[0.; 4]);
    assert_eq!(blind[0].regime, Blind);
    assert_eq!(blind[0].hit.hybrid_score, (1. - cfg.blind_w_bm25) as f32);
    assert_eq!(run(&[7.99, 1., 1., 0.])[0].regime, Blind);
    let sat = run(&[10., 9., 8., 7.9]);
    assert_eq!(sat[0].regime, Saturated);
    assert_eq!(sat[0].hit.pointer_id, ids[2]);
    assert_eq!(sat.len(), 3);
    let sharp = run(&[8., 7., 6., 0.]);
    assert_eq!(sharp[0].regime, Sharp);
    assert_eq!(sharp[0].hit.pointer_id, ids[0]);
    let flat = SaturationGateConfig::default()
        .rank(&ids, &[9., 9., 9., 0.], &[1.; 4], 4)
        .unwrap();
    assert_eq!(flat.len(), 3);
    assert_eq!(flat[0].hit.pointer_id, ids[1]);
    assert!(cfg.rank(&[], &[], &[], 1).unwrap().is_empty());
    assert!(cfg.rank(&ids, &[], &[], 0).is_err());
    for x in [f64::NAN, f64::INFINITY, -1.] {
        assert!(cfg.rank(&ids, &[x; 4], &[0.; 4], 4).is_err());
        assert!(SaturationGateConfig { tau_low: x, ..cfg }
            .validate()
            .is_err());
        assert!(SaturationGateConfig {
            sat_w_bm25: x,
            ..cfg
        }
        .validate()
        .is_err());
    }
    assert!(cfg.rank(&ids, &[0.; 4], &[f32::NAN; 4], 1).is_err());
    assert!(SaturationGateConfig {
        tau_sat: 1.1,
        ..cfg
    }
    .validate()
    .is_err());
    assert!(SaturationGateConfig {
        sat_pool_k: 0,
        ..cfg
    }
    .validate()
    .is_err());
}
#[test]
fn alias_retention() {
    let (mut idx, [a, _, _]) = dataset();
    for i in 0..4 {
        assert!(idx
            .attach_realized_concept(a, &axis(i), i as u64, 0.7, 1.)
            .unwrap());
    }
    let mut close = axis(3);
    close[4] = 0.1;
    assert!(!idx.attach_realized_concept(a, &close, 3, 0.6, 1.).unwrap());
    assert!(idx.attach_realized_concept(a, &close, 4, 0.8, 1.).unwrap());
    assert!(!idx
        .attach_realized_concept(a, &axis(5), 12, 0.5, 1.)
        .unwrap());
    assert!(idx
        .attach_realized_concept(a, &axis(5), 8, 0.7, 1.)
        .unwrap());
    assert_eq!(
        idx.realized_aliases(a)
            .iter()
            .map(|a| a.captured_at_ns)
            .collect::<Vec<_>>(),
        [4, 8, 2, 1]
    );
    for x in [0., f32::NAN, f32::INFINITY] {
        assert!(idx
            .attach_realized_concept(a, &[x; 512], 0, 0.8, 1.)
            .is_err());
    }
    assert!(idx
        .attach_realized_concept(a, &axis(1), 1, 1.1, 1.)
        .is_err());
    assert!(idx
        .attach_realized_concept(a, &axis(1), 1, 0.4, -1.)
        .is_err());
}
#[test]
fn conceptual_rescue_and_preserved_ingest() {
    let (mut idx, ids) = dataset();
    let raw = [1., -2., 3.];
    let sig = project_wsig_to_jepa512(&raw);
    let gate = |index: &PointerIndex| {
        index
            .search_saturated("", Some(&raw), None, Default::default(), 3)
            .unwrap()
    };
    let initial = gate(&idx);
    let a = initial[2].hit.pointer_id;
    let before = idx.to_bytes().unwrap();
    idx.attach_realized_concept(a, &raw, 12, 0.9, 0.1).unwrap();
    assert_eq!(before, idx.to_bytes().unwrap());
    assert_eq!(idx.iter_realized_pointers().collect::<Vec<_>>(), [a]);
    let hits = gate(&idx);
    assert_eq!(hits[0].hit.pointer_id, a);
    assert!(hits[0].matched_realized_alias);
    let r = idx
        .search_rrf_detailed("", Some(&raw), None, Default::default(), 3)
        .unwrap();
    assert_eq!(r[0].hit.pointer_id, a);
    assert!(r[0].matched_realized_alias);
    let h = idx.search_hybrid(
        Some((&sig, JepaSourceTag::WsigProjected512, [0; 8])),
        &[0; 512],
        &[],
        1.,
        0.,
        1,
    );
    assert_eq!(h[0].pointer_id, a);
    let merged = idx
        .search_saturated_decomposed(
            &[("", Some(&raw)), ("", Some(&raw))],
            None,
            Default::default(),
            6,
        )
        .unwrap();
    assert_eq!(merged.len(), ids.len());
    assert!(merged[0].matched_realized_alias);
    assert!(idx
        .search_saturated("", Some(&[f32::NAN]), None, Default::default(), 1)
        .is_err());
}
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn dense_roundtrip_binding_corruption_and_special_files() {
    let (mut idx, [a, b, c]) = dataset();
    let tmp = Temp(std::env::temp_dir().join(format!("dense-sidecars-{}", std::process::id())));
    fs::create_dir(&tmp.0).unwrap();
    let mut p = RootPolicy::new();
    p.register_root("r", &tmp.0).unwrap();
    let rows = vec![
        vec![axis(0), axis(1), axis(2), axis(3)],
        vec![axis(4)],
        vec![axis(5)],
    ];
    let bank = SubAnchorSidecar::build(&idx, [0; 8], &rows, false).unwrap();
    assert_eq!(bank.scores(&axis(3)).unwrap(), [1., 0., 0.]);
    assert!(SubAnchorSidecar::build(&idx, [0; 8], &vec![vec![axis(0); 5]; 3], false).is_err());
    assert!(SubAnchorSidecar::build(&idx, [0; 8], &vec![vec![[0.; 512]]; 3], false).is_err());
    idx.attach_realized_concept(a, &axis(7), 42, 0.9, 1.)
        .unwrap();
    let save = |name: &str| {
        if name == "s" {
            bank.save_atomic_under_root(&p, "r", name)
        } else {
            idx.realized.save_atomic_under_root(&p, "r", name, &idx)
        }
    };
    let load = |name: &str| {
        if name == "s" {
            SubAnchorSidecar::load_verified_under_root(&p, "r", name, &idx, [0; 8], false)
                .map(|_| ())
        } else {
            RealizedConceptSidecar::load_verified_under_root(&p, "r", name, &idx).map(|_| ())
        }
    };
    for (name, magic) in [("s", b"ANMS0001"), ("r", b"ANMR0001")] {
        let path = tmp.0.join(name);
        save(name).unwrap();
        let good = fs::read(&path).unwrap();
        assert_eq!(&good[..8], magic);
        p.set_fail_next_atomic_write(true);
        assert!(save(name).is_err());
        assert_eq!(good, fs::read(&path).unwrap());
        for n in [0, 8, 40, good.len() - 1] {
            fs::write(&path, &good[..n]).unwrap();
            assert!(load(name).is_err());
        }
        for i in [0, 44, good.len() - 36, good.len() - 1] {
            let mut bad = good.clone();
            bad[i] ^= 1;
            fs::write(&path, bad).unwrap();
            assert!(load(name).is_err());
        }
        // Recompute both checksums to exercise semantic validation too.
        let mut forged = good[..good.len() - 36].to_vec();
        if name == "s" {
            // Fixed ANMS header (60), three counts, then the second FP16 element.
            forged[65..67].copy_from_slice(&0x7e00u16.to_le_bytes());
        } else {
            forged[60] = 5;
        }
        forged.extend(crc32_ieee(&forged).to_le_bytes());
        forged.extend(sha256_bytes(&forged));
        fs::write(&path, forged).unwrap();
        assert!(load(name).is_err());
        fs::remove_file(&path).unwrap();
        fs::write(tmp.0.join("real"), &good).unwrap();
        symlink("real", &path).unwrap();
        assert!(load(name).is_err());
        assert!(save(name).is_err());
        fs::remove_file(&path).unwrap();
        assert!(Command::new("mkfifo")
            .arg(&path)
            .status()
            .unwrap()
            .success());
        assert!(load(name).is_err());
        assert!(save(name).is_err());
        fs::remove_file(&path).unwrap();
        save(name).unwrap();
    }
    let loaded = RealizedConceptSidecar::load_verified_under_root(&p, "r", "r", &idx).unwrap();
    let mut restored = PointerIndex::from_bytes(&idx.to_bytes().unwrap()).unwrap();
    restored.realized = loaded;
    assert_eq!(restored.realized_aliases(a), idx.realized_aliases(a));
    let read = |i: &PointerIndex, fp, debias| {
        SubAnchorSidecar::load_verified_under_root(&p, "r", "s", i, fp, debias).unwrap()
    };
    assert!(read(&idx, [1; 8], false).is_none());
    assert!(read(&idx, [0; 8], true).unwrap().scores(&axis(3)).unwrap()[0] > 0.5);
    idx.set_sub_anchors(read(&idx, [0; 8], false));
    let search = |idx: &PointerIndex, fp| {
        idx.search_hybrid(
            Some((
                &axis(3).map(f32_to_f16),
                JepaSourceTag::WsigProjected512,
                fp,
            )),
            &[0; 512],
            &[],
            1.,
            0.,
            3,
        )
    };
    assert_eq!(search(&idx, [0; 8])[0].pointer_id, a);
    assert!(!search(&idx, [1; 8])[0].dense_space_matched);
    idx.get_mut(&c).unwrap().state = PointerState::Tombstoned;
    assert!(read(&idx, [0; 8], false).is_none());
    assert!(RealizedConceptSidecar::load_verified_under_root(&p, "r", "r", &idx).is_err());
    assert!(search(&idx, [0; 8]).iter().all(|h| h.semantic_score == 0.));
    assert!(idx.get(&b).is_some());
}

#[test]
fn two_sided_trace_and_opt_in_slots_are_scale_free() {
    let ids: Vec<_> = (0..12).map(|i| PointerId([i; 16])).collect();
    let mut bm = vec![10.; 12];
    bm[0] = 11.;
    let mut dense = vec![1.; 12];
    dense[8] = 20.;
    dense[4] = 4.;
    let cfg = SaturationGateConfig::default();
    let rank = |b: &[f64], d: &[f32], on| cfg.with_top2_diversity(on).rank(&ids, b, d, 12).unwrap();
    let original = rank(&bm, &dense, false);
    assert!(original[0].trace.channels_disagree && original[0].trace.dense_sharp);
    assert!(!original[0].trace.top2_diversified);
    let pair = rank(&bm, &dense, true);
    let winners: Vec<_> = pair[..2].iter().map(|h| h.hit.pointer_id).collect();
    assert!(winners.contains(&ids[0]) && winners.contains(&ids[8]));
    let scaled = rank(
        &bm.iter().map(|v| v * 4.).collect::<Vec<_>>(),
        &dense.iter().map(|v| v * 0.5).collect::<Vec<_>>(),
        true,
    );
    assert_eq!(pair[0].trace.z_bm25, scaled[0].trace.z_bm25);
    assert_eq!(pair[0].trace.z_jepa, scaled[0].trace.z_jepa);
    // A compromise leads continuous fusion when the lexical leaders tie.
    bm.fill(10.);
    bm[0] = 10.1;
    bm[4] = 10.1;
    dense[4] = 19.;
    dense[0] = 1.;
    let weak = rank(&bm, &dense, true);
    assert!(!weak[0].trace.dense_sharp && !weak[0].trace.top2_diversified);
    for flat in [0., -1., f32::MAX] {
        let row = rank(&bm, &[flat; 12], true);
        assert_eq!(row[0].trace.z_jepa, 0.);
        assert!(!row[0].trace.dense_sharp && !row[0].trace.top2_diversified);
    }
    assert!(cfg.rank(&ids, &bm, &[f32::INFINITY; 12], 1).is_err());
    assert!(cfg.rank(&ids, &[f64::NEG_INFINITY; 12], &dense, 1).is_err());
}

#[test]
fn opt_in_promotes_lexical_leader_from_outside_two_slots() {
    let ids: Vec<_> = (0..32).map(|i| PointerId([i; 16])).collect();
    let mut bm = vec![9.; 32];
    bm[31] = 9.001;
    bm[30] = 9.00099;
    let mut dense = vec![0.01; 32];
    dense[1] = 1.;
    dense[30] = 0.65;
    let cfg = SaturationGateConfig::default();
    let base = cfg.rank(&ids, &bm, &dense, 2).unwrap();
    assert!(!base.iter().any(|h| h.hit.pointer_id == ids[31]));
    let cfg = cfg.with_top2_diversity(true);
    let pair = cfg.rank(&ids, &bm, &dense, 2).unwrap();
    assert!(pair[0].trace.top2_diversified);
    assert_eq!(
        [pair[0].hit.pointer_id, pair[1].hit.pointer_id],
        [ids[1], ids[31]]
    );
    assert_eq!(
        cfg.rank(&ids, &bm, &dense, 1).unwrap()[0].hit.pointer_id,
        ids[1]
    );
}
