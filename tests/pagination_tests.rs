// SPDX-License-Identifier: MIT
//! Pagination primitives (`v1.1.0`) unit & live CPU integration tests (`ngl=0`, `0` NVIDIA FDs).

use anamnesis_v2::{
    count_open_nvidia_fds, extract_key_a2, sha256_bytes, text_to_jepa512_sketch, AnamnesisV2Engine,
    ArtifactLifecycle, BirthRole, ChunkPosition, EngineConfig, Error, JepaSourceTag, MountMode,
    PaginateDecision, PaginatePolicy, PaginateStepKind, Paginator, PointerId, PointerIndex,
    PointerRecord, PointerState, SourceRef, StopReason, TierPolicy, WakeupTier,
    DETERMINISTIC_PROJECTOR_FP, ROOT_EPHEMERAL, ROOT_REPO, ROOT_STATE_DB, ROOT_WORKSPACE,
};
use fovea_kv::{Config as FoveaConfig, GenConfig};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "anamnesis_v2_pag_{name}_{}",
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
    if let Ok(p) = std::env::var("ANAMNESIS_TEST_MODEL_06B") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .unwrap()
        .join("models/gguf/Qwen3-0.6B-Q8_0.gguf")
}

fn model_4b() -> PathBuf {
    if let Ok(p) = std::env::var("ANAMNESIS_TEST_MODEL_4B") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .unwrap()
        .join("models/gguf/Qwen3-4B-Instruct-2507-Q6_K.gguf")
}

fn make_record(source: SourceRef, text: &str, state: PointerState) -> PointerRecord {
    let sha = source.expected_sha256();
    let pid = PointerId::derive(&source, BirthRole::External);
    PointerRecord {
        pointer_id: pid,
        source,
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
        jepa_512: text_to_jepa512_sketch(text),
        key_a2: extract_key_a2(text),
        state,
    }
}

#[test]
fn unit_chunk_position_and_adjacent_chunk_all_variants_and_boundaries() {
    let mut idx = PointerIndex::new();

    // 1. Single-chunk LocalFile
    let single_src = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "solo.txt".to_string(),
        byte_start: 0,
        byte_end: 42,
        expected_sha256: sha256_bytes(b"solo"),
    };
    let single_id = idx
        .insert(make_record(single_src, "solo document", PointerState::ColdDormant))
        .unwrap();
    let single_hex = single_id.to_hex();
    assert_eq!(
        idx.chunk_position(&single_hex),
        Some(ChunkPosition {
            chunk_index: 0,
            total_chunks: 1,
            has_prev: false,
            has_next: false,
        })
    );
    assert_eq!(idx.chunk_position(&single_hex).unwrap().display_one_based(), (1, 1));
    assert_eq!(idx.adjacent_chunk(&single_hex, 1), None);
    assert_eq!(idx.adjacent_chunk(&single_hex, -1), None);
    assert_eq!(idx.adjacent_chunk(&single_hex, 0), None);

    // 2. Multi-chunk LocalFile ingested OUT OF ORDER + one tombstoned + one stale chunk
    let c2 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 200,
        byte_end: 300,
        expected_sha256: sha256_bytes(b"chunk2"),
    };
    let c0 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 0,
        byte_end: 100,
        expected_sha256: sha256_bytes(b"chunk0"),
    };
    let c1 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 100,
        byte_end: 200,
        expected_sha256: sha256_bytes(b"chunk1"),
    };
    let c_tomb = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 300,
        byte_end: 400,
        expected_sha256: sha256_bytes(b"tomb"),
    };
    let c_stale = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 400,
        byte_end: 500,
        expected_sha256: sha256_bytes(b"stale"),
    };
    let id2 = idx.insert(make_record(c2, "c2", PointerState::ColdDormant)).unwrap();
    let id0 = idx.insert(make_record(c0, "c0", PointerState::ColdDormant)).unwrap();
    let id1 = idx.insert(make_record(c1, "c1", PointerState::ColdDormant)).unwrap();
    let id_tomb = idx.insert(make_record(c_tomb, "ct", PointerState::Tombstoned)).unwrap();
    let id_stale = idx
        .insert(make_record(
            c_stale,
            "cs",
            PointerState::Stale {
                old_sha256: [1u8; 32],
                observed_sha256: [2u8; 32],
            },
        ))
        .unwrap();

    assert_eq!(
        idx.chunk_position(&id0.to_hex()),
        Some(ChunkPosition {
            chunk_index: 0,
            total_chunks: 3,
            has_prev: false,
            has_next: true,
        })
    );
    assert_eq!(
        idx.chunk_position(&id1.to_hex()),
        Some(ChunkPosition {
            chunk_index: 1,
            total_chunks: 3,
            has_prev: true,
            has_next: true,
        })
    );
    assert_eq!(
        idx.chunk_position(&id2.to_hex()),
        Some(ChunkPosition {
            chunk_index: 2,
            total_chunks: 3,
            has_prev: true,
            has_next: false,
        })
    );
    assert_eq!(idx.chunk_position(&id1.to_hex()).unwrap().display_one_based(), (2, 3));
    assert_eq!(idx.adjacent_chunk(&id0.to_hex(), 1), Some(id1.to_hex()));
    assert_eq!(idx.adjacent_chunk(&id0.to_hex(), 2), Some(id2.to_hex()));
    assert_eq!(idx.adjacent_chunk(&id0.to_hex(), -1), None);
    assert_eq!(idx.adjacent_chunk(&id0.to_hex(), isize::MIN), None);
    assert_eq!(idx.adjacent_chunk(&id2.to_hex(), 1), None);
    assert_eq!(idx.adjacent_chunk(&id2.to_hex(), isize::MAX), None);
    assert_eq!(idx.adjacent_chunk(&id2.to_hex(), -1), Some(id1.to_hex()));
    assert_eq!(idx.chunk_position(&id_tomb.to_hex()), None);
    assert_eq!(idx.chunk_position(&id_stale.to_hex()), None);
    assert_eq!(idx.adjacent_chunk(&id_tomb.to_hex(), 1), None);
    assert_eq!(idx.chunk_position("deadbeef"), None);
    assert_eq!(idx.adjacent_chunk("deadbeef", 1), None);

    // 3. GitBlob chain & StateDbTurn chain & EphemeralArtifact isolation
    let g1 = SourceRef::GitBlob {
        root_id: ROOT_REPO.to_string(),
        git_sha: "abcdef1234567".to_string(),
        rel_path: "src/lib.rs".to_string(),
        byte_start: 50,
        byte_end: 100,
        expected_sha256: sha256_bytes(b"g1"),
    };
    let g0 = SourceRef::GitBlob {
        root_id: ROOT_REPO.to_string(),
        git_sha: "abcdef1234567".to_string(),
        rel_path: "src/lib.rs".to_string(),
        byte_start: 0,
        byte_end: 50,
        expected_sha256: sha256_bytes(b"g0"),
    };
    let gid1 = idx.insert(make_record(g1, "g1", PointerState::ColdDormant)).unwrap();
    let gid0 = idx.insert(make_record(g0, "g0", PointerState::ColdDormant)).unwrap();
    assert_eq!(idx.adjacent_chunk(&gid0.to_hex(), 1), Some(gid1.to_hex()));
    assert_eq!(idx.adjacent_chunk(&gid1.to_hex(), -1), Some(gid0.to_hex()));

    let t2 = SourceRef::StateDbTurn {
        root_id: ROOT_STATE_DB.to_string(),
        db_rel_path: "state.db".to_string(),
        turn_id: 20,
        lead_in_k: 2,
        expected_sha256: sha256_bytes(b"t20"),
    };
    let t1 = SourceRef::StateDbTurn {
        root_id: ROOT_STATE_DB.to_string(),
        db_rel_path: "state.db".to_string(),
        turn_id: 10,
        lead_in_k: 2,
        expected_sha256: sha256_bytes(b"t10"),
    };
    let tid2 = idx.insert(make_record(t2, "t20", PointerState::ColdDormant)).unwrap();
    let tid1 = idx.insert(make_record(t1, "t10", PointerState::ColdDormant)).unwrap();
    assert_eq!(idx.adjacent_chunk(&tid1.to_hex(), 1), Some(tid2.to_hex()));

    let eph = SourceRef::EphemeralArtifact {
        root_id: ROOT_EPHEMERAL.to_string(),
        rel_path: "cap.txt".to_string(),
        origin_uri: Some("https://example.invalid/a".into()),
        captured_at_ns: 123,
        lifecycle: ArtifactLifecycle::Ephemeral,
        expected_sha256: sha256_bytes(b"eph"),
    };
    let eid = idx.insert(make_record(eph, "eph", PointerState::ColdDormant)).unwrap();
    assert_eq!(
        idx.chunk_position(&eid.to_hex()),
        Some(ChunkPosition {
            chunk_index: 0,
            total_chunks: 1,
            has_prev: false,
            has_next: false,
        })
    );
}

#[test]
fn unit_search_paged_exact_counts_zero_duplicates_and_bounds() {
    let mut idx = PointerIndex::new();
    let q_text = text_to_jepa512_sketch("cobalt turbine calibration");
    let q_key = extract_key_a2("cobalt turbine calibration");

    // Empty index
    let empty = idx.search_paged(None, &q_text, &q_key, false, 1, 4).unwrap();
    assert_eq!(empty.total_hits, 0);
    assert_eq!(empty.total_pages, 0);
    assert!(!empty.has_more);
    assert!(empty.hits.is_empty());

    // Invalid args
    assert!(matches!(
        idx.search_paged(None, &q_text, &q_key, false, 0, 4),
        Err(Error::InvalidArg(_))
    ));
    assert!(matches!(
        idx.search_paged(None, &q_text, &q_key, false, 1, 0),
        Err(Error::InvalidArg(_))
    ));
    assert!(matches!(
        idx.search_paged(None, &q_text, &q_key, false, 1, 65),
        Err(Error::InvalidArg(_))
    ));

    // Insert 11 live records + 1 tombstoned
    for i in 0..11usize {
        let body = format!("cobalt turbine record number {i} calibration value {}", i * 17);
        let src = SourceRef::LocalFile {
            root_id: ROOT_WORKSPACE.to_string(),
            rel_path: format!("doc_{i:02}.txt"),
            byte_start: 0,
            byte_end: body.len() as u64,
            expected_sha256: sha256_bytes(body.as_bytes()),
        };
        idx.insert(make_record(src, &body, PointerState::ColdDormant))
            .unwrap();
    }
    let tomb_src = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "tomb.txt".to_string(),
        byte_start: 0,
        byte_end: 4,
        expected_sha256: sha256_bytes(b"tomb"),
    };
    idx.insert(make_record(tomb_src, "cobalt turbine tomb", PointerState::Tombstoned))
        .unwrap();

    let full = idx.search_hybrid(None, &q_text, &q_key, 0.35, 0.65, 100);
    assert_eq!(full.len(), 11);

    let p1 = idx.search_paged(None, &q_text, &q_key, false, 1, 4).unwrap();
    let p2 = idx.search_paged(None, &q_text, &q_key, false, 2, 4).unwrap();
    let p3 = idx.search_paged(None, &q_text, &q_key, false, 3, 4).unwrap();
    let p4 = idx.search_paged(None, &q_text, &q_key, false, 4, 4).unwrap();
    let p_huge = idx
        .search_paged(None, &q_text, &q_key, false, usize::MAX, 4)
        .unwrap();

    assert_eq!((p1.hits.len(), p1.total_hits, p1.total_pages, p1.has_more), (4, 11, 3, true));
    assert_eq!((p2.hits.len(), p2.total_hits, p2.total_pages, p2.has_more), (4, 11, 3, true));
    assert_eq!((p3.hits.len(), p3.total_hits, p3.total_pages, p3.has_more), (3, 11, 3, false));
    assert!(p4.hits.is_empty() && !p4.has_more && p4.total_hits == 11);
    assert!(p_huge.hits.is_empty() && !p_huge.has_more);

    let mut seen = HashSet::new();
    let mut combined = Vec::new();
    for h in p1.hits.iter().chain(&p2.hits).chain(&p3.hits) {
        assert!(seen.insert(h.pointer_id), "duplicate pointer across pages");
        combined.push(h.pointer_id);
    }
    let expected: Vec<PointerId> = full.iter().map(|h| h.pointer_id).collect();
    assert_eq!(combined, expected);
}

#[test]
fn unit_paginator_circuit_breakers_adversarial_loop_and_nan_safety() {
    let mut idx = PointerIndex::new();
    let mut chain_ids = Vec::new();
    for i in 0..20u64 {
        let body = format!("chunk {i} payload");
        let src = SourceRef::LocalFile {
            root_id: ROOT_WORKSPACE.to_string(),
            rel_path: "long_manual.txt".to_string(),
            byte_start: i * 100,
            byte_end: (i + 1) * 100,
            expected_sha256: sha256_bytes(body.as_bytes()),
        };
        let pid = idx
            .insert(make_record(src, &body, PointerState::ColdDormant))
            .unwrap();
        chain_ids.push(pid.to_hex());
    }

    // 1. Policy validation rejects NaN / out-of-range / excessive max_hops
    assert!(PaginatePolicy::Auto {
        max_hops: 4,
        cold_gaze_threshold: f32::NAN,
        prefer_adjacent_on_seam: true,
    }
    .validate()
    .is_err());
    assert!(PaginatePolicy::Auto {
        max_hops: 4,
        cold_gaze_threshold: -0.1,
        prefer_adjacent_on_seam: true,
    }
    .validate()
    .is_err());
    assert!(PaginatePolicy::Auto {
        max_hops: 4,
        cold_gaze_threshold: 1.5,
        prefer_adjacent_on_seam: true,
    }
    .validate()
    .is_err());
    assert!(PaginatePolicy::Auto {
        max_hops: 100,
        cold_gaze_threshold: 0.1,
        prefer_adjacent_on_seam: true,
    }
    .validate()
    .is_err());

    // 2. PaginatePolicy::Off always stops with Disabled
    let mut off_pag = Paginator::new(PaginatePolicy::Off, chain_ids.clone());
    assert_eq!(
        off_pag.step(&idx, &chain_ids[0], 0.0, true),
        PaginateDecision::Stop(StopReason::Disabled)
    );
    assert_eq!(off_pag.hops_used(), 0);

    // 3. Adversarial 100-iteration low-gaze loop MUST stop at <= max_hops (4) with ZERO duplicates
    let policy = PaginatePolicy::auto_bounded(4, 0.10, true).unwrap();
    let mut pag = Paginator::new(policy, chain_ids.clone());
    let mut current = chain_ids[0].clone();
    let mut emitted = Vec::new();
    let mut seen = HashSet::new();
    seen.insert(current.clone());

    for iter in 0..100usize {
        let gaze = if iter % 3 == 0 {
            f32::NAN
        } else if iter % 3 == 1 {
            f32::NEG_INFINITY
        } else {
            0.0
        };
        match pag.step(&idx, &current, gaze, true) {
            PaginateDecision::Mount { pointer_id, kind } => {
                assert_eq!(kind, PaginateStepKind::AdjacentNext);
                assert!(seen.insert(pointer_id.clone()), "duplicate pointer emitted!");
                emitted.push(pointer_id.clone());
                current = pointer_id;
            }
            PaginateDecision::Stop(StopReason::BudgetExhausted) => {
                assert_eq!(pag.hops_used(), 4);
                assert_eq!(pag.remaining_hops(), 0);
            }
            other => panic!("unexpected decision at iter {iter}: {other:?}"),
        }
    }
    assert_eq!(emitted.len(), 4);
    assert_eq!(pag.hops_used(), 4);

    // 4. GazeSufficient when gaze >= threshold and seam == false (including +Inf)
    let mut pag_ok = Paginator::new(policy, chain_ids.clone());
    assert_eq!(
        pag_ok.step(&idx, &chain_ids[0], 0.50, false),
        PaginateDecision::Stop(StopReason::GazeSufficient)
    );
    assert_eq!(
        pag_ok.step(&idx, &chain_ids[0], f32::INFINITY, false),
        PaginateDecision::Stop(StopReason::GazeSufficient)
    );
    assert_eq!(pag_ok.hops_used(), 0);

    // 5. Exhausting all 2-chunk candidates stops with NoUnvisitedCandidates before max_hops
    let mut small_idx = PointerIndex::new();
    let s0 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "two.txt".to_string(),
        byte_start: 0,
        byte_end: 10,
        expected_sha256: sha256_bytes(b"0123456789"),
    };
    let s1 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "two.txt".to_string(),
        byte_start: 10,
        byte_end: 20,
        expected_sha256: sha256_bytes(b"abcdefghij"),
    };
    let p0 = small_idx.insert(make_record(s0, "first", PointerState::ColdDormant)).unwrap().to_hex();
    let p1 = small_idx.insert(make_record(s1, "second", PointerState::ColdDormant)).unwrap().to_hex();
    let mut pag2 = Paginator::new(policy, vec![p0.clone(), p1.clone()]);
    assert_eq!(
        pag2.step(&small_idx, &p0, 0.0, true),
        PaginateDecision::Mount {
            pointer_id: p1.clone(),
            kind: PaginateStepKind::AdjacentNext
        }
    );
    assert_eq!(
        pag2.step(&small_idx, &p1, 0.0, true),
        PaginateDecision::Stop(StopReason::NoUnvisitedCandidates)
    );
}

#[test]
fn unit_paginator_mixed_pointer_id_and_page_id_alias_cannot_revisit() {
    let mut idx = PointerIndex::new();
    let src = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "alias_repro.txt".to_string(),
        byte_start: 0,
        byte_end: 24,
        expected_sha256: sha256_bytes(b"alias canonicalization!"),
    };
    let pid = idx
        .insert(make_record(src, "alias canonicalization", PointerState::ColdDormant))
        .unwrap();
    let canon_hex = pid.to_hex();
    let page_alias = pid.to_page_id();
    assert_eq!(idx.resolve_pointer_id(&page_alias), Some(pid));
    assert_eq!(idx.resolve_pointer_id(&canon_hex), Some(pid));

    // Exact regression: candidate is canonical hex, visited marked via page-ID alias
    let policy = PaginatePolicy::auto_bounded(4, 0.08, true).unwrap();
    let mut pag = Paginator::new(policy, vec![canon_hex.clone()]);
    assert!(pag.mark_visited(&page_alias));
    assert!(pag.is_visited_in(&idx, &canon_hex));
    assert!(pag.is_visited_in(&idx, &page_alias));
    assert_eq!(
        pag.step(&idx, "", 0.0, true),
        PaginateDecision::Stop(StopReason::NoUnvisitedCandidates)
    );
    assert_eq!(pag.hops_used(), 0);
    assert_eq!(pag.visited_count(), 1);
    assert!(pag.is_visited(&canon_hex));

    // Reverse: candidate is page-ID alias, visited marked via mark_visited_in(canonical)
    let mut pag_rev = Paginator::new(policy, vec![page_alias.clone()]);
    assert!(pag_rev.mark_visited_in(&idx, &canon_hex));
    assert!(!pag_rev.mark_visited_in(&idx, &page_alias));
    assert_eq!(
        pag_rev.step(&idx, "", 0.0, true),
        PaginateDecision::Stop(StopReason::NoUnvisitedCandidates)
    );
    assert_eq!(pag_rev.hops_used(), 0);
    assert_eq!(
        pag_rev.try_consume_manual_hop_in(&idx, &page_alias),
        Err(StopReason::NoUnvisitedCandidates)
    );
}

#[test]
fn integration_live_cpu_paginate_auto_cold_tier2_seam_recovery() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(count_open_nvidia_fds(), 0);
    let tmp = TmpGuard::new("live_seam");
    let ws = tmp.path().join("ws");
    let warm = tmp.path().join("warm");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&warm)?;

    let chunk1_body = "Section 1: Overview of the Helium Cryostat Procedure.\n\
        The primary pressure gauge is verified at room temperature before cooldown.\n\
        The final override passcode is documented in the following section.\n";
    let chunk2_body = "Section 2: Final Override Authorization.\n\
        The exact cryogenic override passcode is COBALT-7749-OMEGA.\n\
        Record this passcode in the shift ledger after cooldown completes.\n";
    let full_doc = format!("{chunk1_body}{chunk2_body}");
    let split_off = chunk1_body.len() as u64;
    let total_len = full_doc.len() as u64;
    fs::write(ws.join("cryostat_manual.txt"), full_doc.as_bytes())?;

    // Verify with Qwen3-0.6B-Q8_0 (and also test Qwen3-4B if present!)
    let mut models: Vec<(&str, PathBuf)> = vec![("0.6B", model_06b())];
    let m4b = model_4b();
    if m4b.is_file() {
        models.push(("4B", m4b));
    }

    for (label, model_path) in models {
        let warm_sub = warm.join(label);
        fs::create_dir_all(&warm_sub)?;

        // First verify PaginatePolicy::Off (default) NEVER mounts chunk 2
        let mut fcfg_off = FoveaConfig::new(model_path.to_string_lossy().into_owned());
        fcfg_off.n_ctx = 2048;
        fcfg_off.band0_sink_cap = 128;
        fcfg_off.band1_pool_cap = 1024;
        fcfg_off.band1_max_slots = 6;
        fcfg_off.band2_ring_cap = 512;
        fcfg_off.ngl = 0;
        fcfg_off.threads = 8;

        let mut ecfg_off = EngineConfig::cpu_default(fcfg_off, warm_sub.join("off"));
        assert_eq!(ecfg_off.paginate_policy, PaginatePolicy::Off);
        ecfg_off.tier_policy = TierPolicy::pointer_first_direct();
        ecfg_off.logical_roots.push((ROOT_WORKSPACE.into(), ws.clone()));
        let mut eng_off = AnamnesisV2Engine::open(ecfg_off)?;
        let c1_off = eng_off.ingest_local_file_rel(
            ROOT_WORKSPACE,
            "cryostat_manual.txt",
            Some((0, split_off)),
            BirthRole::External,
            false,
        )?;
        let _c2_off = eng_off.ingest_local_file_rel(
            ROOT_WORKSPACE,
            "cryostat_manual.txt",
            Some((split_off, total_len)),
            BirthRole::External,
            false,
        )?;
        let mut pag_off = eng_off.create_paginator(vec![c1_off.to_hex()]);
        let off_step = eng_off.paginate_step(&mut pag_off, &c1_off.to_hex(), 0.0, true, MountMode::Sharp, 0)?;
        assert_eq!(off_step.decision, PaginateDecision::Stop(StopReason::Disabled));
        assert!(off_step.mounted.is_none());
        drop(eng_off);

        // Now run live PaginatePolicy::Auto Cold Tier-2 -> Band-1 seam recovery!
        let mut fcfg = FoveaConfig::new(model_path.to_string_lossy().into_owned());
        fcfg.n_ctx = 2048;
        fcfg.band0_sink_cap = 128;
        fcfg.band1_pool_cap = 1024;
        fcfg.band1_max_slots = 6;
        fcfg.band2_ring_cap = 512;
        fcfg.ngl = 0;
        fcfg.threads = 8;

        let mut ecfg = EngineConfig::cpu_default(fcfg, warm_sub.join("auto"));
        ecfg.tier_policy = TierPolicy::pointer_first_direct();
        ecfg.paginate_policy = PaginatePolicy::auto_bounded(4, 0.08, true)?;
        ecfg.logical_roots.push((ROOT_WORKSPACE.into(), ws.clone()));

        let mut eng = AnamnesisV2Engine::open(ecfg)?;
        eng.set_sinks_text(
            "<|im_start|>system\nYou are a precise factual assistant. Answer using only the active memory pages.<|im_end|>\n",
        )?;

        // Ingest both chunks ColdDormant (0 Band-2 body text!)
        let c1 = eng.ingest_local_file_rel(
            ROOT_WORKSPACE,
            "cryostat_manual.txt",
            Some((0, split_off)),
            BirthRole::External,
            false,
        )?;
        let c2 = eng.ingest_local_file_rel(
            ROOT_WORKSPACE,
            "cryostat_manual.txt",
            Some((split_off, total_len)),
            BirthRole::External,
            false,
        )?;

        let pos1 = eng.index().chunk_position(&c1.to_hex()).unwrap();
        assert_eq!(pos1.display_one_based(), (1, 2));
        assert!(pos1.has_next && !pos1.has_prev);

        // Mount chunk 1 from Cold Tier-2
        let r1 = eng.recall_and_mount(c1, MountMode::Sharp, 0)?;
        assert_eq!(r1.source_tier, WakeupTier::Tier2ColdReencode);

        // Prompt contains ZERO chunk body text (0 Band-2 leaks!)
        let prompt = "<|im_start|>user\nWhat is the exact cryogenic override passcode in the cryostat manual? Reply ONLY with the code or UNKNOWN.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
        assert!(!prompt.contains("COBALT-7749-OMEGA"));

        let mut gcfg = GenConfig::default();
        gcfg.max_tokens = 32;
        gcfg.temperature = 0.0;
        gcfg.capture_gaze = true;
        gcfg.stop_seqs = vec!["<|im_end|>".to_string()];

        let (gen1, _) = eng.generate_and_reinforce(prompt, &gcfg)?;
        assert!(
            !gen1.text.contains("COBALT-7749-OMEGA"),
            "[{label}] chunk 1 should not contain chunk 2 marker, got: {}",
            gen1.text
        );

        // Step Paginator on seam -> automatically wakes chunk 2 from Cold Tier-2 into Band-1!
        let mut pag = eng.create_paginator(vec![c1.to_hex()]);
        let step_out = eng.paginate_step(&mut pag, &c1.to_hex(), 0.0, true, MountMode::Sharp, 0)?;
        assert_eq!(
            step_out.decision,
            PaginateDecision::Mount {
                pointer_id: c2.to_hex(),
                kind: PaginateStepKind::AdjacentNext,
            }
        );
        let mounted = step_out.mounted.expect("chunk 2 must be mounted");
        assert_eq!(mounted.source_tier, WakeupTier::Tier2ColdReencode);
        assert_eq!(pag.hops_used(), 1);

        // Re-ask with chunk 2 mounted in Band-1 (still 0 Band-2 body leaks!)
        let (gen2, _) = eng.generate_and_reinforce(prompt, &gcfg)?;
        assert!(
            gen2.text.contains("COBALT-7749-OMEGA"),
            "[{label}] expected chunk 2 marker COBALT-7749-OMEGA after paginate_step, got: {}",
            gen2.text
        );

        // Subsequent step stops cleanly with NoUnvisitedCandidates (zero loops!)
        let step2 = eng.paginate_step(&mut pag, &c2.to_hex(), 0.0, true, MountMode::Sharp, 0)?;
        assert_eq!(
            step2.decision,
            PaginateDecision::Stop(StopReason::NoUnvisitedCandidates)
        );
        assert_eq!(count_open_nvidia_fds(), 0);
    }

    Ok(())
}

#[test]
fn decomposed_ranking_interleaves_canonical_pointers_and_preserves_single_scores() {
    use anamnesis_v2::project_wsig_to_jepa512;
    let mut idx = PointerIndex::new();
    let mut ids = Vec::new();
    let a = [1.0, 0.0];
    let b = [0.0, 1.0];
    for (i, (book, text, sig)) in [
        ("a", "Kovrin orchard", a),
        ("a", "Kovrin", a),
        ("b", "Emma village", b),
        ("b", "Emma", b),
    ]
    .into_iter()
    .enumerate()
    {
        let source = SourceRef::LocalFile {
            root_id: ROOT_WORKSPACE.into(),
            rel_path: format!("{book}.txt"),
            byte_start: i as u64 * 50,
            byte_end: (i as u64 + 1) * 50,
            expected_sha256: sha256_bytes(text.as_bytes()),
        };
        let mut rec = make_record(source, text, PointerState::ColdDormant);
        rec.jepa_source_tag = JepaSourceTag::WsigProjected512;
        rec.jepa_512 = project_wsig_to_jepa512(&sig);
        ids.push(idx.insert(rec).unwrap());
    }
    let q1 = ("Kovrin orchard", Some(a.as_slice()));
    let q2 = ("Emma village", Some(b.as_slice()));
    let single = idx.search_hybrid(
        Some((
            &project_wsig_to_jepa512(&a),
            JepaSourceTag::WsigProjected512,
            DETERMINISTIC_PROJECTOR_FP,
        )),
        &text_to_jepa512_sketch(q1.0),
        &extract_key_a2(q1.0),
        0.35,
        0.65,
        4,
    );
    assert_eq!(
        [single[0].pointer_id, single[1].pointer_id],
        [ids[0], ids[1]]
    );
    let one = idx.search_decomposed(&[q1], None, 4).unwrap();
    assert_eq!(one.len(), single.len());
    for (before, after) in single.iter().zip(one) {
        assert_eq!(before.pointer_id, after.pointer_id);
        assert_eq!(before.semantic_score, after.semantic_score);
        assert_eq!(before.key_a2_score, after.key_a2_score);
        assert_eq!(before.hybrid_score, after.hybrid_score);
        assert_eq!(before.dense_space_matched, after.dense_space_matched);
    }
    for k in [0, 1, 2, 4, usize::MAX] {
        let hits = idx.search_decomposed(&[q1, q2, q1], None, k).unwrap();
        let order: Vec<_> = hits.iter().map(|h| h.pointer_id).collect();
        assert_eq!(order, [ids[0], ids[2], ids[1], ids[3]][..k.min(4)]);
    }
    assert!(idx.search_decomposed(&[], None, 10).unwrap().is_empty());
    assert!(idx.search_decomposed(&[q1; 5], None, 10).is_err());
    let mut paginator = Paginator::new(PaginatePolicy::auto_default(), vec![ids[2].to_hex()]);
    assert!(matches!(
        paginator.step_for_response(
            &idx,
            &ids[0].to_hex(),
            0.9,
            "The text does not explicitly name him."
        ),
        PaginateDecision::Mount {
            kind: PaginateStepKind::AdjacentNext,
            ..
        }
    ));
}
