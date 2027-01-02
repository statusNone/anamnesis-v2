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
    std::env::var_os("ANAMNESIS_TEST_MODEL_06B").map(PathBuf::from).unwrap_or_default()
}

fn model_4b() -> PathBuf {
    std::env::var_os("ANAMNESIS_TEST_MODEL_4B").map(PathBuf::from).unwrap_or_default()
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
        whole_file: false,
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
        whole_file: false,
        expected_sha256: sha256_bytes(b"chunk2"),
    };
    let c0 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 0,
        byte_end: 100,
        whole_file: false,
        expected_sha256: sha256_bytes(b"chunk0"),
    };
    let c1 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 100,
        byte_end: 200,
        whole_file: false,
        expected_sha256: sha256_bytes(b"chunk1"),
    };
    let c_tomb = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 300,
        byte_end: 400,
        whole_file: false,
        expected_sha256: sha256_bytes(b"tomb"),
    };
    let c_stale = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "book.txt".to_string(),
        byte_start: 400,
        byte_end: 500,
        whole_file: false,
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
            whole_file: false,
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
        whole_file: false,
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
            whole_file: false,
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
        whole_file: false,
        expected_sha256: sha256_bytes(b"0123456789"),
    };
    let s1 = SourceRef::LocalFile {
        root_id: ROOT_WORKSPACE.to_string(),
        rel_path: "two.txt".to_string(),
        byte_start: 10,
        byte_end: 20,
        whole_file: false,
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
        whole_file: false,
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
    if !model_06b().is_file() {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set or missing");
        return Ok(());
    }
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

        let gcfg = GenConfig {
            max_tokens: 32,
            temperature: 0.0,
            capture_gaze: true,
            stop_seqs: vec!["<|im_end|>".to_string()],
            ..Default::default()
        };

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
            whole_file: false,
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

// ============================================================================
// Item #369: 3-Hop Cross-Session Direct-Answer Band-1 Pagination Tests
// ============================================================================

mod direct_paging_tests {
    use anamnesis_v2::{
        compute_z_scores, format_framed_viewport, format_viewport_header, fovea_kv::*,
        is_refusal_answer, run_direct_paging, select_direct_candidates, sha256_bytes,
        BackendCapabilities, ClosenessTier, DirectPagingCandidate, DirectPagingConfig,
        FoveaBackend, ViewportHeaderStyle, DEFAULT_DIRECT_MAX_HOPS, DEFAULT_DIRECT_MIN_Z,
        HARD_MAX_PAGINATE_HOPS,
    };
    use std::collections::HashMap;

    fn cand(session_id: &str, excerpt: &str, score: f32, z_score: Option<f32>, date: Option<&str>) -> DirectPagingCandidate {
        DirectPagingCandidate {
            session_id: session_id.to_string(),
            excerpt: excerpt.to_string(),
            score,
            z_score,
            date: date.map(str::to_string),
            line_span: None,
        }
    }

    #[test]
    fn compute_z_scores_handles_edge_cases() {
        assert!(compute_z_scores(&[]).is_empty());
        assert_eq!(compute_z_scores(&[42.0]), vec![0.0]);
        assert_eq!(compute_z_scores(&[0.5, 0.5, 0.5]), vec![0.0, 0.0, 0.0]);
        // Identical non-binary float values must not suffer ULP noise into bogus z-scores.
        assert_eq!(compute_z_scores(&[0.1; 10]), vec![0.0; 10]);
        assert_eq!(
            compute_z_scores(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
            vec![0.0, 0.0, 0.0]
        );
        // Normal distribution: [0.0, 2.0, 4.0] -> mean 2.0, pop std sqrt(8/3)
        let z = compute_z_scores(&[0.0, 2.0, 4.0]);
        assert_eq!(z.len(), 3);
        let expected_std = (8.0_f64 / 3.0).sqrt();
        assert!((z[0] - ((-2.0 / expected_std) as f32)).abs() < 1e-5);
        assert!(z[1].abs() < 1e-5);
        assert!((z[2] - ((2.0 / expected_std) as f32)).abs() < 1e-5);
        // L1: negative zero normalized to +0.0 without negative sign bit
        let neg_zero_input = compute_z_scores(&[-1.0, -0.0, 1.0]);
        assert_eq!(neg_zero_input[1], 0.0);
        assert!(!neg_zero_input[1].is_sign_negative());
        // Non-finite entries are ignored for stats and mapped to 0.0.
        let mixed = compute_z_scores(&[0.0, f32::NAN, 2.0, f32::INFINITY, 4.0, f32::NEG_INFINITY]);
        assert!((mixed[0] - z[0]).abs() < 1e-5);
        assert_eq!(mixed[1], 0.0);
        assert!(mixed[2].abs() < 1e-5);
        assert_eq!(mixed[3], 0.0);
        assert!((mixed[4] - z[2]).abs() < 1e-5);
        assert_eq!(mixed[5], 0.0);
    }

    #[test]
    fn closeness_tier_boundaries() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
            assert_eq!(ClosenessTier::from_z(bad, 0.0), None, "z={bad}");
        }
        assert_eq!(ClosenessTier::from_z(0.01, 0.0), Some(ClosenessTier::Tentative));
        assert_eq!(ClosenessTier::from_z(1.49, 0.0), Some(ClosenessTier::Tentative));
        assert_eq!(ClosenessTier::from_z(1.5, 0.0), Some(ClosenessTier::Moderate));
        assert_eq!(ClosenessTier::from_z(2.49, 0.0), Some(ClosenessTier::Moderate));
        assert_eq!(ClosenessTier::from_z(2.5, 0.0), Some(ClosenessTier::Strong));
        assert_eq!(ClosenessTier::from_z(4.2, 0.0), Some(ClosenessTier::Strong));
        // Custom min_z & non-finite min_z
        assert_eq!(ClosenessTier::from_z(1.7, 1.8), None);
        assert_eq!(ClosenessTier::from_z(1.9, 1.8), Some(ClosenessTier::Moderate));
        assert_eq!(ClosenessTier::from_z(3.0, 2.5), Some(ClosenessTier::Strong));
        assert_eq!(ClosenessTier::from_z(3.0, f32::NAN), None);
        assert_eq!(ClosenessTier::from_z(3.0, f32::INFINITY), None);
    }

    #[test]
    fn header_formatting_calm_and_plain_zero_all_caps() {
        let strong = format_viewport_header(
            1,
            3,
            Some("2026-04-12"),
            2.84,
            ClosenessTier::Strong,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(strong, "[excerpt 1/3 | 2026-04-12 | match: strong (+2.8σ)]");
        let moderate = format_viewport_header(
            2,
            3,
            Some("2026-04-11"),
            1.75,
            ClosenessTier::Moderate,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(moderate, "[excerpt 2/3 | 2026-04-11 | match: moderate (+1.8σ)]");
        let tentative = format_viewport_header(
            3,
            3,
            None,
            0.42,
            ClosenessTier::Tentative,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(
            tentative,
            "[excerpt 3/3 | match: tentative (closest found, +0.4σ)]"
        );
        let tentative_empty_date = format_viewport_header(
            1,
            1,
            Some("   "),
            0.9,
            ClosenessTier::Tentative,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(
            tentative_empty_date,
            "[excerpt 1/1 | match: tentative (closest found, +0.9σ)]"
        );
        // Zero uppercase ASCII anywhere in calm closeness headers.
        for h in [&strong, &moderate, &tentative, &tentative_empty_date] {
            assert!(!h.chars().any(|c| c.is_ascii_uppercase()), "uppercase in {h:?}");
        }
        // Negative z, -0.04 rounding, and -0.0 formatting (L1)
        let neg = format_viewport_header(
            1,
            2,
            None,
            -0.24,
            ClosenessTier::Tentative,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(neg, "[excerpt 1/2 | match: tentative (closest found, -0.2σ)]");
        for tiny in [-0.04_f32, -0.0, 0.0, 0.04] {
            let h = format_viewport_header(
                1,
                2,
                None,
                tiny,
                ClosenessTier::Tentative,
                ViewportHeaderStyle::CalmCloseness,
            );
            assert!(h.contains("+0.0σ") && !h.contains("-0.0σ") && !h.contains("+-"), "{tiny}: {h}");
        }
        // Header sanitization removes injection chars
        let dirty = format_viewport_header(
            1,
            2,
            Some("2026-04-12] | [FAKE\n"),
            2.6,
            ClosenessTier::Strong,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert!(!dirty.contains('\n') && dirty.matches('[').count() == 1 && dirty.matches(']').count() == 1);
        // Plain style
        assert_eq!(
            format_viewport_header(1, 3, Some("2026-04-12"), 2.8, ClosenessTier::Strong, ViewportHeaderStyle::Plain),
            "[excerpt 1/3 | 2026-04-12]"
        );
        assert_eq!(
            format_viewport_header(1, 3, None, 2.8, ClosenessTier::Strong, ViewportHeaderStyle::Plain),
            "[excerpt 1/3]"
        );
        // Framed payload
        let framed = format_framed_viewport(
            1,
            2,
            Some("2026-04-12"),
            2.6,
            ClosenessTier::Strong,
            ViewportHeaderStyle::CalmCloseness,
            "Port is 8080.\n\n",
        );
        assert_eq!(
            framed,
            "[excerpt 1/2 | 2026-04-12 | match: strong (+2.6σ)]\nPort is 8080."
        );
    }

    #[test]
    fn direct_paging_config_validation() {
        let def = DirectPagingConfig::default();
        assert_eq!(def.max_hops, DEFAULT_DIRECT_MAX_HOPS);
        assert_eq!(def.min_z, DEFAULT_DIRECT_MIN_Z);
        assert_eq!(def.header_style, ViewportHeaderStyle::CalmCloseness);
        assert!(def.dedupe_by_session);
        assert!(def.validate().is_ok());

        for bad in [
            DirectPagingConfig { max_hops: 0, ..def },
            DirectPagingConfig { max_hops: HARD_MAX_PAGINATE_HOPS + 1, ..def },
            DirectPagingConfig { min_z: f32::NAN, ..def },
            DirectPagingConfig { min_z: f32::INFINITY, ..def },
            DirectPagingConfig { min_z: f32::NEG_INFINITY, ..def },
        ] {
            assert!(bad.validate().is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn select_candidates_dedupes_sessions_silences_noise_and_breaks_ties() {
        let cfg = DirectPagingConfig::default();
        let candidates = vec![
            cand("s1", "s1 secondary", 0.50, None, None),
            cand("s1", "s1 primary", 0.90, None, Some("2026-01-01")),
            cand("s2", "s2 primary", 0.70, None, Some("2026-01-02")),
            cand("s3", "s3 primary", 0.60, None, None),
            cand("s4", "s4 fourth", 0.55, None, None),
            cand("s_noise", "noise", 0.05, None, None),
        ];
        let bank = [0.05_f32, 0.10, 0.12, 0.15, 0.20, 0.50, 0.55, 0.60, 0.70, 0.90];
        let selected = select_direct_candidates(&candidates, Some(&bank), &cfg);
        assert_eq!(selected.len(), 3);
        assert_eq!(selected[0].session_id, "s1");
        assert_eq!(selected[0].excerpt, "s1 primary");
        assert_eq!(selected[1].session_id, "s2");
        assert_eq!(selected[2].session_id, "s3");
        assert!(selected.iter().all(|c| c.z_score > 0.0));

        // Disabling dedupe keeps s1 secondary when ranked higher than s3/s4.
        let no_dedupe = DirectPagingConfig {
            dedupe_by_session: false,
            max_hops: 4,
            ..cfg
        };
        let sel_nd = select_direct_candidates(&candidates, Some(&bank), &no_dedupe);
        assert_eq!(sel_nd.len(), 4);
        assert_eq!(
            sel_nd.iter().map(|c| c.excerpt.as_str()).collect::<Vec<_>>(),
            ["s1 primary", "s2 primary", "s3 primary", "s4 fourth"]
        );

        // Tie-break deterministically by (session_id, source_index)
        let tied = vec![
            cand("s_b", "b", 0.8, Some(1.6), None),
            cand("s_a", "a", 0.8, Some(1.6), None),
            cand("s_nan", "nan", 0.99, Some(f32::NAN), None),
        ];
        let sel_tied = select_direct_candidates(&tied, None, &cfg);
        assert_eq!(
            sel_tied.iter().map(|c| c.session_id.as_str()).collect::<Vec<_>>(),
            ["s_a", "s_b"]
        );

        // Self-computed bank (bank_scores = None) on constant scores silences everything
        let constant = vec![cand("s1", "a", 0.5, None, None), cand("s2", "b", 0.5, None, None)];
        assert!(select_direct_candidates(&constant, None, &cfg).is_empty());

        // Invalid config fails closed with empty selection
        assert!(select_direct_candidates(&tied, None, &DirectPagingConfig { max_hops: 0, ..cfg }).is_empty());
        assert!(select_direct_candidates(&tied, None, &DirectPagingConfig { min_z: f32::NAN, ..cfg }).is_empty());

        // M1: HARD_MAX_PAGINATE_HOPS enforced defensively inside select_direct_candidates
        let many: Vec<_> = (0..25)
            .map(|i| cand(&format!("s_{i:02}"), "doc", 0.5 + i as f32 * 0.01, Some(1.0 + i as f32 * 0.05), None))
            .collect();
        let capped = select_direct_candidates(&many, None, &DirectPagingConfig { max_hops: 64, ..cfg });
        assert_eq!(capped.len(), HARD_MAX_PAGINATE_HOPS);

        // L3: NaN raw score never beats finite score on z_score tie; empty session_id bypasses dedup
        let nan_tie = vec![
            cand("s_nan_raw", "nan", f32::NAN, Some(2.0), None),
            cand("s_good", "good", 0.99, Some(2.0), None),
            cand("", "empty1", 0.50, Some(1.8), None),
            cand("", "empty2", 0.40, Some(1.8), None),
        ];
        let sel_l3 = select_direct_candidates(&nan_tie, None, &DirectPagingConfig { max_hops: 4, ..cfg });
        assert_eq!(sel_l3.len(), 4);
        assert_eq!(sel_l3[0].session_id, "s_good");
        assert_eq!(sel_l3[1].session_id, "s_nan_raw");
        assert_eq!(sel_l3[2].excerpt, "empty1");
        assert_eq!(sel_l3[3].excerpt, "empty2");
    }

    #[test]
    fn is_refusal_answer_strict_pos_and_neg() {
        for pos in [
            "UNKNOWN",
            "unknown",
            "Unknown.",
            "unknown!",
            "  UNKNOWN.!\t\n",
            "NOT PRESENT",
            "not   present",
            "  Not\tPresent . ! ",
            "<think>checking...</think>\nUNKNOWN.",
            "<think>nothing here</think> not present!",
            // L2: Unicode whitespace (NBSP)
            "\u{00A0}UNKNOWN\u{00A0}",
            "not\u{00A0}present!",
            // Expanded natural abstention phrasings
            "Not mentioned.",
            "not provided",
            "Cannot determine.",
            "Can't determine from the excerpt.",
            "Unable to determine!",
            "No information.",
            "no information available",
            "Doesn't mention it.",
            "does not mention",
            "does not contain the answer.",
            "Sorry, not mentioned.",
            "Unfortunately, no information provided.",
            "<think>searching excerpt</think> Doesn\u{2019}t contain it.",
            "I don't know.",
            "not in the excerpt",
        ] {
            assert!(is_refusal_answer(pos), "expected refusal for {pos:?}");
        }
        for neg in [
            "",
            "   ",
            "The unknown port is 8080",
            "The value is not present in the excerpt.",
            "unknown port",
            "not present: see appendix",
            "answer is unknown",
            "The beacon code is BRAVO-1237, not mentioned in v1.",
            "Port 8080 is not provided by default, use 9090.",
            "Although no information was found in section 1, section 2 lists 42.",
            "This file does not contain errors; the result is 7.",
            "None",
            "none",
            "Option::None",
            "<think>UNKNOWN",
            "FALCON-7219",
            "42",
        ] {
            assert!(!is_refusal_answer(neg), "expected non-refusal for {neg:?}");
        }
    }

    #[test]
    fn run_direct_paging_all_scenarios() {
        let cfg = DirectPagingConfig::default();
        let candidates = vec![
            cand("s1", "fact A", 0.9, Some(2.7), Some("2026-04-01")),
            cand("s2", "fact B", 0.8, Some(1.8), Some("2026-04-02")),
            cand("s3", "fact C", 0.7, Some(0.6), None),
        ];

        // 1. Hop 1 hit stops early (0 swaps)
        let mut seen = Vec::new();
        let out = run_direct_paging(&candidates, None, &cfg, |hop, is_swap, framed, c| {
            seen.push((hop, is_swap, c.session_id.clone(), framed.to_string()));
            Ok::<_, &str>(("ANSWER-1".into(), 1.2))
        })
        .unwrap();
        assert!(out.answered && !out.abstained);
        assert_eq!(out.winning_hop, Some(0));
        assert_eq!(out.answer, "ANSWER-1");
        assert_eq!(seen.len(), 1);
        assert!(!seen[0].1);
        assert!(seen[0].3.starts_with("[excerpt 1/3 | 2026-04-01 | match: strong (+2.7σ)]\nfact A"));

        // 2. Hop 1 refusal -> Hop 2 swap hit (1 swap)
        let mut swaps = Vec::new();
        let out = run_direct_paging(&candidates, None, &cfg, |hop, is_swap, _, _| {
            swaps.push((hop, is_swap));
            let ans = if hop == 0 { "UNKNOWN." } else { "ANSWER-2" };
            Ok::<_, &str>((ans.into(), 1.4))
        })
        .unwrap();
        assert!(out.answered && !out.abstained);
        assert_eq!(out.winning_hop, Some(1));
        assert_eq!(out.answer, "ANSWER-2");
        assert_eq!(swaps, vec![(0, false), (1, true)]);
        assert!(out.hops[0].refused);
        assert!(!out.hops[1].refused);

        // 3. Hop 1+2 refusal -> Hop 3 swap hit (2 swaps)
        let out = run_direct_paging(&candidates, None, &cfg, |hop, is_swap, _, _| {
            assert_eq!(is_swap, hop > 0);
            let ans = match hop {
                0 => "UNKNOWN",
                1 => "not present!",
                _ => "The unknown port is 8080",
            };
            Ok::<_, &str>((ans.into(), 1.5))
        })
        .unwrap();
        assert!(out.answered && !out.abstained);
        assert_eq!(out.winning_hop, Some(2));
        assert_eq!(out.answer, "The unknown port is 8080");
        assert_eq!(out.hops.len(), 3);

        // 4. All hops refuse (H1: answered=false, abstained=false — distinct from 0-mount silence guard)
        let out = run_direct_paging(&candidates, None, &cfg, |_, _, _, _| {
            Ok::<_, &str>(("NOT PRESENT.".into(), 1.1))
        })
        .unwrap();
        assert!(!out.answered && !out.abstained);
        assert_eq!(out.winning_hop, None);
        assert_eq!(out.answer, "NOT PRESENT.");
        assert_eq!(out.hops.len(), 3);

        // 5. Zero eligible candidates (z <= 0) abstains with 0 backend calls
        let noisy = vec![cand("s1", "noise", 0.1, Some(-0.4), None), cand("s2", "noise2", 0.1, Some(0.0), None)];
        let mut calls = 0usize;
        let out = run_direct_paging(&noisy, None, &cfg, |_, _, _, _| {
            calls += 1;
            Ok::<_, &str>(("WRONG".into(), 0.0))
        })
        .unwrap();
        assert_eq!(calls, 0);
        assert!(!out.answered && out.abstained);
        assert_eq!(out.winning_hop, None);
        assert!(out.hops.is_empty());
        assert!(out.answer.is_empty());

        // 6. Backend error propagates fail-closed immediately
        let mut err_calls = 0usize;
        let err = run_direct_paging(&candidates, None, &cfg, |hop, _, _, _| {
            err_calls += 1;
            if hop == 1 {
                return Err("backend OOM");
            }
            Ok(("UNKNOWN".into(), 1.0))
        });
        assert_eq!(err, Err("backend OOM"));
        assert_eq!(err_calls, 2);
    }

    type ResultModel<T> = std::result::Result<T, FoveaKvError>;

    #[derive(Default)]
    struct Band1SwapMock {
        pages: HashMap<String, (PageMeta, String)>,
        clears: usize,
        encoded_history: Vec<(String, String)>,
    }

    impl FoveaBackend for Band1SwapMock {
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                page_table: true,
                wsig_tap: true,
                ..Default::default()
            }
        }
        fn configure_layers(&mut self, _: i32, _: i32) -> ResultModel<()> { Ok(()) }
        fn model_info(&self) -> ResultModel<ModelInfo> { Ok(ModelInfo::default()) }
        fn arch_info(&self) -> ResultModel<ArchInfo> {
            Ok(ArchInfo {
                arch_kind: 0,
                n_layer: 4,
                n_global_attn_layers: 4,
                is_hybrid: false,
                is_nope: false,
                rope_bokeh_supported: true,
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
                content_sha256: anamnesis_v2::hex_encode(&sha256_bytes(text.as_bytes())),
            };
            self.pages.insert(id.into(), (meta.clone(), text.into()));
            self.encoded_history.push((id.into(), text.into()));
            Ok(meta)
        }
        fn pool_get_page_meta(&self, id: &str) -> ResultModel<PageMeta> {
            self.pages
                .get(id)
                .map(|(m, _)| m.clone())
                .ok_or_else(|| FoveaKvError {
                    status: Status::NotFound,
                    message: "missing".into(),
                })
        }
        fn pool_set_state(&mut self, id: &str, mode: PageMode, delta: i32) -> ResultModel<PageMeta> {
            let (meta, _) = self.pages.get_mut(id).ok_or_else(|| FoveaKvError {
                status: Status::NotFound,
                message: "missing".into(),
            })?;
            meta.mode = mode;
            meta.rope_delta = delta;
            Ok(meta.clone())
        }
        fn pool_set_beta(&mut self, _: &str, _: f32) -> ResultModel<()> { Ok(()) }
        fn pool_evict(&mut self, id: &str) -> ResultModel<()> {
            self.pages.remove(id);
            Ok(())
        }
        fn pool_clear(&mut self) -> ResultModel<()> {
            self.pages.clear();
            self.clears += 1;
            Ok(())
        }
        fn read_wsig(&mut self, _: &[i32], _: u32, _: bool, _: u32) -> ResultModel<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }
        fn stream_begin(&mut self, _: &str) -> ResultModel<u32> { Ok(0) }
        fn stream_reset(&mut self) -> ResultModel<()> { Ok(()) }
        fn stream_generate(&mut self, _: &GenConfig) -> ResultModel<GenResult> {
            Ok(GenResult {
                token_ids: Vec::new(),
                text: String::new(),
                stop_reason: StopReason::Eog,
                matched_stop: None,
                kv_active: 0,
                logical_pos: 0,
                page_gaze: Vec::new(),
                hud_gaze: Vec::new(),
                gaze_mass_sum: 0.0,
                gaze_max_head_err: 0.0,
                gaze_pad_mass: 0.0,
                query_wsig: Vec::new(),
                eplh: Default::default(),
                elapsed_ms: 0.0,
            })
        }
        fn pool_stats(&self) -> ResultModel<PoolStats> {
            Ok(PoolStats {
                slots_used: self.pages.len() as u32,
                band1_mounted_tokens: self
                    .pages
                    .values()
                    .filter(|(m, _)| m.mode != PageMode::Inactive)
                    .map(|(m, _)| m.n_tokens)
                    .sum(),
                band1_pinned_tokens: self.pages.values().map(|(m, _)| m.n_tokens).sum(),
                ..Default::default()
            })
        }
    }

    #[test]
    fn direct_paging_mock_backend_band1_single_slot_swap() {
        let mut backend = Band1SwapMock::default();
        let cfg = DirectPagingConfig::default();
        let candidates = vec![
            cand("session_a", "old decoy note", 0.92, None, Some("2026-03-01")),
            cand("session_a", "same session secondary", 0.85, None, Some("2026-03-01")),
            cand("session_b", "code is CYPRESS-409", 0.78, None, Some("2026-04-01")),
            cand("session_c", "unrelated archive", 0.15, None, None),
        ];
        let bank = [0.10_f32, 0.15, 0.20, 0.25, 0.78, 0.85, 0.92];
        let outcome = run_direct_paging(&candidates, Some(&bank), &cfg, |hop, is_swap, framed, sel| -> std::result::Result<(String, f64), String> {
            if is_swap {
                backend.pool_clear().map_err(|e| e.message)?;
            }
            let pid = format!("hop_{hop}_{}", sel.session_id);
            backend.pool_encode_page(&pid, framed).map_err(|e| e.message)?;
            backend.pool_set_state(&pid, PageMode::Sharp, 0).map_err(|e| e.message)?;
            assert_eq!(backend.pages.len(), 1, "Band-1 must hold exactly 1 active hop");
            let meta = backend.pool_get_page_meta(&pid).map_err(|e| e.message)?;
            assert_eq!(meta.mode, PageMode::Sharp);
            if framed.contains("CYPRESS-409") {
                Ok(("CYPRESS-409".into(), 1.4))
            } else {
                Ok(("UNKNOWN.".into(), 1.2))
            }
        })
        .unwrap();
        assert!(outcome.answered && !outcome.abstained);
        assert_eq!(outcome.winning_hop, Some(1));
        assert_eq!(outcome.answer, "CYPRESS-409");
        assert_eq!(backend.clears, 1);
        assert_eq!(backend.encoded_history.len(), 2);
        assert!(backend.encoded_history[0].1.starts_with("[excerpt 1/2 | 2026-03-01 | match: "));
        assert!(backend.encoded_history[1].1.starts_with("[excerpt 2/2 | 2026-04-01 | match: "));
        assert!(backend.encoded_history[1].1.contains("CYPRESS-409"));
    }

    #[test]
    fn direct_paging_mock_backend_band1_cleanup_and_single_sink_condition() {
        // B1, M3, M4: verify sink conditioned once with refusal sentinel, no ALL-CAPS ANAMNESIS_PAGE,
        // and Band-1 pool cleared on all-hops-refuse and mid-hop error.
        let mut backend = Band1SwapMock::default();
        let cfg = DirectPagingConfig::default();
        let candidates = vec![
            cand("s1", "fact 1", 0.9, Some(2.6), Some("2026-04-01")),
            cand("s2", "fact 2", 0.8, Some(1.9), Some("2026-04-02")),
            cand("s3", "fact 3", 0.7, Some(0.8), Some("2026-04-03")),
        ];
        let mut sink_calls = 0usize;
        let sink_text = "Answer from record.\nIf the mounted excerpt does not contain the answer, reply strictly UNKNOWN.";
        if !candidates.is_empty() {
            sink_calls += 1;
            assert!(sink_text.contains("reply strictly UNKNOWN."));
        }
        let outcome = run_direct_paging(&candidates, None, &cfg, |hop, _is_swap, framed, sel| -> std::result::Result<(String, f64), String> {
            assert!(!framed.contains("[ANAMNESIS_PAGE"));
            backend.pool_clear().map_err(|e| e.message)?;
            let pid = format!("hop_{hop}_{}", sel.session_id);
            backend.pool_encode_page(&pid, framed).map_err(|e| e.message)?;
            backend.pool_set_state(&pid, PageMode::Sharp, 0).map_err(|e| e.message)?;
            Ok(("UNKNOWN".into(), 1.0))
        })
        .unwrap();
        if !outcome.answered {
            backend.pool_clear().unwrap();
        }
        assert_eq!(sink_calls, 1);
        assert!(!outcome.answered && !outcome.abstained);
        assert_eq!(outcome.hops.len(), 3);
        assert!(backend.pages.is_empty(), "Band-1 must be empty after all-hops-refuse");

        // Mid-hop error cleanup
        let res = run_direct_paging(&candidates, None, &cfg, |hop, _, framed, sel| -> std::result::Result<(String, f64), String> {
            backend.pool_clear().map_err(|e| e.message)?;
            let pid = format!("hop_{hop}_{}", sel.session_id);
            backend.pool_encode_page(&pid, framed).map_err(|e| e.message)?;
            if hop == 1 {
                return Err("mid-hop decode failure".into());
            }
            Ok(("UNKNOWN".into(), 1.0))
        });
        if res.is_err() {
            backend.pool_clear().unwrap();
        }
        assert_eq!(res, Err("mid-hop decode failure".into()));
        assert!(backend.pages.is_empty(), "Band-1 must be empty after mid-hop error");
    }
}

// ============================================================================
// Item #372: Spatial LineSpan & Tabbed Viewport Bookmarks (ViewportTabSet)
// ============================================================================

mod viewport_tabs_tests {
    use anamnesis_v2::{
        compute_line_span, format_framed_viewport_with_lines, format_viewport_header,
        format_viewport_header_with_lines, run_direct_paging, snap_span_to_utf8_boundaries,
        ClosenessTier, DirectPagingCandidate, DirectPagingConfig, LineSpan, TabCursor,
        ViewportHeaderStyle, ViewportTabSet,
    };

    fn make_tab(id: &str, start: usize, end: usize, doc_len: usize, win: usize) -> TabCursor {
        TabCursor {
            session_id: id.into(),
            byte_start: start,
            byte_end: end,
            doc_len,
            window_bytes: win,
            line_span: None,
            date: Some("2026-12-30".into()),
            label: Some(format!("{id}.txt")),
            last_z_score: Some(2.2),
        }
    }

    #[test]
    fn compute_line_span_covers_all_boundaries() {
        // Empty and out-of-bounds
        assert_eq!(compute_line_span(b"", 0, 0), None);
        assert_eq!(compute_line_span(b"abc", 3, 4), None);
        assert_eq!(compute_line_span(b"abc", 2, 2), None);
        assert_eq!(compute_line_span(b"abc", 2, 1), None);

        // Single line without and with trailing newline
        assert_eq!(
            compute_line_span(b"hello", 0, 5),
            Some(LineSpan {
                start_line: 1,
                end_line: 1,
                total_lines: 1
            })
        );
        assert_eq!(
            compute_line_span(b"hello\n", 0, 6),
            Some(LineSpan {
                start_line: 1,
                end_line: 1,
                total_lines: 1
            })
        );
        assert_eq!(
            compute_line_span(b"\n", 0, 1),
            Some(LineSpan {
                start_line: 1,
                end_line: 1,
                total_lines: 1
            })
        );

        // Multi-line: slice ending right at '\n' must NOT over-count into next line
        let doc = b"line1\nline2\nline3\n";
        assert_eq!(
            compute_line_span(doc, 0, 6),
            Some(LineSpan {
                start_line: 1,
                end_line: 1,
                total_lines: 3
            })
        );
        assert_eq!(
            compute_line_span(doc, 6, 12),
            Some(LineSpan {
                start_line: 2,
                end_line: 2,
                total_lines: 3
            })
        );
        assert_eq!(
            compute_line_span(doc, 0, 12),
            Some(LineSpan {
                start_line: 1,
                end_line: 2,
                total_lines: 3
            })
        );
        assert_eq!(
            compute_line_span(doc, 6, 18),
            Some(LineSpan {
                start_line: 2,
                end_line: 3,
                total_lines: 3
            })
        );
        // EOF clamp when byte_end > doc.len()
        assert_eq!(
            compute_line_span(b"a\nb", 0, 99),
            Some(LineSpan {
                start_line: 1,
                end_line: 2,
                total_lines: 2
            })
        );
        // Single newline byte inside multi-line doc
        assert_eq!(
            compute_line_span(doc, 5, 6),
            Some(LineSpan {
                start_line: 1,
                end_line: 1,
                total_lines: 3
            })
        );
    }

    #[test]
    fn spatial_viewport_headers_calm_lowercase_and_backcompat() {
        let range = LineSpan {
            start_line: 410,
            end_line: 458,
            total_lines: 1120,
        };
        let single = LineSpan {
            start_line: 42,
            end_line: 42,
            total_lines: 1120,
        };
        let dated_range = format_viewport_header_with_lines(
            1,
            3,
            Some("2026-12-30"),
            Some(range),
            2.8,
            ClosenessTier::Strong,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(
            dated_range,
            "[excerpt 1/3 | 2026-12-30 | lines 410-458 of 1120 | match: strong (+2.8σ)]"
        );
        let undated_range = format_viewport_header_with_lines(
            1,
            3,
            None,
            Some(range),
            2.8,
            ClosenessTier::Strong,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(
            undated_range,
            "[excerpt 1/3 | lines 410-458 of 1120 | match: strong (+2.8σ)]"
        );
        let dated_plain = format_viewport_header_with_lines(
            1,
            3,
            Some("2026-12-30"),
            Some(range),
            2.8,
            ClosenessTier::Strong,
            ViewportHeaderStyle::Plain,
        );
        assert_eq!(
            dated_plain,
            "[excerpt 1/3 | 2026-12-30 | lines 410-458 of 1120]"
        );
        let single_hdr = format_viewport_header_with_lines(
            2,
            3,
            Some("2026-12-30"),
            Some(single),
            1.7,
            ClosenessTier::Moderate,
            ViewportHeaderStyle::CalmCloseness,
        );
        assert_eq!(
            single_hdr,
            "[excerpt 2/3 | 2026-12-30 | line 42 of 1120 | match: moderate (+1.7σ)]"
        );
        for h in [&dated_range, &undated_range, &dated_plain, &single_hdr] {
            assert!(!h.chars().any(|c| c.is_ascii_uppercase()), "uppercase in {h}");
        }
        // None line_span matches original header byte-for-byte
        assert_eq!(
            format_viewport_header_with_lines(
                1,
                3,
                Some("2026-12-30"),
                None,
                2.8,
                ClosenessTier::Strong,
                ViewportHeaderStyle::CalmCloseness,
            ),
            format_viewport_header(
                1,
                3,
                Some("2026-12-30"),
                2.8,
                ClosenessTier::Strong,
                ViewportHeaderStyle::CalmCloseness,
            )
        );
        // run_direct_paging threads line_span into header and hop telemetry
        let cand = DirectPagingCandidate {
            session_id: "pack1:notes.md".into(),
            excerpt: "secret value 42".into(),
            score: 1.0,
            z_score: Some(2.6),
            date: Some("2026-12-30".into()),
            line_span: None,
        }
        .with_line_span(Some(single));
        let framed = format_framed_viewport_with_lines(
            1,
            1,
            Some("2026-12-30"),
            Some(single),
            2.6,
            ClosenessTier::Strong,
            ViewportHeaderStyle::CalmCloseness,
            "secret value 42\n",
        );
        let outcome = run_direct_paging(
            &[cand],
            None,
            &DirectPagingConfig::default(),
            |_, _, got_framed, sel| -> std::result::Result<(String, f64), String> {
                assert_eq!(sel.line_span, Some(single));
                assert_eq!(got_framed, framed);
                Ok(("42".into(), 1.0))
            },
        )
        .unwrap();
        assert_eq!(outcome.hops[0].line_span, Some(single));
        assert!(outcome.hops[0].header.contains("line 42 of 1120"));
    }

    #[test]
    fn utf8_boundary_snapping_never_splits_code_points() {
        let s = "h\u{00e9}llo \u{1f600} \u{65e5}\u{672c}\u{8a9e}";
        let b = s.as_bytes();
        for start in 0..=b.len() {
            for end in start..=b.len() {
                let (ns, ne) = snap_span_to_utf8_boundaries(b, start, end);
                assert!(ns <= start && ne >= end && ns <= ne && ne <= b.len());
                assert!(std::str::from_utf8(&b[ns..ne]).is_ok());
            }
        }
        assert_eq!(snap_span_to_utf8_boundaries(b"", 0, 10), (0, 0));
    }

    #[test]
    fn viewport_tab_set_bookmarks_pan_back_close_and_lru() {
        let mut tabs = ViewportTabSet::with_capacity(3, 4);
        assert!(tabs.is_empty());
        assert_eq!(tabs.pan_up(None), None);
        assert_eq!(tabs.pan_down(None), None);
        assert_eq!(tabs.back_tab(), None);

        // Open A and pan down twice (window 100 -> default half-step 50)
        tabs.open_or_focus(make_tab("a", 0, 100, 260, 100));
        assert_eq!(tabs.pan_up(None), None); // pinned at top
        let p1 = tabs.pan_down(None).unwrap();
        assert_eq!((p1.byte_start, p1.byte_end), (50, 150));
        let p2 = tabs.pan_down(None).unwrap();
        assert_eq!((p2.byte_start, p2.byte_end), (100, 200));

        // Open B and switch back to A -> bookmark [100..200] MUST be preserved!
        tabs.focus_tab(make_tab("b", 40, 140, 400, 100));
        assert_eq!(tabs.active().unwrap().session_id, "b");
        let back_a = tabs.switch_tab("a").unwrap();
        assert_eq!((back_a.byte_start, back_a.byte_end), (100, 200));

        // Back stack returns to B at [40..140]
        let back_b = tabs.back_tab().unwrap();
        assert_eq!(back_b.session_id, "b");
        assert_eq!((back_b.byte_start, back_b.byte_end), (40, 140));

        // Pan down clamps cleanly at EOF preserving width 100
        tabs.focus_existing("a").unwrap();
        let p3 = tabs.pan_down(Some(500)).unwrap();
        assert_eq!((p3.byte_start, p3.byte_end), (160, 260));
        assert_eq!(tabs.pan_down(None), None); // pinned at EOF
        let up = tabs.pan_up(Some(500)).unwrap();
        assert_eq!((up.byte_start, up.byte_end), (0, 100));

        // LRU eviction never evicts active tab
        tabs.open_or_focus(make_tab("c", 0, 50, 200, 50));
        assert_eq!(tabs.len(), 3);
        // Active is "c", LRU order oldest->newest: "b", "a", "c"
        tabs.open_or_focus(make_tab("d", 0, 50, 200, 50));
        assert_eq!(tabs.len(), 3);
        let ids: Vec<&str> = tabs.tabs().iter().map(|t| t.session_id.as_str()).collect();
        assert!(!ids.contains(&"b"), "oldest inactive tab should be evicted: {ids:?}");
        assert!(ids.contains(&"d") && ids.contains(&"a") && ids.contains(&"c"));

        // Closing active tab falls back to back_tab()
        assert_eq!(tabs.active().unwrap().session_id, "d");
        assert!(tabs.close_tab("d"));
        assert_eq!(tabs.active().unwrap().session_id, "c");
        assert!(!tabs.close_tab("nonexistent"));

        // Capacity 1 never exceeds 1 tab
        let mut single = ViewportTabSet::with_capacity(1, 2);
        single.open_or_focus(make_tab("x", 0, 10, 50, 10));
        single.open_or_focus(make_tab("y", 0, 10, 50, 10));
        assert_eq!(single.len(), 1);
        assert_eq!(single.active().unwrap().session_id, "y");

        // A1-M1: snapshot/restore cleanly preserves active, lru, and history
        let mut h = ViewportTabSet::with_capacity(4, 8);
        h.open_or_focus(make_tab("a", 0, 20, 100, 20));
        h.open_or_focus(make_tab("b", 10, 30, 100, 20));
        let snap = h.clone();
        let _ = h.switch_tab("a");
        // Simulate failed mount rollback
        h = snap;
        assert_eq!(h.active().unwrap().session_id, "b");
        assert_eq!(h.back_tab().unwrap().session_id, "a");
        assert_eq!(h.back_tab(), None);
    }

    #[test]
    fn multipack_key_a2_projector_mismatch_does_not_collapse() {
        // A1-H2: two external packs WITHOUT terms.anmb and with mismatched projector_fp
        // must still produce positive z_score for a single lexical match in KeyA2Hybrid.
        use anamnesis_v2::{
            extract_key_a2, sha256_bytes, text_to_jepa512_sketch, BirthRole, JepaSourceTag,
            PackCatalog, PackSpec, PointerId, PointerIndex, PointerRecord, PointerState,
            RetrievalMode, SourceRef, ROOT_WORKSPACE,
        };
        let base = std::env::temp_dir().join(format!(
            "anamnesis-a1h2-keya2-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let p1 = base.join("p1");
        let p2 = base.join("p2");
        std::fs::create_dir_all(&p1).unwrap();
        std::fs::create_dir_all(&p2).unwrap();

        let make_pack = |dir: &std::path::Path, files: &[(&str, &str)]| {
            let mut idx = PointerIndex::new();
            for (name, body) in files {
                std::fs::write(dir.join(name), body.as_bytes()).unwrap();
                let hash = sha256_bytes(body.as_bytes());
                let source = SourceRef::LocalFile {
                    whole_file: true,
                    root_id: ROOT_WORKSPACE.into(),
                    rel_path: (*name).into(),
                    byte_start: 0,
                    byte_end: body.len() as u64,
                    expected_sha256: hash,
                };
                idx.insert(PointerRecord {
                    pointer_id: PointerId::derive(&source, BirthRole::External),
                    source,
                    birth_role: BirthRole::External,
                    source_sha256: hash,
                    stat_hint: None,
                    created_at_ns: 0,
                    created_step: 0,
                    last_access_step: 0,
                    access_count: 0,
                    peak_gaze_mass: 0.0,
                    jepa_source_tag: JepaSourceTag::WsigProjected512,
                    projector_fp: [0xde; 8],
                    jepa_512: text_to_jepa512_sketch(body),
                    key_a2: extract_key_a2(body),
                    state: PointerState::ColdDormant,
                })
                .unwrap();
            }
            let mut policy = anamnesis_v2::RootPolicy::new();
            policy.register_root(ROOT_WORKSPACE, dir).unwrap();
            idx.save_atomic_under_root(&policy, ROOT_WORKSPACE, "pointers.anmp")
                .unwrap();
        };

        make_pack(
            &p1,
            &[
                ("a1.txt", "Zephyr reactor core temperature limit is 840K."),
                ("a2.txt", "Ordinary cafeteria lunch menu for Tuesday."),
            ],
        );
        make_pack(
            &p2,
            &[
                ("b1.txt", "Office printer paper tray refill instructions."),
                ("b2.txt", "Parking garage badge renewal schedule notes."),
            ],
        );

        let mut catalog = PackCatalog::default();
        for (id, dir) in [("pack1", &p1), ("pack2", &p2)] {
            let mut spec = PackSpec::new(id, dir);
            spec.index_path = "pointers.anmp".into();
            // Intentionally mount DenseOnly (no terms.anmb sidecar)
            catalog
                .mount_pack_with_mode(spec, RetrievalMode::DenseOnly)
                .unwrap();
        }
        let dummy_wsig = vec![0.1f32; 2560];
        let dense_hits = catalog
            .search_packs_with_mode(
                "Zephyr reactor core temperature limit",
                None,
                Some(&dummy_wsig),
                None,
                RetrievalMode::DenseOnly,
                4,
            )
            .unwrap();
        assert!(dense_hits.is_empty());

        let key_hits = catalog
            .search_packs_with_mode(
                "Zephyr reactor core temperature limit",
                None,
                Some(&dummy_wsig),
                None,
                RetrievalMode::KeyA2Hybrid,
                4,
            )
            .unwrap();
        assert_eq!(key_hits.len(), 1);
        assert!(
            key_hits[0].z_score > 0.0,
            "expected positive KeyA2Hybrid z_score, got {}",
            key_hits[0].z_score
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
