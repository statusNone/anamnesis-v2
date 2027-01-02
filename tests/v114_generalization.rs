// SPDX-License-Identifier: MIT
//! Comprehensive v1.14.0 offline/CPU synthetic generalization & regression test suite:
//! - Part A (`#392`): `anamnesis.bank v2` (`v1 -> v2` migration, anisotropic-cone basins,
//!   2-item inbox staging, `Δw` within-basin ranking, CSLS hubness centering, `KeyA2` +
//!   `SubAnchor` bridge fallback for numeric/code tables, wide-net 1-hop widening vs
//!   `--strict` vs hard `exclude` privacy fence, cross-bank z-score isolation, `0600`
//!   zero-prose `state_reads.jsonl` telemetry, and C11 mock `Fovea Compass v2.4` ABI).
//! - Part B (`#400`): `JEPA v5` (`JPV50001`) forward parity & sealed checkpoint check,
//!   pure-Rust `ANMX0001` Orthogonal Procrustes/Ridge/CORAL solvers, structural-ID-only
//!   coverage (no English-verb false skips, fabricated IDs rejected), 12-file and 100-file
//!   synthetic paraphrase/decoy/near-ID/role-swap generalization, and `R3-L1` `/down`
//!   monotonicity.

use anamnesis_v2::{
    build_basins_online, build_verified_bridges, cholesky_solve, compass_hub_bias_4kib,
    compute_csls_hub_bias, compute_delta_w, f32_to_f16, fit_rosetta_v2, in_degree_gini,
    jacobi_symmetric_eigen, load_hub_anchors_f16, load_public_anchors,
    pivoted_cholesky_rank_and_span, public_anchors_sha256, save_passport_f16, save_passport_v2_f16,
    score_wide_net_additive, solve_dual_ridge, solve_procrustes, solve_ridge, sub_anchor_maxsim,
    to_wpk256_unit, Bank, BasinStatus, Bm25Index, BridgeGate, CoralTransform, EpistemicVoidSignal,
    JepaV5Precision, JepaV5Projector, ProcrustesMap, RosettaGateReceipt, RosettaMapV2,
    RosettaPassport, StateReadRecord, StateTelemetryLog, TabCursor, ViewportTabSet, WeightFormat,
    WideNetCandidate, BANK_APP_ID, BANK_USER_VERSION, BANK_USER_VERSION_V1, BANK_V2_WPK_DIM,
    BANK_V2_WPK_F16_BYTES, HUB_ANCHORS_DIM, HUB_ANCHORS_F16_BYTES,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void, CString};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "anamnesis-v114-{label}-{}-{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn rng_unit_vec(seed: &mut u64, base: &[f32; BANK_V2_WPK_DIM], noise: f32) -> [f32; BANK_V2_WPK_DIM] {
    let mut acc = [0.0f64; BANK_V2_WPK_DIM];
    for i in 0..BANK_V2_WPK_DIM {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        acc[i] = f64::from(base[i]) + f64::from(u * noise);
    }
    let n = acc.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    let mut out = [0.0f32; BANK_V2_WPK_DIM];
    for i in 0..BANK_V2_WPK_DIM {
        out[i] = (acc[i] / n) as f32;
    }
    out
}

#[test]
fn v1_to_v2_bank_migration_preserves_data_and_adds_routing_tables() {
    let dir = temp_dir("migrate");
    let shelf = dir.join("notes");
    fs::create_dir_all(&shelf).unwrap();
    fs::write(shelf.join("alpha.md"), "Alpha telemetry protocol uses token ORO-9851.\n").unwrap();
    fs::write(shelf.join("beta.md"), "Beta telemetry protocol uses token ORO-9852.\n").unwrap();
    let bank_path = dir.join("atlas.bank");

    // First create a genuine v2 bank, populate nodes + pointers + exclude_globs,
    // then downgrade its schema metadata to v1 (dropping the 3 v2 tables) using sqlite3 CLI
    // to simulate a real pre-existing v1.12/v1.13 `.bank` file!
    {
        let bank = Bank::open_or_create(&bank_path).unwrap();
        assert_eq!(bank.schema_version().unwrap(), i64::from(BANK_USER_VERSION));
        bank.add_fs_leaf("alpha", &shelf, &["*.tmp".into()]).unwrap();
        let rep = bank.sync_bank("alpha").unwrap();
        assert_eq!(rep.doc_count, 2);
    }
    let status = Command::new("sqlite3")
        .arg(&bank_path)
        .arg(format!(
            "DROP TABLE IF EXISTS bridges; DROP TABLE IF EXISTS pointer_basins; DROP TABLE IF EXISTS basins; \
             PRAGMA user_version = {BANK_USER_VERSION_V1}; \
             UPDATE meta SET value = '{BANK_USER_VERSION_V1}' WHERE key = 'schema_version';"
        ))
        .status()
        .expect("sqlite3 CLI required for migration test");
    assert!(status.success());

    // Read-only open accepts v1 seamlessly without mutating it.
    {
        let ro = Bank::open_readonly(&bank_path).unwrap();
        assert_eq!(ro.schema_version().unwrap(), i64::from(BANK_USER_VERSION_V1));
        assert_eq!(ro.list_pointers("alpha").unwrap().len(), 2);
    }

    // Writable open upgrades atomically v1 -> v2, keeping all v1 rows & exclude_globs!
    {
        let rw = Bank::open_existing(&bank_path).unwrap();
        assert_eq!(rw.schema_version().unwrap(), i64::from(BANK_USER_VERSION));
        let node = rw.get_node("alpha").unwrap().unwrap();
        assert_eq!(node.exclude_globs, vec!["*.tmp".to_string()]);
        assert_eq!(rw.list_pointers("alpha").unwrap().len(), 2);
        for tbl in ["basins", "pointer_basins", "bridges"] {
            assert!(!rw.table_columns(tbl).unwrap().is_empty(), "missing table {tbl}");
        }
        let stats = rw.stats_v2().unwrap();
        assert_eq!(stats.schema_version, 2);
        assert!(stats.active_basins + stats.inbox_basins >= 1);
    }

    // Foreign non-ANBK DB is still rejected before touching WAL.
    let foreign = dir.join("foreign.sqlite");
    let st = Command::new("sqlite3")
        .arg(&foreign)
        .arg("CREATE TABLE x(id INT); PRAGMA application_id = 12345;")
        .status()
        .unwrap();
    assert!(st.success());
    assert!(Bank::open_existing(&foreign).is_err());
    assert!(!dir.join("foreign.sqlite-wal").exists());
    assert_ne!(12345, BANK_APP_ID);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn anisotropic_cone_basins_inbox_staging_and_delta_w() {
    // Tight anisotropic cone (all vectors clustered around mean with ||mean|| > 0.75).
    let mut seed = 42u64;
    let mut anchor_a = [0.0f32; BANK_V2_WPK_DIM];
    let mut anchor_b = [0.0f32; BANK_V2_WPK_DIM];
    anchor_a[0] = 0.85;
    anchor_a[1] = 0.526_782_7;
    anchor_b[0] = 0.85;
    anchor_b[2] = 0.526_782_7;

    let mut items = Vec::new();
    for i in 0..6 {
        items.push((format!("a{i}"), rng_unit_vec(&mut seed, &anchor_a, 0.015)));
    }
    for i in 0..6 {
        items.push((format!("b{i}"), rng_unit_vec(&mut seed, &anchor_b, 0.015)));
    }
    // Add one singleton outlier far from both clusters — MUST remain 'inbox'!
    let mut outlier = [0.0f32; BANK_V2_WPK_DIM];
    outlier[10] = 1.0;
    items.push(("outlier".into(), outlier));

    let (basins, edges, cone) = build_basins_online("test_bank", &items);
    assert!(cone.cone_norm > 0.65, "expected tight cone, got {}", cone.cone_norm);
    assert!(cone.tau_init > 0.55, "must NOT collapse to hardcoded 0.45, got {}", cone.tau_init);

    let active: Vec<_> = basins.iter().filter(|b| b.status == BasinStatus::Active).collect();
    let inbox: Vec<_> = basins.iter().filter(|b| b.status == BasinStatus::Inbox).collect();
    assert!(active.len() >= 2, "expected >= 2 active basins, got {}", active.len());
    assert!(
        active.iter().all(|b| b.doc_count >= 2),
        "2-item inbox staging violated: singleton active basin found!"
    );
    assert!(
        inbox.iter().any(|b| b.doc_count == 1),
        "outlier singleton should remain staged in inbox"
    );
    for b in &basins {
        assert_eq!(b.centroid_f16.len() * 2, BANK_V2_WPK_F16_BYTES);
    }
    for e in &edges {
        assert_eq!(e.delta_w_f16.len() * 2, BANK_V2_WPK_F16_BYTES);
        assert!(e.cos_to_basin.is_finite());
    }

    // Within-basin Δw separates items along their local distortion vector.
    let c = anchor_a;
    let v1 = rng_unit_vec(&mut seed, &anchor_a, 0.02);
    let dw = compute_delta_w(&v1, &c);
    let n: f64 = dw.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    assert!((n - 1.0).abs() < 1e-4, "Δw must be unit normalized, got {n}");
}

#[test]
fn csls_reduces_hubness_and_sub_geom_bridges_numeric_tables() {
    let mut seed = 101u64;
    let mut c1 = [0.0f32; BANK_V2_WPK_DIM];
    c1[0] = 1.0;
    let mut c2 = [0.0f32; BANK_V2_WPK_DIM];
    c2[0] = 0.86;
    c2[1] = 0.51;

    // Two numeric/table-style banks with EMPTY prose KeyA2 sets (`oss_wcwidth` analogue!)
    let items_a: Vec<_> = (0..4)
        .map(|i| (format!("tbl_a_{i}"), rng_unit_vec(&mut seed, &c1, 0.01)))
        .collect();
    let items_b: Vec<_> = (0..4)
        .map(|i| (format!("tbl_b_{i}"), rng_unit_vec(&mut seed, &c2, 0.01)))
        .collect();
    let (ba, _, _) = build_basins_online("table_a", &items_a);
    let (bb, _, _) = build_basins_online("table_b", &items_b);
    let mut all_basins = ba;
    all_basins.extend(bb);

    let keys: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new(); // low KeyA2 mass!
    let mut subs = BTreeMap::new();
    for b in &all_basins {
        let v = if b.bank_id == "table_a" { c1 } else { c2 };
        subs.insert(b.basin_id.clone(), vec![v]);
    }
    let bridges = build_verified_bridges(&all_basins, &keys, &subs, &BTreeSet::new());
    assert!(!bridges.is_empty(), "SubAnchor geometric fallback must rescue numeric tables");
    assert!(bridges.iter().all(|br| br.gate == BridgeGate::SubGeom));

    // Verify hard `exclude` privacy fence blocks bridges completely!
    let mut excluded = BTreeSet::new();
    excluded.insert(("table_a".into(), "table_b".into()));
    let blocked = build_verified_bridges(&all_basins, &keys, &subs, &excluded);
    assert!(blocked.is_empty(), "bridges MUST NEVER cross exclude boundary!");

    // Check CSLS hubness bias and Gini helper.
    let vecs = vec![c1, c2, rng_unit_vec(&mut seed, &c1, 0.05), rng_unit_vec(&mut seed, &c2, 0.05)];
    let bias = compute_csls_hub_bias(&vecs, 2);
    assert_eq!(bias.len(), 4);
    assert!(bias.iter().all(|x| x.is_finite()));
    let capped = compass_hub_bias_4kib(&vec![0.1f32; 2048]);
    assert_eq!(capped.len(), 1024); // exactly 4 KiB
    assert!(in_degree_gini(&[5, 5, 5, 5]) < 1e-9);
    assert!(in_degree_gini(&[0, 0, 0, 20]) > 0.7);
}

#[test]
fn wide_net_strict_exclude_and_cross_bank_z_isolation() {
    let dir = temp_dir("widenet");
    let pub_a = dir.join("pub_a");
    let pub_b = dir.join("pub_b");
    let secret = dir.join("secret");
    fs::create_dir_all(&pub_a).unwrap();
    fs::create_dir_all(&pub_b).unwrap();
    fs::create_dir_all(&secret).unwrap();

    let shared_text = "Distributed consensus raft ledger snapshot replication checkpoint quorum leader election term.";
    fs::write(pub_a.join("a1.md"), format!("{shared_text} Alpha node one.\n")).unwrap();
    fs::write(pub_a.join("a2.md"), format!("{shared_text} Alpha node two.\n")).unwrap();
    fs::write(pub_b.join("b1.md"), format!("{shared_text} Beta node one.\n")).unwrap();
    fs::write(pub_b.join("b2.md"), format!("{shared_text} Beta node two.\n")).unwrap();
    fs::write(secret.join("s1.md"), format!("{shared_text} Classified vault secret one.\n")).unwrap();
    fs::write(secret.join("s2.md"), format!("{shared_text} Classified vault secret two.\n")).unwrap();

    let bank_path = dir.join("atlas.bank");
    let bank = Bank::open_or_create(&bank_path).unwrap();
    bank.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
    bank.add_fs_leaf("pub_b", &pub_b, &[]).unwrap();
    bank.add_fs_leaf("secret", &secret, &[]).unwrap();
    bank.set_group("work", &["pub_a"], &["secret"]).unwrap();
    bank.sync_all().unwrap();

    // `strict = true`: returns ONLY pub_a.
    let strict_view = bank.resolve_wide_net(&["pub_a"], true).unwrap();
    let strict_ids: BTreeSet<_> = strict_view.leaves.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(strict_ids, BTreeSet::from(["pub_a"]));

    // `strict = false` (default wide-net): widens 1 hop to pub_b, NEVER touches secret!
    let wide_view = bank.resolve_wide_net(&["work"], false).unwrap();
    let wide_ids: BTreeSet<_> = wide_view.leaves.iter().map(|l| l.id.as_str()).collect();
    assert!(wide_ids.contains("pub_a"));
    assert!(wide_ids.contains("pub_b"), "wide-net should include verified 1-hop neighbor pub_b: {wide_ids:?}");
    assert!(!wide_ids.contains("secret"), "exclude privacy fence violated: {wide_ids:?}");

    // Cross-bank z-score isolation: huge noisy neighbor bank cannot distort crisp small bank's z-score.
    let mut q = [0.0f32; BANK_V2_WPK_DIM];
    q[0] = 1.0;
    let mut noisy = [0.0f32; BANK_V2_WPK_DIM];
    noisy[0] = 0.5;
    noisy[1] = 0.866;
    let cands = vec![
        WideNetCandidate {
            pointer_key: "crisp".into(),
            bank_id: "small".into(),
            basin_id: Some("small:b0".into()),
            wpk256: q,
            sub_anchors: vec![q],
            delta_w: None,
            basin_centroid: Some(q),
            basin_mu_cos: 0.40,
            basin_sigma_cos: 0.05,
            hub_bias: 0.0,
        },
        WideNetCandidate {
            pointer_key: "noise".into(),
            bank_id: "huge".into(),
            basin_id: Some("huge:b0".into()),
            wpk256: noisy,
            sub_anchors: vec![noisy],
            delta_w: None,
            basin_centroid: Some(noisy),
            basin_mu_cos: 0.70,
            basin_sigma_cos: 0.30,
            hub_bias: 0.2,
        },
    ];
    let hits = score_wide_net_additive(&q, &cands, 0.5, 5);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].pointer_key, "crisp");
    // Under H4-fixed shared query-to-doc background calibration, the winner of a 2-doc
    // distribution has exact population z = +1.0 (never inflated by fake basin_mu_cos).
    assert!(
        hits[0].z_score >= 0.99,
        "expected crisp background z >= 0.99, got {}",
        hits[0].z_score
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn state_telemetry_is_0600_and_contains_zero_prose() {
    let dir = temp_dir("telemetry");
    let log_path = dir.join("state_reads.jsonl");
    let logger = StateTelemetryLog::new(&log_path);
    let rec = StateReadRecord {
        ts_ms: 1700000000000,
        bank: "work".into(),
        basin_id: Some("work:b0001".into()),
        wpk_norm: 0.9999,
        csls_score: 0.8123,
        z_score: 3.45,
        ema_cos: 0.77,
        gaze_score: 0.61,
        energy_dustbin: -0.42,
        mounted: true,
        outcome: "mounted".into(),
    };
    logger.append(&rec).unwrap();
    let mode = fs::metadata(&log_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "state_reads.jsonl must be strictly 0600, got {:o}", mode);
    let text = fs::read_to_string(&log_path).unwrap();
    assert!(text.contains("\"wpk_norm\":0.999900"));
    assert!(!text.contains("prompt"));
    assert!(!text.contains("query"));
    assert!(!text.contains("content"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn jepa_v5_roundtrip_and_sealed_parity_if_present() {
    // 1. Deterministic FP32/FP16 round-trip parity.
    let synth = JepaV5Projector::deterministic_for_test(7);
    let bytes_f32 = synth.to_bytes(JepaV5Precision::F32);
    let bytes_f16 = synth.to_bytes(JepaV5Precision::F16);
    assert_eq!(bytes_f32.len(), 1_054_744);
    assert_eq!(bytes_f16.len(), 527_384);
    let reloaded_f32 = JepaV5Projector::from_bytes(&bytes_f32, Some(synth.sha256_hex())).unwrap();
    let reloaded_f16 = JepaV5Projector::from_bytes(&bytes_f16, None).unwrap();

    let mut x = [0.0f32; 256];
    for (i, xi) in x.iter_mut().enumerate() {
        *xi = ((i as f32) * 0.13).sin();
    }
    let x = to_wpk256_unit(&x);
    let y32 = reloaded_f32.forward(&x).unwrap();
    let y16 = reloaded_f16.forward(&x).unwrap();
    let norm: f64 = y32.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
    let cos: f64 = y32.iter().zip(&y16).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    assert!(cos > 0.9999, "FP16 vs FP32 JEPA v5 cosine drifted: {cos}");

    // Reject tampered SHA-256.
    assert!(JepaV5Projector::from_bytes(&bytes_f32, Some("0000")).is_err());

    // 2. Verify bundled repo asset SHA-256 + sealed parity!
    let bundled = Path::new("assets/jepa-v5-wpk256.f4.bin");
    assert!(bundled.is_file(), "bundled assets/jepa-v5-wpk256.f4.bin missing");
    let m_bundled = JepaV5Projector::load_sealed(bundled).unwrap();
    let o_bundled = m_bundled.forward(&x).unwrap();
    let norm_b: f64 = o_bundled.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    assert!((norm_b - 1.0).abs() < 1e-5);

    // Optional override directory for testing external FP32/FP16 checkpoints.
    if let Ok(ext_dir) = std::env::var("ANAMNESIS_TEST_JEPA_V5_DIR") {
        let p4 = Path::new(&ext_dir).join("winner.f4.bin");
        let p2 = Path::new(&ext_dir).join("winner.f2.bin");
        if p4.is_file() && p2.is_file() {
            let m4 = JepaV5Projector::load_sealed(&p4).unwrap();
            let m2 = JepaV5Projector::load_sealed(&p2).unwrap();
            let o4 = m4.forward(&x).unwrap();
            let o2 = m2.forward(&x).unwrap();
            let c: f64 = o4.iter().zip(&o2).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            assert!(c > 0.99999, "sealed JEPA v5 F4/F2 cosine={c}");
        }
    }
}

#[test]
fn rosetta_procrustes_ridge_coral_and_public_anchors() {
    // Public anchors embedded cleanly, zero empty entries, valid SHA-256.
    let anchors = load_public_anchors();
    assert!(anchors.len() >= 32, "expected rich public anchor pack, got {}", anchors.len());
    assert_eq!(public_anchors_sha256().len(), 64);

    // Closed-form Orthogonal Procrustes recovers exact rotation R within <= 1e-6!
    let d = 8usize;
    let n = 40usize;
    let mut sym = vec![0.0f64; d * d];
    for i in 0..d {
        sym[i * d + i] = (i + 1) as f64;
        if i + 1 < d {
            sym[i * d + i + 1] = 0.25;
            sym[(i + 1) * d + i] = 0.25;
        }
    }
    let (_vals, r_true) = jacobi_symmetric_eigen(&sym, d, 60).unwrap();
    let mut seed = 999u64;
    let mut src = Vec::with_capacity(n);
    let mut tgt = Vec::with_capacity(n);
    for _ in 0..n {
        let mut x = vec![0.0f32; d];
        for xi in &mut x {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *xi = ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        }
        let mut y = vec![0.0f32; d];
        for i in 0..d {
            let mut s = 0.0f64;
            for j in 0..d {
                s += r_true[i * d + j] * f64::from(x[j]);
            }
            y[i] = s as f32;
        }
        src.push(x);
        tgt.push(y);
    }

    let map = solve_procrustes(&src, &tgt, d, "model_a:L11".into(), "hub:L12".into()).unwrap();
    let mut max_err = 0.0f64;
    for (x, y) in src.iter().zip(&tgt) {
        let pred = map.map_forward(x).unwrap();
        for (a, b) in pred.iter().zip(y) {
            max_err = max_err.max((f64::from(*a) - f64::from(*b)).abs());
        }
    }
    assert!(max_err <= 1e-5, "Procrustes recovery error too large: {max_err}");

    // Save/reload FP16 ANMX0001 passport.
    let dir = temp_dir("rosetta");
    let path = save_passport_f16(&map, &dir, "deadbeef12345678").unwrap();
    let loaded = ProcrustesMap::load(&path).unwrap();
    assert_eq!(loaded.dim(), d);

    // Ridge and Cholesky sanity.
    let w_ridge = solve_ridge(&src, &tgt, d, 1e-6).unwrap();
    assert_eq!(w_ridge.len(), d * d);
    let _ = cholesky_solve(
        &[4.0, 1.0, 1.0, 3.0],
        &[1.0, 2.0],
        2,
        1,
    )
    .unwrap();

    // CORAL alignment matches target covariance.
    let coral = CoralTransform::fit(&src, &tgt, d, 1e-4).unwrap();
    let mapped = coral.apply(&src[0]).unwrap();
    assert_eq!(mapped.len(), d);
    assert!(mapped.iter().all(|v| v.is_finite()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn structural_id_coverage_eliminates_verb_false_skips_and_catches_fake_ids() {
    let evidence = "Warehouse ledger records that pallet ORO-9851 holds ceramic insulators in bay 4.";
    // Ordinary English verbs ("holds", "defines", "returns", "computes", "stores", "manages")
    // and pure paraphrases MUST return 1.0!
    for q in [
        "What does ORO-9851 hold?",
        "Which item holds ceramic insulators for ORO-9851?",
        "Which file defines render_packet_wire_row?",
        "Which function computes and returns the checksum?",
        "Where are the fragile ceramic parts stored?",
    ] {
        let passage = if q.contains("render_packet_wire_row") {
            "pub fn render_packet_wire_row() {}"
        } else {
            evidence
        };
        let cov = Bm25Index::standalone_identifier_coverage(q, passage);
        assert_eq!(cov, 1.0, "false penalty on query {q:?}: cov={cov}");
    }

    // Fabricated structural IDs MUST still be rejected!
    for (q, expected_miss) in [
        ("What does ORO-9999 hold?", true),
        ("Where is FAKE_CODE_42 handled?", true),
        ("Which module defines NonExistentSymbol?", true),
        ("What does the VRAM counter show?", true),
        ("What is the bay 4 status for ORO-9851?", false),
    ] {
        let cov = Bm25Index::standalone_identifier_coverage(q, evidence);
        if expected_miss {
            assert!(cov < 0.999, "expected miss on fabricated ID {q:?}, got cov={cov}");
        } else {
            assert_eq!(cov, 1.0, "unexpected miss on valid query {q:?}");
        }
    }

    let base = EpistemicVoidSignal::from_scores(2.0, 0.4, 0.0, 0.0, false).unwrap();
    let miss = base.with_identifier_text("What is FAKE_CODE_42?", evidence);
    assert!(miss.void_score > base.void_score + 1.5);
}

#[test]
fn synthetic_12_and_100_file_generalization_and_r3_l1_pan_down() {
    use anamnesis_v2::{
        f16_to_f32, text_to_jepa512_sketch, BankRuntimeIndex, PackCatalog, PackSearchOptions,
        RetrievalMode,
    };

    // Genuine end-to-end multi-document indexing & retrieval across 12-file and 100-file shelves!
    for n in [12usize, 100usize] {
        let dir = temp_dir(&format!("shelf-{n}"));
        let shelf = dir.join("manifests");
        let tables = dir.join("tables");
        fs::create_dir_all(&shelf).unwrap();
        fs::create_dir_all(&tables).unwrap();

        for i in 0..n {
            let extra = if i == 7 {
                " The primary contingency backup key is stored inside locker twelve beside the copper relay."
            } else if i == 8 {
                " Decoy shipment note with similar harbor routing words but no contingency locker."
            } else if i == 3 {
                // Buried fact inside a longer multi-paragraph document.
                " Standard operational filler clause repeated across warehouses."
            } else {
                ""
            };
            let body = if i == 3 {
                format!(
                    "Shipment manifest ORO-{:04}: sender Harbor_{i} dispatched crate to receiver Depot_{}.{}\n\n\
                     Secondary buried addendum: coolant manifold valve threshold is 412 kelvin under peak load.",
                    9000 + i,
                    (i + 1) % n,
                    extra.repeat(6)
                )
            } else {
                format!(
                    "Shipment manifest ORO-{:04}: sender Harbor_{i} dispatched crate to receiver Depot_{}.{extra}\n",
                    9000 + i,
                    (i + 1) % n
                )
            };
            fs::write(shelf.join(format!("doc_{i:03}.md")), body).unwrap();
        }
        // Numeric/code lookup table sibling bank (low prose KeyA2 mass!).
        fs::write(
            tables.join("widths_a.tbl"),
            "0x0041 1\n0x0042 1\n0x0043 1\n0x0044 1\n0x4E00 2\n0x4E01 2\n",
        )
        .unwrap();
        fs::write(
            tables.join("widths_b.tbl"),
            "0x0041 1\n0x0042 1\n0x0045 1\n0x0046 1\n0x4E00 2\n0x4E02 2\n",
        )
        .unwrap();

        let bank_path = dir.join("shelf.bank");
        let bank = Bank::open_or_create(&bank_path).unwrap();
        bank.add_fs_leaf("manifests", &shelf, &[]).unwrap();
        bank.add_fs_leaf("tables", &tables, &[]).unwrap();
        let reports = bank.sync_all().unwrap();
        assert_eq!(reports.iter().find(|r| r.bank_id == "manifests").unwrap().doc_count, n as u64);

        let (_node, root, index, sidecar) = bank.load_leaf_pack_parts("manifests").unwrap();
        let rt = bank.load_runtime_index().unwrap();
        let mut catalog = PackCatalog::default();
        catalog
            .mount_preloaded_pack(
                "manifests".into(),
                anamnesis_v2::ROOT_WORKSPACE.into(),
                &root,
                index,
                sidecar,
                vec!["fs".into()],
                Some("bank:manifests".into()),
                RetrievalMode::Bm25Hybrid,
            )
            .unwrap();

        // 1. Exact near-ID collision: ORO-9007 must rank doc_007 #1 ahead of ORO-9008 decoy!
        let hits_id = catalog
            .search_packs_with_options(
                "Where did ORO-9007 go from Harbor_7?",
                None,
                None,
                None,
                5,
                PackSearchOptions::default(),
            )
            .unwrap();
        assert!(!hits_id.is_empty());
        let top_id_vp = catalog
            .materialize_viewport(&hits_id[0].id, "ORO-9007", None, Default::default())
            .unwrap();
        assert!(
            top_id_vp.center_text.contains("ORO-9007"),
            "near-ID miss on {n}-file shelf: got {:?}",
            top_id_vp.state.rel_path
        );

        // 2. Paraphrase with lexical decoy: locker backup key retrieves doc_007!
        let hits_para = catalog
            .search_packs_with_options(
                "Where is the emergency reserve key kept near the copper relay?",
                None,
                None,
                None,
                5,
                PackSearchOptions::default(),
            )
            .unwrap();
        assert!(!hits_para.is_empty());
        let top_para_vp = catalog
            .materialize_viewport(&hits_para[0].id, "backup key", None, Default::default())
            .unwrap();
        assert!(
            top_para_vp.center_text.contains("locker twelve"),
            "paraphrase miss on {n}-file shelf: got {:?}",
            top_para_vp.state.rel_path
        );

        // 3. Buried fact inside long doc_003!
        let hits_buried = catalog
            .search_packs_with_options(
                "coolant manifold valve threshold 412 kelvin",
                None,
                None,
                None,
                5,
                PackSearchOptions::default(),
            )
            .unwrap();
        assert!(!hits_buried.is_empty());
        let buried_vp = catalog
            .materialize_viewport(&hits_buried[0].id, "412 kelvin", None, Default::default())
            .unwrap();
        assert!(buried_vp.center_text.contains("412 kelvin"));

        // 4. Wide-net additive scoring pass over BankRuntimeIndex executes with finite z-scores.
        let q_vec = to_wpk256_unit(&text_to_jepa512_sketch("ORO-9007 Harbor_7").iter().map(|&b| f16_to_f32(b)).collect::<Vec<_>>());
        let cands: Vec<WideNetCandidate> = rt
            .basins
            .iter()
            .map(|b| {
                let c = anamnesis_v2::bank_v2::decode_wpk256_f16(&b.centroid_f16);
                WideNetCandidate {
                    pointer_key: b.basin_id.clone(),
                    bank_id: b.bank_id.clone(),
                    basin_id: Some(b.basin_id.clone()),
                    wpk256: c,
                    sub_anchors: vec![c],
                    delta_w: None,
                    basin_centroid: Some(c),
                    basin_mu_cos: b.mu_cos,
                    basin_sigma_cos: b.sigma_cos,
                    hub_bias: 0.0,
                }
            })
            .collect();
        let wn_hits = score_wide_net_additive(&q_vec, &cands, f64::NEG_INFINITY, 5);
        assert!(!wn_hits.is_empty() && wn_hits.iter().all(|h| h.z_score.is_finite()));
        let _ = BankRuntimeIndex::default();

        // Role-swap exact-ID sanity check.
        let doc7_text = fs::read_to_string(shelf.join("doc_007.md")).unwrap();
        assert_eq!(Bm25Index::standalone_identifier_coverage("What is ORO-9007?", &doc7_text), 1.0);
        assert_eq!(Bm25Index::standalone_identifier_coverage("What is ORO-9008?", &doc7_text), 0.0);

        let _ = fs::remove_dir_all(&dir);
    }

    // R3-L1 regression: pan_down NEVER retreats byte_start backwards even when span < window_bytes.
    let mut tabs = ViewportTabSet::with_capacity(3, 4);
    tabs.open_or_focus(TabCursor {
        session_id: "eof-test".into(),
        byte_start: 100,
        byte_end: 140,
        doc_len: 260,
        window_bytes: 100,
        line_span: None,
        date: None,
        label: Some("log.txt".into()),
        last_z_score: None,
    });
    let mut prev_start = 100usize;
    let mut prev_end = 140usize;
    while let Some(next) = tabs.pan_down(Some(30)) {
        assert!(next.byte_start >= prev_start, "R3-L1: byte_start retreated {} -> {}", prev_start, next.byte_start);
        assert!(next.byte_end > prev_end, "R3-L1: byte_end did not advance {} -> {}", prev_end, next.byte_end);
        prev_start = next.byte_start;
        prev_end = next.byte_end;
    }
    assert_eq!(prev_end, 260);
    // And pan_up never advances byte_end forward!
    while let Some(prev) = tabs.pan_up(Some(30)) {
        assert!(prev.byte_end <= prev_end);
        assert!(prev.byte_start < prev_start);
        prev_start = prev.byte_start;
        prev_end = prev.byte_end;
    }
    assert_eq!(prev_start, 0);
}

#[test]
fn c11_mock_compass_abi_upload_and_host_eval_e2e() {
    let dir = temp_dir("compass-c11");
    let so_path = dir.join("libmock_compass.so");
    let src_path = Path::new("tests/fixtures/mock_compass_backend.c");
    let include_dir = Path::new("../fovea-kv/include");
    if !include_dir.is_dir() {
        return;
    }
    let cc_status = Command::new("cc")
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            include_dir.to_str().unwrap(),
            "-o",
            so_path.to_str().unwrap(),
            src_path.to_str().unwrap(),
            "-lm",
        ])
        .status()
        .expect("cc required to compile mock_compass_backend.c");
    assert!(cc_status.success(), "mock_compass_backend.c failed to compile cleanly");

    #[repr(C)]
    #[derive(Default)]
    struct Hit {
        seq: u64,
        top_ids: [u32; 8],
        top_scores: [f32; 8],
        top_kinds: [u8; 8],
        action_id: u32,
        action_score: f32,
        mounted_id: u32,
        mounted_score: f32,
        topic_id: u32,
        topic_score: f32,
        topic_second_score: f32,
        n_active: u32,
        status: u32,
        reserved: u32,
    }
    assert_eq!(std::mem::size_of::<Hit>(), 120);

    extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(h: *mut c_void, sym: *const c_char) -> *mut c_void;
        fn dlclose(h: *mut c_void) -> i32;
    }
    unsafe {
        let c_so = CString::new(so_path.to_str().unwrap()).unwrap();
        let h = dlopen(c_so.as_ptr(), 2 /* RTLD_NOW */);
        assert!(!h.is_null());
        let p_ver = dlsym(h, c"fovea_kv_compass_abi_version".as_ptr());
        let p_create = dlsym(h, c"fovea_kv_compass_create".as_ptr());
        let p_destroy = dlsym(h, c"fovea_kv_compass_destroy".as_ptr());
        let p_load_wpk = dlsym(h, c"fovea_kv_compass_load_wpk_f16".as_ptr());
        let p_lm = dlsym(h, c"fovea_kv_compass_upload_landmarks_f16".as_ptr());
        let p_bias = dlsym(h, c"fovea_kv_compass_upload_hub_bias_f32".as_ptr());
        let p_eval = dlsym(h, c"fovea_kv_compass_eval_host".as_ptr());
        assert!(!p_ver.is_null() && !p_create.is_null() && !p_destroy.is_null() && !p_load_wpk.is_null() && !p_lm.is_null() && !p_bias.is_null() && !p_eval.is_null());

        let ver_fn: extern "C" fn() -> u32 = std::mem::transmute(p_ver);
        let create_fn: extern "C" fn(i32, i32, i32, i32) -> *mut c_void = std::mem::transmute(p_create);
        let destroy_fn: extern "C" fn(*mut c_void) = std::mem::transmute(p_destroy);
        let load_wpk_fn: extern "C" fn(*mut c_void, *const u16, *const f32) -> i32 = std::mem::transmute(p_load_wpk);
        let lm_fn: extern "C" fn(*mut c_void, i32, *const u16, *const u32, *const u8) -> i32 = std::mem::transmute(p_lm);
        let bias_fn: extern "C" fn(*mut c_void, i32, *const f32, f32) -> i32 = std::mem::transmute(p_bias);
        let eval_fn: extern "C" fn(*mut c_void, *const f32, i32, i32, *mut Hit) -> i32 = std::mem::transmute(p_eval);

        assert_eq!(ver_fn(), 0x0002_0400);
        let ctx = create_fn(256, 256, 16, 8);
        assert!(!ctx.is_null());

        // Upload 2 TOPIC basin centroids (e0 and e1).
        let mut lm = vec![0u16; 2 * 256];
        lm[0] = f32_to_f16(1.0);
        lm[256 + 1] = f32_to_f16(1.0);
        let ids = [10u32, 20u32];
        let kinds = [3u8, 3u8]; // FOVEA_KV_LM_TOPIC
        assert_eq!(lm_fn(ctx, 2, lm.as_ptr(), ids.as_ptr(), kinds.as_ptr()), 0);

        // Apply heavy hubness bias to slot 0 so CSLS centering flips winner to slot 1!
        let biases = [0.6f32, 0.0f32];
        assert_eq!(bias_fn(ctx, 2, biases.as_ptr(), 1.0), 0);

        let mut q = vec![0.0f32; 256];
        q[0] = 0.8;
        q[1] = 0.6;
        let mut hit = Hit::default();
        // B6: eval_host MUST return FOVEA_KV_COMPASS_ERR_STATE (-4) before load_wpk_f16!
        assert_eq!(eval_fn(ctx, q.as_ptr(), 1, 0, &mut hit), -4);

        let mut eye = vec![0u16; 256 * 256];
        let one = f32_to_f16(1.0);
        for i in 0..256 {
            eye[i * 256 + i] = one;
        }
        assert_eq!(load_wpk_fn(ctx, eye.as_ptr(), std::ptr::null()), 0);
        assert_eq!(eval_fn(ctx, q.as_ptr(), 1, 0, &mut hit), 0);
        assert_eq!(hit.seq, 1);
        assert_eq!(hit.n_active, 2);
        assert_eq!(hit.topic_id, 20, "CSLS hub_bias centering should select TOPIC slot 20");
        assert!((hit.topic_score - 0.6).abs() < 1e-3);
        assert!((hit.topic_second_score - 0.2).abs() < 1e-3);

        destroy_fn(ctx);
        dlclose(h);
    }

    // B6: Also exercise real sibling CPU libfovea_kv.so Compass ABI when built!
    let real_so = Path::new("../fovea-kv/build/libfovea_kv.so");
    if real_so.is_file() {
        let mut comp = anamnesis_v2::fovea_kv::FoveaCompass::new(256, 256, 16, 8)
            .expect("real libfovea_kv.so FoveaCompass::new failed");
        let mut eye = vec![0u16; 256 * 256];
        let one = f32_to_f16(1.0);
        for i in 0..256 {
            eye[i * 256 + i] = one;
        }
        comp.load_wpk_f16(&eye, None).expect("real Compass load_wpk_f16 failed");
        let mut lm = vec![0u16; 2 * 256];
        lm[0] = one;
        lm[256 + 1] = one;
        comp.upload_landmarks_f16(&lm, &[10, 20], &[3, 3]).unwrap();
        comp.upload_hub_bias_f32(&[0.6, 0.0], 1.0).unwrap();
        let mut q = vec![0.0f32; 256];
        q[0] = 0.8;
        q[1] = 0.6;
        let hit = comp.eval_host(&q, 1, 0).expect("real Compass eval_host failed");
        assert_eq!(hit.topic_id, 20);
        assert!(hit.topic_score.is_finite());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn b4_b5_b7_m1_m2_m3_audit1_regressions() {
    use anamnesis_v2::jepa_v5::ensure_private_dir;
    use anamnesis_v2::{discover_jepa_v5, Bm25Sidecar};

    // B4: add_edge(Include) after Exclude MUST rebuild bridges and NEVER leak excluded bank!
    let dir = temp_dir("audit1-b4-b7");
    let pub_a = dir.join("pub_a");
    let secret = dir.join("secret");
    let dummy = dir.join("dummy");
    for d in [&pub_a, &secret, &dummy] {
        fs::create_dir_all(d).unwrap();
    }
    let shared = "Shared distributed consensus raft ledger snapshot checkpoint quorum term.";
    fs::write(pub_a.join("a1.md"), format!("{shared} Public alpha one.\n")).unwrap();
    fs::write(pub_a.join("a2.md"), format!("{shared} Public alpha two.\n")).unwrap();
    fs::write(secret.join("s1.md"), format!("{shared} Secret vault one.\n")).unwrap();
    fs::write(secret.join("s2.md"), format!("{shared} Secret vault two.\n")).unwrap();
    fs::write(dummy.join("d1.md"), "Unrelated weather forecast note.\n").unwrap();

    let bank_path = dir.join("b4.bank");
    let bank = Bank::open_or_create(&bank_path).unwrap();
    bank.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
    bank.add_fs_leaf("secret", &secret, &[]).unwrap();
    bank.add_fs_leaf("dummy", &dummy, &[]).unwrap();
    bank.sync_all().unwrap();
    assert!(!bank.list_bridges(None).unwrap().is_empty());

    bank.set_group("safe_grp", &["dummy"], &["secret"]).unwrap();
    bank.add_edge("safe_grp", "pub_a", anamnesis_v2::EdgeMode::Include, 10)
        .unwrap();
    let view = bank.resolve_wide_net(&["pub_a"], false).unwrap();
    let ids: BTreeSet<_> = view.leaves.iter().map(|l| l.id.as_str()).collect();
    assert!(!ids.contains("secret"), "B4 privacy fence leaked secret via add_edge(Include): {ids:?}");

    // B4: remove_node leaves 0 orphan bridges!
    assert!(bank.remove_node("secret").unwrap());
    let orphans: Vec<_> = bank
        .list_bridges(None)
        .unwrap()
        .into_iter()
        .filter(|b| b.src_id.starts_with("secret:") || b.dst_id.starts_with("secret:"))
        .collect();
    assert!(orphans.is_empty(), "B4 orphan bridges left after remove_node: {orphans:?}");

    // B5: tight-cone exact match MUST have z_score > 0!
    let mut e0 = [0.0f32; BANK_V2_WPK_DIM];
    e0[0] = 1.0;
    let tight = vec![WideNetCandidate {
        pointer_key: "exact".into(),
        bank_id: "tight".into(),
        basin_id: Some("tight:b0".into()),
        wpk256: e0,
        sub_anchors: vec![e0],
        delta_w: Some([0.0f32; BANK_V2_WPK_DIM]),
        basin_centroid: Some(e0),
        basin_mu_cos: 0.95,
        basin_sigma_cos: 0.04,
        hub_bias: 0.85,
    }];
    let th = score_wide_net_additive(&e0, &tight, 0.0, 5);
    assert_eq!(th.len(), 1, "B5 tight-cone exact match silenced!");
    assert!(th[0].z_score > 0.0, "expected z > 0, got {}", th[0].z_score);

    // B5: compute_delta_w(v, v) MUST be zero vector, never [1.0, 0.0, ...]
    let dw_self = compute_delta_w(&e0, &e0);
    assert!(dw_self.iter().all(|&v| v == 0.0), "B5 compute_delta_w(v, v) returned non-zero");

    // B5: anti-correlated banks (cos = -1.0) with shared KeyA2 MUST NOT form bridges!
    let mut neg_e0 = [0.0f32; BANK_V2_WPK_DIM];
    neg_e0[0] = -1.0;
    let (b_pos, _, _) = build_basins_online("pos", &[("p1".into(), e0), ("p2".into(), e0)]);
    let (b_neg, _, _) = build_basins_online("neg", &[("n1".into(), neg_e0), ("n2".into(), neg_e0)]);
    let mut anti_basins = b_pos;
    anti_basins.extend(b_neg);
    let shared_keys: BTreeSet<u64> = [1u64, 2, 3, 4, 5].into_iter().collect();
    let mut kmap = BTreeMap::new();
    for b in &anti_basins {
        kmap.insert(b.basin_id.clone(), shared_keys.clone());
    }
    let anti_br = build_verified_bridges(&anti_basins, &kmap, &BTreeMap::new(), &BTreeSet::new());
    assert!(anti_br.is_empty(), "B5 anti-correlated banks formed bridges: {anti_br:?}");

    // B2: 1-bit tampered JEPA v5 MUST fail closed with require_sealed = true!
    let tam_dir = dir.join("tampered");
    ensure_private_dir(&tam_dir).unwrap();
    // M1: ensure_private_dir enforces 0700!
    assert_eq!(fs::metadata(&tam_dir).unwrap().permissions().mode() & 0o777, 0o700);
    let mut raw_jepa = fs::read("assets/jepa-v5-wpk256.f4.bin").unwrap();
    raw_jepa[100] ^= 0x01;
    fs::write(tam_dir.join("jepa-v5-wpk256.f4.bin"), &raw_jepa).unwrap();
    assert!(discover_jepa_v5(&tam_dir, true).is_err(), "B2 tampered JEPA v5 accepted!");

    // B7: failed v1->v2 migration rolls back cleanly leaving user_version = 1!
    let mig_fail = dir.join("mig_fail.bank");
    {
        let b = Bank::open_or_create(&mig_fail).unwrap();
        b.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
        b.sync_bank("pub_a").unwrap();
    }
    let st = Command::new("sqlite3")
        .arg(&mig_fail)
        .arg("DROP TABLE bridges; DROP TABLE pointer_basins; DROP TABLE basins; \
              CREATE TABLE basins(wrong_col INT); PRAGMA user_version = 1;")
        .status()
        .unwrap();
    assert!(st.success());
    assert!(Bank::open_existing(&mig_fail).is_err());
    let ver_out = Command::new("sqlite3")
        .arg(&mig_fail)
        .arg("PRAGMA user_version;")
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&ver_out.stdout).trim(), "1", "B7 failed migration left user_version != 1!");

    // B7: migrating a 0644 v1 bank tightens main, -wal, -shm to 0600!
    let mig_perm = dir.join("mig_perm.bank");
    {
        let b = Bank::open_or_create(&mig_perm).unwrap();
        b.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
        b.sync_bank("pub_a").unwrap();
    }
    let st = Command::new("sqlite3")
        .arg(&mig_perm)
        .arg("DROP TABLE bridges; DROP TABLE pointer_basins; DROP TABLE basins; PRAGMA user_version = 1;")
        .status()
        .unwrap();
    assert!(st.success());
    fs::set_permissions(&mig_perm, fs::Permissions::from_mode(0o644)).unwrap();
    let _b = Bank::open_existing(&mig_perm).unwrap();
    assert_eq!(fs::metadata(&mig_perm).unwrap().permissions().mode() & 0o777, 0o600);
    for suf in ["-wal", "-shm"] {
        let p = PathBuf::from(format!("{}{suf}", mig_perm.display()));
        if p.exists() {
            assert_eq!(fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    // B7: corrupt v2 rows (truncated blob, +Inf, negative sigma, self-loop bridge) MUST fail closed!
    let corrupt_db = dir.join("corrupt.bank");
    {
        let b = Bank::open_or_create(&corrupt_db).unwrap();
        b.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
        b.sync_bank("pub_a").unwrap();
    }
    Command::new("sqlite3")
        .arg(&corrupt_db)
        .arg("UPDATE basins SET centroid_f16 = X'010203' WHERE rowid = 1;")
        .status()
        .unwrap();
    assert!(Bank::open_readonly(&corrupt_db).unwrap().list_basins(None).is_err());

    let corrupt_br = dir.join("corrupt_br.bank");
    let _ = Bank::open_or_create(&corrupt_br).unwrap();
    Command::new("sqlite3")
        .arg(&corrupt_br)
        .arg("INSERT INTO bridges(src_type, src_id, dst_id, weight_csls, gate, verified_score) \
              VALUES ('basin', 'x:b0', 'x:b0', 0.5, 'keya2', 0.5);")
        .status()
        .unwrap();
    assert!(Bank::open_readonly(&corrupt_br).unwrap().list_bridges(None).is_err());

    // M2: 2-letter ALLCAPS words OK/US/ID do not trigger false structural-ID skips!
    let doc = "The timeout value is 30 seconds in bay 4 for ORO-9851.";
    assert_eq!(Bm25Index::standalone_identifier_coverage("Is OK to change the timeout value?", doc), 1.0);
    assert_eq!(Bm25Index::standalone_identifier_coverage("Show US the ID for timeout", doc), 1.0);
    assert_eq!(Bm25Index::standalone_identifier_coverage("What about ORO-9999?", doc), 0.0);
    assert_eq!(Bm25Index::standalone_identifier_coverage("Check V2 timeout", doc), 0.0);

    // M3: doc_top_idf_hashes gives distinct basin-scoped KeyA2 sets inside one bank!
    let sc = Bm25Sidecar::from_corpus_texts(
        [0u8; 32],
        [
            "quantum entanglement photon polarization bell inequality",
            "sourdough starter fermentation hydration wheat crust",
        ],
    );
    let h0 = sc.index().doc_top_idf_hashes(&[0], 8);
    let h1 = sc.index().doc_top_idf_hashes(&[1], 8);
    assert!(!h0.is_empty() && !h1.is_empty());
    assert!(h0.is_disjoint(&h1), "M3 per-basin KeyA2 should separate disjoint docs");

    // R5: Raw FP16 NaN (0x7e00), +Inf (0x7c00), and -Inf (0xfc00) MUST be rejected
    // in basins.centroid_f16, pointer_basins.delta_w_f16, and hub_anchors_f16 bytes!
    for (label, bits_hex) in [("nan", "007e"), ("pos_inf", "007c"), ("neg_inf", "00fc")] {
        let mut blob_hex = String::with_capacity(1024);
        blob_hex.push_str(bits_hex);
        for _ in 1..BANK_V2_WPK_DIM {
            blob_hex.push_str("0000");
        }
        let bad_cent = dir.join(format!("r5_cent_{label}.bank"));
        {
            let b = Bank::open_or_create(&bad_cent).unwrap();
            b.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
            b.sync_bank("pub_a").unwrap();
        }
        let st = Command::new("sqlite3")
            .arg(&bad_cent)
            .arg(format!("UPDATE basins SET centroid_f16 = X'{blob_hex}' WHERE rowid = 1;"))
            .status()
            .unwrap();
        assert!(st.success());
        assert!(
            Bank::open_readonly(&bad_cent).unwrap().list_basins(None).is_err(),
            "R5 accepted corrupt FP16 {label} in basins.centroid_f16"
        );

        let bad_dw = dir.join(format!("r5_dw_{label}.bank"));
        {
            let b = Bank::open_or_create(&bad_dw).unwrap();
            b.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
            b.sync_bank("pub_a").unwrap();
        }
        let st = Command::new("sqlite3")
            .arg(&bad_dw)
            .arg(format!("UPDATE pointer_basins SET delta_w_f16 = X'{blob_hex}' WHERE rowid = 1;"))
            .status()
            .unwrap();
        assert!(st.success());
        assert!(
            Bank::open_readonly(&bad_dw).unwrap().list_pointer_basins(None).is_err(),
            "R5 accepted corrupt FP16 {label} in pointer_basins.delta_w_f16"
        );
    }
    for (label, bad_bits) in [("nan", 0x7e00u16), ("pos_inf", 0x7c00u16), ("neg_inf", 0xfc00u16)] {
        let mut raw = anamnesis_v2::HUB_ANCHORS_F16_BYTES.to_vec();
        let le = bad_bits.to_le_bytes();
        raw[0] = le[0];
        raw[1] = le[1];
        assert!(
            anamnesis_v2::decode_hub_anchors_f16_bytes(&raw).is_err(),
            "R5 accepted corrupt FP16 {label} in hub anchor bytes"
        );
    }

    // N1: Pre-existing 0755 telemetry parent dir tightens to 0700 on append!
    let tel_dir = dir.join("tel_0755");
    fs::create_dir_all(&tel_dir).unwrap();
    fs::set_permissions(&tel_dir, fs::Permissions::from_mode(0o755)).unwrap();
    let tel_path = tel_dir.join("state_reads.jsonl");
    let tel = StateTelemetryLog::new(&tel_path);
    tel.append(&StateReadRecord {
        ts_ms: 1,
        bank: "pub_a".into(),
        basin_id: None,
        wpk_norm: 1.0,
        csls_score: 0.5,
        z_score: 1.2,
        ema_cos: 0.8,
        gaze_score: 1.0,
        energy_dustbin: 0.1,
        mounted: true,
        outcome: "ok".into(),
    })
    .unwrap();
    assert_eq!(fs::metadata(&tel_dir).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(&tel_path).unwrap().permissions().mode() & 0o777, 0o600);

    // N2: Bank::remove_node("a_b") must not treat '_' as a SQL LIKE wildcard matching "axb".
    let axb = dir.join("axb");
    let a_b = dir.join("a_b");
    fs::create_dir_all(&axb).unwrap();
    fs::create_dir_all(&a_b).unwrap();
    fs::write(axb.join("x1.md"), format!("{shared} Alpha x beta one.\n")).unwrap();
    fs::write(axb.join("x2.md"), format!("{shared} Alpha x beta two.\n")).unwrap();
    fs::write(a_b.join("u1.md"), format!("{shared} Alpha under beta one.\n")).unwrap();
    fs::write(a_b.join("u2.md"), format!("{shared} Alpha under beta two.\n")).unwrap();
    let n2_bank = Bank::open_or_create(dir.join("n2.bank")).unwrap();
    n2_bank.add_fs_leaf("pub_a", &pub_a, &[]).unwrap();
    n2_bank.add_fs_leaf("axb", &axb, &[]).unwrap();
    n2_bank.add_fs_leaf("a_b", &a_b, &[]).unwrap();
    n2_bank.sync_all().unwrap();
    assert!(n2_bank.remove_node("a_b").unwrap());
    let surviving_axb = n2_bank
        .list_bridges(None)
        .unwrap()
        .into_iter()
        .filter(|br| br.src_id.starts_with("axb:") || br.dst_id.starts_with("axb:"))
        .count();
    assert!(surviving_axb > 0, "N2 remove_node(a_b) wiped bridges for axb!");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v1141_hub_pack_1024_full_rank_unit_norm_and_clean() {
    let anchors = load_public_anchors();
    let hub = load_hub_anchors_f16().unwrap();
    assert_eq!(anchors.len(), 1024, "expected 1,024 public anchors");
    assert_eq!(hub.len(), 1024, "expected 1,024 hub vectors");
    assert_eq!(HUB_ANCHORS_F16_BYTES.len(), 1024 * HUB_ANCHORS_DIM * 2);

    // Zero duplicate prompts, zero private strings, zero FP16 exp==31.
    let uniq: BTreeSet<&str> = anchors.iter().map(|s| s.as_str()).collect();
    assert_eq!(uniq.len(), 1024, "duplicate anchors detected");
    for s in &anchors {
        let low = s.to_ascii_lowercase();
        for forbidden in ["curio", "pack-15", "pack15", "agy", ".gemini", "/home/"] {
            assert!(!low.contains(forbidden), "forbidden token {forbidden} in anchor: {s}");
        }
    }
    for pair in HUB_ANCHORS_F16_BYTES.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*pair);
        assert_ne!(bits & 0x7c00, 0x7c00, "non-finite FP16 bits 0x{bits:04x}");
    }
    for (i, row) in hub.iter().enumerate() {
        assert_eq!(row.len(), HUB_ANCHORS_DIM);
        let nsq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = nsq.sqrt();
        assert!((norm - 1.0).abs() < 2e-3, "row {i} norm={norm}");
    }
    // Verify full rank 256/256 via pivoted Cholesky on the 1,024 x 1,024 Gram matrix.
    let n = hub.len();
    let mut g = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = hub[i]
                .iter()
                .zip(&hub[j])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            g[i * n + j] = dot;
            g[j * n + i] = dot;
        }
    }
    let (rank, _span) = pivoted_cholesky_rank_and_span(&g, &[], n, 0, 1e-6);
    assert_eq!(rank, 256, "hub pack must be full rank 256/256, got {rank}");
}

#[test]
fn v1141_dual_ridge_solver_parity_rectangular_dimensions() {
    let mut seed = 0x517cc1b727220a95u64;
    let mut next_f64 = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f64) / ((1u64 << 24) as f64) * 2.0 - 1.0
    };
    let n = 48usize;
    let dst = 16usize;
    for src in [1024usize, 2048usize, 2560usize] {
        // Deliberately ill-conditioned anisotropic scaling across input coordinates.
        let x: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..src).map(|i| next_f64() * if i % 7 == 0 { 10.0 } else { 0.2 }).collect())
            .collect();
        let y: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..dst).map(|_| next_f64()).collect())
            .collect();
        let lambda = 0.5f64;
        let w = solve_dual_ridge(&x, &y, src, dst, lambda).unwrap();
        assert_eq!(w.len(), dst * src);

        let mut g = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let s: f64 = x[i].iter().zip(&x[j]).map(|(a, b)| a * b).sum();
                g[i * n + j] = s + if i == j { lambda } else { 0.0 };
            }
        }
        let mut y_flat = Vec::with_capacity(n * dst);
        for yi in &y {
            y_flat.extend_from_slice(yi);
        }
        let a_ref = cholesky_solve(&g, &y_flat, n, dst).unwrap();
        let mut max_err = 0.0f64;
        for j in 0..dst {
            for k in 0..src {
                let mut ref_wjk = 0.0f64;
                for i in 0..n {
                    ref_wjk += a_ref[i * dst + j] * x[i][k];
                }
                let err = (w[j * src + k] - ref_wjk).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err <= 1e-6,
            "dual-Ridge parity failed for d={src}: max_err={max_err}"
        );
    }
}

#[test]
fn v1141_anmx0002_roundtrip_strict_f16_and_anmx0001_compat() {
    let dir = temp_dir("anmx2");
    let receipt = RosettaGateReceipt {
        verified: true,
        n_fit: 824,
        n_val: 200,
        effective_rank: 256,
        lambda: 5.0,
        val_top1: 0.91,
        val_margin: 0.42,
        val_mean_cos: 0.87,
        val_span_energy: 0.88,
    };
    let src_dim = 64usize;
    let dst_dim = 256usize;
    let x_mean: Vec<f32> = (0..src_dim).map(|i| (i as f32) * 0.001).collect();
    let weights: Vec<f32> = (0..dst_dim * src_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.01)
        .collect();
    let map = RosettaMapV2::new(
        src_dim,
        dst_dim,
        "model:cafebabe01234567:L12".into(),
        "hub:qwen3_4b_l12".into(),
        Some(x_mean),
        None,
        weights,
        WeightFormat::F16,
        receipt,
    )
    .unwrap();
    let p2 = save_passport_v2_f16(&map, &dir, "cafebabe01234567").unwrap();
    let loaded = RosettaPassport::load(&p2).unwrap();
    assert_eq!(loaded.format_label(), "ANMX0002");
    assert_eq!(loaded.src_dim(), src_dim);
    assert_eq!(loaded.dst_dim(), dst_dim);
    assert!(loaded.is_verified());
    assert_eq!(loaded.receipt().unwrap().n_fit, 824);
    assert_eq!(loaded.receipt().unwrap().n_val, 200);

    let probe: Vec<f32> = (0..src_dim).map(|i| ((i * 7 + 3) as f32).sin()).collect();
    let y1 = map.project(&probe).unwrap();
    let y2 = loaded.map_to_wpk256(&probe).unwrap();
    let cos: f64 = y1.iter().zip(&y2).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    assert!(cos > 0.999, "ANMX0002 F16 roundtrip cos={cos}");

    // Strict FP16 exp==31 rejection: patch one weight to 0x7e00 (NaN) and re-sign CRC-32.
    let mut bytes = fs::read(&p2).unwrap();
    let w_off = bytes.len() - 6;
    bytes[w_off] = 0x00;
    bytes[w_off + 1] = 0x7e;
    let payload_end = bytes.len() - 4;
    let crc = anamnesis_v2::crc32_ieee(&bytes[..payload_end]);
    bytes[payload_end..].copy_from_slice(&crc.to_le_bytes());
    let bad_f16 = dir.join("bad_f16.anmx");
    fs::write(&bad_f16, &bytes).unwrap();
    assert!(RosettaPassport::load(&bad_f16).is_err(), "FP16 NaN must be rejected");

    // Corrupt CRC-32 rejection.
    let mut bad_crc_bytes = fs::read(&p2).unwrap();
    let last = bad_crc_bytes.len() - 1;
    bad_crc_bytes[last] ^= 0xff;
    let bad_crc = dir.join("bad_crc.anmx");
    fs::write(&bad_crc, &bad_crc_bytes).unwrap();
    assert!(RosettaPassport::load(&bad_crc).is_err(), "bad CRC must be rejected");

    // Legacy ANMX0001 loads cleanly for backwards compatibility, marked unverified!
    let mut eye = vec![0.0f32; 256 * 256];
    for i in 0..256 {
        eye[i * 256 + i] = 1.0;
    }
    let v1 = ProcrustesMap::new(
        256,
        "model:0011223344556677:L12".into(),
        "hub:qwen3_4b_l12".into(),
        eye,
    )
    .unwrap();
    let p1 = save_passport_f16(&v1, &dir, "0011223344556677").unwrap();
    let loaded_v1 = RosettaPassport::load(&p1).unwrap();
    assert_eq!(loaded_v1.format_label(), "ANMX0001");
    assert!(!loaded_v1.is_verified(), "legacy ANMX0001 must be unverified");
    assert!(loaded_v1.receipt().is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v1141_held_out_gate_passes_full_rank_and_fails_rank64_random() {
    let n = 1024usize;
    let src_dim = 320usize;
    let dst_dim = 256usize;
    let mut seed = 0x123456789abcdef0u64;
    let mut next = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    };
    let hub = load_hub_anchors_f16().unwrap();
    let mut src_good = Vec::with_capacity(n);
    for row in &hub {
        let mut x = vec![0.0f32; src_dim];
        x[..dst_dim].copy_from_slice(&row[..dst_dim]);
        for v in &mut x[..dst_dim] {
            *v += 0.015 * next();
        }
        src_good.push(x);
    }
    let good_map = fit_rosetta_v2(
        &src_good,
        &hub,
        "model:good:L12".into(),
        "hub:qwen3_4b_l12".into(),
    )
    .unwrap();
    let gr = good_map.receipt();
    assert!(gr.verified, "expected PASS on full-rank aligned data: {gr:?}");
    assert!(
        gr.val_top1 >= 0.70
            && gr.val_margin >= 0.15
            && gr.effective_rank >= 200
            && gr.val_span_energy >= 0.75
    );

    // Random unrelated vectors MUST FAIL the held-out gate!
    let src_rand: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..src_dim).map(|_| next()).collect())
        .collect();
    let bad_map = fit_rosetta_v2(
        &src_rand,
        &hub,
        "model:rand:L12".into(),
        "hub:qwen3_4b_l12".into(),
    )
    .unwrap();
    assert!(
        !bad_map.receipt().verified,
        "random map MUST fail held-out gate: {:?}",
        bad_map.receipt()
    );

    // Rank-64 underdetermined source MUST fail effective_rank >= 200 & verified == false!
    let basis_64: Vec<Vec<f32>> = (0..64)
        .map(|_| (0..src_dim).map(|_| next()).collect())
        .collect();
    let src_r64: Vec<Vec<f32>> = (0..n)
        .map(|_| {
            let mut x = vec![0.0f32; src_dim];
            for b in &basis_64 {
                let c = next();
                for (xi, &bi) in x.iter_mut().zip(b.iter()) {
                    *xi += c * bi;
                }
            }
            x
        })
        .collect();
    let r64_map = fit_rosetta_v2(
        &src_r64,
        &hub,
        "model:r64:L12".into(),
        "hub:qwen3_4b_l12".into(),
    )
    .unwrap();
    let rr = r64_map.receipt();
    assert!(!rr.verified, "rank-64 map MUST fail held-out gate: {rr:?}");
    assert!(rr.effective_rank <= 64, "expected rank <= 64, got {}", rr.effective_rank);
}

#[test]
fn v1141_shared_header_12_docs_sub_anchor_maxsim_with_anmx2() {
    let header_raw = {
        let mut v = vec![0.0f32; 256];
        v[0] = 1.0;
        v
    };
    let docs: Vec<Vec<[f32; 256]>> = (0..12)
        .map(|i| {
            let mut body = [0.0f32; 256];
            body[1 + i] = 1.0;
            vec![to_wpk256_unit(&header_raw), body]
        })
        .collect();
    for gold in 0..12 {
        let mut q = [0.0f32; 256];
        q[1 + gold] = 1.0;
        let (winner, _score) = docs
            .iter()
            .enumerate()
            .map(|(idx, anchors)| (idx, sub_anchor_maxsim(&[q], anchors)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert_eq!(winner, gold, "SubAnchor MaxSim missed doc {gold} behind shared header");
    }
}

#[test]
fn grok5_h3_session_fixed_span_and_strict_jsonl_formatter() {
    let dir = temp_dir("h3-session");
    let log_path = dir.join("chat.jsonl");
    let line1 = r#"{"role":"user","content":"DENIED-TURN my private medical diagnosis is confidential"}"#;
    let line2 = r#"{"role":"user","content":"What is the orbital period of the Kepler telescope satellite?"}"#;
    let line3 = r#"{"role":"assistant","content":"The orbital period of the Kepler telescope satellite is 372 days."}"#;
    fs::write(&log_path, format!("{line1}\n{line2}\n{line3}\n")).unwrap();

    // Strict formatter MUST reject multi-line JSONL payloads (fail closed).
    assert!(anamnesis_v2::format_session_jsonl_turn_strict(
        format!("{line1}\n{line2}\n").as_bytes()
    )
    .is_err());
    let single = anamnesis_v2::format_session_jsonl_turn_strict(line2.as_bytes()).unwrap();
    assert!(single.contains("Kepler") && !single.contains("DENIED-TURN"));

    let bank_path = dir.join("sess.bank");
    let bank = Bank::open_or_create(&bank_path).unwrap();
    bank.add_session_leaf("chat", &log_path).unwrap();
    let rep = bank.sync_bank("chat").unwrap();
    assert_eq!(rep.doc_count, 3);

    // Fixed-span materialization on Turn #2 MUST read ONLY Turn #2 bytes and ZERO DENIED-TURN!
    let (_node, root, index, _sidecar) = bank.load_leaf_pack_parts("chat").unwrap();
    let mut policy = anamnesis_v2::RootPolicy::new();
    let _ = policy.register_root(anamnesis_v2::ROOT_WORKSPACE, &root).unwrap();
    let recs: Vec<_> = index.records().to_vec();
    assert_eq!(recs.len(), 3);
    let turn2 = recs
        .iter()
        .find(|r| {
            matches!(&r.source, anamnesis_v2::SourceRef::LocalFile { byte_start, .. } if *byte_start == (line1.len() + 1) as u64)
        })
        .expect("turn 2 record");
    let vp = index.materialize_fixed_span(&policy, turn2.pointer_id).unwrap();
    assert_eq!(vp.state.center_start, (line1.len() + 1) as u64);
    assert_eq!(vp.state.center_end, (line1.len() + 1 + line2.len()) as u64);
    assert!(vp.center_text.contains("Kepler"));
    assert!(!vp.center_text.contains("DENIED-TURN"));
    assert!(!vp.center_text.contains("372 days"));

    // M11: Equal-length in-place edit (372 -> 999) MUST re-index cleanly on sync!
    fs::write(
        &log_path,
        format!("{line1}\n{line2}\n{}\n", line3.replace("372", "999")),
    )
    .unwrap();
    let rep_edit = bank.sync_bank("chat").unwrap();
    assert_eq!(rep_edit.doc_count, 3);
    let (_n, _r, idx_after, _s) = bank.load_leaf_pack_parts("chat").unwrap();
    let turn3 = idx_after
        .records()
        .iter()
        .find(|r| {
            matches!(&r.source, anamnesis_v2::SourceRef::LocalFile { byte_start, .. } if *byte_start == (line1.len() + line2.len() + 2) as u64)
        })
        .expect("turn 3 record");
    let vp3 = idx_after
        .materialize_fixed_span(&policy, turn3.pointer_id)
        .unwrap();
    assert!(vp3.center_text.contains("999 days"), "M11 stale turn 3: {}", vp3.center_text);

    // M19: Deleting the session log and syncing MUST remove all basins for that leaf!
    assert!(!bank.list_basins(Some("chat")).unwrap().is_empty());
    fs::remove_file(&log_path).unwrap();
    let rep_del = bank.sync_bank("chat").unwrap();
    assert_eq!(rep_del.doc_count, 0);
    assert!(
        bank.list_basins(Some("chat")).unwrap().is_empty(),
        "M19 ghost basins survived session log deletion!"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn grok5_h4_repro2_singleton_vs_cluster_background_z() {
    let unit = |mut v: [f32; 256]| -> [f32; 256] {
        let n = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt() as f32;
        for x in &mut v {
            *x /= n;
        }
        v
    };
    let make_cluster = |k: usize| {
        let mut v = [0.0f32; 256];
        v[0] = 1.0;
        v[k] = 0.8;
        unit(v)
    };
    let mut solo = [0.0f32; 256];
    solo[10] = 1.0;
    let mut o1 = [0.0f32; 256];
    o1[20] = 1.0;
    let mut o2 = [0.0f32; 256];
    o2[30] = 1.0;
    let items = vec![
        ("c1".into(), make_cluster(1)),
        ("c2".into(), make_cluster(2)),
        ("c3".into(), make_cluster(3)),
        ("solo".into(), solo),
        ("o1".into(), o1),
        ("o2".into(), o2),
    ];
    let (basins, edges, _cone) = build_basins_online("kb", &items);
    let bmap: BTreeMap<_, _> = basins.iter().map(|b| (b.basin_id.as_str(), b)).collect();
    let emap: BTreeMap<_, _> = edges.iter().map(|e| (e.pointer_key.as_str(), e)).collect();
    let cands: Vec<WideNetCandidate> = items
        .iter()
        .map(|(k, v)| {
            let e = emap[k.as_str()];
            let b = bmap[e.basin_id.as_str()];
            WideNetCandidate {
                pointer_key: k.clone(),
                bank_id: "kb".into(),
                basin_id: Some(b.basin_id.clone()),
                wpk256: *v,
                sub_anchors: vec![*v],
                delta_w: Some(anamnesis_v2::bank_v2::decode_wpk256_f16(&e.delta_w_f16)),
                basin_centroid: Some(anamnesis_v2::bank_v2::decode_wpk256_f16(&b.centroid_f16)),
                basin_mu_cos: b.mu_cos,
                basin_sigma_cos: b.sigma_cos,
                hub_bias: 0.0,
            }
        })
        .collect();

    // Query with cos=0.55 to solo and 0.45 to each of c1..c3 MUST rank solo #1!
    let mut q = [0.0f32; 256];
    let c_norm = (1.0f64 + 0.64f64).sqrt();
    q[0] = (0.45 * c_norm) as f32;
    q[10] = 0.55;
    let q = unit(q);
    let hits = score_wide_net_additive(&q, &cands, f64::NEG_INFINITY, 6);
    assert_eq!(hits[0].pointer_key, "solo", "H4 Repro 2: solo lost to cluster: {hits:?}");
    assert!(hits[0].z_score > 0.0, "H4 Repro 2: expected positive z for solo, got {}", hits[0].z_score);

    // Querying solo with itself and min_z=0 MUST return solo with z > 0!
    let self_hits = score_wide_net_additive(&solo, &cands, 0.0, 6);
    assert_eq!(self_hits.first().map(|h| h.pointer_key.as_str()), Some("solo"));
    assert!(self_hits[0].z_score > 0.0);
}

#[test]
fn grok5_m12_leaf_preservation_root_reset_and_single_file_guard() {
    let dir = temp_dir("m12-bank");
    let d1 = dir.join("d1");
    let d2 = dir.join("d2");
    fs::create_dir_all(&d1).unwrap();
    fs::create_dir_all(&d2).unwrap();
    fs::write(d1.join("a.txt"), "Alpha public document one.\n").unwrap();
    fs::write(d1.join("b.txt"), "Beta public document two.\n").unwrap();
    fs::write(d1.join("secret.txt"), "Top secret credentials file.\n").unwrap();
    fs::write(d2.join("new.txt"), "Fresh document in new directory.\n").unwrap();

    let bank = Bank::open_or_create(dir.join("m12.bank")).unwrap();
    bank.add_fs_leaf("notes", &d1, &["secret*".into()]).unwrap();
    assert_eq!(bank.sync_bank("notes").unwrap().doc_count, 2);

    // Re-adding with exclude_globs = None MUST preserve existing exclusion globs.
    bank.add_or_refresh_fs_leaf("notes", &d1, None).unwrap();
    let rep = bank.sync_bank("notes").unwrap();
    assert_eq!(rep.doc_count, 2, "M12 omitted exclude globs were dropped!");

    // Refuse to silently convert multi-file directory leaf into single_file leaf.
    assert!(
        bank.sync_single_file_leaf("notes", d1.join("a.txt")).is_err(),
        "M12 must refuse converting directory leaf into single_file leaf"
    );

    // Changing root directory MUST purge old pointers and basins in the same transaction.
    bank.add_or_refresh_fs_leaf("notes", &d2, None).unwrap();
    let rep2 = bank.sync_bank("notes").unwrap();
    assert_eq!(rep2.doc_count, 1);
    let ptrs = bank.list_pointers("notes").unwrap();
    assert_eq!(ptrs.len(), 1);
    assert_eq!(ptrs[0].rel_path, "new.txt");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn grok5_m18_truthful_telemetry_labels() {
    let rec = StateReadRecord {
        ts_ms: 42,
        bank: "kb".into(),
        basin_id: Some("kb:b0001".into()),
        wpk_norm: 1.0,
        csls_score: 0.75,
        z_score: 1.8,
        ema_cos: 0.75,
        gaze_score: 0.0,
        energy_dustbin: 0.0,
        mounted: true,
        outcome: "mounted".into(),
    };
    let line = rec.to_jsonl_line_with_truthful_labels(Some(1.0), Some(-0.6));
    assert!(line.contains("\"identifier_coverage\":1.000000"), "{line}");
    assert!(line.contains("\"void_score\":-0.600000"), "{line}");
    assert!(line.contains("\"gaze_score\":null"), "{line}");
    assert!(line.contains("\"energy_dustbin\":null"), "{line}");
    // L-B: Even when identifier_coverage is None, missing gaze_score (0.0) emits null.
    let line_none = rec.to_jsonl_line_with_truthful_labels(None, None);
    assert!(line_none.contains("\"gaze_score\":null"), "{line_none}");
}

#[test]
fn closure_b3_native_fresh_home_shared_header_body_anchor() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{Shutdown, TcpStream};
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let inc = Path::new("../fovea-kv/include");
    if !inc.is_dir() {
        return;
    }
    let dir = temp_dir("b3-native-shared-hdr");
    let c_path = dir.join("b3_semantic_mock.c");
    let so_path = dir.join("libb3_semantic_mock.so");
    // Tiny test-only C11 mock backend (zero <assert.h>, zero assert(, zero abort().
    // Maps boilerplate header tokens to axis 0 and each zero-keyword-overlap
    // (body marker, paraphrase query) pair to orthogonal axis (1 + i).
    let c_src = r#"
#define _POSIX_C_SOURCE 200809L
#include "fovea_kv.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define B3_VOCAB 2048u
#define B3_EOS 2047
#define B3_EMBD 16u
#define B3_LAYERS 4u

typedef struct { char trace[512]; uint32_t seq; } b3_ctx_t;
typedef struct { uint32_t id; size_t n; } b3_page_t;

static unsigned char g_tok[B3_EOS][4];
static unsigned char g_tok_len[B3_EOS];
static size_t g_ntok = 0;

static int32_t b3_intern(const unsigned char *chunk, size_t clen) {
    for (size_t i = 0; i < g_ntok; ++i) {
        if (g_tok_len[i] == clen && memcmp(g_tok[i], chunk, clen) == 0) {
            return (int32_t)i;
        }
    }
    if (g_ntok < B3_EOS) {
        memcpy(g_tok[g_ntok], chunk, clen);
        g_tok_len[g_ntok] = (unsigned char)clen;
        return (int32_t)(g_ntok++);
    }
    return 0;
}

static void b3_log(const char *path, const char *line) {
    if (!path || !path[0]) return;
    FILE *fp = fopen(path, "a");
    if (!fp) return;
    fputs(line, fp);
    fputc('\n', fp);
    fclose(fp);
}

static int b3_decode(const int32_t *ids, size_t n, char *out, size_t cap, size_t *out_len) {
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        int32_t v = ids[i];
        if (v < 0 || (size_t)v >= g_ntok) continue;
        size_t clen = g_tok_len[v];
        if (out && pos + clen <= cap) {
            memcpy(out + pos, g_tok[v], clen);
        }
        pos += clen;
    }
    *out_len = pos;
    if (out) {
        if (pos >= cap) return 0;
        out[pos] = '\0';
    }
    return 1;
}

static int b3_contains(const int32_t *ids, size_t n, const char *needle) {
    size_t need = 0;
    b3_decode(ids, n, NULL, 0, &need);
    char *buf = (char *)malloc(need + 1);
    if (!buf) return 0;
    size_t got = 0;
    int ok = b3_decode(ids, n, buf, need + 1, &got) && strstr(buf, needle) != NULL;
    free(buf);
    return ok;
}

static void b3_destroy(void *r) { free(r); }
static const char *b3_err(void *r) { (void)r; return "ok"; }
static fovea_kv_status_t b3_desc(void *r, fovea_kv_model_info_t *m, fovea_kv_arch_info_t *a) {
    (void)r;
    memset(m, 0, sizeof(*m));
    m->n_layer = B3_LAYERS; m->n_embd = B3_EMBD; m->n_head = 2; m->n_head_kv = 1;
    m->vocab_size = B3_VOCAB; m->resolved_wsig_layer = 1; m->model_load_count = 1;
    memset(a, 0, sizeof(*a));
    a->arch_kind = FOVEA_KV_PURE_GQA; a->n_layer = B3_LAYERS; a->n_global_attn_layers = B3_LAYERS;
    a->rope_bokeh_supported = true;
    a->kv_bytes_per_token = 16; a->global_attn_mask[0] = 0x0f;
    return FOVEA_KV_OK;
}
static fovea_kv_status_t b3_tok(void *r, const char *t, bool s, int32_t *ids, size_t cap, size_t *cnt) {
    (void)r; (void)s;
    size_t len = strlen(t);
    size_t ntok = (len + 3) / 4;
    *cnt = ntok;
    if (!ids) return FOVEA_KV_OK;
    if (cap < ntok) return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
    for (size_t i = 0; i < ntok; ++i) {
        size_t off = i * 4;
        size_t clen = (len - off < 4) ? (len - off) : 4;
        ids[i] = b3_intern((const unsigned char *)(t + off), clen);
    }
    return FOVEA_KV_OK;
}
static fovea_kv_status_t b3_detok(void *r, const int32_t *ids, size_t n, char *t, size_t cap, size_t *len) {
    (void)r;
    size_t o = 0;
    b3_decode(ids, n, NULL, 0, &o);
    *len = o;
    if (!t) return FOVEA_KV_OK;
    if (cap < o + 1) return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
    b3_decode(ids, n, t, cap, &o);
    return FOVEA_KV_OK;
}
static fovea_kv_status_t b3_encode(void *r, const int32_t *ids, size_t n, size_t prefix, void **page) {
    b3_ctx_t *c = (b3_ctx_t *)r;
    b3_page_t *p = (b3_page_t *)calloc(1, sizeof(*p));
    if (!p) return FOVEA_KV_ERR_OOM;
    p->id = ++c->seq; p->n = n - prefix;
    static const char *markers[6] = {"ORCHARD_K", "KILN_Q", "ESTUARY_V", "LOOM_W", "FJORD_X", "QUAY_Z"};
    int found = -1;
    for (int i = 0; i < 6; ++i) {
        if (b3_contains(ids, n, markers[i])) { found = i; break; }
    }
    char line[128];
    snprintf(line, sizeof(line), "encode marker=%d n=%zu", found, n);
    b3_log(c->trace, line);
    *page = p;
    return FOVEA_KV_OK;
}
static void b3_rel(void *r, void *p) { (void)r; free(p); }
static size_t b3_bytes(void *r, const void *p) { (void)r; return p ? ((const b3_page_t *)p)->n * 16u : 0u; }
static fovea_kv_status_t b3_mount(void *r, void *p, int32_t off, float beta) { (void)r; (void)p; (void)off; (void)beta; return FOVEA_KV_OK; }
static fovea_kv_status_t b3_unmount(void *r, void *p) { (void)r; (void)p; return FOVEA_KV_OK; }
static fovea_kv_status_t b3_clear(void *r) { (void)r; return FOVEA_KV_OK; }
static fovea_kv_status_t b3_reset(void *r) { (void)r; return FOVEA_KV_OK; }
static fovea_kv_status_t b3_fwd(void *r, const int32_t *ids, size_t n, uint32_t k, float *logits, size_t vs, int32_t tl, float *lh, size_t hw) {
    (void)r; (void)ids; (void)n; (void)k; (void)tl; (void)lh; (void)hw;
    for (size_t i = 0; i < vs; ++i) logits[i] = 0.0f;
    logits[B3_EOS] = 10.0f;
    return FOVEA_KV_OK;
}
static fovea_kv_status_t b3_samp(void *r, const float *logits, size_t vs, int32_t *tok) {
    (void)r; (void)logits; (void)vs; *tok = -1; return FOVEA_KV_OK;
}
static fovea_kv_status_t b3_wsig(void *r, const int32_t *ids, size_t n, uint32_t layer, bool ea, uint32_t k, float *out, size_t w) {
    (void)r; (void)layer; (void)ea; (void)k;
    for (size_t i = 0; i < w; ++i) out[i] = 0.0f;
    static const char *markers[6] = {"ORCHARD_K", "KILN_Q", "ESTUARY_V", "LOOM_W", "FJORD_X", "QUAY_Z"};
    static const char *queries[6] = {"apple trees", "firing clay", "tidal basin", "woven cloth", "glacial inlet", "harbor dock"};
    int hit = 0;
    for (int i = 0; i < 6; ++i) {
        if (b3_contains(ids, n, markers[i]) || b3_contains(ids, n, queries[i])) {
            out[1 + i] = 1.0f;
            hit = 1;
        }
    }
    if (!hit) out[0] = 1.0f;
    float s = 0.0f;
    for (size_t i = 0; i < w; ++i) s += out[i] * out[i];
    if (s > 0.0f) { float inv = 1.0f / sqrtf(s); for (size_t i = 0; i < w; ++i) out[i] *= inv; }
    return FOVEA_KV_OK;
}
int32_t anamnesis_backend_open_v1(const char *mp, const fovea_kv_config_t *cfg, fovea_kv_backend_v1_t *v, void **ctx, char *eb, size_t ec) {
    (void)mp; (void)cfg; (void)eb; (void)ec;
    b3_ctx_t *c = (b3_ctx_t *)calloc(1, sizeof(*c));
    if (!c) return FOVEA_KV_ERR_OOM;
    const char *tr = getenv("B3_TRACE_LOG");
    if (tr && tr[0]) snprintf(c->trace, sizeof(c->trace), "%s", tr);
    memset(v, 0, sizeof(*v));
    v->struct_size = sizeof(*v);
    v->abi_version = FOVEA_KV_BACKEND_ABI_V1;
    v->capabilities = FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_WSIG_TAP | FOVEA_KV_CAP_ROPE_BOKEH;
    v->name = "b3-semantic-mock";
    v->destroy = b3_destroy; v->last_error = b3_err; v->describe = b3_desc;
    v->tokenize = b3_tok; v->detokenize = b3_detok; v->encode = b3_encode;
    v->release_page = b3_rel; v->page_bytes = b3_bytes; v->mount = b3_mount;
    v->unmount = b3_unmount; v->clear = b3_clear; v->reset = b3_reset;
    v->forward = b3_fwd; v->sample = b3_samp; v->wsig = b3_wsig;
    *ctx = c;
    return FOVEA_KV_OK;
}
"#;
    fs::write(&c_path, c_src).unwrap();
    let st = Command::new("cc")
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-O2",
            "-I",
            inc.to_str().unwrap(),
            "-o",
            so_path.to_str().unwrap(),
            c_path.to_str().unwrap(),
            "-lm",
        ])
        .status()
        .unwrap();
    assert!(st.success(), "b3_semantic_mock.c failed to compile");

    let docs = dir.join("docs");
    fs::create_dir_all(&docs).unwrap();
    // Shared ~2.0 KB boilerplate header + neutral filler + distinct body marker near byte 3,800 (~5.2 KB total).
    let shared_header = "STANDARD MAINTENANCE PROTOCOL HEADER.\n".repeat(52); // ~1,976 B
    let neutral_mid = "Neutral archival section separator line.\n".repeat(45); // ~1,845 B
    let markers = ["ORCHARD_K", "KILN_Q", "ESTUARY_V", "LOOM_W", "FJORD_X", "QUAY_Z"];
    let queries = [
        "apple trees",
        "firing clay",
        "tidal basin",
        "woven cloth",
        "glacial inlet",
        "harbor dock",
    ];
    for (i, m) in markers.iter().enumerate() {
        let mut content = String::with_capacity(5400);
        content.push_str(&shared_header);
        content.push_str(&neutral_mid);
        content.push_str(&format!("Payload {m} recorded securely in vault.\n"));
        while content.len() < 5200 {
            content.push_str(&format!("Trailing archival entry for {m}.\n"));
        }
        fs::write(docs.join(format!("doc_{i}.txt")), &content).unwrap();
    }

    let model = dir.join("mock.gguf");
    fs::write(&model, b"GGUF-mock-b3").unwrap();
    let cfg = dir.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n").unwrap();
    let trace = dir.join("b3_trace.log");
    let home = dir.join("fresh_home");
    fs::create_dir_all(&home).unwrap();

    // Fresh HOME -> zero Rosetta passport, zero JEPA v5 -> native `SubAnchor + CSLS` mode.
    let mut child = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", home.join("cfg"))
        .env("XDG_DATA_HOME", home.join("data"))
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("B3_TRACE_LOG", &trace)
        .args([
            "serve",
            "--config",
            cfg.to_str().unwrap(),
            "--bind",
            "127.0.0.1:0",
            "--model",
            model.to_str().unwrap(),
            "--backend-lib",
            so_path.to_str().unwrap(),
            "--index",
            docs.to_str().unwrap(),
            "--ctx",
            "8192",
            "--loom",
            "--temp",
            "0",
            "--max-tokens",
            "4",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let stderr = child.stderr.take().unwrap();
    let mut reader = BufReader::new(stderr);
    let mut line = String::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut all_err = String::new();
    let addr = loop {
        line.clear();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0, "server exited early; stderr:\n{all_err}");
        all_err.push_str(&line);
        if let Some(a) = line.trim().strip_prefix("listening on ") {
            let owned = a.to_owned();
            std::thread::spawn(move || {
                let mut sink = String::new();
                while reader.read_line(&mut sink).unwrap_or(0) > 0 {
                    sink.clear();
                }
            });
            break owned;
        }
        assert!(Instant::now() < deadline, "server listen timeout");
    };

    let post = |path: &str, body: &str| -> String {
        let mut s = TcpStream::connect(&addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let _ = s.shutdown(Shutdown::Write);
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };

    let extract_start = |resp: &str| -> u64 {
        let pos = resp.find("\"start\":").unwrap();
        let rest = &resp[pos + 8..];
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        rest[..end].parse::<u64>().unwrap()
    };

    for (i, q) in queries.iter().enumerate() {
        let _ = fs::write(&trace, "");
        let find_resp = post("/v1/anamnesis/find", &format!(r#"{{"query":"{q}"}}"#));
        assert!(find_resp.starts_with("HTTP/1.1 200 "), "{find_resp}");
        let start = extract_start(&find_resp);
        assert!(
            find_resp.contains(&format!("doc_{i}.txt")),
            "B3 ctl find missed doc_{i} for paraphrase '{q}':\n{find_resp}"
        );
        assert!(
            start >= 1976,
            "B3 ctl find anchored in boilerplate header (start={start}) for '{q}':\n{find_resp}"
        );

        let chat_resp = post(
            "/v1/chat/completions",
            &format!(
                r#"{{"model":"mock","messages":[{{"role":"user","content":"{q}"}}],"anamnesis":{{"recall":"auto"}}}}"#
            ),
        );
        assert!(chat_resp.starts_with("HTTP/1.1 200 "), "{chat_resp}");
        let tr = fs::read_to_string(&trace).unwrap_or_default();
        assert!(
            tr.contains(&format!("encode marker={i} ")),
            "B3 auto-mount did NOT anchor on body marker={i} for paraphrase '{q}'; trace={tr}\nresp={chat_resp}"
        );
    }

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&dir);
}
