// SPDX-License-Identifier: MIT
//! Live 100% CPU-Only Proof Suite for Anamnesis v2 Pointer Architecture.
//! Runs Proofs 1, 2, 3, and 4 against standalone `fovea-kv` + live Qwen3-0.6B-Q8_0 and
//! Qwen3-4B-Instruct-2507-Q6_K (`CUDA_VISIBLE_DEVICES=""`, `ngl=0`, `0` open `/dev/nvidia*` FDs),
//! writes JSON receipts into `artifacts/`, and cleans up all `/tmp` scratch directories.

use anamnesis_v2::{
    check_coherency, count_open_nvidia_fds, extract_key_a2, hex_encode, parse_pinned_clipping,
    resolve_source_live, sha256_bytes, summarize_latencies_us, text_to_jepa512_sketch,
    AnamnesisV2Engine, ArtifactLifecycle, BirthRole, CoherencyStatus, EngineConfig, EphemeralPolicy,
    Error, MountMode, PaginatePolicy, PointerId, PointerIndex, PointerRecord, PointerState,
    RootPolicy, SourceRef, StateDb, TierPolicy, WakeupTier, DETERMINISTIC_PROJECTOR_FP,
    ROOT_CLIPPINGS, ROOT_EPHEMERAL, ROOT_INDEX, ROOT_REPO, ROOT_STATE_DB, ROOT_WORKSPACE,
};
use fovea_kv::{Config as FoveaConfig, GenConfig, PageMode, FOVEA_KV_ABI_VERSION};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "0.0".to_string()
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn create(tag: &str) -> std::result::Result<Self, String> {
        let p = env::temp_dir().join(format!("anamnesis_v2_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).map_err(|e| format!("create tmp dir {}: {e}", p.display()))?;
        Ok(Self(p))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_git(repo: &Path, args: &[&str]) -> std::result::Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .map_err(|e| format!("git {:?} spawn failed: {e}", args))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Proof 1: Zero-Duplication Compact Logical-Root Index (`<= 2.0 KB/entry`, 28 pointers across
/// all 4 SourceRef variants, full field-by-field reload equality, byte-identical re-serialization,
/// and lossless `Some("")` vs `None` `origin_uri` fidelity).
fn run_proof1(artifacts_dir: &Path) -> std::result::Result<(), String> {
    let tmp = TempDirGuard::create("proof1")?;
    let ws_dir = tmp.path().join("workspace");
    let git_dir = tmp.path().join("repo");
    let db_dir = tmp.path().join("state_db");
    let art_dir = tmp.path().join("artifacts_src");
    let idx_dir = tmp.path().join("index_store");
    for d in [&ws_dir, &git_dir, &db_dir, &art_dir, &idx_dir] {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }

    let mut policy = RootPolicy::new();
    policy
        .register_root(ROOT_WORKSPACE, &ws_dir)
        .map_err(|e| e.to_string())?;
    policy
        .register_root(ROOT_REPO, &git_dir)
        .map_err(|e| e.to_string())?;
    policy
        .register_root(ROOT_STATE_DB, &db_dir)
        .map_err(|e| e.to_string())?;
    policy
        .register_root(ROOT_EPHEMERAL, &art_dir)
        .map_err(|e| e.to_string())?;
    policy
        .register_root(ROOT_INDEX, &idx_dir)
        .map_err(|e| e.to_string())?;

    let mut index = PointerIndex::new();
    let mut canaries: Vec<String> = Vec::new();
    let mut full_bodies: Vec<Vec<u8>> = Vec::new();
    let mut total_source_bytes: usize = 0;

    // 10 LocalFile pointers (logical workspace-relative coordinates!)
    for i in 0..10usize {
        let canary = format!("CANARY_LOCAL_BODY_{i:02}_X9Q7Z");
        let body = format!(
            "# Local module {i}\n\
             secret_marker = \"{canary}\"\n\
             Detailed operational specification for subsystem_{i}: calibrate manifold pressure to {} kPa \
             and maintain redundant checksum verification across thermal sensors.\n",
            1100 + i * 37
        );
        let rel = format!("mod_{i:02}.toml");
        fs::write(ws_dir.join(&rel), body.as_bytes()).map_err(|e| e.to_string())?;
        let bytes = body.as_bytes();
        total_source_bytes += bytes.len();
        full_bodies.push(bytes.to_vec());
        let sha = sha256_bytes(bytes);
        let src = SourceRef::LocalFile {
            root_id: ROOT_WORKSPACE.to_string(),
            rel_path: rel,
            byte_start: 0,
            byte_end: bytes.len() as u64,
            whole_file: false,
            expected_sha256: sha,
        };
        let pid = PointerId::derive(&src, BirthRole::External);
        index
            .insert(PointerRecord {
                pointer_id: pid,
                source: src,
                birth_role: BirthRole::External,
                source_sha256: sha,
                stat_hint: None,
                created_at_ns: 1_700_000_000 + i as u64,
                created_step: 1,
                last_access_step: 1,
                access_count: 1,
                peak_gaze_mass: 0.0,
                jepa_source_tag: anamnesis_v2::JepaSourceTag::TextSketch512,
                projector_fp: DETERMINISTIC_PROJECTOR_FP,
                jepa_512: text_to_jepa512_sketch(&body),
                key_a2: extract_key_a2(&body),
                state: PointerState::ColdDormant,
            })
            .map_err(|e| e.to_string())?;
        canaries.push(canary);
    }

    // 6 GitBlob pointers (logical repo-relative coordinates!)
    run_git(&git_dir, &["init", "-q"])?;
    run_git(&git_dir, &["config", "user.email", "test@anamnesis.local"])?;
    run_git(&git_dir, &["config", "user.name", "AnamnesisV2"])?;
    for i in 0..6usize {
        let canary = format!("CANARY_GITBLOB_BODY_{i:02}_K4M2V");
        let rel = format!("src/kernel_{i:02}.rs");
        let full_p = git_dir.join(&rel);
        if let Some(parent) = full_p.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let body = format!(
            "// GitBlob immutable snapshot {i}\n\
             pub const MARKER_{i}: &str = \"{canary}\";\n\
             pub fn ring_guard_{i}(x: u64) -> u64 {{ x.saturating_add({}) }}\n",
            4096 + i * 128
        );
        fs::write(&full_p, body.as_bytes()).map_err(|e| e.to_string())?;
        canaries.push(canary);
    }
    run_git(&git_dir, &["add", "."])?;
    run_git(&git_dir, &["commit", "-q", "-m", "initial snapshot"])?;
    let head_sha = run_git(&git_dir, &["rev-parse", "HEAD"])?;
    for i in 0..6usize {
        let rel = format!("src/kernel_{i:02}.rs");
        let body = fs::read_to_string(git_dir.join(&rel)).map_err(|e| e.to_string())?;
        let bytes = body.as_bytes();
        total_source_bytes += bytes.len();
        full_bodies.push(bytes.to_vec());
        let sha = sha256_bytes(bytes);
        let src = SourceRef::GitBlob {
            root_id: ROOT_REPO.to_string(),
            git_sha: head_sha.clone(),
            rel_path: rel,
            byte_start: 0,
            byte_end: bytes.len() as u64,
            expected_sha256: sha,
        };
        let resolved = resolve_source_live(&src, &policy).map_err(|e| e.to_string())?;
        if resolved.observed_sha256 != sha {
            return Err("GitBlob live resolution sha mismatch".into());
        }
        let pid = PointerId::derive(&src, BirthRole::External);
        index
            .insert(PointerRecord {
                pointer_id: pid,
                source: src,
                birth_role: BirthRole::External,
                source_sha256: sha,
                stat_hint: None,
                created_at_ns: 1_700_000_100 + i as u64,
                created_step: 1,
                last_access_step: 1,
                access_count: 1,
                peak_gaze_mass: 0.0,
                jepa_source_tag: anamnesis_v2::JepaSourceTag::TextSketch512,
                projector_fp: DETERMINISTIC_PROJECTOR_FP,
                jepa_512: text_to_jepa512_sketch(&body),
                key_a2: extract_key_a2(&body),
                state: PointerState::ColdDormant,
            })
            .map_err(|e| e.to_string())?;
    }

    // 6 StateDbTurn pointers (logical state_db-relative coordinates!)
    let db = StateDb::open_or_create_under_root(&policy, ROOT_STATE_DB, "state.db")
        .map_err(|e| e.to_string())?;
    for t in 1..=8u64 {
        let canary = format!("CANARY_STATEDB_TURN_{t:02}_R8P5N");
        let content = format!(
            "Session turn {t}: confirmed telemetry token {canary} for orbital relay sector {t}."
        );
        db.append_turn(
            t,
            if t % 2 == 1 { "user" } else { "assistant" },
            &content,
            1_700_000_200 + t,
        )
        .map_err(|e| e.to_string())?;
        if t >= 3 {
            canaries.push(canary);
        }
    }
    drop(db);
    for t in 3..=8u64 {
        let probe = SourceRef::StateDbTurn {
            root_id: ROOT_STATE_DB.to_string(),
            db_rel_path: "state.db".to_string(),
            turn_id: t,
            lead_in_k: 2,
            expected_sha256: [0u8; 32],
        };
        let resolved = resolve_source_live(&probe, &policy).map_err(|e| e.to_string())?;
        let text_view = String::from_utf8_lossy(&resolved.bytes).into_owned();
        total_source_bytes += resolved.bytes.len();
        full_bodies.push(resolved.bytes.clone());
        let src = SourceRef::StateDbTurn {
            root_id: ROOT_STATE_DB.to_string(),
            db_rel_path: "state.db".to_string(),
            turn_id: t,
            lead_in_k: 2,
            expected_sha256: resolved.observed_sha256,
        };
        let pid = PointerId::derive(&src, BirthRole::Internal);
        index
            .insert(PointerRecord {
                pointer_id: pid,
                source: src,
                birth_role: BirthRole::Internal,
                source_sha256: resolved.observed_sha256,
                stat_hint: None,
                created_at_ns: 1_700_000_200 + t,
                created_step: 1,
                last_access_step: 1,
                access_count: 1,
                peak_gaze_mass: 0.0,
                jepa_source_tag: anamnesis_v2::JepaSourceTag::TextSketch512,
                projector_fp: DETERMINISTIC_PROJECTOR_FP,
                jepa_512: text_to_jepa512_sketch(&text_view),
                key_a2: extract_key_a2(&text_view),
                state: PointerState::ColdDormant,
            })
            .map_err(|e| e.to_string())?;
    }

    // 6 EphemeralArtifact pointers exercising None, Some(""), and Some("https://...") origin_uri!
    for i in 0..6usize {
        let canary = format!("CANARY_ARTIFACT_TOOL_{i:02}_W6T3J");
        let body = format!(
            "Tool output snapshot {i}: retrieved external digest {canary} with latency {} ms.\n",
            12 + i * 5
        );
        let rel = format!("artifact_{i:02}.txt");
        fs::write(art_dir.join(&rel), body.as_bytes()).map_err(|e| e.to_string())?;
        let bytes = body.as_bytes();
        total_source_bytes += bytes.len();
        full_bodies.push(bytes.to_vec());
        let sha = sha256_bytes(bytes);
        let origin_uri = match i {
            0 => None,
            1 => Some(String::new()),
            _ => Some(format!("https://tool.local/fetch/{i:02}")),
        };
        let src = SourceRef::EphemeralArtifact {
            root_id: ROOT_EPHEMERAL.to_string(),
            rel_path: rel,
            origin_uri,
            captured_at_ns: 1_700_000_300 + i as u64,
            lifecycle: ArtifactLifecycle::Ephemeral,
            expected_sha256: sha,
        };
        let pid = PointerId::derive(&src, BirthRole::External);
        index
            .insert(PointerRecord {
                pointer_id: pid,
                source: src,
                birth_role: BirthRole::External,
                source_sha256: sha,
                stat_hint: None,
                created_at_ns: 1_700_000_300 + i as u64,
                created_step: 1,
                last_access_step: 1,
                access_count: 1,
                peak_gaze_mass: 0.0,
                jepa_source_tag: anamnesis_v2::JepaSourceTag::TextSketch512,
                projector_fp: DETERMINISTIC_PROJECTOR_FP,
                jepa_512: text_to_jepa512_sketch(&body),
                key_a2: extract_key_a2(&body),
                state: PointerState::ColdDormant,
            })
            .map_err(|e| e.to_string())?;
        canaries.push(canary);
    }

    let written_bytes = index
        .save_atomic_under_root(&policy, ROOT_INDEX, "pointers.anmp")
        .map_err(|e| e.to_string())?;
    let (raw_idx, _) = policy
        .read_all_under_root(ROOT_INDEX, "pointers.anmp")
        .map_err(|e| e.to_string())?;
    let reloaded = PointerIndex::load_verified_under_root(&policy, ROOT_INDEX, "pointers.anmp")
        .map_err(|e| e.to_string())?;

    // Strict field-by-field parity + byte-identical re-serialization + Some("") vs None fidelity!
    let field_by_field_parity = reloaded.records() == index.records();
    let reserialized = reloaded.to_bytes().map_err(|e| e.to_string())?;
    let reserialization_identical = reserialized == raw_idx;
    let mut saw_none_uri = false;
    let mut saw_empty_some_uri = false;
    for rec in reloaded.records() {
        let live = resolve_source_live(&rec.source, &policy).map_err(|e| e.to_string())?;
        if live.observed_sha256 != rec.source_sha256 {
            return Err("Proof 1 reloaded record failed live SHA-256 resolution".into());
        }
        if let SourceRef::EphemeralArtifact { origin_uri, .. } = &rec.source {
            match origin_uri {
                None => saw_none_uri = true,
                Some(s) if s.is_empty() => saw_empty_some_uri = true,
                _ => {}
            }
        }
    }
    let empty_vs_none_distinct = saw_none_uri && saw_empty_some_uri;
    if !field_by_field_parity || !reserialization_identical || !empty_vs_none_distinct {
        return Err(format!(
            "Proof 1 strict reload parity failed: fields={field_by_field_parity} bytes={reserialization_identical} uri_opt={empty_vs_none_distinct}"
        ));
    }

    // Corrupt 1 byte in memory and verify ANMP0002 CRC32/SHA-256 rejects it
    let mut tampered = raw_idx.clone();
    if let Some(last) = tampered.last_mut() {
        *last ^= 0x01;
    }
    let tamper_rejected = matches!(
        PointerIndex::from_bytes(&tampered),
        Err(Error::IntegrityMismatch { .. })
    );
    if !tamper_rejected {
        return Err("ANMP0002 bitflip tamper was not rejected".into());
    }

    // Raw byte substring scan for ZERO duplicated source text (all 28 canaries + prose + full bodies)
    let mut canary_hits = 0usize;
    for c in &canaries {
        if contains_subslice(&raw_idx, c.as_bytes()) {
            canary_hits += 1;
        }
    }
    let prose_probes = [
        "Detailed operational specification",
        "maintain redundant checksum verification",
        "confirmed telemetry token",
        "retrieved external digest",
        "ring_guard_0",
    ];
    let mut prose_hits = 0usize;
    for pr in &prose_probes {
        if contains_subslice(&raw_idx, pr.as_bytes()) {
            prose_hits += 1;
        }
    }
    for body in &full_bodies {
        if contains_subslice(&raw_idx, body) {
            prose_hits += 1;
        }
    }
    // Verify ZERO absolute host temp path strings leaked into the logical-root index!
    let tmp_str = tmp.path().to_string_lossy();
    let host_path_leaks = if contains_subslice(&raw_idx, tmp_str.as_bytes()) {
        1usize
    } else {
        0usize
    };

    let n_entries = index.len();
    let avg_bytes_per_entry = (written_bytes as f64) / (n_entries as f64);
    let idx_sha256 = hex_encode(&sha256_bytes(&raw_idx));
    let nvidia_fds = count_open_nvidia_fds();

    if avg_bytes_per_entry > 2048.0 {
        return Err(format!(
            "Proof 1 avg_bytes_per_entry={avg_bytes_per_entry:.2} exceeds 2048 B limit"
        ));
    }
    if canary_hits != 0 || prose_hits != 0 || host_path_leaks != 0 {
        return Err(format!(
            "Proof 1 duplication/host-path leak: canary={canary_hits} prose={prose_hits} host_path={host_path_leaks}"
        ));
    }

    let json = format!(
        "{{\n\
         \x20\x20\"schema\": \"anamnesis_v2_proof1_index_v1\",\n\
         \x20\x20\"ok\": true,\n\
         \x20\x20\"format_magic\": \"ANMP0002\",\n\
         \x20\x20\"n_entries\": {n_entries},\n\
         \x20\x20\"counts_by_source_ref\": {{\n\
         \x20\x20\x20\x20\"LocalFile\": 10,\n\
         \x20\x20\x20\x20\"GitBlob\": 6,\n\
         \x20\x20\x20\x20\"StateDbTurn\": 6,\n\
         \x20\x20\x20\x20\"EphemeralArtifact\": 6\n\
         \x20\x20}},\n\
         \x20\x20\"index_file_bytes\": {written_bytes},\n\
         \x20\x20\"avg_bytes_per_entry\": {},\n\
         \x20\x20\"total_source_bytes_referenced\": {total_source_bytes},\n\
         \x20\x20\"canaries_checked\": {},\n\
         \x20\x20\"canary_substring_hits_in_index\": {canary_hits},\n\
         \x20\x20\"prose_substring_hits_in_index\": {prose_hits},\n\
         \x20\x20\"host_path_leaks_in_index\": {host_path_leaks},\n\
         \x20\x20\"roundtrip_parity_ok\": {field_by_field_parity},\n\
         \x20\x20\"reserialization_byte_identical\": {reserialization_identical},\n\
         \x20\x20\"empty_vs_none_origin_uri_distinct\": {empty_vs_none_distinct},\n\
         \x20\x20\"anmp_bitflip_rejected\": {tamper_rejected},\n\
         \x20\x20\"index_sha256\": {},\n\
         \x20\x20\"open_nvidia_fds\": {nvidia_fds}\n\
         }}\n",
        fmt_f64(avg_bytes_per_entry),
        canaries.len(),
        json_escape(&idx_sha256),
    );
    fs::write(artifacts_dir.join("proof1_index_receipt.json"), json).map_err(|e| e.to_string())?;
    println!(
        "[PROOF 1 PASS] entries={n_entries} index_bytes={written_bytes} avg={avg_bytes_per_entry:.1} B/entry canary_hits=0 prose_hits=0 host_path_leaks=0 field_parity=true"
    );
    Ok(())
}

struct WakeupModelReceipt {
    model_name: String,
    n_layer: u32,
    n_embd: u32,
    resolved_gaze_layer: u32,
    resolved_wsig_layer: u32,
    tier0_after_ingest_slots: u32,
    tier0_after_ingest_tokens: u32,
    tier1_after_warm_files: usize,
    tier1_after_warm_bytes: u64,
    tier2_cold_ram_slots: u32,
    tier2_cold_ram_tokens: u32,
    tier2_cold_disk_files: usize,
    tier2_cold_disk_bytes: u64,
    tier2_cold_pointers: usize,
    hybrid_top1_matches_target: bool,
    hybrid_top1_score: f64,
    hybrid_top2_score: f64,
    wakeup_tier: String,
    woken_tokens: u32,
    placebo_output: String,
    placebo_contains_answer: bool,
    woken_output: String,
    woken_contains_answer: bool,
    band2_prompt_leaks_answer: bool,
    mounted_page_gaze_mass: f64,
    gaze_mass_sum: f64,
    reinforced_peak_gaze_mass: f64,
    open_nvidia_fds: i32,
}

fn run_proof2_for_model(
    model_name: &str,
    model_path: &Path,
    is_06b: bool,
) -> std::result::Result<WakeupModelReceipt, String> {
    let tmp = TempDirGuard::create(&format!("proof2_{model_name}"))?;
    let ws_dir = tmp.path().join("workspace");
    let db_dir = tmp.path().join("state_db");
    let warm_dir = tmp.path().join("warm_kv");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws_dir, &db_dir, &warm_dir, &idx_dir] {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }

    let f_billing = ws_dir.join("billing_ledger.txt");
    let f_sched = ws_dir.join("scheduler_rules.txt");
    let f_thermal = ws_dir.join("thermal_coolant.txt");
    fs::write(
        &f_billing,
        "Billing Ledger: quarterly invoice settlement uses account code LEDGER-2044.\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &f_sched,
        "Scheduler Policy: worker batch quantum is 45 milliseconds on cluster node B7.\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &f_thermal,
        "Thermal Coolant: primary pump pressure nominal band is 310 to 340 kPa.\n",
    )
    .map_err(|e| e.to_string())?;

    let mut tmp_policy = RootPolicy::new();
    tmp_policy
        .register_root(ROOT_STATE_DB, &db_dir)
        .map_err(|e| e.to_string())?;
    let db = StateDb::open_or_create_under_root(&tmp_policy, ROOT_STATE_DB, "state.db")
        .map_err(|e| e.to_string())?;
    db.append_turn(
        1,
        "user",
        "Station Meridian security initialization: assigning vault override authorization.",
        1001,
    )
    .map_err(|e| e.to_string())?;
    db.append_turn(
        2,
        "assistant",
        "Station Meridian context logged. Ready to record final vault override code.",
        1002,
    )
    .map_err(|e| e.to_string())?;
    db.append_turn(
        3,
        "user",
        "Confirmed: the Station Meridian vault override code is KESTREL-9417.",
        1003,
    )
    .map_err(|e| e.to_string())?;
    db.append_turn(
        4,
        "user",
        "Station Borealis routine check: optical sensor calibration nominal.",
        1004,
    )
    .map_err(|e| e.to_string())?;
    db.append_turn(
        5,
        "assistant",
        "Station Borealis log archived with status GREEN.",
        1005,
    )
    .map_err(|e| e.to_string())?;
    drop(db);

    let mut fcfg = FoveaConfig::new(model_path.to_string_lossy().into_owned());
    fcfg.n_ctx = 2048;
    fcfg.band0_sink_cap = 128;
    fcfg.band1_pool_cap = 1024;
    fcfg.band1_max_slots = 8;
    fcfg.band2_ring_cap = 512;
    fcfg.ngl = 0;
    fcfg.threads = 8;
    fcfg.enable_taps = true;

    let mut eng = AnamnesisV2Engine::open(EngineConfig {
        fovea_cfg: fcfg,
        n_gpu_layers: 0,
        warm_cache_dir: warm_dir,
        tier_policy: TierPolicy::bounded_warm(64 * 1024 * 1024),
        index_path: Some(idx_dir.join("index.anmp")),
        clippings_dir: None,
        profile_path: None,
        profile_strict_hash: true,
        jepa_projector_path: None,
        paginate_policy: PaginatePolicy::Off,
        logical_roots: vec![
            (ROOT_WORKSPACE.to_string(), ws_dir.clone()),
            (ROOT_STATE_DB.to_string(), db_dir.clone()),
        ],
        allowed_roots: Vec::new(),
    })
    .map_err(|e| e.to_string())?;

    let info = eng.model_info();
    eng.set_sinks_text("<|im_start|>system\nYou are a precise factual assistant. Use the mounted memory pages below to answer the user's question. If the answer is not in the memory pages below, reply UNKNOWN.\n\n")
        .map_err(|e| e.to_string())?;

    let _p1 = eng
        .ingest_local_file_rel(ROOT_WORKSPACE, "billing_ledger.txt", None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let _p2 = eng
        .ingest_local_file_rel(ROOT_WORKSPACE, "scheduler_rules.txt", None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let _p3 = eng
        .ingest_local_file_rel(ROOT_WORKSPACE, "thermal_coolant.txt", None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let p_target = eng
        .ingest_state_db_turn_rel(ROOT_STATE_DB, "state.db", 3, 2, BirthRole::Internal, true)
        .map_err(|e| e.to_string())?;
    let _p_borealis = eng
        .ingest_state_db_turn_rel(ROOT_STATE_DB, "state.db", 5, 1, BirthRole::Internal, true)
        .map_err(|e| e.to_string())?;

    let acc_hot = eng.tier_accounting().map_err(|e| e.to_string())?;

    let warm_st = eng.demote_to_warm(p_target).map_err(|e| e.to_string())?;
    if !matches!(warm_st, PointerState::WarmDiskKv { .. }) {
        return Err(format!("expected WarmDiskKv after demote_to_warm, got {warm_st:?}"));
    }
    let acc_warm = eng.tier_accounting().map_err(|e| e.to_string())?;

    let _ = eng.demote_all_to_cold().map_err(|e| e.to_string())?;
    let acc_cold = eng.tier_accounting().map_err(|e| e.to_string())?;
    if acc_cold.tier0_hot_slots != 0
        || acc_cold.tier0_hot_tokens != 0
        || acc_cold.tier1_warm_files != 0
        || acc_cold.tier1_warm_bytes != 0
    {
        return Err(format!("Tier 2 cold invariant violated: {acc_cold:?}"));
    }

    let question = "What is the Station Meridian vault override code?";
    let prompt = if is_06b {
        format!(
            "<|im_end|>\n<|im_start|>user\n{question} State only the code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        )
    } else {
        format!(
            "<|im_end|>\n<|im_start|>user\n{question} State only the code.<|im_end|>\n<|im_start|>assistant\n"
        )
    };
    let band2_prompt_leaks_answer = prompt.contains("KESTREL-9417");

    let gcfg = GenConfig {
        max_tokens: 24,
        temperature: 0.0,
        top_p: 1.0,
        seed: 1337,
        stop_seqs: vec!["<|im_end|>".to_string(), "\n".to_string()],
        capture_gaze: true,
        capture_wsig: false,
        capture_eplh: false,
        ..Default::default()
    };

    let (placebo_res, _) = eng
        .generate_and_reinforce(&prompt, &gcfg)
        .map_err(|e| e.to_string())?;
    let placebo_contains = placebo_res.text.contains("KESTREL-9417");

    let hits = eng
        .hybrid_retrieve(question, true, 3)
        .map_err(|e| e.to_string())?;
    if hits.is_empty() {
        return Err("hybrid_retrieve returned 0 hits".into());
    }
    let top1 = &hits[0];
    let top2_score = hits.get(1).map(|h| h.hybrid_score as f64).unwrap_or(0.0);
    let top1_matches = top1.pointer_id == p_target;
    if !top1_matches {
        return Err(format!(
            "hybrid_retrieve top1 mismatch: expected {} got {}",
            p_target.to_hex(),
            top1.pointer_id.to_hex()
        ));
    }

    let outcome = eng
        .recall_and_mount(top1.pointer_id, MountMode::Sharp, 0)
        .map_err(|e| e.to_string())?;
    if outcome.source_tier != WakeupTier::Tier2ColdReencode {
        return Err(format!("expected Tier2ColdReencode, got {:?}", outcome.source_tier));
    }

    let (woken_res, reinforcements) = eng
        .generate_and_reinforce(&prompt, &gcfg)
        .map_err(|e| e.to_string())?;
    let woken_contains = woken_res.text.contains("KESTREL-9417");
    let mounted_gaze = woken_res
        .page_gaze
        .iter()
        .find(|g| g.label == outcome.page_id)
        .map(|g| g.raw_mass)
        .unwrap_or(0.0);
    let mounted_gaze_norm = woken_res
        .page_gaze
        .iter()
        .find(|g| g.label == outcome.page_id)
        .map(|g| g.norm_mass)
        .unwrap_or(0.0);
    let reinforced_peak = reinforcements
        .iter()
        .find(|r| r.pointer_id == p_target)
        .map(|r| r.updated_peak_gaze_mass as f64)
        .unwrap_or(0.0);

    let nvidia_fds = count_open_nvidia_fds();
    println!(
        "[PROOF 2 {model_name}] cold_ram=0/0 cold_disk=0/0 top1_match={top1_matches} wakeup={:?} \
         placebo={:?} (ans={placebo_contains}) -> woken={:?} (ans={woken_contains}) raw_gaze={mounted_gaze:.4} norm_gaze={mounted_gaze_norm:.4}",
        outcome.source_tier,
        placebo_res.text.trim(),
        woken_res.text.trim()
    );

    if band2_prompt_leaks_answer
        || placebo_contains
        || !woken_contains
        || mounted_gaze <= 0.0
        || reinforced_peak <= 0.0
    {
        return Err(format!(
            "Proof 2 causal check failed for {model_name}: leak={band2_prompt_leaks_answer} \
             placebo={placebo_contains} woken={woken_contains} gaze={mounted_gaze} peak={reinforced_peak}"
        ));
    }

    Ok(WakeupModelReceipt {
        model_name: model_name.to_string(),
        n_layer: info.n_layer,
        n_embd: info.n_embd,
        resolved_gaze_layer: info.resolved_gaze_layer,
        resolved_wsig_layer: info.resolved_wsig_layer,
        tier0_after_ingest_slots: acc_hot.tier0_hot_slots,
        tier0_after_ingest_tokens: acc_hot.tier0_hot_tokens,
        tier1_after_warm_files: acc_warm.tier1_warm_files,
        tier1_after_warm_bytes: acc_warm.tier1_warm_bytes,
        tier2_cold_ram_slots: acc_cold.tier0_hot_slots,
        tier2_cold_ram_tokens: acc_cold.tier0_hot_tokens,
        tier2_cold_disk_files: acc_cold.tier1_warm_files,
        tier2_cold_disk_bytes: acc_cold.tier1_warm_bytes,
        tier2_cold_pointers: acc_cold.tier2_cold_pointers,
        hybrid_top1_matches_target: top1_matches,
        hybrid_top1_score: top1.hybrid_score as f64,
        hybrid_top2_score: top2_score,
        wakeup_tier: format!("{:?}", outcome.source_tier),
        woken_tokens: outcome.page_meta.n_tokens,
        placebo_output: placebo_res.text.trim().to_string(),
        placebo_contains_answer: placebo_contains,
        woken_output: woken_res.text.trim().to_string(),
        woken_contains_answer: woken_contains,
        band2_prompt_leaks_answer,
        mounted_page_gaze_mass: mounted_gaze,
        gaze_mass_sum: woken_res.gaze_mass_sum,
        reinforced_peak_gaze_mass: reinforced_peak,
        open_nvidia_fds: nvidia_fds,
    })
}

fn format_wakeup_model_json(r: &WakeupModelReceipt) -> String {
    format!(
        "{{\n\
         \x20\x20\x20\x20\"model_name\": {},\n\
         \x20\x20\x20\x20\"n_layer\": {},\n\
         \x20\x20\x20\x20\"n_embd\": {},\n\
         \x20\x20\x20\x20\"resolved_gaze_layer\": {},\n\
         \x20\x20\x20\x20\"resolved_wsig_layer\": {},\n\
         \x20\x20\x20\x20\"tier0_after_ingest_slots\": {},\n\
         \x20\x20\x20\x20\"tier0_after_ingest_tokens\": {},\n\
         \x20\x20\x20\x20\"tier1_after_warm_files\": {},\n\
         \x20\x20\x20\x20\"tier1_after_warm_bytes\": {},\n\
         \x20\x20\x20\x20\"tier2_cold_ram_slots\": {},\n\
         \x20\x20\x20\x20\"tier2_cold_ram_tokens\": {},\n\
         \x20\x20\x20\x20\"tier2_cold_disk_files\": {},\n\
         \x20\x20\x20\x20\"tier2_cold_disk_bytes\": {},\n\
         \x20\x20\x20\x20\"tier2_cold_pointers\": {},\n\
         \x20\x20\x20\x20\"hybrid_top1_matches_target\": {},\n\
         \x20\x20\x20\x20\"hybrid_top1_score\": {},\n\
         \x20\x20\x20\x20\"hybrid_top2_score\": {},\n\
         \x20\x20\x20\x20\"wakeup_tier\": {},\n\
         \x20\x20\x20\x20\"woken_tokens\": {},\n\
         \x20\x20\x20\x20\"placebo_output\": {},\n\
         \x20\x20\x20\x20\"placebo_contains_answer\": {},\n\
         \x20\x20\x20\x20\"woken_output\": {},\n\
         \x20\x20\x20\x20\"woken_contains_answer\": {},\n\
         \x20\x20\x20\x20\"band2_prompt_leaks_answer\": {},\n\
         \x20\x20\x20\x20\"mounted_page_gaze_mass\": {},\n\
         \x20\x20\x20\x20\"gaze_mass_sum\": {},\n\
         \x20\x20\x20\x20\"reinforced_peak_gaze_mass\": {},\n\
         \x20\x20\x20\x20\"open_nvidia_fds\": {}\n\
         \x20\x20}}",
        json_escape(&r.model_name),
        r.n_layer,
        r.n_embd,
        r.resolved_gaze_layer,
        r.resolved_wsig_layer,
        r.tier0_after_ingest_slots,
        r.tier0_after_ingest_tokens,
        r.tier1_after_warm_files,
        r.tier1_after_warm_bytes,
        r.tier2_cold_ram_slots,
        r.tier2_cold_ram_tokens,
        r.tier2_cold_disk_files,
        r.tier2_cold_disk_bytes,
        r.tier2_cold_pointers,
        r.hybrid_top1_matches_target,
        fmt_f64(r.hybrid_top1_score),
        fmt_f64(r.hybrid_top2_score),
        json_escape(&r.wakeup_tier),
        r.woken_tokens,
        json_escape(&r.placebo_output),
        r.placebo_contains_answer,
        json_escape(&r.woken_output),
        r.woken_contains_answer,
        r.band2_prompt_leaks_answer,
        fmt_f64(r.mounted_page_gaze_mass),
        fmt_f64(r.gaze_mass_sum),
        fmt_f64(r.reinforced_peak_gaze_mass),
        r.open_nvidia_fds,
    )
}

fn run_proof2(artifacts_dir: &Path, model_06b: &Path, model_4b: &Path) -> std::result::Result<(), String> {
    let r06 = run_proof2_for_model("Qwen3-0.6B-Q8_0", model_06b, true)?;
    let r4b = run_proof2_for_model("Qwen3-4B-Instruct-2507-Q6_K", model_4b, false)?;

    let json = format!(
        "{{\n\
         \x20\x20\"schema\": \"anamnesis_v2_proof2_wakeup_v1\",\n\
         \x20\x20\"ok\": true,\n\
         \x20\x20\"fovea_kv_abi_version\": {FOVEA_KV_ABI_VERSION},\n\
         \x20\x20\"lora_scale\": 0.0,\n\
         \x20\x20\"lead_in_k\": 2,\n\
         \x20\x20\"target_answer\": \"KESTREL-9417\",\n\
         \x20\x20\"qwen3_06b\": {},\n\
         \x20\x20\"qwen3_4b\": {},\n\
         \x20\x20\"open_nvidia_fds\": {}\n\
         }}\n",
        format_wakeup_model_json(&r06),
        format_wakeup_model_json(&r4b),
        count_open_nvidia_fds(),
    );
    fs::write(artifacts_dir.join("proof2_wakeup_receipt.json"), json).map_err(|e| e.to_string())?;
    Ok(())
}

/// Proof 3: `< 50 us` Dir-FD Coherency Benchmark & Live Stale-File Invalidation + `+1024` Bokeh `[compare]`
/// on frozen `Qwen3-4B-Instruct-2507-Q6_K` (100% CPU-only).
fn run_proof3(artifacts_dir: &Path, model_4b: &Path) -> std::result::Result<(), String> {
    let tmp = TempDirGuard::create("proof3")?;
    let ws_dir = tmp.path().join("workspace");
    let warm_dir = tmp.path().join("warm_kv");
    fs::create_dir_all(&ws_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&warm_dir).map_err(|e| e.to_string())?;

    let cfg_file = ws_dir.join("thermal_policy.cfg");
    fs::write(
        &cfg_file,
        "STATION_MERIDIAN_THERMAL_LIMIT_MV = 1450\n# Authoritative safety cutoff threshold in millivolts.\n",
    )
    .map_err(|e| e.to_string())?;

    let mut fcfg = FoveaConfig::new(model_4b.to_string_lossy().into_owned());
    fcfg.n_ctx = 2048;
    fcfg.band0_sink_cap = 128;
    fcfg.band1_pool_cap = 1024;
    fcfg.band1_max_slots = 6;
    fcfg.band2_ring_cap = 512;
    fcfg.ngl = 0;
    fcfg.threads = 8;
    fcfg.enable_taps = true;

    let mut eng = AnamnesisV2Engine::open(EngineConfig {
        fovea_cfg: fcfg,
        n_gpu_layers: 0,
        warm_cache_dir: warm_dir,
        tier_policy: TierPolicy::bounded_warm(32 * 1024 * 1024),
        index_path: None,
        clippings_dir: None,
        profile_path: None,
        profile_strict_hash: true,
        jepa_projector_path: None,
        paginate_policy: PaginatePolicy::Off,
        logical_roots: vec![(ROOT_WORKSPACE.to_string(), ws_dir.clone())],
        allowed_roots: Vec::new(),
    })
    .map_err(|e| e.to_string())?;

    eng.set_sinks_text("<|im_start|>system\nYou are a precise configuration assistant. Always report the most recent active value from the mounted memory pages below.\n\n")
        .map_err(|e| e.to_string())?;

    let old_ptr = eng
        .ingest_local_file_rel(ROOT_WORKSPACE, "thermal_policy.cfg", None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let _ = eng
        .recall_and_mount(old_ptr, MountMode::Sharp, 0)
        .map_err(|e| e.to_string())?;

    let rec_snap = eng
        .index()
        .get(&old_ptr)
        .cloned()
        .ok_or_else(|| "old_ptr missing".to_string())?;
    let mut fast_samples = Vec::with_capacity(1000);
    let mut full_samples = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let st_fast = check_coherency(&rec_snap, eng.policy(), false).map_err(|e| e.to_string())?;
        if !matches!(st_fast, CoherencyStatus::FreshFastPath { .. }) {
            return Err(format!("expected FreshFastPath, got {st_fast:?}"));
        }
        fast_samples.push(st_fast.elapsed_us());

        let st_full = check_coherency(&rec_snap, eng.policy(), true).map_err(|e| e.to_string())?;
        if !matches!(st_full, CoherencyStatus::FreshVerifiedHash { .. }) {
            return Err(format!("expected FreshVerifiedHash, got {st_full:?}"));
        }
        full_samples.push(st_full.elapsed_us());
    }
    let fast_sum = summarize_latencies_us(fast_samples);
    let full_sum = summarize_latencies_us(full_samples);
    if fast_sum.p50_us >= 50.0 || fast_sum.p95_us >= 50.0 || full_sum.p50_us >= 50.0 || full_sum.p95_us >= 50.0 {
        return Err(format!(
            "Coherency latency exceeded 50 us: fast=({:.2}/{:.2}) full=({:.2}/{:.2})",
            fast_sum.p50_us, fast_sum.p95_us, full_sum.p50_us, full_sum.p95_us
        ));
    }

    let prompt = "<|im_end|>\n<|im_start|>user\nWhat is the current value of STATION_MERIDIAN_THERMAL_LIMIT_MV? Reply with only the integer.<|im_end|>\n<|im_start|>assistant\n";
    let gcfg = GenConfig {
        max_tokens: 16,
        temperature: 0.0,
        seed: 1337,
        stop_seqs: vec!["<|im_end|>".to_string(), "\n".to_string()],
        capture_gaze: true,
        capture_wsig: false,
        capture_eplh: false,
        ..Default::default()
    };

    let (before_res, _) = eng
        .generate_and_reinforce(prompt, &gcfg)
        .map_err(|e| e.to_string())?;
    let before_has_1450 = before_res.text.contains("1450") && !before_res.text.contains("2500");
    if !before_has_1450 {
        return Err(format!(
            "Proof 3 initial answer expected 1450, got {:?}",
            before_res.text
        ));
    }

    // Mutate file live on disk: 1450 -> 2500
    fs::write(
        &cfg_file,
        "STATION_MERIDIAN_THERMAL_LIMIT_MV = 2500\n# Authoritative safety cutoff threshold in millivolts.\n",
    )
    .map_err(|e| e.to_string())?;

    let stale_rejected = matches!(
        eng.recall_and_mount(old_ptr, MountMode::Sharp, 0),
        Err(Error::PointerStale { .. })
    );
    let old_marked_stale = matches!(
        eng.index().get(&old_ptr).map(|r| &r.state),
        Some(PointerState::Stale { .. })
    );
    if !stale_rejected || !old_marked_stale {
        return Err("stale pointer was not rejected & marked Stale".into());
    }

    let refresh = eng
        .refresh_if_stale(old_ptr, true)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "refresh_if_stale returned None for mutated file".to_string())?;

    let old_bokeh_pid = refresh
        .old_bokeh_page_id
        .clone()
        .ok_or_else(|| "old_bokeh_page_id missing".to_string())?;
    let old_meta = eng
        .fovea()
        .pool_get_page_meta(&old_bokeh_pid)
        .map_err(|e| e.to_string())?;
    let new_meta = eng
        .fovea()
        .pool_get_page_meta(&refresh.new_page_id)
        .map_err(|e| e.to_string())?;

    let bokeh_delta_ok = old_meta.mode == PageMode::Bokeh && old_meta.rope_delta == 1024;
    let sharp_delta_ok = new_meta.mode == PageMode::Sharp && new_meta.rope_delta == 0;
    let rope_gap_ok = new_meta.pos_min == old_meta.pos_max + 1 + 1024;
    if !bokeh_delta_ok || !sharp_delta_ok || !rope_gap_ok {
        return Err(format!(
            "Bokeh/Sharp mount invariant failed: old={old_meta:?} new={new_meta:?}"
        ));
    }

    let (after_res, _) = eng
        .generate_and_reinforce(prompt, &gcfg)
        .map_err(|e| e.to_string())?;
    let after_has_2500 = after_res.text.contains("2500");
    let sharp_gaze = after_res
        .page_gaze
        .iter()
        .find(|g| g.label == refresh.new_page_id)
        .map(|g| g.raw_mass)
        .unwrap_or(0.0);
    let bokeh_gaze = after_res
        .page_gaze
        .iter()
        .find(|g| g.label == old_bokeh_pid)
        .map(|g| g.raw_mass)
        .unwrap_or(0.0);

    if !after_has_2500 || sharp_gaze <= 0.0 {
        return Err(format!(
            "Proof 3 post-refresh answer did not flip to 2500: out={:?} sharp_gaze={sharp_gaze}",
            after_res.text
        ));
    }

    let nvidia_fds = count_open_nvidia_fds();
    println!(
        "[PROOF 3 PASS] fast_coh p50={:.2}us p95={:.2}us | full_sha p50={:.2}us p95={:.2}us | \
         answer flip {:?} -> {:?} | bokeh_pos={}..{} sharp_pos={}..{}",
        fast_sum.p50_us,
        fast_sum.p95_us,
        full_sum.p50_us,
        full_sum.p95_us,
        before_res.text.trim(),
        after_res.text.trim(),
        old_meta.pos_min,
        old_meta.pos_max,
        new_meta.pos_min,
        new_meta.pos_max
    );

    let json = format!(
        "{{\n\
         \x20\x20\"schema\": \"anamnesis_v2_proof3_coherency_v1\",\n\
         \x20\x20\"ok\": true,\n\
         \x20\x20\"model_name\": \"Qwen3-4B-Instruct-2507-Q6_K\",\n\
         \x20\x20\"fast_stat_coherency_us\": {{\n\
         \x20\x20\x20\x20\"samples\": {},\n\
         \x20\x20\x20\x20\"min_us\": {},\n\
         \x20\x20\x20\x20\"p50_us\": {},\n\
         \x20\x20\x20\x20\"p95_us\": {},\n\
         \x20\x20\x20\x20\"max_us\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"full_sha256_coherency_us\": {{\n\
         \x20\x20\x20\x20\"samples\": {},\n\
         \x20\x20\x20\x20\"min_us\": {},\n\
         \x20\x20\x20\x20\"p50_us\": {},\n\
         \x20\x20\x20\x20\"p95_us\": {},\n\
         \x20\x20\x20\x20\"max_us\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"old_sha256\": {},\n\
         \x20\x20\"new_sha256\": {},\n\
         \x20\x20\"stale_recall_rejected\": {stale_rejected},\n\
         \x20\x20\"old_marked_stale\": {old_marked_stale},\n\
         \x20\x20\"old_bokeh_delta\": {},\n\
         \x20\x20\"new_sharp_delta\": {},\n\
         \x20\x20\"old_pos_min\": {},\n\
         \x20\x20\"old_pos_max\": {},\n\
         \x20\x20\"new_pos_min\": {},\n\
         \x20\x20\"new_pos_max\": {},\n\
         \x20\x20\"rope_gap_exact_1024\": {rope_gap_ok},\n\
         \x20\x20\"before_output\": {},\n\
         \x20\x20\"before_has_1450\": {before_has_1450},\n\
         \x20\x20\"after_output\": {},\n\
         \x20\x20\"after_has_2500\": {after_has_2500},\n\
         \x20\x20\"sharp_page_gaze_mass\": {},\n\
         \x20\x20\"bokeh_page_gaze_mass\": {},\n\
         \x20\x20\"open_nvidia_fds\": {nvidia_fds}\n\
         }}\n",
        fast_sum.samples,
        fmt_f64(fast_sum.min_us),
        fmt_f64(fast_sum.p50_us),
        fmt_f64(fast_sum.p95_us),
        fmt_f64(fast_sum.max_us),
        full_sum.samples,
        fmt_f64(full_sum.min_us),
        fmt_f64(full_sum.p50_us),
        fmt_f64(full_sum.p95_us),
        fmt_f64(full_sum.max_us),
        json_escape(&hex_encode(&refresh.old_sha256)),
        json_escape(&hex_encode(&refresh.new_sha256)),
        old_meta.rope_delta,
        new_meta.rope_delta,
        old_meta.pos_min,
        old_meta.pos_max,
        new_meta.pos_min,
        new_meta.pos_max,
        json_escape(before_res.text.trim()),
        json_escape(after_res.text.trim()),
        fmt_f64(sharp_gaze),
        fmt_f64(bokeh_gaze),
    );
    fs::write(artifacts_dir.join("proof3_coherency_receipt.json"), json).map_err(|e| e.to_string())?;
    Ok(())
}

/// Proof 4: WeakRef Self-Healing GC, Dir-FD FIFO & Symlink Security Probes,
/// CKVP SHA-256 Tamper Guard, Ebbinghaus Gaze-Mass Retention, and 3-Branch EphemeralArtifact Lifecycle.
fn run_proof4(artifacts_dir: &Path, model_06b: &Path) -> std::result::Result<(), String> {
    let tmp = TempDirGuard::create("proof4")?;
    let ws_dir = tmp.path().join("workspace");
    let outside_dir = tmp.path().join("outside_secret");
    let warm_dir = tmp.path().join("warm_kv");
    let clip_dir = tmp.path().join("clippings");
    let idx_dir = tmp.path().join("idx");
    for d in [&ws_dir, &outside_dir, &warm_dir, &clip_dir, &idx_dir] {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }

    let f_live = ws_dir.join("live_doc.txt");
    let f_del = ws_dir.join("will_delete.txt");
    let f_del_sweep = ws_dir.join("will_delete_for_sweep.txt");
    let f_trunc = ws_dir.join("will_truncate.txt");
    let f_fifo = ws_dir.join("will_become_fifo.txt");
    let f_outside = outside_dir.join("forbidden.txt");
    let f_escape = ws_dir.join("symlink_escape.txt");

    fs::write(&f_live, "Live healthy document: reactor telemetry green code LIVE-8080.\n")
        .map_err(|e| e.to_string())?;
    fs::write(&f_del, "Temporary file scheduled for lazy deletion: DEL-1111.\n")
        .map_err(|e| e.to_string())?;
    fs::write(
        &f_del_sweep,
        "Temporary hot file scheduled for gc_sweep hot eviction: DEL-SWEEP-4444.\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &f_trunc,
        "Longer file that will be truncated below its pointer byte_end offset: TRUNC-2222-PADDING-DATA.\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(&f_fifo, "File that will be replaced with a named FIFO pipe: FIFO-3333.\n")
        .map_err(|e| e.to_string())?;
    fs::write(&f_outside, "OUTSIDE_ROOT_SECRET_DATA").map_err(|e| e.to_string())?;
    std::os::unix::fs::symlink(&f_outside, &f_escape).map_err(|e| e.to_string())?;

    let mut fcfg = FoveaConfig::new(model_06b.to_string_lossy().into_owned());
    fcfg.n_ctx = 2048;
    fcfg.band0_sink_cap = 128;
    fcfg.band1_pool_cap = 1024;
    fcfg.band1_max_slots = 6;
    fcfg.band2_ring_cap = 512;
    fcfg.ngl = 0;
    fcfg.threads = 8;
    fcfg.enable_taps = true;

    let mut eng = AnamnesisV2Engine::open(EngineConfig {
        fovea_cfg: fcfg,
        n_gpu_layers: 0,
        warm_cache_dir: warm_dir.clone(),
        tier_policy: TierPolicy::bounded_warm(64 * 1024 * 1024),
        index_path: Some(idx_dir.join("index.anmp")),
        clippings_dir: Some(clip_dir.clone()),
        profile_path: None,
        profile_strict_hash: true,
        jepa_projector_path: None,
        paginate_policy: PaginatePolicy::Off,
        logical_roots: vec![(ROOT_WORKSPACE.to_string(), ws_dir.clone())],
        allowed_roots: Vec::new(),
    })
    .map_err(|e| e.to_string())?;

    eng.set_sinks_text("<|im_start|>system\nAnswer concisely from mounted pages.<|im_end|>\n")
        .map_err(|e| e.to_string())?;

    let symlink_escape_rejected = matches!(
        eng.ingest_local_file(&f_escape, None, BirthRole::External, false),
        Err(Error::PathOutsideAllowedRoot { .. })
    );
    if !symlink_escape_rejected {
        return Err("symlink escape was not rejected".into());
    }

    let p_live = eng
        .ingest_local_file(&f_live, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let p_del = eng
        .ingest_local_file(&f_del, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let _p_del_sweep = eng
        .ingest_local_file(&f_del_sweep, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let p_trunc = eng
        .ingest_local_file(&f_trunc, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let p_fifo = eng
        .ingest_local_file(&f_fifo, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;

    let _ = eng.demote_to_warm(p_trunc).map_err(|e| e.to_string())?;
    let _ = eng.demote_to_warm(p_fifo).map_err(|e| e.to_string())?;

    let orphan_ckvp = warm_dir.join("orphan_dangling.ckvp");
    fs::write(&orphan_ckvp, vec![0xABu8; 4096]).map_err(|e| e.to_string())?;

    fs::remove_file(&f_del).map_err(|e| e.to_string())?;
    fs::remove_file(&f_del_sweep).map_err(|e| e.to_string())?;
    fs::write(&f_trunc, "short").map_err(|e| e.to_string())?;
    fs::remove_file(&f_fifo).map_err(|e| e.to_string())?;
    let mk_st = Command::new("mkfifo")
        .arg(&f_fifo)
        .status()
        .map_err(|e| format!("mkfifo failed: {e}"))?;
    if !mk_st.success() {
        return Err("mkfifo exited non-zero".into());
    }

    let t_fifo = Instant::now();
    let fifo_res = eng.recall_and_mount(p_fifo, MountMode::Sharp, 0);
    let fifo_reject_ms = t_fifo.elapsed().as_secs_f64() * 1000.0;
    let fifo_rejected_nonblocking =
        matches!(fifo_res, Err(Error::NotRegularFile { .. })) && fifo_reject_ms < 200.0;
    let fifo_auto_tombstoned = matches!(
        eng.index().get(&p_fifo).map(|r| &r.state),
        Some(PointerState::Tombstoned)
    );
    if !fifo_rejected_nonblocking || !fifo_auto_tombstoned {
        return Err(format!(
            "FIFO probe failed: res={fifo_res:?} ms={fifo_reject_ms:.2} tomb={fifo_auto_tombstoned}"
        ));
    }

    let del_res = eng.recall_and_mount(p_del, MountMode::Sharp, 0);
    let deleted_auto_tombstoned = matches!(del_res, Err(Error::SourceMissing { .. }))
        && matches!(
            eng.index().get(&p_del).map(|r| &r.state),
            Some(PointerState::Tombstoned)
        );
    if !deleted_auto_tombstoned {
        return Err(format!("deleted file lazy probe failed: {del_res:?}"));
    }

    let gc = eng.gc_sweep().map_err(|e| e.to_string())?;
    let live_still_healthy = eng
        .recall_and_mount(p_live, MountMode::Sharp, 0)
        .is_ok();
    if gc.compacted_tombstones != 4
        || gc.hot_evicted < 1
        || gc.warm_removed < 2
        || gc.live_remaining != 1
        || !live_still_healthy
        || orphan_ckvp.exists()
    {
        return Err(format!(
            "gc_sweep invariant failed: {gc:?} live_ok={live_still_healthy} orphan_exists={}",
            orphan_ckvp.exists()
        ));
    }

    // Part B: Ebbinghaus Gaze-Mass Reinforcement under bounded `max_warm_bytes` + CKVP tamper check
    let _ = eng.demote_all_to_cold().map_err(|e| e.to_string())?;
    let f_high = ws_dir.join("high_gaze.txt");
    let f_cold = ws_dir.join("cold_zero_gaze.txt");
    let f_third = ws_dir.join("third_evictor.txt");
    fs::write(
        &f_high,
        "High Gaze Priority Spec: orbital station telemetry beacon frequency is 437.8 MHz.\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &f_cold,
        "Cold Unread Archive Note: cafeteria menu schedule rotates every second Tuesday.\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &f_third,
        "Third Page Trigger: telemetry buffer allocation ring uses 64 KB aligned blocks.\n",
    )
    .map_err(|e| e.to_string())?;

    let p_high = eng
        .ingest_local_file(&f_high, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let p_cold = eng
        .ingest_local_file(&f_cold, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;
    let p_third = eng
        .ingest_local_file(&f_third, None, BirthRole::External, true)
        .map_err(|e| e.to_string())?;

    let _ = eng
        .recall_and_mount(p_high, MountMode::Sharp, 0)
        .map_err(|e| e.to_string())?;
    let gcfg = GenConfig {
        max_tokens: 8,
        temperature: 0.0,
        capture_gaze: true,
        capture_wsig: false,
        capture_eplh: false,
        ..Default::default()
    };
    let (_, _) = eng
        .generate_and_reinforce(
            "<|im_start|>user\nWhat is the beacon frequency?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            &gcfg,
        )
        .map_err(|e| e.to_string())?;

    let high_peak_gaze = eng
        .index()
        .get(&p_high)
        .map(|r| r.peak_gaze_mass as f64)
        .unwrap_or(0.0);
    let cold_peak_gaze = eng
        .index()
        .get(&p_cold)
        .map(|r| r.peak_gaze_mass as f64)
        .unwrap_or(0.0);
    if high_peak_gaze <= 0.0 || cold_peak_gaze != 0.0 {
        return Err(format!(
            "gaze reinforcement setup failed: high={high_peak_gaze} cold={cold_peak_gaze}"
        ));
    }

    let _ = eng.demote_to_warm(p_high).map_err(|e| e.to_string())?;
    let single_ckvp_bytes = eng
        .warm_manager()
        .get(&p_high)
        .map(|e| e.bytes)
        .ok_or_else(|| "p_high not in warm cache".to_string())?;
    let bounded_cap = single_ckvp_bytes * 2 + single_ckvp_bytes / 2;
    eng.set_max_warm_bytes(bounded_cap);

    let _ = eng.demote_to_warm(p_cold).map_err(|e| e.to_string())?;
    let _ = eng.demote_to_warm(p_third).map_err(|e| e.to_string())?;

    let high_survived_warm = matches!(
        eng.index().get(&p_high).map(|r| &r.state),
        Some(PointerState::WarmDiskKv { .. })
    );
    let cold_evicted_to_cold = matches!(
        eng.index().get(&p_cold).map(|r| &r.state),
        Some(PointerState::ColdDormant)
    );
    let acc_bounded = eng.tier_accounting().map_err(|e| e.to_string())?;
    if !high_survived_warm
        || !cold_evicted_to_cold
        || acc_bounded.tier1_warm_bytes > bounded_cap
        || acc_bounded.tier1_tracked_bytes != acc_bounded.tier1_warm_bytes
    {
        return Err(format!(
            "Ebbinghaus bounded eviction failed: high_warm={high_survived_warm} cold_evicted={cold_evicted_to_cold} acc={acc_bounded:?}"
        ));
    }

    // Security probe 3: CKVP SHA-256 tamper guard rejects corrupted warm file
    let high_ckvp_name = match eng.index().get(&p_high).map(|r| &r.state) {
        Some(PointerState::WarmDiskKv { ckvp_filename, .. }) => ckvp_filename.clone(),
        _ => return Err("p_high missing WarmDiskKv filename".into()),
    };
    let high_ckvp_path = warm_dir.join(&high_ckvp_name);
    let mut ckvp_bytes = fs::read(&high_ckvp_path).map_err(|e| e.to_string())?;
    if let Some(b) = ckvp_bytes.last_mut() {
        *b ^= 0xff;
    }
    fs::write(&high_ckvp_path, &ckvp_bytes).map_err(|e| e.to_string())?;
    let ckvp_tamper_rejected = matches!(
        eng.recall_and_mount(p_high, MountMode::Sharp, 0),
        Err(Error::IntegrityMismatch { .. })
    );
    if !ckvp_tamper_rejected {
        return Err("tampered Warm CKVP file was not rejected with IntegrityMismatch".into());
    }

    // Part C: EphemeralArtifact Trial Period + Content-Addressed PinnedClipping Promotion + Expiry Reaping
    let _ = eng.demote_all_to_cold().map_err(|e| e.to_string())?;
    eng.set_max_warm_bytes(64 * 1024 * 1024);

    let f_eph_trial = ws_dir.join("eph_trial_keep.txt");
    let f_eph_promote = ws_dir.join("eph_promote_me.txt");
    let f_eph_expire = ws_dir.join("eph_will_expire.txt");
    fs::write(&f_eph_trial, "Web tool trial result: transient weather telemetry 18C.\n")
        .map_err(|e| e.to_string())?;
    fs::write(
        &f_eph_promote,
        "Web spec clipping: Station Helios docking frequency is 121.5 MHz.\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(&f_eph_expire, "Low-value transient scratch output that should expire.\n")
        .map_err(|e| e.to_string())?;

    let t_base_ns: u64 = 1_700_500_000_000_000_000;
    let trial_ttl_ns: u64 = 60_000_000_000;
    eng.set_ephemeral_policy(EphemeralPolicy {
        clippings_dir: clip_dir.clone(),
        ephemeral_trial_steps: 50,
        ephemeral_trial_ttl_ns: trial_ttl_ns,
        promote_min_accesses: 2,
        promote_min_gaze: 0.15,
    })
    .map_err(|e| e.to_string())?;

    let p_eph_trial = eng
        .ingest_ephemeral_artifact(
            &f_eph_trial,
            Some("https://weather.local/station/1".to_string()),
            t_base_ns,
            BirthRole::External,
            false,
        )
        .map_err(|e| e.to_string())?;
    let p_eph_promote = eng
        .ingest_ephemeral_artifact(
            &f_eph_promote,
            Some("https://docs.helios.local/docking-spec".to_string()),
            t_base_ns + 1,
            BirthRole::External,
            true,
        )
        .map_err(|e| e.to_string())?;
    let p_eph_expire = eng
        .ingest_ephemeral_artifact(
            &f_eph_expire,
            Some("cmd:curl -s https://scratch.local/tmp".to_string()),
            t_base_ns + 2,
            BirthRole::External,
            false,
        )
        .map_err(|e| e.to_string())?;

    let gc_trial = eng
        .gc_sweep_at(t_base_ns + 10_000_000_000)
        .map_err(|e| e.to_string())?;
    let protected_during_trial = gc_trial.ephemeral_protected >= 3
        && eng.index().get(&p_eph_trial).is_some()
        && f_eph_trial.exists()
        && eng.index().get(&p_eph_expire).is_some()
        && f_eph_expire.exists();
    if !protected_during_trial {
        return Err(format!("Branch 1 trial protection failed: {gc_trial:?}"));
    }

    let _ = eng
        .recall_and_mount(p_eph_promote, MountMode::Sharp, 0)
        .map_err(|e| e.to_string())?;
    let (_, _) = eng
        .generate_and_reinforce(
            "<|im_start|>user\nWhat is the Station Helios docking frequency?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
            &gcfg,
        )
        .map_err(|e| e.to_string())?;

    let (promoted_to_clipping, clip_path_ok, clip_origin_preserved) =
        match eng.index().get(&p_eph_promote).map(|r| &r.source) {
            Some(SourceRef::EphemeralArtifact {
                root_id,
                rel_path,
                origin_uri,
                captured_at_ns,
                lifecycle: ArtifactLifecycle::PinnedClipping,
                expected_sha256,
            }) => {
                let (raw_clip, _) = eng
                    .policy()
                    .read_all_under_root(root_id, rel_path)
                    .map_err(|e| e.to_string())?;
                let parsed = parse_pinned_clipping(&raw_clip).map_err(|e| e.to_string())?;
                let path_ok = root_id == ROOT_CLIPPINGS && rel_path.ends_with(".clip");
                let meta_ok = origin_uri.as_deref() == Some("https://docs.helios.local/docking-spec")
                    && *captured_at_ns == t_base_ns + 1
                    && parsed.source_sha256 == *expected_sha256;
                (true, path_ok, meta_ok)
            }
            other => return Err(format!("Branch 2 promotion failed: {other:?}")),
        };

    let _ = eng.demote_to_cold(p_eph_promote).map_err(|e| e.to_string())?;

    let gc_expired = eng
        .gc_sweep_at(t_base_ns + 120_000_000_000)
        .map_err(|e| e.to_string())?;
    let expired_reaped_both = gc_expired.ephemeral_reaped >= 2
        && eng.index().get(&p_eph_expire).is_none()
        && !f_eph_expire.exists()
        && eng.index().get(&p_eph_trial).is_none()
        && !f_eph_trial.exists();
    let clipping_survived_gc_and_woke = eng.index().get(&p_eph_promote).is_some()
        && matches!(
            eng.recall_and_mount(p_eph_promote, MountMode::Sharp, 0),
            Ok(ref o) if o.source_tier == WakeupTier::Tier2ColdReencode
        );

    if !promoted_to_clipping
        || !clip_path_ok
        || !clip_origin_preserved
        || !expired_reaped_both
        || !clipping_survived_gc_and_woke
    {
        return Err(format!(
            "EphemeralArtifact lifecycle check failed: promoted={promoted_to_clipping} path_ok={clip_path_ok} \
             origin_ok={clip_origin_preserved} reaped={expired_reaped_both} survived_woke={clipping_survived_gc_and_woke}"
        ));
    }

    let nvidia_fds = count_open_nvidia_fds();
    println!(
        "[PROOF 4 PASS] fifo_reject={fifo_reject_ms:.2}ms symlink_blocked={symlink_escape_rejected} \
         gc_compacted={} live_rem={} high_gaze={high_peak_gaze:.4} survived_warm={high_survived_warm} \
         cold_evicted={cold_evicted_to_cold} ckvp_tamper_rejected={ckvp_tamper_rejected} \
         eph_trial_protected={protected_during_trial} eph_promoted={promoted_to_clipping} eph_reaped={}",
        gc.compacted_tombstones, gc.live_remaining, gc_expired.ephemeral_reaped
    );

    let json = format!(
        "{{\n\
         \x20\x20\"schema\": \"anamnesis_v2_proof4_gc_security_v1\",\n\
         \x20\x20\"ok\": true,\n\
         \x20\x20\"model_name\": \"Qwen3-0.6B-Q8_0\",\n\
         \x20\x20\"symlink_escape_rejected\": {symlink_escape_rejected},\n\
         \x20\x20\"fifo_reject_ms\": {},\n\
         \x20\x20\"fifo_rejected_nonblocking\": {fifo_rejected_nonblocking},\n\
         \x20\x20\"fifo_auto_tombstoned\": {fifo_auto_tombstoned},\n\
         \x20\x20\"deleted_auto_tombstoned\": {deleted_auto_tombstoned},\n\
         \x20\x20\"gc_sweep\": {{\n\
         \x20\x20\x20\x20\"scanned\": {},\n\
         \x20\x20\x20\x20\"tombstoned\": {},\n\
         \x20\x20\x20\x20\"hot_evicted\": {},\n\
         \x20\x20\x20\x20\"warm_removed\": {},\n\
         \x20\x20\x20\x20\"compacted_tombstones\": {},\n\
         \x20\x20\x20\x20\"reclaimed_bytes\": {},\n\
         \x20\x20\x20\x20\"live_remaining\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"live_pointer_healthy_after_gc\": {live_still_healthy},\n\
         \x20\x20\"ebbinghaus_gaze_retention\": {{\n\
         \x20\x20\x20\x20\"high_gaze_peak_mass\": {},\n\
         \x20\x20\x20\x20\"cold_zero_gaze_peak_mass\": {},\n\
         \x20\x20\x20\x20\"single_ckvp_bytes\": {single_ckvp_bytes},\n\
         \x20\x20\x20\x20\"max_warm_bytes\": {bounded_cap},\n\
         \x20\x20\x20\x20\"warm_bytes_after_eviction\": {},\n\
         \x20\x20\x20\x20\"warm_evictions_to_cold\": {},\n\
         \x20\x20\x20\x20\"high_gaze_survived_warm\": {high_survived_warm},\n\
         \x20\x20\x20\x20\"cold_zero_gaze_evicted_to_cold\": {cold_evicted_to_cold}\n\
         \x20\x20}},\n\
         \x20\x20\"ephemeral_lifecycle\": {{\n\
         \x20\x20\x20\x20\"protected_during_trial\": {protected_during_trial},\n\
         \x20\x20\x20\x20\"ephemeral_protected_count\": {},\n\
         \x20\x20\x20\x20\"promoted_to_pinned_clipping\": {promoted_to_clipping},\n\
         \x20\x20\x20\x20\"clipping_path_verified\": {clip_path_ok},\n\
         \x20\x20\x20\x20\"origin_uri_and_sha_preserved\": {clip_origin_preserved},\n\
         \x20\x20\x20\x20\"expired_artifacts_reaped\": {expired_reaped_both},\n\
         \x20\x20\x20\x20\"ephemeral_reaped_count\": {},\n\
         \x20\x20\x20\x20\"pinned_clipping_survived_gc_and_cold_wakeup\": {clipping_survived_gc_and_woke}\n\
         \x20\x20}},\n\
         \x20\x20\"ckvp_tamper_rejected\": {ckvp_tamper_rejected},\n\
         \x20\x20\"open_nvidia_fds\": {nvidia_fds}\n\
         }}\n",
        fmt_f64(fifo_reject_ms),
        gc.scanned,
        gc.tombstoned,
        gc.hot_evicted,
        gc.warm_removed,
        gc.compacted_tombstones,
        gc.reclaimed_bytes,
        gc.live_remaining,
        fmt_f64(high_peak_gaze),
        fmt_f64(cold_peak_gaze),
        acc_bounded.tier1_warm_bytes,
        acc_bounded.warm_evictions_to_cold,
        gc_trial.ephemeral_protected,
        gc_expired.ephemeral_reaped,
    );
    fs::write(artifacts_dir.join("proof4_gc_security_receipt.json"), json).map_err(|e| e.to_string())?;
    Ok(())
}

fn main() -> std::process::ExitCode {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let parent_root = manifest_dir
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| manifest_dir.clone());
    let artifacts_dir = env::var("ANAMNESIS_V2_ARTIFACTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("artifacts"));
    let model_06b = env::var("ANAMNESIS_V2_MODEL_06B")
        .or_else(|_| env::var("ANAMNESIS_TEST_MODEL_06B"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| parent_root.join("models/gguf/Qwen3-0.6B-Q8_0.gguf"));
    let model_4b = env::var("ANAMNESIS_V2_MODEL_4B")
        .or_else(|_| env::var("ANAMNESIS_TEST_MODEL_4B"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| parent_root.join("models/gguf/Qwen3-4B-Instruct-2507-Q6_K.gguf"));

    if let Err(e) = fs::create_dir_all(&artifacts_dir) {
        eprintln!("Failed to create artifacts dir: {e}");
        return std::process::ExitCode::FAILURE;
    }

    if count_open_nvidia_fds() != 0 {
        eprintln!("CPU-only invariant violated at startup: open_nvidia_fds != 0");
        return std::process::ExitCode::FAILURE;
    }

    if let Err(e) = run_proof1(&artifacts_dir) {
        eprintln!("PROOF 1 FAILED: {e}");
        return std::process::ExitCode::FAILURE;
    }
    if let Err(e) = run_proof2(&artifacts_dir, &model_06b, &model_4b) {
        eprintln!("PROOF 2 FAILED: {e}");
        return std::process::ExitCode::FAILURE;
    }
    if let Err(e) = run_proof3(&artifacts_dir, &model_4b) {
        eprintln!("PROOF 3 FAILED: {e}");
        return std::process::ExitCode::FAILURE;
    }
    if let Err(e) = run_proof4(&artifacts_dir, &model_06b) {
        eprintln!("PROOF 4 FAILED: {e}");
        return std::process::ExitCode::FAILURE;
    }

    if count_open_nvidia_fds() != 0 {
        eprintln!("CPU-only invariant violated at shutdown: open_nvidia_fds != 0");
        return std::process::ExitCode::FAILURE;
    }

    println!("ALL 4 ANAMNESIS V2 LIVE CPU PROOFS PASSED (0 NVIDIA FDs).");
    std::process::ExitCode::SUCCESS
}
