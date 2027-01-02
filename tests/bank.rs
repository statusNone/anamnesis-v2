// SPDX-License-Identifier: MIT
//! Comprehensive tests for `anamnesis.bank` pure routing atlas.

use anamnesis_v2::{
    format_session_jsonl_turn, resolve_source_live, Bank, BankKind, EdgeMode, Error,
    PlacementVerdict, PointerIndex, RootPolicy, SourceRef, BANK_APP_ID, ROOT_WORKSPACE,
};
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "anamnesis-bank-test-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p)?;
        Ok(Self(p))
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn bank_permissions_magic_wal_schema_and_injection_rejection() -> Result<()> {
    let tmp = TempDir::new("perms")?;
    let bank_dir = tmp.0.join("private");
    let bank_path = bank_dir.join("anamnesis.bank");

    let bank = Bank::open_or_create(&bank_path)?;
    assert_eq!(
        fs::metadata(&bank_dir)?.permissions().mode() & 0o777,
        0o700,
        "parent dir must be created 0700"
    );
    assert_eq!(
        fs::metadata(&bank_path)?.permissions().mode() & 0o777,
        0o600,
        "bank file must be created 0600"
    );
    assert_eq!(bank.journal_mode()?.to_ascii_lowercase(), "wal");

    // Verify zero prose/content/body columns in pointers table.
    let cols = bank.table_columns("pointers")?;
    for forbidden in ["content", "body", "prose", "text", "raw"] {
        assert!(
            !cols.iter().any(|c| c.eq_ignore_ascii_case(forbidden)),
            "forbidden prose column {forbidden} in pointers: {cols:?}"
        );
    }

    // Parameterized/strict ID validation rejects SQL injection attempts.
    assert!(bank.add_fs_leaf("ok'; DROP TABLE banks;--", &tmp.0, &[]).is_err());
    assert!(bank.get_node("ok'; DROP TABLE banks;--").is_err());
    assert!(bank.set_group("bad#name", &[], &[]).is_err());
    assert!(bank.set_group("../escape", &[], &[]).is_err());

    // Symlink to bank file rejected.
    let sym = tmp.0.join("sym.bank");
    symlink(&bank_path, &sym)?;
    assert!(matches!(
        Bank::open_or_create(&sym),
        Err(Error::NotRegularFile { .. })
    ));
    drop(bank);

    // Non-bank / corrupt file rejected fail-closed.
    let junk = tmp.0.join("junk.bank");
    fs::write(&junk, b"not a sqlite database at all")?;
    assert!(Bank::open_or_create(&junk).is_err());
    assert!(Bank::open_existing(&junk).is_err());
    assert!(Bank::open_readonly(&junk).is_err());

    // Valid SQLite DB with wrong application_id rejected fail-closed.
    let wrong_app = tmp.0.join("wrong.bank");
    {
        let mut policy = RootPolicy::new();
        policy.register_root("state_db", &tmp.0)?;
        let _sdb = anamnesis_v2::StateDb::open_or_create_under_root(
            &policy,
            "state_db",
            "wrong.bank",
        )?;
    }
    assert!(Bank::open_or_create(&wrong_app).is_err());
    assert!(Bank::open_readonly(&wrong_app).is_err());
    let _ = BANK_APP_ID;
    Ok(())
}

#[test]
fn dag_dedup_transitive_include_exclude_and_cycle_rejection() -> Result<()> {
    let tmp = TempDir::new("dag")?;
    let dirs = ["obsidian", "anamnesis", "fovea-kv", "session-core", "secret"];
    for d in dirs {
        fs::create_dir_all(tmp.0.join(d))?;
    }
    let bank_path = tmp.0.join("test.bank");
    let bank = Bank::open_or_create(&bank_path)?;

    bank.add_fs_leaf("obsidian", tmp.0.join("obsidian"), &[])?;
    bank.add_fs_leaf("anamnesis", tmp.0.join("anamnesis"), &[])?;
    bank.add_fs_leaf("fovea-kv", tmp.0.join("fovea-kv"), &[])?;
    bank.add_fs_leaf("session-core", tmp.0.join("session-core"), &[])?;
    bank.add_fs_leaf("secret", tmp.0.join("secret"), &[])?;

    // core-stack includes anamnesis, fovea-kv, session-core
    bank.set_group("core-stack", &["anamnesis", "fovea-kv", "session-core"], &[])?;
    // shared-grp also includes anamnesis (shared leaf deduplication) + secret
    bank.set_group("shared-grp", &["anamnesis", "secret"], &[])?;
    // monograph includes obsidian, core-stack, shared-grp; excludes session-core and secret
    bank.set_group(
        "monograph",
        &["obsidian", "core-stack", "shared-grp"],
        &["session-core", "secret"],
    )?;

    let view = bank.resolve_dag("monograph")?;
    let leaf_ids: Vec<&str> = view.leaves.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(leaf_ids, vec!["obsidian", "anamnesis", "fovea-kv"]);
    assert_eq!(view.excluded_leaves, vec!["secret", "session-core"]);

    // Exclude an entire group transitively included via monograph.
    bank.set_group("no-core", &["monograph"], &["core-stack"])?;
    let v2 = bank.resolve_dag("no-core")?;
    let ids2: Vec<&str> = v2.leaves.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids2, vec!["obsidian"]);

    // Tree marks shared leaf.
    let tree = bank.format_tree(Some("monograph"))?;
    assert!(tree.contains("(shared)"), "expected (shared) marker:\n{tree}");
    assert!(tree.contains("[exclude] session-core"), "tree:\n{tree}");

    // Direct self-edge rejected.
    assert!(bank.set_group("self-loop", &["self-loop"], &[]).is_err());
    // Outgoing edge from leaf rejected.
    assert!(bank
        .add_edge("obsidian", "anamnesis", EdgeMode::Include, 0)
        .is_err());

    // 2-cycle: a -> b -> a
    bank.set_group("g-a", &["obsidian"], &[])?;
    bank.set_group("g-b", &["g-a"], &[])?;
    let err2 = bank.set_group("g-a", &["g-b"], &[]).unwrap_err();
    assert!(err2.to_string().contains("cycle"), "err2={err2}");

    // 3-cycle: x -> y -> z -> x
    bank.set_group("g-x", &["obsidian"], &[])?;
    bank.set_group("g-y", &["g-x"], &[])?;
    bank.set_group("g-z", &["g-y"], &[])?;
    let err3 = bank.set_group("g-x", &["g-z"], &[]).unwrap_err();
    assert!(err3.to_string().contains("cycle"), "err3={err3}");
    // Verify original valid edge g-x -> obsidian remained intact after rolled-back cycle!
    assert_eq!(
        bank.resolve_dag("g-x")?
            .leaves
            .iter()
            .map(|n| n.id.as_str())
            .collect::<Vec<_>>(),
        vec!["obsidian"]
    );
    drop(bank);

    // Corrupted-DB read cycle check using raw sqlite3 CLI.
    let corrupt_path = tmp.0.join("cycle.bank");
    let cb = Bank::open_or_create(&corrupt_path)?;
    cb.add_fs_leaf("leaf1", tmp.0.join("obsidian"), &[])?;
    cb.set_group("c1", &["leaf1"], &[])?;
    cb.set_group("c2", &["c1"], &[])?;
    drop(cb);

    let st = Command::new("sqlite3")
        .arg(&corrupt_path)
        .arg("INSERT INTO edges (parent_id, child_id, mode, ord) VALUES ('c1', 'c2', 'include', 1);")
        .status()?;
    assert!(
        st.success(),
        "sqlite3 failed to inject cycle into {}",
        corrupt_path.display()
    );
    let cb2 = Bank::open_readonly(&corrupt_path)?;
    let err = cb2.resolve_dag("c1").unwrap_err();
    assert!(err.to_string().contains("cycle"), "corrupted read err={err}");

    Ok(())
}

#[test]
fn fs_sync_incremental_globs_symlink_rejection_and_zero_prose_canary() -> Result<()> {
    let tmp = TempDir::new("sync")?;
    let docs = tmp.0.join("docs");
    fs::create_dir_all(&docs)?;
    let outside = tmp.0.join("outside_secret.txt");
    fs::write(&outside, "OUTSIDE_SYMLINK_SECRET_CANARY_9911")?;

    let canary_fs = "ZEBRA_FLAMINGO_QUANTUM_CANARY_PHRASE_88442299";
    fs::write(docs.join("keep1.md"), format!("Architecture note\n{canary_fs}\n"))?;
    fs::write(docs.join("keep2.md"), "Rust memory safety and dir-fd confinement.\n")?;
    fs::write(docs.join("ignore.tmp"), "Should be skipped by exclude glob.\n")?;
    symlink(&outside, docs.join("escape.md"))?;

    let bank_path = tmp.0.join("atlas.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("docs", &docs, &["*.tmp".to_owned()])?;

    let r1 = bank.sync_bank("docs")?;
    assert_eq!(r1.kind, BankKind::Fs);
    assert_eq!(r1.added, 2, "only keep1.md and keep2.md should be indexed");
    assert_eq!(r1.updated, 0);
    assert_eq!(r1.deleted, 0);
    assert_eq!(r1.doc_count, 2);

    // Ensure exclude_glob and symlink were skipped.
    let ptrs = bank.list_pointers("docs")?;
    let rels: Vec<&str> = ptrs.iter().map(|p| p.rel_path.as_str()).collect();
    assert_eq!(rels, vec!["keep1.md", "keep2.md"]);

    // Second sync with zero edits is a pure incremental no-op.
    let r2 = bank.sync_bank("docs")?;
    assert_eq!(r2.added, 0);
    assert_eq!(r2.updated, 0);
    assert_eq!(r2.unchanged, 2);
    assert_eq!(r2.deleted, 0);

    // Modify one file (sleep briefly so mtime_ns strictly advances on all FS).
    thread::sleep(Duration::from_millis(15));
    fs::write(
        docs.join("keep2.md"),
        "Updated Rust memory safety with atomic writes and WAL.\n",
    )?;
    let r3 = bank.sync_bank("docs")?;
    assert_eq!(r3.added, 0);
    assert_eq!(r3.updated, 1);
    assert_eq!(r3.unchanged, 1);
    assert_eq!(r3.deleted, 0);

    // Delete one file -> pruned from pointers.
    fs::remove_file(docs.join("keep1.md"))?;
    let r4 = bank.sync_bank("docs")?;
    assert_eq!(r4.deleted, 1);
    assert_eq!(r4.doc_count, 1);

    // Also add and sync a session leaf with a unique canary phrase.
    let canary_sess = "ORCHID_NEBULA_SESSION_CANARY_PHRASE_55117733";
    let sess_log = tmp.0.join("sessions/core.jsonl");
    bank.add_session_leaf("core-sess", &sess_log)?;
    bank.append_session_turn("core-sess", "user", canary_sess, 1700000001)?;
    bank.append_session_turn("core-sess", "assistant", "Acknowledged router note.", 1700000002)?;

    let s_ptrs = bank.list_pointers("core-sess")?;
    assert_eq!(s_ptrs.len(), 2);
    assert_eq!(s_ptrs[0].line_start, 1);
    assert_eq!(s_ptrs[0].total_lines, 2);
    assert_eq!(s_ptrs[1].line_start, 2);
    assert_eq!(s_ptrs[1].total_lines, 2);

    // Append-only growth leaves turn 1 unchanged.
    bank.append_session_turn("core-sess", "user", "Followup calibration question.", 1700000003)?;
    let s_sync = bank.sync_bank("core-sess")?;
    assert_eq!(s_sync.unchanged, 3);
    assert_eq!(s_sync.added, 0);

    // Verify exact byte-span read through RootPolicy + format_session_jsonl_turn.
    let mut policy = RootPolicy::new();
    policy.register_root(ROOT_WORKSPACE, tmp.0.join("sessions"))?;
    let p0 = &bank.list_pointers("core-sess")?[0];
    let expected_sha = anamnesis_v2::hex_decode_32(&p0.sha256_hex)?;
    let src = SourceRef::LocalFile {
        whole_file: false,
        root_id: ROOT_WORKSPACE.into(),
        rel_path: p0.rel_path.clone(),
        byte_start: p0.byte_start,
        byte_end: p0.byte_end,
        expected_sha256: expected_sha,
    };
    let resolved = resolve_source_live(&src, &policy)?;
    assert_eq!(resolved.observed_sha256, expected_sha);
    let rendered = format_session_jsonl_turn(&resolved.bytes);
    assert!(rendered.starts_with("[user]\n"));
    assert!(rendered.contains(canary_sess));

    drop(bank);

    // Inspect raw SQLite bytes (+ WAL if present): ZERO canary prose may appear inside `.bank`!
    let mut raw_db = fs::read(&bank_path)?;
    let wal_path = PathBuf::from(format!("{}-wal", bank_path.display()));
    if wal_path.exists() {
        raw_db.extend(fs::read(&wal_path)?);
    }
    assert!(
        !contains_bytes(&raw_db, canary_fs.as_bytes()),
        "FS canary prose leaked into anamnesis.bank!"
    );
    assert!(
        !contains_bytes(&raw_db, canary_sess.as_bytes()),
        "Session canary prose leaked into anamnesis.bank!"
    );
    assert!(
        !contains_bytes(&raw_db, b"OUTSIDE_SYMLINK_SECRET_CANARY_9911"),
        "Symlink escape canary leaked into anamnesis.bank!"
    );

    // Verify remove_node never deletes user files on disk.
    let bank2 = Bank::open_existing(&bank_path)?;
    assert!(bank2.remove_node("docs")?);
    assert!(docs.join("keep2.md").is_file());
    assert!(sess_log.is_file());

    // Verify loading a leaf into PointerIndex + Bm25Sidecar works cleanly.
    let (_node, _root, idx, sc_opt) = bank2.load_leaf_pack_parts("core-sess")?;
    let idx: PointerIndex = idx;
    assert_eq!(idx.len(), 3);
    assert!(sc_opt.is_some());
    idx.set_bm25_sidecar(sc_opt)?;

    Ok(())
}

#[test]
fn zero_training_placement_single_bridge_ood_and_newborn() -> Result<()> {
    let tmp = TempDir::new("place")?;
    let rust_dir = tmp.0.join("rust");
    let cook_dir = tmp.0.join("cooking");
    let tiny_dir = tmp.0.join("tiny");
    fs::create_dir_all(&rust_dir)?;
    fs::create_dir_all(&cook_dir)?;
    fs::create_dir_all(&tiny_dir)?;

    for (name, body) in [
        ("a.md", "rust borrow checker lifetime ownership memory safety compiler"),
        ("b.md", "rust async tokio runtime futures polling executor safety"),
        ("c.md", "rust trait generics impl compiler monomorphization borrow"),
        ("d.md", "rust cargo workspace crate dependencies compiler testing"),
    ] {
        fs::write(rust_dir.join(name), body)?;
    }
    for (name, body) in [
        ("r1.md", "sourdough bread fermentation starter flour yeast oven baking"),
        ("r2.md", "pasta sauce tomato garlic basil olive oil simmer kitchen"),
        ("r3.md", "chocolate cake butter sugar cocoa flour frosting baking"),
        ("r4.md", "roasted chicken herbs lemon garlic butter skillet kitchen"),
    ] {
        fs::write(cook_dir.join(name), body)?;
    }
    // Newborn leaf (< 3 docs)
    fs::write(tiny_dir.join("t1.md"), "telescope optics mirror aperture nebula astronomy")?;

    let bank_path = tmp.0.join("place.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("rust", &rust_dir, &[])?;
    bank.add_fs_leaf("cooking", &cook_dir, &[])?;
    bank.add_fs_leaf("tiny", &tiny_dir, &[])?;
    bank.sync_all()?;

    // 1. Single-node strong fit
    let p_rust = bank.place_content("rust borrow checker lifetime compiler ownership crate")?;
    assert_eq!(p_rust.verdict, PlacementVerdict::FitsExisting);
    assert!(
        p_rust.matching_nodes.contains(&"rust".to_owned()),
        "scores={:?}",
        p_rust.scores
    );
    assert!(!p_rust.matching_nodes.contains(&"cooking".to_owned()));

    // 2. Multi-node DAG bridge fit (spans both rust and cooking terms)
    let p_bridge = bank.place_content(
        "rust borrow checker compiler tokio runtime sourdough bread fermentation yeast oven baking kitchen",
    )?;
    assert_eq!(p_bridge.verdict, PlacementVerdict::FitsExisting);
    assert!(
        p_bridge.matching_nodes.contains(&"rust".to_owned())
            && p_bridge.matching_nodes.contains(&"cooking".to_owned()),
        "expected bridge fit across rust & cooking, got {:?}",
        p_bridge.scores
    );

    // 3. Orthogonal OOD content -> NeedsNewNode
    let p_ood = bank.place_content(
        "paleontology triassic ammonite fossil limestone sedimentary stratum excavation",
    )?;
    assert_eq!(
        p_ood.verdict,
        PlacementVerdict::NeedsNewNode,
        "expected OOD, got {:?}",
        p_ood.scores
    );

    // 4. Newborn leaf (doc_count < 3) must report z_score=None and never NaN/inf.
    let tiny_score = p_ood
        .scores
        .iter()
        .find(|s| s.bank_id == "tiny")
        .ok_or("missing tiny score")?;
    assert_eq!(tiny_score.doc_count, 1);
    assert!(tiny_score.z_score.is_none());
    assert!(tiny_score.centroid_cos.is_finite());
    assert!(tiny_score.max_ptr_cos.is_finite());

    // 5. place_file matches place_content without mutating disk.
    let query_file = tmp.0.join("query.md");
    fs::write(&query_file, "sourdough fermentation yeast oven flour baking recipe")?;
    let p_file = bank.place_file(&query_file)?;
    assert_eq!(p_file.verdict, PlacementVerdict::FitsExisting);
    assert!(p_file.matching_nodes.contains(&"cooking".to_owned()));

    // 6. TOML export is valid and lists leaves before groups.
    bank.set_group("life", &["cooking", "tiny"], &[])?;
    let exported = bank.export_toml()?;
    let leaf_pos = exported.find("[bank.cooking]").ok_or("missing cooking")?;
    let group_pos = exported.find("[bank.life]").ok_or("missing life")?;
    assert!(leaf_pos < group_pos, "leaves must precede groups:\n{exported}");
    assert!(exported.contains("kind = \"fs\""));
    assert!(exported.contains("kind = \"group\""));
    assert!(exported.contains("include = [\"cooking\", \"tiny\"]"));

    Ok(())
}

#[test]
fn cli_bank_commands_and_config_roundtrip() -> Result<()> {
    let tmp = TempDir::new("cli")?;
    let bin = env!("CARGO_BIN_EXE_anamnesis");
    let bank_path = tmp.0.join("cli.bank");
    let bank_s = bank_path.to_str().ok_or("bank path")?;
    let docs = tmp.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(docs.join("a.md"), "vulkan shader pipeline descriptor set graphics")?;
    fs::write(docs.join("b.md"), "vulkan command buffer swapchain frame graphics")?;
    fs::write(docs.join("c.md"), "vulkan memory barrier semaphore synchronization")?;
    fs::write(docs.join("skip.log"), "excluded log file")?;

    let run_cli = |args: &[&str]| -> Result<String> {
        let out = Command::new(bin)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args(args)
            .output()?;
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "cmd {args:?} failed:\n{combined}");
        Ok(combined)
    };

    run_cli(&[
        "bank",
        "add",
        "gfx",
        docs.to_str().ok_or("docs")?,
        "--bank-file",
        bank_s,
        "--exclude-glob",
        "*.log",
    ])?;
    run_cli(&[
        "bank",
        "add-session",
        "chat1",
        "--log",
        tmp.0.join("chat1.jsonl").to_str().ok_or("log")?,
        "--bank-file",
        bank_s,
    ])?;
    run_cli(&[
        "bank",
        "group",
        "work",
        "--include",
        "gfx,chat1",
        "--bank-file",
        bank_s,
    ])?;
    let sync_out = run_cli(&["bank", "sync", "--bank-file", bank_s])?;
    assert!(sync_out.contains("gfx [fs] +3"), "{sync_out}");
    assert!(sync_out.contains("chat1 [session]"), "{sync_out}");

    let tree_out = run_cli(&["bank", "tree", "--bank-file", bank_s])?;
    assert!(tree_out.contains("work"), "{tree_out}");
    assert!(tree_out.contains("gfx"), "{tree_out}");
    assert!(tree_out.contains("chat1"), "{tree_out}");

    let place_out = run_cli(&[
        "bank",
        "place",
        "--text",
        "vulkan shader swapchain command buffer graphics",
        "--bank-file",
        bank_s,
        "--json",
    ])?;
    assert!(place_out.contains("\"verdict\":\"fits_existing\""), "{place_out}");
    assert!(place_out.contains("\"gfx\""), "{place_out}");

    let export_out = run_cli(&["bank", "export", "--bank-file", bank_s])?;
    assert!(export_out.contains("[bank.gfx]"), "{export_out}");
    assert!(export_out.contains("[bank.work]"), "{export_out}");

    // Config TOML [bank] roundtrip via `setup`
    let cfg_path = tmp.0.join("config.toml");
    fs::write(
        &cfg_path,
        format!("model_dirs = []\n\n[bank]\nfile = \"{}\"\ndefault = \"work\"\n", bank_s),
    )?;
    let mut setup_child = Command::new(bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["setup", "--config", cfg_path.to_str().ok_or("cfg")?, "--no-color"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = setup_child.stdin.take() {
        use std::io::Write;
        stdin.write_all(b"\n\n\n\ny\n")?;
    }
    let setup_out = setup_child.wait_with_output()?;
    assert!(
        setup_out.status.success(),
        "setup failed: {}",
        String::from_utf8_lossy(&setup_out.stderr)
    );
    let saved = fs::read_to_string(&cfg_path)?;
    assert!(saved.contains("[bank]"), "saved config lost [bank]:\n{saved}");
    assert!(saved.contains("default = \"work\""), "saved config lost default:\n{saved}");
    assert!(saved.contains(bank_s), "saved config lost bank file:\n{saved}");

    Ok(())
}

#[test]
fn relocation_check_unique_in_scope_out_of_scope_ambiguous_and_symlink() -> Result<()> {
    let tmp = TempDir::new("reloc")?;
    let root = tmp.0.join("approved");
    let outside = tmp.0.join("outside");
    let nested = root.join("sub/dir");
    fs::create_dir_all(&nested)?;
    fs::create_dir_all(&outside)?;

    let body = b"Unique relocated beacon content: PHOENIX-9911-DELTA.\n";
    let sha = anamnesis_v2::sha256_bytes(body);
    let orig = root.join("beacon.md");
    fs::write(&orig, body)?;

    // Move inside approved root -> unique exact (size, sha256) match found.
    let moved = nested.join("beacon_renamed.md");
    fs::rename(&orig, &moved)?;
    let found = anamnesis_v2::find_relocated_file_in_scope(
        &root,
        &["*.tmp".to_owned()],
        body.len() as u64,
        &sha,
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES,
    )?;
    let (rel, bytes, _hint) = found.ok_or("expected unique relocated match")?;
    assert_eq!(rel, "sub/dir/beacon_renamed.md");
    assert_eq!(bytes.as_slice(), body);

    // Same-size modified content -> SHA-256 mismatch -> None.
    let wrong_body = b"Unique relocated beacon content: PHOENIX-9911-WRONG.\n";
    assert_eq!(wrong_body.len(), body.len());
    fs::write(&moved, wrong_body)?;
    assert!(anamnesis_v2::find_relocated_file_in_scope(
        &root,
        &[],
        body.len() as u64,
        &sha,
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES,
    )?
    .is_none());

    // Ambiguous duplicate exact copies inside approved root -> None (fail closed).
    fs::write(&moved, body)?;
    let dup = root.join("copy_of_beacon.md");
    fs::write(&dup, body)?;
    assert!(anamnesis_v2::find_relocated_file_in_scope(
        &root,
        &[],
        body.len() as u64,
        &sha,
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES,
    )?
    .is_none());

    // Excluded by glob -> ignored cleanly, leaving the other copy unique.
    let tmp_dup = root.join("copy_of_beacon.tmp");
    fs::rename(&dup, &tmp_dup)?;
    let found2 = anamnesis_v2::find_relocated_file_in_scope(
        &root,
        &["*.tmp".to_owned()],
        body.len() as u64,
        &sha,
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES,
    )?;
    assert_eq!(
        found2.map(|(r, _, _)| r).as_deref(),
        Some("sub/dir/beacon_renamed.md")
    );
    fs::remove_file(&tmp_dup)?;

    // Move outside approved root + drop a symlink inside root pointing to it -> None (O_NOFOLLOW!).
    let ext_file = outside.join("beacon_ext.md");
    fs::rename(&moved, &ext_file)?;
    symlink(&ext_file, root.join("sym_beacon.md"))?;
    assert!(anamnesis_v2::find_relocated_file_in_scope(
        &root,
        &[],
        body.len() as u64,
        &sha,
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES,
    )?
    .is_none());

    Ok(())
}

#[test]
fn resized_file_sync_keeps_single_pointer_and_remounts_cleanly() -> Result<()> {
    let tmp = TempDir::new("resize")?;
    let docs = tmp.0.join("docs");
    fs::create_dir_all(&docs)?;
    let f = docs.join("note.md");
    let v1 = "Initial 47-byte routing note for resize test!!\n";
    assert_eq!(v1.len(), 47);
    fs::write(&f, v1)?;

    let bank_path = tmp.0.join("resize.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("docs", &docs, &[])?;
    let r1 = bank.sync_bank("docs")?;
    assert_eq!(r1.added, 1);
    assert_eq!(r1.doc_count, 1);

    // Append 21 bytes (total length 68).
    thread::sleep(Duration::from_millis(15));
    let v2 = format!("{v1}Extra 21 bytes here!\n");
    assert_eq!(v2.len(), 68);
    fs::write(&f, &v2)?;

    let r2 = bank.sync_bank("docs")?;
    assert_eq!(r2.updated, 1);
    assert_eq!(r2.doc_count, 1);

    let ptrs = bank.list_pointers("docs")?;
    assert_eq!(ptrs.len(), 1, "expected strictly 1 pointer row, got {ptrs:?}");
    assert_eq!(ptrs[0].byte_start, 0);
    assert_eq!(ptrs[0].byte_end, 68);
    assert_eq!(ptrs[0].size_bytes, 68);

    // Remount into PackCatalog cleanly with zero BM25 sidecar corpus mismatch.
    let (_node, mount_root, index, sidecar) = bank.load_leaf_pack_parts("docs")?;
    let mut catalog = anamnesis_v2::PackCatalog::new();
    catalog.mount_preloaded_pack(
        "docs".into(),
        ROOT_WORKSPACE.into(),
        &mount_root,
        index,
        sidecar,
        vec!["fs".into()],
        Some("bank:docs".into()),
        anamnesis_v2::RetrievalMode::Bm25Hybrid,
    )?;
    Ok(())
}

#[test]
fn remove_single_file_leaf_clears_scope_meta() -> Result<()> {
    let tmp = TempDir::new("single-scope")?;
    let single_dir = tmp.0.join("single");
    let full_dir = tmp.0.join("full");
    fs::create_dir_all(&single_dir)?;
    fs::create_dir_all(&full_dir)?;
    let one = single_dir.join("only.md");
    fs::write(&one, "single scoped document alpha beta gamma\n")?;
    fs::write(full_dir.join("a.md"), "first dir document delta epsilon\n")?;
    fs::write(full_dir.join("b.md"), "second dir document zeta eta theta\n")?;

    let bank_path = tmp.0.join("scope.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.sync_single_file_leaf("foo", &one)?;
    assert_eq!(bank.list_pointers("foo")?.len(), 1);

    assert!(bank.remove_node("foo")?);
    bank.add_fs_leaf("foo", &full_dir, &[])?;
    let r = bank.sync_bank("foo")?;
    assert_eq!(r.doc_count, 2, "stale single_file scope hid directory files: {r:?}");
    assert_eq!(bank.list_pointers("foo")?.len(), 2);

    // Also verify overwriting a live single-file leaf directly with add_fs_leaf clears scope meta.
    bank.sync_single_file_leaf("bar", &one)?;
    assert_eq!(bank.list_pointers("bar")?.len(), 1);
    bank.add_fs_leaf("bar", &full_dir, &[])?;
    let r2 = bank.sync_bank("bar")?;
    assert_eq!(r2.doc_count, 2, "add_fs_leaf did not clear single_file scope: {r2:?}");
    Ok(())
}

#[test]
fn foreign_delete_mode_db_is_bit_identical_on_rejection() -> Result<()> {
    let tmp = TempDir::new("foreign-ro")?;
    let foreign = tmp.0.join("foreign.db");
    let st = Command::new("sqlite3")
        .arg(&foreign)
        .arg("PRAGMA journal_mode=DELETE; CREATE TABLE t(x TEXT); INSERT INTO t VALUES ('keep');")
        .status()?;
    assert!(st.success(), "failed to create foreign sqlite db");

    let before_bytes = fs::read(&foreign)?;
    let before_sha = anamnesis_v2::sha256_bytes(&before_bytes);

    assert!(Bank::open_existing(&foreign).is_err());
    assert!(Bank::open_or_create(&foreign).is_err());
    assert!(Bank::open_readonly(&foreign).is_err());

    let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["bank", "sync", "--bank-file", foreign.to_str().ok_or("foreign")?])
        .output()?;
    assert!(!out.status.success());

    let after_bytes = fs::read(&foreign)?;
    let after_sha = anamnesis_v2::sha256_bytes(&after_bytes);
    assert_eq!(
        before_sha, after_sha,
        "foreign DB bytes were mutated when rejected!"
    );
    assert!(!PathBuf::from(format!("{}-wal", foreign.display())).exists());
    assert!(!PathBuf::from(format!("{}-shm", foreign.display())).exists());
    Ok(())
}

#[test]
fn relocation_wide_dir_bounds_enumerated_entries() -> Result<()> {
    let tmp = TempDir::new("wide-reloc")?;
    let wide = tmp.0.join("wide");
    fs::create_dir_all(&wide)?;
    for i in 0..2200usize {
        fs::write(wide.join(format!("f_{i:04}.txt")), "x\n")?;
    }
    let missing_sha = anamnesis_v2::sha256_bytes(b"definitely-missing-content-needle");
    let (found, visited) = anamnesis_v2::find_relocated_file_in_scope_counted(
        &wide,
        &[],
        33,
        &missing_sha,
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES,
    )?;
    assert!(found.is_none());
    assert_eq!(
        visited,
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES,
        "must stop enumerating at max_entries={}",
        anamnesis_v2::BANK_RELOCATE_MAX_ENTRIES
    );

    // Budget cap reached even when a single matching file exists must discard the tentative match.
    let small = tmp.0.join("small-budget");
    fs::create_dir_all(&small)?;
    let needle = b"unique-needle-before-cap-012345\n";
    let needle_sha = anamnesis_v2::sha256_bytes(needle);
    fs::write(small.join("a_match.txt"), needle)?;
    for i in 0..10usize {
        fs::write(small.join(format!("z_{i:02}.txt")), "x\n")?;
    }
    let (capped_found, capped_visited) = anamnesis_v2::find_relocated_file_in_scope_counted(
        &small,
        &[],
        needle.len() as u64,
        &needle_sha,
        5,
    )?;
    assert!(
        capped_found.is_none(),
        "must discard tentative match when budget exhausts before full scan"
    );
    assert_eq!(capped_visited, 5, "must not pull entry #(max_entries + 1)");
    Ok(())
}

#[test]
fn empty_file_and_fresh_bank_enforce_0600_on_main_wal_and_shm() -> Result<()> {
    let tmp = TempDir::new("wal-perms")?;
    let docs = tmp.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(docs.join("a.md"), "alpha beta gamma wal perm test\n")?;

    let assert_all_0600 = |path: &Path| -> Result<()> {
        for candidate in [
            path.to_path_buf(),
            PathBuf::from(format!("{}-wal", path.display())),
            PathBuf::from(format!("{}-shm", path.display())),
        ] {
            if candidate.exists() {
                let mode = fs::metadata(&candidate)?.permissions().mode() & 0o777;
                assert_eq!(
                    mode, 0o600,
                    "expected 0600 on {}, got {:o}",
                    candidate.display(),
                    mode
                );
            }
        }
        Ok(())
    };

    // Path 1: brand-new file
    let fresh = tmp.0.join("fresh.bank");
    let b1 = Bank::open_or_create(&fresh)?;
    b1.add_fs_leaf("docs", &docs, &[])?;
    b1.sync_bank("docs")?;
    assert_all_0600(&fresh)?;
    drop(b1);

    // Path 2: pre-existing 0-byte 0644 file
    let empty = tmp.0.join("empty.bank");
    fs::write(&empty, b"")?;
    fs::set_permissions(&empty, fs::Permissions::from_mode(0o644))?;
    let b2 = Bank::open_or_create(&empty)?;
    b2.add_fs_leaf("docs", &docs, &[])?;
    b2.sync_bank("docs")?;
    assert_all_0600(&empty)?;
    drop(b2);

    Ok(())
}

#[test]
fn corrupt_pointer_rel_path_fails_closed_on_load() -> Result<()> {
    let tmp = TempDir::new("bad-rel")?;
    let docs = tmp.0.join("docs");
    fs::create_dir_all(&docs)?;
    let bank_path = tmp.0.join("badrel.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("docs", &docs, &[])?;
    drop(bank);

    let zeros_hex = "0".repeat(64);
    let st = Command::new("sqlite3")
        .arg(&bank_path)
        .arg(format!(
            "INSERT INTO pointers \
             (bank_id, rel_path, byte_start, byte_end, line_start, line_end, total_lines, mtime_ns, size_bytes, sha256_hex, vec_f16, doc_len_tokens, updated_at) \
             VALUES ('docs', '../escape.txt', 0, 10, 1, 1, 1, 0, 10, '{zeros_hex}', zeroblob(1024), 1, 0);"
        ))
        .status()?;
    assert!(st.success(), "failed to inject bad rel_path");

    let bank2 = Bank::open_readonly(&bank_path)?;
    let err = bank2.list_pointers("docs").unwrap_err();
    assert!(
        matches!(err, Error::CorruptFormat(_)) && err.to_string().contains("rel_path"),
        "expected CorruptFormat on ../escape.txt, got: {err}"
    );
    assert!(bank2.load_leaf_pack_parts("docs").is_err());
    Ok(())
}

#[allow(dead_code)]
fn _check_path_unused(_: &Path) {}
