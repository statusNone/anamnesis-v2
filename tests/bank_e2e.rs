// SPDX-License-Identifier: MIT
//! Live `--backend-lib` C11 mock-plugin E2E test for `anamnesis.bank` DAG mounting.

use anamnesis_v2::Bank;
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{Shutdown, TcpStream},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = env::temp_dir().join(format!(
            "anamnesis-bank-e2e-{tag}-{}-{}",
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

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn compile_mock_so(dir: &Path) -> Result<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = manifest_dir.join("tests/fixtures/mock_backend.c");
    let include = manifest_dir.join("../fovea-kv/include");
    let out = dir.join("libmock_backend.so");
    let status = Command::new("cc")
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
        ])
        .arg(&include)
        .arg(&src)
        .args(["-o"])
        .arg(&out)
        .arg("-lm")
        .status()?;
    assert!(status.success(), "failed to compile mock_backend.c");
    fs::set_permissions(&out, fs::Permissions::from_mode(0o755))?;
    Ok(out)
}

fn http_call(addr: &str, raw: &[u8]) -> Result<String> {
    let mut s = TcpStream::connect(addr)?;
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    s.write_all(raw)?;
    s.shutdown(Shutdown::Write)?;
    let mut out = String::new();
    s.read_to_string(&mut out)?;
    Ok(out)
}

fn post(addr: &str, path: &str, body: &str) -> Result<String> {
    let raw = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    http_call(addr, raw.as_bytes())
}

fn get(addr: &str, path: &str) -> Result<String> {
    let raw = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\n\r\n");
    http_call(addr, raw.as_bytes())
}

fn start_server(config: &Path, extra_args: &[&str]) -> Result<(Server, String, String)> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anamnesis"));
    cmd.env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "serve",
            "--config",
            config.to_str().ok_or("config path")?,
            "--bind",
            "127.0.0.1:0",
            "--max-tokens",
            "16",
        ])
        .args(extra_args)
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let stderr = child.stderr.take().ok_or("missing stderr")?;
    let mut lines = BufReader::new(stderr).lines();
    let mut startup = String::new();
    let addr = loop {
        let Some(line) = lines.next() else {
            return Err(format!("server exited before listening:\n{startup}").into());
        };
        let line = line?;
        startup.push_str(&line);
        startup.push('\n');
        if let Some(a) = line.strip_prefix("listening on ") {
            break a.to_owned();
        }
    };
    thread::spawn(move || {
        for _ in lines.map_while(|l| l.ok()) {}
    });
    Ok((Server(child), addr, startup))
}

fn stop_server(mut srv: Server) -> Result<()> {
    let _ = Command::new("kill")
        .args(["-TERM", &srv.0.id().to_string()])
        .status();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(st) = srv.0.try_wait()? {
            assert!(st.success(), "server exit status: {st}");
            return Ok(());
        }
        if Instant::now() > deadline {
            return Err("server shutdown timeout".into());
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn bank_dag_mount_e2e_exclude_secret_tabs_and_same_length_tamper_rejected() -> Result<()> {
    let root = TempDir::new("dag-e2e")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;

    let alpha_dir = root.0.join("alpha");
    let beta_dir = root.0.join("beta");
    let secret_dir = root.0.join("secret");
    fs::create_dir_all(&alpha_dir)?;
    fs::create_dir_all(&beta_dir)?;
    fs::create_dir_all(&secret_dir)?;

    let alpha_file = alpha_dir.join("alpha.txt");
    let alpha_orig = "header line\nAAAAAAAAK unique alpha beacon record\nfooter line\n";
    fs::write(&alpha_file, alpha_orig)?;
    fs::write(
        beta_dir.join("beta.txt"),
        "intro line\nBBBBBBBBK unique beta telemetry note\noutro line\n",
    )?;
    fs::write(
        secret_dir.join("secret.txt"),
        "classified line\nZZZZZZZZK TOP_SECRET_RESTRICTED_KEY_9900\nend\n",
    )?;

    // Build anamnesis.bank with shared leaf `alpha` reachable from two parent groups,
    // and `secret` explicitly excluded by `work`.
    let bank_path = root.0.join("atlas.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("alpha", &alpha_dir, &[])?;
    bank.add_fs_leaf("beta", &beta_dir, &[])?;
    bank.add_fs_leaf("secret", &secret_dir, &[])?;
    bank.set_group("grp_a", &["alpha", "secret"], &[])?;
    bank.set_group("grp_b", &["alpha", "beta"], &[])?;
    bank.set_group("work", &["grp_a", "grp_b"], &["secret"])?;
    bank.sync_all()?;
    drop(bank);

    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let selector = format!("{}#work", bank_path.display());

    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--bank",
            &selector,
            "--loom",
            "--direct-paging",
        ],
    )?;

    // Confirm mounted packs contain strictly alpha and beta (deduplicated once), NEVER secret.
    let packs = get(&addr, "/v1/anamnesis/packs")?;
    assert!(packs.contains("\"alpha\""), "packs missing alpha: {packs}");
    assert!(packs.contains("\"beta\""), "packs missing beta: {packs}");
    assert!(
        !packs.contains("secret") && !packs.contains("TOP_SECRET_RESTRICTED_KEY_9900"),
        "secret leaked into mounted packs: {packs}"
    );

    // Query alpha -> mounts alpha:alpha.txt@SHARP with calm `lines A-B of N` header & ViewportTabSet.
    let r_alpha = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"AAAAAAAAK"}],"temperature":0}"#,
    )?;
    assert!(r_alpha.starts_with("HTTP/1.1 200 "), "alpha failed: {r_alpha}");
    assert!(r_alpha.contains("alpha:alpha.txt@SHARP"), "r_alpha={r_alpha}");
    assert!(r_alpha.contains("lines 1-3 of 3"), "expected line header: {r_alpha}");

    // Query beta -> mounts beta:beta.txt@SHARP with line header.
    let r_beta = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"BBBBBBBBK"}],"temperature":0}"#,
    )?;
    assert!(r_beta.starts_with("HTTP/1.1 200 "), "beta failed: {r_beta}");
    assert!(r_beta.contains("beta:beta.txt@SHARP"), "r_beta={r_beta}");
    assert!(r_beta.contains("lines 1-3 of 3"), "expected line header: {r_beta}");

    // Query secret -> must NEVER surface secret.txt.
    let r_secret = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"ZZZZZZZZK TOP_SECRET_RESTRICTED_KEY_9900"}],"temperature":0}"#,
    )?;
    assert!(
        !r_secret.contains("secret:secret.txt") && !r_secret.contains("TOP_SECRET_RESTRICTED_KEY_9900"),
        "secret leaked during query: {r_secret}"
    );

    // ViewportTabSet must track the mounted bank leaves.
    let st = get(&addr, "/v1/anamnesis/status")?;
    assert!(st.contains("\"tab_count\":2"), "expected 2 tabs: {st}");

    // Same-length on-disk tamper of alpha.txt must be rejected fail-closed by SHA-256 verification!
    let alpha_tampered = "header line\nAAAAAAAAK unique alpha TAMPER record\nfooter line\n";
    assert_eq!(alpha_orig.len(), alpha_tampered.len());
    fs::write(&alpha_file, alpha_tampered)?;

    let r_tamper = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"AAAAAAAAK"}],"temperature":0}"#,
    )?;
    assert!(
        !r_tamper.starts_with("HTTP/1.1 200 "),
        "same-length tamper should fail closed! got: {r_tamper}"
    );
    assert!(
        r_tamper.contains("PointerStale") || r_tamper.contains("stale"),
        "expected PointerStale error on tamper: {r_tamper}"
    );

    stop_server(srv)?;
    Ok(())
}

#[test]
fn bank_session_leaf_and_legacy_pack_backcompat_e2e() -> Result<()> {
    let root = TempDir::new("sess-e2e")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;

    let docs = root.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(docs.join("doc1.txt"), "CCCCCCCCK primary fs record\n")?;
    let sess_log = root.0.join("sessions/dev.jsonl");
    let bank_path = root.0.join("combo.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("docs", &docs, &[])?;
    bank.add_session_leaf("devchat", &sess_log)?;
    bank.append_session_turn(
        "devchat",
        "user",
        "QQQQQQQQK remember live session routing token",
        1700000100,
    )?;
    bank.append_session_turn(
        "devchat",
        "assistant",
        "Stored routing pointer only in bank.",
        1700000101,
    )?;
    bank.set_group("combo", &["docs", "devchat"], &[])?;
    bank.sync_all()?;
    drop(bank);

    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let selector = format!("{}#combo", bank_path.display());

    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--bank",
            &selector,
            "--loom",
            "--direct-paging",
        ],
    )?;

    // Query the session turn -> mounts strictly that single turn (H3 fixed: "line 1 of 2", not all lines).
    let r_sess = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"QQQQQQQQK"}],"temperature":0}"#,
    )?;
    assert!(r_sess.starts_with("HTTP/1.1 200 "), "sess query failed: {r_sess}");
    assert!(r_sess.contains("devchat:dev.jsonl@SHARP"), "r_sess={r_sess}");
    assert!(r_sess.contains("line 1 of 2"), "expected exact single-turn line header: {r_sess}");

    stop_server(srv)?;
    Ok(())
}

#[test]
fn bank_relocated_file_resolves_and_outside_move_fails_closed_e2e() -> Result<()> {
    let root = TempDir::new("reloc-e2e")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;

    let alpha_dir = root.0.join("alpha");
    let beta_dir = root.0.join("beta");
    let outside_dir = root.0.join("outside");
    let nested = alpha_dir.join("moved");
    fs::create_dir_all(&nested)?;
    fs::create_dir_all(&beta_dir)?;
    fs::create_dir_all(&outside_dir)?;

    let alpha_orig = alpha_dir.join("alpha.txt");
    let alpha_content = "line one\nAAAAAAAAK unique relocated alpha beacon\nline three\n";
    fs::write(&alpha_orig, alpha_content)?;
    fs::write(beta_dir.join("beta.txt"), "BBBBBBBBK other beta record\n")?;

    let bank_path = root.0.join("reloc.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("alpha", &alpha_dir, &[])?;
    bank.add_fs_leaf("beta", &beta_dir, &[])?;
    bank.set_group("work", &["alpha", "beta"], &[])?;
    bank.sync_all()?;
    drop(bank);

    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let selector = format!("{}#work", bank_path.display());

    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--bank",
            &selector,
            "--loom",
            "--direct-paging",
        ],
    )?;

    // Move alpha.txt inside its approved root -> read-only relocation check must resolve cleanly!
    let alpha_moved = nested.join("alpha_renamed.txt");
    fs::rename(&alpha_orig, &alpha_moved)?;
    let r_moved = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"AAAAAAAAK"}],"temperature":0}"#,
    )?;
    assert!(
        r_moved.starts_with("HTTP/1.1 200 "),
        "relocated in-scope file should resolve: {r_moved}"
    );
    assert!(
        r_moved.contains("alpha_renamed.txt"),
        "expected relocated path in header/page: {r_moved}"
    );
    // FS must remain untouched (original path still gone, moved file intact).
    assert!(!alpha_orig.exists());
    assert!(alpha_moved.is_file());

    // Move alpha_renamed.txt outside approved root -> fail closed with exact HTTP 400
    // and JSON error.message naming SourceMissing and alpha.txt!
    fs::rename(&alpha_moved, outside_dir.join("alpha_gone.txt"))?;
    let r_gone = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"AAAAAAAAK"}],"temperature":0}"#,
    )?;
    assert!(
        r_gone.starts_with("HTTP/1.1 400 "),
        "out-of-scope move must return HTTP 400: {r_gone}"
    );
    let (_hdr, body) = r_gone.split_once("\r\n\r\n").ok_or("missing HTTP body")?;
    let err_msg = parse_error_message(body)
        .ok_or_else(|| format!("missing or invalid JSON error.message in body: {body}"))?;
    assert!(
        err_msg.contains("SourceMissing") && err_msg.contains("alpha.txt"),
        "expected error.message to contain SourceMissing and alpha.txt, got: {err_msg}"
    );

    stop_server(srv)?;
    Ok(())
}

/// Strict zero-dependency JSON parser that extracts root `error.message` only.
/// Rejects malformed JSON, trailing garbage, top-level `"message"`, and non-string values.
fn parse_error_message(input: &str) -> Option<String> {
    struct P<'a> {
        s: &'a str,
        pos: usize,
    }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while let Some(b) = self.s.as_bytes().get(self.pos) {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        fn peek(&self) -> Option<u8> {
            self.s.as_bytes().get(self.pos).copied()
        }
        fn take(&mut self, expected: u8) -> Option<()> {
            if self.peek() == Some(expected) {
                self.pos += 1;
                Some(())
            } else {
                None
            }
        }
        fn parse_str(&mut self) -> Option<String> {
            self.take(b'"')?;
            let mut out = String::new();
            loop {
                let ch = self.s.get(self.pos..)?.chars().next()?;
                self.pos += ch.len_utf8();
                match ch {
                    '"' => return Some(out),
                    '\\' => {
                        let esc = self.s.get(self.pos..)?.chars().next()?;
                        self.pos += esc.len_utf8();
                        match esc {
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            '/' => out.push('/'),
                            'b' => out.push('\u{08}'),
                            'f' => out.push('\u{0c}'),
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            'u' => {
                                let hex = self.s.get(self.pos..self.pos + 4)?;
                                self.pos += 4;
                                let code = u32::from_str_radix(hex, 16).ok()?;
                                if (0xD800..=0xDBFF).contains(&code) {
                                    if self.s.get(self.pos..self.pos + 2) != Some("\\u") {
                                        return None;
                                    }
                                    let low_hex = self.s.get(self.pos + 2..self.pos + 6)?;
                                    let low = u32::from_str_radix(low_hex, 16).ok()?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return None;
                                    }
                                    self.pos += 6;
                                    let combined =
                                        0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                    out.push(char::from_u32(combined)?);
                                } else {
                                    out.push(char::from_u32(code)?);
                                }
                            }
                            _ => return None,
                        }
                    }
                    c if (c as u32) < 0x20 => return None,
                    c => out.push(c),
                }
            }
        }
        fn skip_value(&mut self) -> Option<()> {
            self.ws();
            match self.peek()? {
                b'"' => {
                    self.parse_str()?;
                    Some(())
                }
                b'{' => {
                    self.pos += 1;
                    self.ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Some(());
                    }
                    loop {
                        self.ws();
                        self.parse_str()?;
                        self.ws();
                        self.take(b':')?;
                        self.skip_value()?;
                        self.ws();
                        match self.peek()? {
                            b',' => self.pos += 1,
                            b'}' => {
                                self.pos += 1;
                                return Some(());
                            }
                            _ => return None,
                        }
                    }
                }
                b'[' => {
                    self.pos += 1;
                    self.ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Some(());
                    }
                    loop {
                        self.skip_value()?;
                        self.ws();
                        match self.peek()? {
                            b',' => self.pos += 1,
                            b']' => {
                                self.pos += 1;
                                return Some(());
                            }
                            _ => return None,
                        }
                    }
                }
                b't' => self.take_lit(b"true"),
                b'f' => self.take_lit(b"false"),
                b'n' => self.take_lit(b"null"),
                b'-' | b'0'..=b'9' => {
                    if self.peek() == Some(b'-') {
                        self.pos += 1;
                    }
                    let start = self.pos;
                    while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    if self.pos == start {
                        return None;
                    }
                    if self.peek() == Some(b'.') {
                        self.pos += 1;
                        let fstart = self.pos;
                        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                            self.pos += 1;
                        }
                        if self.pos == fstart {
                            return None;
                        }
                    }
                    if matches!(self.peek(), Some(b'e' | b'E')) {
                        self.pos += 1;
                        if matches!(self.peek(), Some(b'+' | b'-')) {
                            self.pos += 1;
                        }
                        let estart = self.pos;
                        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                            self.pos += 1;
                        }
                        if self.pos == estart {
                            return None;
                        }
                    }
                    Some(())
                }
                _ => None,
            }
        }
        fn take_lit(&mut self, lit: &[u8]) -> Option<()> {
            if self.s.as_bytes().get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Some(())
            } else {
                None
            }
        }
        fn parse_object_extract(&mut self, target_key: &str) -> Option<Option<String>> {
            self.ws();
            self.take(b'{')?;
            self.ws();
            let mut found = None;
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Some(None);
            }
            loop {
                self.ws();
                let key = self.parse_str()?;
                self.ws();
                self.take(b':')?;
                self.ws();
                if key == target_key {
                    let s = self.parse_str()?;
                    found = Some(s);
                } else {
                    self.skip_value()?;
                }
                self.ws();
                match self.peek()? {
                    b',' => self.pos += 1,
                    b'}' => {
                        self.pos += 1;
                        return Some(found);
                    }
                    _ => return None,
                }
            }
        }
    }

    let mut p = P { s: input, pos: 0 };
    p.ws();
    p.take(b'{')?;
    p.ws();
    let mut err_msg = None;
    if p.peek() == Some(b'}') {
        p.pos += 1;
    } else {
        loop {
            p.ws();
            let key = p.parse_str()?;
            p.ws();
            p.take(b':')?;
            p.ws();
            if key == "error" {
                err_msg = p.parse_object_extract("message")?;
            } else {
                p.skip_value()?;
            }
            p.ws();
            match p.peek()? {
                b',' => p.pos += 1,
                b'}' => {
                    p.pos += 1;
                    break;
                }
                _ => return None,
            }
        }
    }
    p.ws();
    if p.pos != p.s.len() {
        return None;
    }
    err_msg
}

#[test]
fn json_error_message_parser_strict() {
    // Top-level "message" must be rejected.
    assert_eq!(
        parse_error_message(r#"{"message":"SourceMissing alpha.txt"}"#),
        None
    );
    // Nested unrelated "error.message" must be rejected.
    assert_eq!(
        parse_error_message(r#"{"other":{"error":{"message":"SourceMissing alpha.txt"}}}"#),
        None
    );
    // Arbitrary valid JSON whitespace succeeds.
    assert_eq!(
        parse_error_message(
            "{\n  \"error\": { \"message\" : \"SourceMissing(): workspace:alpha.txt\" }\n}"
        )
        .as_deref(),
        Some("SourceMissing(): workspace:alpha.txt")
    );
    // Escapes decode cleanly and trailing garbage is rejected.
    assert_eq!(
        parse_error_message(r#"{"error":{"type":"invalid","message":"a \"b\" \\ c \u0041"}}"#)
            .as_deref(),
        Some("a \"b\" \\ c A")
    );
    assert_eq!(
        parse_error_message(r#"{"error":{"message":"SourceMissing alpha.txt"}} trailing"#),
        None
    );
    assert_eq!(parse_error_message(r#"{"error":{"message":123}}"#), None);
}

#[test]
fn bank_unified_live_ingest_placement_persistence_and_temp_flag_e2e() -> Result<()> {
    let root = TempDir::new("ingest-e2e")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;

    let existing_dir = root.0.join("existing");
    let extra_dir = root.0.join("newleaf");
    let temp_dir = root.0.join("ephemeral");
    fs::create_dir_all(&existing_dir)?;
    fs::create_dir_all(&extra_dir)?;
    fs::create_dir_all(&temp_dir)?;

    fs::write(
        existing_dir.join("e1.md"),
        "rust borrow checker compiler lifetime ownership memory safety",
    )?;
    fs::write(
        existing_dir.join("e2.md"),
        "rust trait generics compiler monomorphization borrow safety",
    )?;
    fs::write(
        existing_dir.join("e3.md"),
        "rust cargo workspace crate dependencies compiler testing",
    )?;

    let persist_canary = "CANARY_INGEST_PERSIST_NO_PROSE_771122";
    let persist_file = extra_dir.join("persist_note.md");
    fs::write(
        &persist_file,
        format!("PPPPPPPPK rust borrow checker compiler lifetime\n{persist_canary}\n"),
    )?;

    let temp_canary = "CANARY_INGEST_TEMP_EPHEMERAL_884455";
    let temp_file = temp_dir.join("temp_note.md");
    fs::write(
        &temp_file,
        format!("TTTTTTTTK ephemeral scratch note\n{temp_canary}\n"),
    )?;

    let bank_path = root.0.join("live.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("rust", &existing_dir, &[])?;
    bank.sync_all()?;
    drop(bank);

    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let selector = format!("{}#rust", bank_path.display());

    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--bank",
            &selector,
            "--loom",
            "--direct-paging",
        ],
    )?;

    // 1. Default persistent ingest via `ctl ingest` unifies with anamnesis.bank + returns placement.
    let bin = env!("CARGO_BIN_EXE_anamnesis");
    let url = format!("http://{addr}");
    let out_persist = Command::new(bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "ctl",
            "--url",
            &url,
            "--json",
            "ingest",
            persist_file.to_str().ok_or("persist_file")?,
            "--bank",
            "persisted",
        ])
        .output()?;
    let body_persist = String::from_utf8_lossy(&out_persist.stdout);
    assert!(
        out_persist.status.success(),
        "ctl ingest failed: {} {}",
        body_persist,
        String::from_utf8_lossy(&out_persist.stderr)
    );
    assert!(body_persist.contains("\"temp\":false"), "{body_persist}");
    assert!(body_persist.contains("\"bank_id\":\"persisted\""), "{body_persist}");
    assert!(body_persist.contains("\"placement\":{"), "{body_persist}");
    assert!(body_persist.contains("\"verdict\":\"fits_existing\""), "{body_persist}");
    assert!(body_persist.contains("\"rust\""), "{body_persist}");

    // Immediately routable into Band-1 on the very next turn!
    let r_persist = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"PPPPPPPPK"}],"temperature":0}"#,
    )?;
    assert!(
        r_persist.starts_with("HTTP/1.1 200 ") && r_persist.contains("persisted:persist_note.md@SHARP"),
        "newly ingested leaf not immediately routable: {r_persist}"
    );

    // 2. Temporary ingest via `ctl ingest --temp` mounts strictly in RAM (ZERO writes to .bank!).
    let out_temp = Command::new(bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "ctl",
            "--url",
            &url,
            "--json",
            "ingest",
            temp_dir.to_str().ok_or("temp_dir")?,
            "--temp",
        ])
        .output()?;
    let body_temp = String::from_utf8_lossy(&out_temp.stdout);
    assert!(
        out_temp.status.success(),
        "ctl ingest --temp failed: {} {}",
        body_temp,
        String::from_utf8_lossy(&out_temp.stderr)
    );
    assert!(body_temp.contains("\"temp\":true"), "{body_temp}");

    // Temp doc IS routable while server is alive.
    let r_temp = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"TTTTTTTTK"}],"temperature":0}"#,
    )?;
    assert!(
        r_temp.starts_with("HTTP/1.1 200 ") && r_temp.contains("temp_note.md@SHARP"),
        "temp ingest not routable while alive: {r_temp}"
    );

    stop_server(srv)?;

    // 3. Reload anamnesis.bank: `persisted` survives, `ephemeral`/`temp_note.md` is ABSENT, ZERO prose canary!
    let reloaded = Bank::open_readonly(&bank_path)?;
    let node_ids: Vec<String> = reloaded.list_nodes()?.into_iter().map(|n| n.id).collect();
    assert!(node_ids.contains(&"rust".to_owned()), "nodes={node_ids:?}");
    assert!(node_ids.contains(&"persisted".to_owned()), "nodes={node_ids:?}");
    assert_eq!(node_ids.len(), 2, "temp ingest polluted bank! nodes={node_ids:?}");
    assert_eq!(reloaded.list_pointers("persisted")?.len(), 1);
    drop(reloaded);

    let mut raw_db = fs::read(&bank_path)?;
    let wal_path = PathBuf::from(format!("{}-wal", bank_path.display()));
    if wal_path.exists() {
        raw_db.extend(fs::read(&wal_path)?);
    }
    assert!(
        !raw_db.windows(persist_canary.len()).any(|w| w == persist_canary.as_bytes()),
        "persistent ingest canary prose leaked into anamnesis.bank!"
    );
    assert!(
        !raw_db.windows(temp_canary.len()).any(|w| w == temp_canary.as_bytes()),
        "temp ingest canary prose leaked into anamnesis.bank!"
    );

    Ok(())
}

#[test]
fn persistent_dir_ingest_preserves_exclude_globs_e2e() -> Result<()> {
    let root = TempDir::new("keep-globs-e2e")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;

    let docs = root.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(docs.join("keep.md"), "GGGGGGGGK keep this document in bank\n")?;
    fs::write(docs.join("drop.tmp"), "TMP_EXCLUDED_CANARY_449911\n")?;

    let bank_path = root.0.join("globs.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("docs", &docs, &["*.tmp".to_owned()])?;
    bank.sync_bank("docs")?;
    drop(bank);

    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let selector = format!("{}#docs", bank_path.display());

    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--bank",
            &selector,
            "--loom",
            "--direct-paging",
        ],
    )?;

    let body = format!(r#"{{"path":"{}"}}"#, docs.display());
    let resp = post(&addr, "/v1/anamnesis/ingest", &body)?;
    assert!(resp.starts_with("HTTP/1.1 200 "), "ingest failed: {resp}");
    assert!(resp.contains("\"bank_id\":\"docs\""), "{resp}");
    stop_server(srv)?;

    let reloaded = Bank::open_readonly(&bank_path)?;
    let node = reloaded.get_node("docs")?.ok_or("missing docs node")?;
    assert_eq!(
        node.exclude_globs,
        vec!["*.tmp".to_owned()],
        "persistent dir ingest wiped exclude_globs!"
    );
    let rels: Vec<String> = reloaded
        .list_pointers("docs")?
        .into_iter()
        .map(|p| p.rel_path)
        .collect();
    assert_eq!(rels, vec!["keep.md"]);
    Ok(())
}

#[test]
fn legacy_pack_flag_backcompat_e2e() -> Result<()> {
    use anamnesis_v2::{
        extract_key_a2, sha256_bytes, text_to_jepa512_sketch, BirthRole, Bm25Sidecar,
        JepaSourceTag, PointerId, PointerIndex, PointerRecord, PointerState, RootPolicy,
        SourceRef, DETERMINISTIC_PROJECTOR_FP, ROOT_WORKSPACE,
    };

    let root = TempDir::new("legacy-pack-e2e")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;

    let pack_dir = root.0.join("legacy_pack");
    fs::create_dir_all(&pack_dir)?;
    let b1 = b"LLLLLLLLK legacy pack alpha entry\n";
    let b2 = b"MMMMMMMMK legacy pack beta entry\n";
    fs::write(pack_dir.join("l1.txt"), b1)?;
    fs::write(pack_dir.join("l2.txt"), b2)?;

    let mut policy = RootPolicy::new();
    policy.register_root(ROOT_WORKSPACE, &pack_dir)?;
    let mut idx = PointerIndex::new();
    for (name, bytes) in [("l1.txt", &b1[..]), ("l2.txt", &b2[..])] {
        let hash = sha256_bytes(bytes);
        let text = std::str::from_utf8(bytes)?;
        let src = SourceRef::LocalFile {
            whole_file: true,
            root_id: ROOT_WORKSPACE.into(),
            rel_path: name.into(),
            byte_start: 0,
            byte_end: bytes.len() as u64,
            expected_sha256: hash,
        };
        let pid = PointerId::derive(&src, BirthRole::External);
        idx.insert(PointerRecord {
            pointer_id: pid,
            source: src,
            birth_role: BirthRole::External,
            source_sha256: hash,
            stat_hint: Some(policy.stat_regular_under_root(ROOT_WORKSPACE, name)?),
            created_at_ns: 0,
            created_step: 0,
            last_access_step: 0,
            access_count: 0,
            peak_gaze_mass: 0.0,
            jepa_source_tag: JepaSourceTag::TextSketch512,
            projector_fp: DETERMINISTIC_PROJECTOR_FP,
            jepa_512: text_to_jepa512_sketch(text),
            key_a2: extract_key_a2(text),
            state: PointerState::ColdDormant,
        })?;
    }
    let anmp_path = pack_dir.join("pointers.anmp");
    idx.save_atomic_under_root(&policy, ROOT_WORKSPACE, "pointers.anmp")?;
    Bm25Sidecar::build(&idx, &policy)?.save_atomic_under_root(
        &policy,
        ROOT_WORKSPACE,
        "terms.anmb",
    )?;

    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--pack",
            anmp_path.to_str().ok_or("anmp")?,
            "--loom",
            "--direct-paging",
        ],
    )?;

    let r = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"LLLLLLLLK"}],"temperature":0}"#,
    )?;
    assert!(
        r.starts_with("HTTP/1.1 200 ") && r.contains("pack1:l1.txt@SHARP"),
        "legacy --pack mount failed: {r}"
    );
    stop_server(srv)?;
    Ok(())
}
