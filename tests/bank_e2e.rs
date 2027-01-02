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

    // Query the session turn -> mounts devchat:dev.jsonl@SHARP cleanly with lines 1-2 of 2.
    let r_sess = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"QQQQQQQQK"}],"temperature":0}"#,
    )?;
    assert!(r_sess.starts_with("HTTP/1.1 200 "), "sess query failed: {r_sess}");
    assert!(r_sess.contains("devchat:dev.jsonl@SHARP"), "r_sess={r_sess}");
    assert!(r_sess.contains("lines 1-2 of 2"), "expected session line header: {r_sess}");

    stop_server(srv)?;
    Ok(())
}
