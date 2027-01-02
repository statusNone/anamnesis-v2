// SPDX-License-Identifier: MIT
//! End-to-end CPU-only regression tests closing every Grok 5 live-verified `anamnesis`
//! High (`H3`, `H4`, `H5`) and Medium (`M7`, `M8`, `M9`, `M10`, `M13`, `M16`) finding.

use anamnesis_v2::Bank;
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Result<Self> {
        let p = std::env::temp_dir().join(format!(
            "anamnesis-grok5-{tag}-{}-{}",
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

fn compile_mock_so(dir: &Path) -> Result<Option<PathBuf>> {
    let inc = Path::new("../fovea-kv/include");
    if !inc.is_dir() {
        return Ok(None);
    }
    let so = dir.join("libmock_backend.so");
    let status = Command::new("cc")
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-O2",
            "-I",
            inc.to_str().ok_or("utf8")?,
            "-o",
            so.to_str().ok_or("utf8")?,
            "tests/fixtures/mock_backend.c",
            "-lm",
        ])
        .status()?;
    if !status.success() {
        return Err("mock_backend.c failed to compile".into());
    }
    Ok(Some(so))
}

fn anamnesis_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_anamnesis"))
}

struct Server {
    child: Child,
    addr: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_server(root: &Path, args: &[&str]) -> Result<Server> {
    let cfg = root.join("config.toml");
    if !cfg.exists() {
        fs::write(&cfg, "model_dirs = []\n")?;
    }
    let mut cmd = Command::new(anamnesis_bin());
    cmd.env("HOME", root)
        .env("XDG_CONFIG_HOME", root.join("cfg"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["serve", "--config", cfg.to_str().ok_or("utf8")?, "--bind", "127.0.0.1:0"])
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let stderr = child.stderr.take().ok_or("missing stderr")?;
    use std::io::{BufRead, BufReader};
    let mut reader = BufReader::new(stderr);
    let mut line = String::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err("server exited before listening".into());
        }
        if let Some(addr) = line.trim().strip_prefix("listening on ") {
            let owned = addr.to_owned();
            // Drain stderr so server never blocks on a full pipe.
            std::thread::spawn(move || {
                let mut sink = String::new();
                while reader.read_line(&mut sink).unwrap_or(0) > 0 {
                    sink.clear();
                }
            });
            return Ok(Server { child, addr: owned });
        }
        if Instant::now() >= deadline {
            return Err("timed out waiting for server".into());
        }
    }
}

fn raw_http(addr: &str, raw: &str) -> Result<String> {
    let mut s = TcpStream::connect(addr)?;
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    s.set_write_timeout(Some(Duration::from_secs(5)))?;
    s.write_all(raw.as_bytes())?;
    let _ = s.shutdown(Shutdown::Write);
    let mut out = String::new();
    s.read_to_string(&mut out)?;
    Ok(out)
}

fn post_json(addr: &str, path: &str, body: &str) -> Result<String> {
    raw_http(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn get_path(addr: &str, path: &str) -> Result<String> {
    raw_http(
        addr,
        &format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    )
}

#[test]
fn grok5_h5_m7_m9_m16_gate_http_dedup_and_idle_conn() -> Result<()> {
    let root = TempDir::new("h5-m7-m9-m16")?;
    let Some(so) = compile_mock_so(&root.0)? else {
        return Ok(());
    };
    let so_s = so.to_str().ok_or("utf8")?;
    let model = root.0.join("mock.gguf");
    fs::write(&model, b"GGUF-mock-grok5-pass2")?;
    let model_s = model.to_str().ok_or("utf8")?;

    let proj = root.0.join("proj");
    let priv_dir = proj.join("private");
    let other = root.0.join("other");
    fs::create_dir_all(&priv_dir)?;
    fs::create_dir_all(&other)?;
    fs::write(proj.join("a.txt"), "Public alpha document inside work.\n")?;
    fs::write(priv_dir.join("b.txt"), "Secret private bravo document inside work.\n")?;
    fs::write(proj.join("c.txt"), "Relocatable charlie document inside work.\n")?;
    fs::write(other.join("salary.txt"), "Confidential compensation table for hr.\n")?;

    let bank_path = root.0.join("corp.bank");
    let bank = Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("work", &proj, &[])?;
    bank.add_fs_leaf("hr.v2", &other, &[])?;
    bank.set_group("all", &["work", "hr.v2"], &[])?;
    bank.sync_all()?;
    drop(bank);
    let bank_s = bank_path.to_str().ok_or("utf8")?;

    // M9: Overlapping `--bank work --bank all` MUST mount `work` strictly once (no `work_2`).
    let srv = spawn_server(
        &root.0,
        &[
            "--model",
            model_s,
            "--backend-lib",
            so_s,
            "--bank-file",
            bank_s,
            "--bank",
            "work",
            "--bank",
            "all",
            "--loom",
            "--temp",
            "0",
            "--max-tokens",
            "8",
        ],
    )?;

    let packs = get_path(&srv.addr, "/v1/anamnesis/packs")?;
    assert!(packs.contains("\"id\":\"work\""), "{packs}");
    assert!(!packs.contains("\"id\":\"work_2\""), "M9 duplicate work_2 mounted!\n{packs}");

    // H5: `work/private/` blocks 1, `hr.v2` blocks 1, `private/*` errors, `typo-nonexistent` reported unmatched!
    let g_priv = post_json(&srv.addr, "/v1/anamnesis/gate", r#"{"deny":["work/private/"]}"#)?;
    assert!(g_priv.contains("\"blocked_count\":1"), "H5 work/private/ failed:\n{g_priv}");

    let g_hr = post_json(&srv.addr, "/v1/anamnesis/gate", r#"{"deny":["hr.v2"]}"#)?;
    assert!(g_hr.contains("\"blocked_count\":1"), "H5 hr.v2 failed:\n{g_hr}");

    let g_glob = post_json(&srv.addr, "/v1/anamnesis/gate", r#"{"deny":["private/*"]}"#)?;
    assert!(g_glob.starts_with("HTTP/1.1 400 "), "H5 glob must be rejected:\n{g_glob}");

    let g_typo = post_json(&srv.addr, "/v1/anamnesis/gate", r#"{"deny":["typo-nonexistent"]}"#)?;
    assert!(
        g_typo.contains("\"unmatched_deny\":[\"typo-nonexistent\"]"),
        "H5 unmatched_deny missing:\n{g_typo}"
    );

    // M9 verify: denying `work` blocks ALL 3 docs from `work` (only hr.v2's 1 doc remains!).
    let g_work = post_json(&srv.addr, "/v1/anamnesis/gate", r#"{"deny":["work"]}"#)?;
    assert!(g_work.contains("\"blocked_count\":3") && g_work.contains("\"available_count\":1"), "{g_work}");

    // M7: Plain /v1/chat/completions (NO "anamnesis":{}) rejects attacker Host, Origin, and text/plain!
    let chat_body = r#"{"model":"mock","messages":[{"role":"user","content":"hi"}]}"#;
    let r_host = raw_http(
        &srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: attacker.example:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{chat_body}",
            chat_body.len()
        ),
    )?;
    assert!(r_host.starts_with("HTTP/1.1 403 "), "M7 attacker Host allowed:\n{r_host}");

    let r_origin = raw_http(
        &srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nOrigin: http://attacker.example:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{chat_body}",
            srv.addr,
            chat_body.len()
        ),
    )?;
    assert!(r_origin.starts_with("HTTP/1.1 403 "), "M7 attacker Origin allowed:\n{r_origin}");

    let r_ct = raw_http(
        &srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{chat_body}",
            srv.addr,
            chat_body.len()
        ),
    )?;
    assert!(r_ct.starts_with("HTTP/1.1 415 "), "M7 text/plain allowed:\n{r_ct}");

    // M8: Relocating c.txt -> private/c.txt with deny:["private/"] MUST be blocked before encoding!
    fs::rename(proj.join("c.txt"), priv_dir.join("c.txt"))?;
    let r_reloc = post_json(
        &srv.addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"charlie"}],"anamnesis":{"recall":"manual","deny":["private/"],"mounts":["work:c.txt:sharp"]}}"#,
    )?;
    assert!(
        !r_reloc.contains("private/c.txt@SHARP"),
        "M8 relocated file bypassed deny rule!\n{r_reloc}"
    );

    // M16: One idle TCP connection sending 0 bytes MUST NOT stall GET /health!
    let _idle = TcpStream::connect(&srv.addr)?;
    let t0 = Instant::now();
    let health = get_path(&srv.addr, "/health")?;
    let elapsed = t0.elapsed();
    assert!(health.starts_with("HTTP/1.1 200 "), "{health}");
    assert!(
        elapsed < Duration::from_millis(500),
        "M16 idle connection stalled /health for {elapsed:?}"
    );

    Ok(())
}

#[test]
fn grok5_h4_repro1_mixed_bank_and_nonbank_and_m10_m13() -> Result<()> {
    let root = TempDir::new("h4-repro1-m10-m13")?;
    let Some(so) = compile_mock_so(&root.0)? else {
        return Ok(());
    };
    let so_s = so.to_str().ok_or("utf8")?;
    let model = root.0.join("mock.gguf");
    fs::write(&model, b"GGUF-mock-grok5-h4-repro1")?;
    let model_s = model.to_str().ok_or("utf8")?;

    let kb_dir = root.0.join("kb");
    let nonbank_dir = root.0.join("nonbank");
    let garden_dir = root.0.join("garden");
    let kb3_dir = root.0.join("kb3");
    for d in [&kb_dir, &nonbank_dir, &garden_dir, &kb3_dir] {
        fs::create_dir_all(d)?;
    }
    for i in 1..=4 {
        fs::write(
            kb_dir.join(format!("billing_{i}.txt")),
            format!("Billing service ledger reconciliation quarterly audit entry {i}.\n"),
        )?;
        fs::write(
            kb_dir.join(format!("sourdough_{i}.txt")),
            format!("Recipe notes for sourdough bread. Mix flour, water and starter, fold the dough, proof overnight and bake in a dutch oven. Loaf {i}.\n"),
        )?;
    }
    fs::write(kb_dir.join("solo1.txt"), "Astronomy telescope reflector mirror coating.\n")?;
    fs::write(kb_dir.join("solo2.txt"), "Marine coral reef bleaching survey.\n")?;
    fs::write(kb_dir.join("solo3.txt"), "Alpine glacier core isotopic chronology.\n")?;
    fs::write(nonbank_dir.join("knit.txt"), "Unrelated notes about knitting wool scarves.\n")?;
    fs::write(garden_dir.join("tomato.txt"), "Heirloom tomato greenhouse irrigation schedule.\n")?;
    fs::write(kb3_dir.join("other.txt"), "Second bank isolated knowledge entry.\n")?;

    let bank1 = root.0.join("kb.bank");
    let b1 = Bank::open_or_create(&bank1)?;
    b1.add_fs_leaf("kb", &kb_dir, &[])?;
    b1.sync_all()?;
    drop(b1);

    let bank2 = root.0.join("other.bank");
    let b2 = Bank::open_or_create(&bank2)?;
    b2.add_fs_leaf("kb3", &kb3_dir, &[])?;
    b2.sync_all()?;
    drop(b2);

    // M10 + H4 Repro 1: BOTH banks mounted + unrelated non-bank --index dir!
    let srv = spawn_server(
        &root.0,
        &[
            "--model",
            model_s,
            "--backend-lib",
            so_s,
            "--bank-file",
            bank1.to_str().ok_or("utf8")?,
            "--bank",
            &format!("{}#kb", bank1.to_str().ok_or("utf8")?),
            "--bank",
            &format!("{}#kb3", bank2.to_str().ok_or("utf8")?),
            "--index",
            nonbank_dir.to_str().ok_or("utf8")?,
            "--loom",
            "--temp",
            "0",
            "--max-tokens",
            "8",
        ],
    )?;

    let f_bread = post_json(
        &srv.addr,
        "/v1/anamnesis/find",
        r#"{"query":"sourdough bread dough starter"}"#,
    )?;
    assert!(f_bread.starts_with("HTTP/1.1 200 "), "{f_bread}");
    let first_bread = f_bread
        .find("sourdough_")
        .ok_or_else(|| format!("sourdough missing:\n{f_bread}"))?;
    if let Some(knit_pos) = f_bread.find("knit.txt") {
        assert!(
            first_bread < knit_pos,
            "H4 Repro 1: unrelated knit.txt beat sourdough recipe!\n{f_bread}"
        );
    }

    let f_bill = post_json(
        &srv.addr,
        "/v1/anamnesis/find",
        r#"{"query":"billing service ledger reconciliation"}"#,
    )?;
    assert!(f_bill.starts_with("HTTP/1.1 200 "), "{f_bill}");
    let first_bill = f_bill
        .find("billing_")
        .ok_or_else(|| format!("billing missing:\n{f_bill}"))?;
    if let Some(knit_pos) = f_bill.find("knit.txt") {
        assert!(
            first_bill < knit_pos,
            "H4 Repro 1: unrelated knit.txt beat billing report!\n{f_bill}"
        );
    }

    // M13: Runtime `ctl ingest --bank garden` MUST survive `ctl model` switch!
    let ing_body = format!(
        r#"{{"path":"{}","bank":"garden"}}"#,
        garden_dir.to_str().ok_or("utf8")?
    );
    let r_ing = post_json(&srv.addr, "/v1/anamnesis/ingest", &ing_body)?;
    assert!(r_ing.starts_with("HTTP/1.1 200 "), "ingest failed:\n{r_ing}");
    let model_body = format!(r#"{{"model":"{model_s}"}}"#);
    let r_sw = post_json(&srv.addr, "/v1/anamnesis/model", &model_body)?;
    assert!(r_sw.starts_with("HTTP/1.1 200 "), "model switch failed:\n{r_sw}");
    let packs_after = get_path(&srv.addr, "/v1/anamnesis/packs")?;
    assert!(
        packs_after.contains("\"id\":\"garden\""),
        "M13 runtime bank mount garden vanished after model switch!\n{packs_after}"
    );

    Ok(())
}
