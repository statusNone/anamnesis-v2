// SPDX-License-Identifier: MIT
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{Shutdown, TcpStream},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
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
            "anamnesis-backendlib-{tag}-{}-{}",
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

fn start_server(
    config: &Path,
    extra_args: &[&str],
    envs: &[(&str, &str)],
) -> Result<(Server, String, String)> {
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
    for &(k, v) in envs {
        cmd.env(k, v);
    }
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
        for line in lines.map_while(|l| l.ok()) {
            let _ = line;
        }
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

fn output_text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[test]
fn valid_nope_dimmer_backend_e2e_and_drop_order() -> Result<()> {
    let root = TempDir::new("e2e")?;
    let so = compile_mock_so(&root.0)?;
    let docs = root.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(
        docs.join("beacon.txt"),
        "Station Orion docking beacon code is NOVA-7741.",
    )?;
    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let marker = root.0.join("destroy.marker");
    let trace = root.0.join("trace.log");

    let (srv, addr, startup) = start_server(
        &cfg,
        &[
            "--model",
            "mock-weights://non-gguf",
            "--backend-lib",
            so.to_str().ok_or("so path")?,
            "--nope",
            "--loops",
            "4",
            "--loom",
            "--index",
            docs.to_str().ok_or("docs path")?,
        ],
        &[
            (
                "MOCK_BACKEND_DESTROY_MARKER",
                marker.to_str().ok_or("marker path")?,
            ),
            ("MOCK_BACKEND_TRACE", trace.to_str().ok_or("trace path")?),
        ],
    )?;
    assert!(startup.contains("open_nvidia_fds=0"), "{startup}");
    assert!(startup.contains("backend=mock-dory-v1"), "{startup}");

    let health = get(&addr, "/health")?;
    assert!(health.starts_with("HTTP/1.1 200 "), "{health}");
    assert!(health.contains("\"backend\":\"mock-dory-v1\""), "{health}");
    assert!(health.contains("NOPE_DIMMER"), "{health}");
    assert!(health.contains("ELASTIC_LOOPS"), "{health}");
    assert!(
        health.contains(&format!("\"backend_lib\":\"{}\"", so.display())),
        "{health}"
    );

    let ctl = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["ctl", "--url", &format!("http://{addr}"), "--json", "status"])
        .output()?;
    assert!(ctl.status.success(), "{}", output_text(&ctl));
    let ctl_out = String::from_utf8_lossy(&ctl.stdout);
    assert!(ctl_out.contains("\"backend\":\"mock-dory-v1\""), "{ctl_out}");
    assert!(ctl_out.contains("NOPE_DIMMER"), "{ctl_out}");
    assert!(ctl_out.contains("ELASTIC_LOOPS"), "{ctl_out}");
    assert!(
        ctl_out.contains(&format!("\"backend_lib\":\"{}\"", so.display())),
        "{ctl_out}"
    );

    // Reject backend_lib injection over HTTP control API.
    let bad_model = post(
        &addr,
        "/v1/anamnesis/model",
        r#"{"model":"x","backend_lib":"/tmp/evil.so"}"#,
    )?;
    assert!(bad_model.starts_with("HTTP/1.1 400 "), "{bad_model}");
    assert!(bad_model.contains("backend_lib"), "{bad_model}");

    // Chat completion generates through the custom backend with Band-1 recall.
    let chat = post(
        &addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"What is the Station Orion docking beacon code?"}]}"#,
    )?;
    assert!(chat.starts_with("HTTP/1.1 200 "), "{chat}");
    assert!(chat.contains("\"content\":\"MOCK\""), "{chat}");

    // Gate preview accepts beta=1.25 mount on NOPE_DIMMER backend.
    let gate = post(
        &addr,
        "/v1/anamnesis/gate",
        r#"{"recall":"manual","mounts":[{"page":"pack1:beacon.txt","focus":"bokeh","beta":1.25}]}"#,
    )?;
    assert!(gate.starts_with("HTTP/1.1 200 "), "{gate}");
    assert!(
        gate.contains(r#""valid_mounts":["pack1:beacon.txt:bokeh:beta=1.25"]"#),
        "{gate}"
    );
    assert!(gate.contains(r#""blocked_mounts":[]"#), "{gate}");

    // Raw /v1/completions passes beta=1.25 straight through to mount().
    // fovea-kv callback backends currently accept greedy sampling (temperature <= 1e-6).
    let comp = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"Orion: ","max_tokens":8,"temperature":0,"anamnesis":{"recall":"manual","mounts":[{"page":"pack1:beacon.txt","focus":"bokeh","beta":1.25}],"trace":true}}"#,
    )?;
    assert!(comp.starts_with("HTTP/1.1 200 "), "{comp}");
    assert!(comp.contains("\"text\":\"MOCK\""), "{comp}");
    assert!(comp.contains("NoPE-1.25"), "{comp}");

    stop_server(srv)?;

    let trace_text = fs::read_to_string(&trace)?;
    assert!(trace_text.contains("beta=1.250000"), "{trace_text}");
    assert!(trace_text.contains("k=4"), "{trace_text}");
    assert!(trace_text.contains("encode prefix="), "{trace_text}");

    // Exact drop order: vtable.destroy MUST execute before dlclose destructor.
    let marker_text = fs::read_to_string(&marker)?;
    assert_eq!(marker_text, "destroy\ndtor\n", "{marker_text:?}");
    Ok(())
}

#[test]
fn non_dimmer_backend_negative_capabilities() -> Result<()> {
    let root = TempDir::new("non-dimmer")?;
    let so = compile_mock_so(&root.0)?;
    let docs = root.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(docs.join("doc.txt"), "Alpha station record ALPHA-101.")?;
    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let so_s = so.to_str().ok_or("so path")?;

    // --nope fails closed.
    let out_nope = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "serve",
            "--config",
            cfg.to_str().ok_or("cfg")?,
            "--model",
            "mock-minimal",
            "--backend-lib",
            so_s,
            "--backend-symbol",
            "mock_open_minimal",
            "--nope",
        ])
        .output()?;
    assert!(!out_nope.status.success());
    let text = output_text(&out_nope);
    assert!(text.contains("FOVEA_KV_CAP_NOPE_DIMMER"), "{text}");

    // --loops 4 fails closed.
    let out_loops = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "serve",
            "--config",
            cfg.to_str().ok_or("cfg")?,
            "--model",
            "mock-minimal",
            "--backend-lib",
            so_s,
            "--backend-symbol",
            "mock_open_minimal",
            "--loops",
            "4",
        ])
        .output()?;
    assert!(!out_loops.status.success());
    let text = output_text(&out_loops);
    assert!(text.contains("FOVEA_KV_CAP_ELASTIC_LOOPS"), "{text}");

    // Loom beta mount returns 400 and appears in blocked_mounts on /v1/anamnesis/gate.
    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock-minimal",
            "--backend-lib",
            so_s,
            "--backend-symbol",
            "mock_open_minimal",
            "--loom",
            "--index",
            docs.to_str().ok_or("docs")?,
        ],
        &[],
    )?;
    let gate = post(
        &addr,
        "/v1/anamnesis/gate",
        r#"{"recall":"manual","mounts":[{"page":"pack1:doc.txt","focus":"bokeh","beta":1.0}]}"#,
    )?;
    assert!(gate.starts_with("HTTP/1.1 200 "), "{gate}");
    assert!(gate.contains(r#""valid_mounts":[]"#), "{gate}");
    assert!(gate.contains("FOVEA_KV_CAP_NOPE_DIMMER"), "{gate}");

    let comp = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"hi","temperature":0,"anamnesis":{"recall":"manual","mounts":[{"page":"pack1:doc.txt","focus":"bokeh","beta":1.0}]}}"#,
    )?;
    assert!(comp.starts_with("HTTP/1.1 400 "), "{comp}");
    assert!(comp.contains("FOVEA_KV_CAP_NOPE_DIMMER"), "{comp}");

    stop_server(srv)?;
    Ok(())
}

#[test]
fn adversarial_abi_and_security_matrix() -> Result<()> {
    let root = TempDir::new("adversarial")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so path")?;
    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let cfg_s = cfg.to_str().ok_or("cfg")?;
    let marker = root.0.join("marker.log");
    let marker_s = marker.to_str().ok_or("marker")?;

    let run = |lib: &str, sym: &str| -> Result<Output> {
        let _ = fs::remove_file(&marker);
        Ok(Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("MOCK_BACKEND_DESTROY_MARKER", marker_s)
            .args([
                "serve",
                "--config",
                cfg_s,
                "--model",
                "mock",
                "--backend-lib",
                lib,
                "--backend-symbol",
                sym,
            ])
            .output()?)
    };

    // Mismatched struct_size / abi_version MUST NOT invoke vtable.destroy.
    for (sym, needle) in [
        ("mock_open_bad_struct_size", "struct_size"),
        ("mock_open_bad_abi", "abi_version"),
    ] {
        let out = run(so_s, sym)?;
        assert!(!out.status.success(), "{sym} should fail");
        let text = output_text(&out);
        assert!(text.contains(needle), "{sym}: {text}");
        assert!(!marker.exists(), "{sym} must NOT call destroy");
    }

    // Valid header with bad callbacks / cap mismatch MUST call destroy cleanly.
    for (sym, needle) in [
        ("mock_open_missing_forward", "forward"),
        ("mock_open_missing_page_bytes", "page_bytes"),
        ("mock_open_cap_mismatch_gaze", "FOVEA_KV_CAP_GAZE"),
        ("mock_open_cap_mismatch_ckvp", "FOVEA_KV_CAP_CKVP_WARM"),
    ] {
        let out = run(so_s, sym)?;
        assert!(!out.status.success(), "{sym} should fail");
        let text = output_text(&out);
        assert!(text.contains(needle), "{sym}: {text}");
        let m = fs::read_to_string(&marker)?;
        assert_eq!(m, "destroy\ndtor\n", "{sym}: {m:?}");
    }

    // Non-zero open_fn return surfaces exact error message.
    let fail_out = run(so_s, "mock_open_fail_status")?;
    assert!(!fail_out.status.success());
    assert!(output_text(&fail_out).contains("custom mock open failure"));

    // Null ctx rejected cleanly without calling destroy.
    let null_out = run(so_s, "mock_open_null_ctx")?;
    assert!(!null_out.status.success());
    assert!(output_text(&null_out).contains("null ctx"));
    assert!(!marker.exists());

    // Missing symbol and invalid symbol identifier rejected.
    for (sym, needle) in [
        ("does_not_exist", "dlsym"),
        ("bad;sym", "invalid backend symbol"),
    ] {
        let out = run(so_s, sym)?;
        assert!(!out.status.success(), "{sym} should fail");
        assert!(output_text(&out).contains(needle), "{sym}: {}", output_text(&out));
    }

    // Missing path and directory path rejected.
    let missing = root.0.join("missing.so");
    assert!(!run(missing.to_str().ok_or("missing")?, "anamnesis_backend_open_v1")?
        .status
        .success());
    let dir_out = run(root.0.to_str().ok_or("dir")?, "anamnesis_backend_open_v1")?;
    assert!(!dir_out.status.success());
    assert!(output_text(&dir_out).contains("regular file"));

    // World-writable .so (0o777) rejected fail-closed.
    let ww = root.0.join("world_writable.so");
    fs::copy(&so, &ww)?;
    fs::set_permissions(&ww, fs::Permissions::from_mode(0o777))?;
    let ww_out = run(ww.to_str().ok_or("ww")?, "anamnesis_backend_open_v1")?;
    assert!(!ww_out.status.success());
    assert!(
        output_text(&ww_out).contains("world-writable"),
        "{}",
        output_text(&ww_out)
    );

    // Invalid --loops range rejected.
    for bad_loops in ["0", "65"] {
        let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "serve",
                "--config",
                cfg_s,
                "--model",
                "mock",
                "--backend-lib",
                so_s,
                "--loops",
                bad_loops,
            ])
            .output()?;
        assert!(!out.status.success());
        assert!(output_text(&out).contains("1..=64"));
    }

    Ok(())
}

#[test]
fn config_setup_preservation_and_models_footer() -> Result<()> {
    let root = TempDir::new("config")?;
    let so = compile_mock_so(&root.0)?;
    let cfg = root.0.join("config.toml");
    fs::write(
        &cfg,
        format!(
            "model_dirs = []\ndefault_model = \"mock\"\nbackend_lib = {:?}\nbackend_symbol = \"anamnesis_backend_open_v1\"\nbackend_loops = 4\n",
            so.to_str().ok_or("so")?
        ),
    )?;
    let cfg_s = cfg.to_str().ok_or("cfg")?;

    // `anamnesis models` shows backend_lib footer line.
    let models = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["models", "--config", cfg_s])
        .output()?;
    assert!(models.status.success(), "{}", output_text(&models));
    let mtext = String::from_utf8_lossy(&models.stdout);
    assert!(mtext.contains("backend_lib:"), "{mtext}");
    assert!(mtext.contains("loops=4"), "{mtext}");

    // `anamnesis setup` preserves all 3 backend keys across rewrite.
    let mut child = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["setup", "--config", cfg_s, "--no-color"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(b"\n\n\n\nY\n")?;
    }
    let out = child.wait_with_output()?;
    assert!(out.status.success(), "{}", output_text(&out));
    let saved = fs::read_to_string(&cfg)?;
    assert!(saved.contains("backend_lib = "), "{saved}");
    assert!(saved.contains("backend_symbol = \"anamnesis_backend_open_v1\""), "{saved}");
    assert!(saved.contains("backend_loops = 4"), "{saved}");

    // Invalid config keys rejected.
    for (name, content) in [
        ("bad_sym.toml", "backend_symbol = 'bad;sym'\n"),
        ("bad_loops_0.toml", "backend_loops = 0\n"),
        ("bad_loops_65.toml", "backend_loops = 65\n"),
        ("bad_loops_str.toml", "backend_loops = '4'\n"),
        ("empty_lib.toml", "backend_lib = ''\n"),
    ] {
        let p = root.0.join(name);
        fs::write(&p, content)?;
        let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .args(["models", "--config", p.to_str().ok_or("p")?])
            .output()?;
        assert!(!out.status.success(), "{name} should fail");
    }

    Ok(())
}

#[test]
fn audit1_b1_bokeh_and_multi_doc_recall() -> Result<()> {
    let root = TempDir::new("b1")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;
    let docs = root.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(
        docs.join("alpha.txt"),
        "Station Orion docking beacon code is NOVA-7741.",
    )?;
    fs::write(
        docs.join("beta.txt"),
        "Station Orion secondary docking beacon code is VEGA-8822.",
    )?;
    let docs_s = docs.to_str().ok_or("docs")?;
    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;

    // 1. Minimal non-dimmer plugin + 2 indexed docs -> chat succeeds 200 (secondary degrades to SHARP).
    let (srv_min, addr_min, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock-min",
            "--backend-lib",
            so_s,
            "--backend-symbol",
            "mock_open_minimal",
            "--loom",
            "--index",
            docs_s,
        ],
        &[],
    )?;
    let chat_min = post(
        &addr_min,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"What is the Station Orion docking beacon code?"}]}"#,
    )?;
    assert!(chat_min.starts_with("HTTP/1.1 200 "), "{chat_min}");
    assert!(chat_min.contains("\"content\":\"MOCK\""), "{chat_min}");

    // 4. Minimal plugin + explicit :bokeh -> blocked on /gate AND HTTP 400 pre-SSE on /completions.
    let gate_min = post(
        &addr_min,
        "/v1/anamnesis/gate",
        r#"{"recall":"manual","mounts":["pack1:alpha.txt:bokeh"]}"#,
    )?;
    assert!(gate_min.starts_with("HTTP/1.1 200 "), "{gate_min}");
    assert!(gate_min.contains(r#""valid_mounts":[]"#), "{gate_min}");
    assert!(
        gate_min.contains("FOVEA_KV_CAP_ROPE_BOKEH or FOVEA_KV_CAP_NOPE_DIMMER"),
        "{gate_min}"
    );
    let comp_min = post(
        &addr_min,
        "/v1/completions",
        r#"{"prompt":"Orion: ","temperature":0,"stream":true,"echo":true,"anamnesis":{"recall":"manual","mounts":["pack1:alpha.txt:bokeh"]}}"#,
    )?;
    assert!(comp_min.starts_with("HTTP/1.1 400 "), "{comp_min}");
    assert!(
        comp_min.contains("FOVEA_KV_CAP_ROPE_BOKEH or FOVEA_KV_CAP_NOPE_DIMMER"),
        "{comp_min}"
    );
    // M2: beta error no longer says "GGUF backend".
    let beta_min = post(
        &addr_min,
        "/v1/completions",
        r#"{"prompt":"Orion: ","temperature":0,"anamnesis":{"recall":"manual","mounts":[{"page":"pack1:alpha.txt","focus":"bokeh","beta":1.0}]}}"#,
    )?;
    assert!(beta_min.starts_with("HTTP/1.1 400 "), "{beta_min}");
    assert!(!beta_min.contains("GGUF backend"), "{beta_min}");
    stop_server(srv_min)?;

    // 2. RoPE-Bokeh plugin + 2 indexed docs AND Loom :bokeh -> 200 with positive delta=256.
    let rope_trace = root.0.join("rope.trace");
    let (srv_rope, addr_rope, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock-rope",
            "--backend-lib",
            so_s,
            "--backend-symbol",
            "mock_open_rope_bokeh",
            "--loom",
            "--index",
            docs_s,
        ],
        &[(
            "MOCK_BACKEND_TRACE",
            rope_trace.to_str().ok_or("rope trace")?,
        )],
    )?;
    let chat_rope = post(
        &addr_rope,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"What is the Station Orion docking beacon code?"}]}"#,
    )?;
    assert!(chat_rope.starts_with("HTTP/1.1 200 "), "{chat_rope}");
    assert!(chat_rope.contains("BOKEH+256"), "{chat_rope}");

    let comp_rope = post(
        &addr_rope,
        "/v1/completions",
        r#"{"prompt":"Orion: ","temperature":0,"max_tokens":8,"anamnesis":{"recall":"manual","mounts":["pack1:alpha.txt:bokeh"],"trace":true}}"#,
    )?;
    assert!(comp_rope.starts_with("HTTP/1.1 200 "), "{comp_rope}");
    assert!(comp_rope.contains("BOKEH+256"), "{comp_rope}");
    stop_server(srv_rope)?;
    let rt = fs::read_to_string(&rope_trace)?;
    assert!(rt.contains("offset=256"), "{rt}");

    // 3. NoPE-Dimmer plugin (--nope --loom) + :bokeh (no explicit beta) -> beta=1.0 everywhere.
    let nope_trace = root.0.join("nope.trace");
    let (srv_nope, addr_nope, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock-nope",
            "--backend-lib",
            so_s,
            "--nope",
            "--loom",
            "--index",
            docs_s,
        ],
        &[(
            "MOCK_BACKEND_TRACE",
            nope_trace.to_str().ok_or("nope trace")?,
        )],
    )?;
    let gate_nope = post(
        &addr_nope,
        "/v1/anamnesis/gate",
        r#"{"recall":"manual","mounts":["pack1:alpha.txt:bokeh"]}"#,
    )?;
    assert!(gate_nope.starts_with("HTTP/1.1 200 "), "{gate_nope}");
    assert!(
        gate_nope.contains(r#""valid_mounts":["pack1:alpha.txt:bokeh"]"#),
        "{gate_nope}"
    );
    let comp_nope = post(
        &addr_nope,
        "/v1/completions",
        r#"{"prompt":"Orion: ","temperature":0,"max_tokens":8,"anamnesis":{"recall":"manual","mounts":["pack1:alpha.txt:bokeh"],"trace":true}}"#,
    )?;
    assert!(comp_nope.starts_with("HTTP/1.1 200 "), "{comp_nope}");
    assert!(comp_nope.contains("NoPE-1"), "{comp_nope}");
    let chat_nope = post(
        &addr_nope,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"What is the Station Orion docking beacon code?"}],"anamnesis":{"recall":"manual","mounts":["pack1:alpha.txt:bokeh"],"trace":true}}"#,
    )?;
    assert!(chat_nope.starts_with("HTTP/1.1 200 "), "{chat_nope}");
    assert!(chat_nope.contains("NoPE-1"), "{chat_nope}");
    stop_server(srv_nope)?;
    let nt = fs::read_to_string(&nope_trace)?;
    assert!(nt.contains("beta=1.000000"), "{nt}");
    Ok(())
}

#[test]
fn audit1_b2_b3_and_m1_m3_m4_regressions() -> Result<()> {
    let root = TempDir::new("b2b3")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;
    let docs = root.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(docs.join("a.txt"), "Alpha record.")?;
    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;
    let cfg_s = cfg.to_str().ok_or("cfg")?;

    // B2: serve --backend-lib --temp 0.7 fails closed at startup.
    let bad_temp = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "serve",
            "--config",
            cfg_s,
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--temp",
            "0.7",
        ])
        .output()?;
    assert!(!bad_temp.status.success());
    let bt = output_text(&bad_temp);
    assert!(bt.contains("greedy sampling only") && bt.contains("--temp 0"), "{bt}");

    // B2: POST /v1/completions with omitted temperature (defaults 1.0) returns HTTP 400 pre-SSE.
    let (srv, addr, _) = start_server(
        &cfg,
        &["--model", "mock", "--backend-lib", so_s, "--loom"],
        &[],
    )?;
    for body in [
        r#"{"prompt":"Orion: ","max_tokens":8}"#,
        r#"{"prompt":"Orion: ","max_tokens":8,"stream":true,"echo":true}"#,
    ] {
        let r = post(&addr, "/v1/completions", body)?;
        assert!(r.starts_with("HTTP/1.1 400 "), "{body} -> {r}");
        assert!(r.contains("greedy sampling only"), "{r}");
        assert!(!r.contains("text/event-stream"), "{r}");
    }
    stop_server(srv)?;

    // B3: symlink to valid .so loads via /proc/self/fd; symlink to world-writable .so is rejected.
    let good_link = root.0.join("good_link.so");
    std::os::unix::fs::symlink(&so, &good_link)?;
    let (srv_sym, addr_sym, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            good_link.to_str().ok_or("link")?,
        ],
        &[],
    )?;
    let health = get(&addr_sym, "/health")?;
    assert!(health.starts_with("HTTP/1.1 200 "), "{health}");
    assert!(
        health.contains(&format!("\"backend_lib\":\"{}\"", so.display())),
        "{health}"
    );
    stop_server(srv_sym)?;

    let ww = root.0.join("ww.so");
    fs::copy(&so, &ww)?;
    fs::set_permissions(&ww, fs::Permissions::from_mode(0o777))?;
    let ww_link = root.0.join("ww_link.so");
    std::os::unix::fs::symlink(&ww, &ww_link)?;
    let ww_out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "serve",
            "--config",
            cfg_s,
            "--model",
            "mock",
            "--backend-lib",
            ww_link.to_str().ok_or("ww_link")?,
        ])
        .output()?;
    assert!(!ww_out.status.success());
    assert!(output_text(&ww_out).contains("world-writable"));

    // M1: --loops / --backend-symbol without --backend-lib fail before profile calibration.
    if let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") {
        for extra in [&["--loops", "4"][..], &["--backend-symbol", "custom_open"][..]] {
            let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
                .env("CUDA_VISIBLE_DEVICES", "")
                .args(["serve", "--config", cfg_s, "--model", &model])
                .args(extra)
                .output()?;
            assert!(!out.status.success());
            let txt = output_text(&out);
            assert!(!txt.contains("[profile]"), "{extra:?}: {txt}");
        }
    }

    // M3: --index on PAGE_TABLE-only backend returns explicit FOVEA_KV_CAP_WSIG_TAP error.
    let m3 = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "serve",
            "--config",
            cfg_s,
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--backend-symbol",
            "mock_open_page_table_only",
            "--index",
            docs.to_str().ok_or("docs")?,
        ])
        .output()?;
    assert!(!m3.status.success());
    assert!(
        output_text(&m3).contains("FOVEA_KV_CAP_WSIG_TAP"),
        "{}",
        output_text(&m3)
    );

    // M4: relative --backend-lib canonicalizes cleanly and survives /v1/anamnesis/model hot-swap.
    let marker = root.0.join("swap.marker");
    let mut child = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .current_dir(&root.0)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("MOCK_BACKEND_DESTROY_MARKER", marker.to_str().ok_or("m")?)
        .args([
            "serve",
            "--config",
            cfg_s,
            "--model",
            "mock-v1",
            "--backend-lib",
            "./libmock_backend.so",
            "--bind",
            "127.0.0.1:0",
        ])
        .stderr(Stdio::piped())
        .spawn()?;
    let stderr = child.stderr.take().ok_or("stderr")?;
    let mut lines = BufReader::new(stderr).lines();
    let addr_swap = loop {
        let line = lines.next().ok_or("exited early")??;
        if let Some(a) = line.strip_prefix("listening on ") {
            break a.to_owned();
        }
    };
    thread::spawn(move || {
        for _ in lines.map_while(|l| l.ok()) {}
    });
    let srv_swap = Server(child);
    let swap = post(&addr_swap, "/v1/anamnesis/model", r#"{"model":"mock-v2"}"#)?;
    assert!(swap.starts_with("HTTP/1.1 200 "), "{swap}");
    let h_swap = get(&addr_swap, "/health")?;
    assert!(h_swap.contains("\"model\":\"mock-v2\""), "{h_swap}");
    assert!(
        h_swap.contains(&format!("\"backend_lib\":\"{}\"", so.display())),
        "{h_swap}"
    );
    stop_server(srv_swap)?;
    assert_eq!(fs::read_to_string(&marker)?, "destroy\ndestroy\ndtor\n");

    Ok(())
}

#[test]
fn a3_b1_direct_paging_back_to_back_and_warm_band1_isolation() -> Result<()> {
    let root = TempDir::new("a3b1")?;
    let so = compile_mock_so(&root.0)?;
    let so_s = so.to_str().ok_or("so")?;
    let docs = root.0.join("docs");
    fs::create_dir_all(&docs)?;
    // Terminate with 'K' so mock_backend.c emits MOCK_EOS during query_wsig and
    // preserves each document's distinct fill_sig bucket vector (A4-B1).
    fs::write(docs.join("alpha.txt"), "AAAAAAAAK")?;
    fs::write(docs.join("beta.txt"), "BBBBBBBBK")?;
    fs::write(docs.join("gamma.txt"), "DDDDDDDDK")?;
    fs::write(docs.join("delta.txt"), "GGGGGGGGK")?;
    let cfg = root.0.join("config.toml");
    fs::write(&cfg, "model_dirs = []\n")?;

    let (srv, addr, _) = start_server(
        &cfg,
        &[
            "--model",
            "mock",
            "--backend-lib",
            so_s,
            "--index",
            docs.to_str().ok_or("docs")?,
            "--loom",
            "--direct-paging",
        ],
        &[],
    )?;

    // Back-to-back ungated direct-paged chat turns must all hit 1 real hop and return HTTP 200.
    for (q, expected_doc) in [
        ("AAAAAAAAK", "pack1:alpha.txt@SHARP"),
        ("BBBBBBBBK", "pack1:beta.txt@SHARP"),
        ("DDDDDDDDK", "pack1:gamma.txt@SHARP"),
    ] {
        let body = format!(
            r#"{{"model":"mock","messages":[{{"role":"user","content":"{q}"}}],"temperature":0}}"#
        );
        let r = post(&addr, "/v1/chat/completions", &body)?;
        assert!(r.starts_with("HTTP/1.1 200 "), "turn {q} failed: {r}");
        assert!(r.contains("\"abstained\":false"), "turn {q} abstained: {r}");
        assert!(r.contains("\"answered\":true"), "turn {q} unanswered: {r}");
        assert!(r.contains("\"hops_used\":1"), "turn {q} wrong hop count: {r}");
        assert!(r.contains(expected_doc), "turn {q} expected {expected_doc}: {r}");
    }

    // Pin alpha.txt and run an ungated pinned-tab turn so Band-1 is warm (3 tabs open).
    let m = post(&addr, "/v1/anamnesis/mount", r#"{"target":"alpha.txt"}"#)?;
    assert!(m.starts_with("HTTP/1.1 200 "), "{m}");
    let t_pin = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"What is shown?"}],"temperature":0}"#,
    )?;
    assert!(t_pin.starts_with("HTTP/1.1 200 "), "{t_pin}");
    let st_before = get(&addr, "/v1/anamnesis/status")?;
    assert!(st_before.contains("\"active_tab\":\"pack1:alpha.txt\""), "{st_before}");
    assert!(st_before.contains("\"tab_count\":3"), "{st_before}");

    // Warm-Band-1 gated /v1/chat/completions must execute 1 real hop (no InvalidArg) and preserve tab state.
    let t_gated = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"BBBBBBBBK"}],"temperature":0,"anamnesis":{"recall":"auto","allow":["pack1:beta.txt","pack1:gamma.txt","pack1:delta.txt"]}}"#,
    )?;
    assert!(t_gated.starts_with("HTTP/1.1 200 "), "gated warm Band-1 failed: {t_gated}");
    assert!(t_gated.contains("\"abstained\":false"), "{t_gated}");
    assert!(t_gated.contains("\"answered\":true"), "{t_gated}");
    assert!(t_gated.contains("\"hops_used\":1"), "{t_gated}");
    assert!(t_gated.contains("pack1:beta.txt@SHARP"), "{t_gated}");
    let st_after_chat = get(&addr, "/v1/anamnesis/status")?;
    assert!(
        st_after_chat.contains("\"active_tab\":\"pack1:alpha.txt\""),
        "{st_after_chat}"
    );
    assert!(st_after_chat.contains("\"tab_count\":3"), "{st_after_chat}");

    // Gated /v1/completions (n=1) must also execute 1 real hop and preserve tab state.
    let t_raw = post(
        &addr,
        "/v1/completions",
        r#"{"model":"mock","prompt":"DDDDDDDDK","max_tokens":8,"temperature":0,"n":1}"#,
    )?;
    assert!(t_raw.starts_with("HTTP/1.1 200 "), "raw gated failed: {t_raw}");
    assert!(t_raw.contains("\"abstained\":false"), "{t_raw}");
    assert!(t_raw.contains("\"answered\":true"), "{t_raw}");
    assert!(t_raw.contains("\"hops_used\":1"), "{t_raw}");
    let st_after_raw = get(&addr, "/v1/anamnesis/status")?;
    assert!(
        st_after_raw.contains("\"active_tab\":\"pack1:alpha.txt\""),
        "{st_after_raw}"
    );
    assert!(st_after_raw.contains("\"tab_count\":3"), "{st_after_raw}");

    // Next ungated turn must still serve the A1-B1 pinned alpha.txt tab slice.
    let t_next = post(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"mock","messages":[{"role":"user","content":"Still alpha?"}],"temperature":0}"#,
    )?;
    assert!(t_next.starts_with("HTTP/1.1 200 "), "{t_next}");
    assert!(
        t_next.contains("pack1:alpha.txt@SHARP"),
        "expected pinned alpha.txt slice: {t_next}"
    );

    stop_server(srv)?;
    Ok(())
}
