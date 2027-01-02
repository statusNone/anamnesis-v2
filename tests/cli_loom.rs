// SPDX-License-Identifier: MIT
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{Shutdown, TcpStream},
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct TempDir(PathBuf);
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

fn http_call(addr: &str, raw: &[u8]) -> Result<String> {
    let mut s = TcpStream::connect(addr)?;
    s.set_read_timeout(Some(Duration::from_secs(90)))?;
    s.write_all(raw)?;
    s.shutdown(Shutdown::Write)?;
    let mut out = String::new();
    s.read_to_string(&mut out)?;
    Ok(out)
}

fn post(addr: &str, path: &str, body: &str, extra_headers: &str) -> Result<String> {
    let raw = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    http_call(addr, raw.as_bytes())
}

fn get(addr: &str, path: &str) -> Result<String> {
    let raw = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\n\r\n");
    http_call(addr, raw.as_bytes())
}

fn start_server(
    config: &std::path::Path,
    model: &str,
    extra_args: &[&str],
) -> Result<(Server, String, String)> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anamnesis"));
    cmd.env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "serve",
            "--config",
            config.to_str().ok_or("config path")?,
            "--model",
            model,
            "--max-tokens",
            "24",
            "--bind",
            "127.0.0.1:0",
        ])
        .args(extra_args)
        .stderr(Stdio::piped());
    if let Ok(p) = env::var("ANAMNESIS_TEST_PROFILE") {
        cmd.env("FOVEA_KV_PROFILE", p);
    }
    let mut child = cmd.spawn()?;
    let stderr = child.stderr.take().ok_or("missing stderr")?;
    let mut lines = BufReader::new(stderr).lines();
    let mut startup = String::new();
    let addr = loop {
        let line = lines.next().ok_or("server exited before listening")??;
        startup.push_str(&line);
        startup.push('\n');
        if let Some(a) = line.strip_prefix("listening on ") {
            break a.to_string();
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

#[test]
fn loom_config_rejects_invalid_gates() -> Result<()> {
    let root = TempDir(env::temp_dir().join(format!("anamnesis-loom-cfg-{}", std::process::id())));
    fs::create_dir_all(&root.0)?;
    for (name, content) in [
        ("reserved.toml", "loom = true\n[gates.off]\nrecall = 'off'\n"),
        ("bad_recall.toml", "loom = true\n[gates.a]\nrecall = 'yolo'\n"),
        ("bad_key.toml", "loom = true\n[gates.a]\nfoo = 'bar'\n"),
        ("bad_mount.toml", "loom = true\n[gates.a]\nmounts = ['a:b:fuzzy']\n"),
    ] {
        let p = root.0.join(name);
        fs::write(&p, content)?;
        let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .args(["models", "--config", p.to_str().ok_or("path")?])
            .output()?;
        assert!(!out.status.success(), "{name} should fail");
    }
    Ok(())
}

#[test]
fn loom_disabled_and_enabled_http_contract() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let root = TempDir(env::temp_dir().join(format!("anamnesis-loom-http-{}", std::process::id())));
    let alpha = root.0.join("alpha");
    let beta = root.0.join("beta");
    fs::create_dir_all(&alpha)?;
    fs::create_dir_all(&beta)?;
    fs::write(
        alpha.join("beacon.txt"),
        "Alpha station docking beacon code is ORION-4482.",
    )?;
    fs::write(
        beta.join("cipher.txt"),
        "Beta vault master cipher key is ZEPPELIN-9913.",
    )?;
    let model_dir = std::path::Path::new(&model)
        .parent()
        .ok_or("model parent")?;

    // 1. Default loom = false
    let cfg_off = root.0.join("off.toml");
    fs::write(
        &cfg_off,
        format!(
            "model_dirs = [{:?}]\ndefault_model = {model:?}\n",
            model_dir.to_str().ok_or("dir")?
        ),
    )?;
    let (srv, addr, startup) = start_server(
        &cfg_off,
        &model,
        &[
            "--index",
            alpha.to_str().ok_or("alpha")?,
            "--index",
            beta.to_str().ok_or("beta")?,
        ],
    )?;
    assert!(startup.contains("open_nvidia_fds=0"), "{startup}");
    let models_off = get(&addr, "/v1/models")?;
    assert!(models_off.starts_with("HTTP/1.1 200 "));
    assert!(!models_off.contains("@off"));
    assert_eq!(models_off.matches("\"object\":\"model\"").count(), 1);
    for r in [
        post(&addr, "/v1/completions", r#"{"prompt":"Hi"}"#, "")?,
        post(&addr, "/v1/anamnesis/gate", r#"{}"#, "")?,
        post(
            &addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Hi"}],"anamnesis":{"trace":true}}"#,
            "",
        )?,
        post(
            &addr,
            "/v1/chat/completions",
            &format!(
                r#"{{"model":"{model}@off","messages":[{{"role":"user","content":"Hi"}}]}}"#
            ),
            "",
        )?,
    ] {
        assert!(r.starts_with("HTTP/1.1 403 "), "{r}");
        assert!(r.contains("\"type\":\"loom_disabled\""), "{r}");
    }
    let normal_chat = post(
        &addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Say ok."}],"max_tokens":4}"#,
        "",
    )?;
    assert!(normal_chat.starts_with("HTTP/1.1 200 "), "{normal_chat}");
    // P2-4: "anamnesis": null behaves identically to omitting "anamnesis".
    let null_gate_chat = post(
        &addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Say ok."}],"max_tokens":4,"anamnesis":null}"#,
        "",
    )?;
    assert!(null_gate_chat.starts_with("HTTP/1.1 200 "), "{null_gate_chat}");
    stop_server(srv)?;

    // 2. Loom enabled (--loom) with [gates.alpha_only]
    let cfg_on = root.0.join("on.toml");
    fs::write(
        &cfg_on,
        format!(
            "model_dirs = [{:?}]\ndefault_model = {model:?}\n\n[gates.alpha_only]\nrecall = \"auto\"\nallow = [\"alpha\"]\ntrace = true\n",
            model_dir.to_str().ok_or("dir")?
        ),
    )?;
    let (srv, addr, startup) = start_server(
        &cfg_on,
        &model,
        &[
            "--loom",
            "--index",
            alpha.to_str().ok_or("alpha")?,
            "--index",
            beta.to_str().ok_or("beta")?,
        ],
    )?;
    assert!(startup.contains("open_nvidia_fds=0"), "{startup}");
    let models_on = get(&addr, "/v1/models")?;
    assert!(models_on.contains("@off"), "{models_on}");
    assert!(models_on.contains("@alpha_only"), "{models_on}");

    // Gate dry-run + CSRF guard
    let preview = post(
        &addr,
        "/v1/anamnesis/gate",
        r#"{"allow":["alpha"],"mounts":["alpha:beacon.txt:sharp","beta:cipher.txt:sharp"]}"#,
        "",
    )?;
    assert!(preview.starts_with("HTTP/1.1 200 "), "{preview}");
    assert!(preview.contains("\"available_count\":1"), "{preview}");
    assert!(preview.contains("\"blocked_count\":1"), "{preview}");
    assert!(preview.contains("\"valid_mounts\":[\"alpha:beacon.txt:sharp\"]"), "{preview}");
    assert!(preview.contains("page blocked by memory gate"), "{preview}");
    let csrf = post(
        &addr,
        "/v1/anamnesis/gate",
        r#"{}"#,
        "Origin: https://evil.example\r\n",
    )?;
    assert!(csrf.starts_with("HTTP/1.1 403 "), "{csrf}");

    // Raw /v1/completions with logprobs, n=2, stop, stream, and trace
    let raw_cmpl = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"The capital of France is","max_tokens":6,"temperature":0,"logprobs":3,"n":2,"stop":["."],"anamnesis":{"recall":"off","trace":true}}"#,
        "",
    )?;
    assert!(raw_cmpl.starts_with("HTTP/1.1 200 "), "{raw_cmpl}");
    assert!(raw_cmpl.contains("\"object\":\"text_completion\""), "{raw_cmpl}");
    assert!(raw_cmpl.contains("\"index\":1"), "{raw_cmpl}");
    assert!(raw_cmpl.contains("\"top_logprobs\""), "{raw_cmpl}");
    assert!(raw_cmpl.contains("\"mounted_pages\":[]"), "{raw_cmpl}");
    assert!(raw_cmpl.contains("\"finish_reason\":\"stop\""), "{raw_cmpl}");
    assert!(raw_cmpl.contains("\"text\":\" Paris\""), "{raw_cmpl}");

    // @off alias sets allow=[] so blocked_count == total docs
    let off_cmpl = post(
        &addr,
        "/v1/completions",
        &format!(
            r#"{{"model":"{model}@off","prompt":"Hello","max_tokens":3,"temperature":0,"anamnesis":{{"trace":true}}}}"#
        ),
        "",
    )?;
    assert!(off_cmpl.starts_with("HTTP/1.1 200 "), "{off_cmpl}");
    assert!(off_cmpl.contains("\"blocked_count\":2"), "{off_cmpl}");
    assert!(off_cmpl.contains("\"available_count\":0"), "{off_cmpl}");
    assert!(off_cmpl.contains("\"mounted_pages\":[]"), "{off_cmpl}");

    let raw_stream = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"Hello","max_tokens":4,"stream":true,"temperature":0,"anamnesis":{"recall":"off","trace":true}}"#,
        "",
    )?;
    assert!(raw_stream.starts_with("HTTP/1.1 200 "), "{raw_stream}");
    assert!(raw_stream.contains("text/event-stream"), "{raw_stream}");
    assert!(raw_stream.ends_with("data: [DONE]\n\n"), "{raw_stream}");
    assert!(raw_stream.contains("\"anamnesis\""), "{raw_stream}");

    // Manual mount of denied page returns 400
    let blocked_mount = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"hi","max_tokens":1,"anamnesis":{"deny":["alpha"],"mounts":["alpha:beacon.txt:sharp"]}}"#,
        "",
    )?;
    assert!(blocked_mount.starts_with("HTTP/1.1 400 "), "{blocked_mount}");
    assert!(blocked_mount.contains("page blocked by memory gate"), "{blocked_mount}");

    // Epistemic gate control: alpha_only sees alpha; deny alpha gates it shut
    let allow_q = post(
        &addr,
        "/v1/chat/completions",
        &format!(
            r#"{{"model":"{model}@alpha_only","messages":[{{"role":"user","content":"What is the Alpha station docking beacon code? Respond with just the code."}}],"max_tokens":16}}"#
        ),
        "",
    )?;
    assert!(allow_q.starts_with("HTTP/1.1 200 "), "{allow_q}");
    assert!(allow_q.contains("ORION-4482"), "{allow_q}");
    assert!(allow_q.contains("\"blocked_count\":1"), "{allow_q}");

    // Epistemic deny: deny=[alpha]
    let deny_q = post(
        &addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"What is the Alpha station docking beacon code? Respond with just the code."}],"max_tokens":16,"anamnesis":{"deny":["alpha"],"trace":true}}"#,
        "",
    )?;
    assert!(deny_q.starts_with("HTTP/1.1 200 "), "{deny_q}");
    assert!(deny_q.contains("\"mounted_pages\":[]"), "{deny_q}");
    assert!(deny_q.contains("\"band2_tokens_saved\":0"), "{deny_q}");

    // B1 Repro 1: holdback-then-flush text_offset exactness (non-streaming)
    let b1_r1 = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"The capital of France is","max_tokens":6,"temperature":0,"logprobs":3,"stop":[" Paris.ZZZZ"],"anamnesis":{"recall":"off"}}"#,
        "",
    )?;
    assert!(b1_r1.starts_with("HTTP/1.1 200 "), "{b1_r1}");
    assert!(b1_r1.contains("\"text_offset\":[0,6,7,11,19,22]"), "{b1_r1}");

    // B1 Repro 2: streaming holdback-then-flush keeps ALL 6 tokens and exact offsets
    let b1_r2 = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"The capital of France is","max_tokens":6,"temperature":0,"logprobs":3,"stop":[" Paris.ZZZZ"],"stream":true,"anamnesis":{"recall":"off"}}"#,
        "",
    )?;
    assert!(b1_r2.starts_with("HTTP/1.1 200 "), "{b1_r2}");
    assert!(b1_r2.contains("\" Paris\""), "{b1_r2}");
    assert!(b1_r2.contains("\".\""), "{b1_r2}");
    assert!(b1_r2.contains("\"text_offset\":[0,6,7]") || b1_r2.contains("\"text_offset\":[0,6,7,11,19,22]"), "{b1_r2}");

    // B1 Repro 3: multi-token stop match strips stop-prefix token from logprobs.tokens
    let b1_r3 = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"The capital of France is","max_tokens":8,"temperature":0,"logprobs":3,"stop":[". The"],"anamnesis":{"recall":"off"}}"#,
        "",
    )?;
    assert!(b1_r3.starts_with("HTTP/1.1 200 "), "{b1_r3}");
    assert!(b1_r3.contains("\"text\":\" Paris\""), "{b1_r3}");
    assert!(b1_r3.contains("\"tokens\":[\" Paris\"]"), "{b1_r3}");
    assert!(b1_r3.contains("\"finish_reason\":\"stop\""), "{b1_r3}");

    // B1 Repro 4: streaming EOF flush preserves logprobs
    let b1_r4 = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"The capital of France is","max_tokens":2,"temperature":0,"logprobs":3,"stop":[" Paris.ZZZZ"],"stream":true,"anamnesis":{"recall":"off"}}"#,
        "",
    )?;
    assert!(b1_r4.starts_with("HTTP/1.1 200 "), "{b1_r4}");
    assert!(b1_r4.contains("\"tokens\":[\" Paris\",\".\"]"), "{b1_r4}");
    assert!(b1_r4.contains("\"text_offset\":[0,6]"), "{b1_r4}");

    // B1 Repro 5: multi-token UTF-8 emoji preserves offsets & streamed logprobs
    let b1_r5 = post(
        &addr,
        "/v1/completions",
        r#"{"prompt":"Rocket emoji: \ud83d\ude80, Fire emoji: \ud83d\udd25, Star emoji: ","max_tokens":8,"temperature":0,"logprobs":3,"stream":true,"anamnesis":{"recall":"off"}}"#,
        "",
    )?;
    assert!(b1_r5.starts_with("HTTP/1.1 200 "), "{b1_r5}");
    assert!(b1_r5.contains("data: [DONE]\n\n"), "{b1_r5}");
    // Every non-final chunk emitting text must have non-null logprobs.
    for line in b1_r5.lines().filter(|l| l.starts_with("data: {")) {
        if line.contains("\"finish_reason\":null") {
            assert!(!line.contains("\"logprobs\":null"), "dropped SSE logprobs: {line}");
        }
    }

    // B2: pre-SSE validation returns HTTP 400 (NOT HTTP 200 SSE)
    for (label, path, body) in [
        (
            "completions blocked mount stream",
            "/v1/completions",
            r#"{"prompt":"hi","stream":true,"max_tokens":2,"anamnesis":{"deny":["alpha"],"mounts":["alpha:beacon.txt:sharp"]}}"#,
        ),
        (
            "completions unsupported beta stream",
            "/v1/completions",
            r#"{"prompt":"hi","stream":true,"max_tokens":2,"anamnesis":{"mounts":[{"page":"alpha:beacon.txt","beta":1.5}]}}"#,
        ),
        (
            "chat blocked mount stream",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":2,"anamnesis":{"deny":["alpha"],"mounts":["alpha:beacon.txt:sharp"]}}"#,
        ),
        (
            "chat unsupported beta stream",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":2,"anamnesis":{"mounts":[{"page":"alpha:beacon.txt","beta":1.5}]}}"#,
        ),
    ] {
        let r = post(&addr, path, body, "")?;
        assert!(r.starts_with("HTTP/1.1 400 "), "{label}: {r}");
    }

    // M2: preview_gate reports unsupported beta mounts in blocked_mounts
    let m2 = post(
        &addr,
        "/v1/anamnesis/gate",
        r#"{"mounts":[{"page":"alpha:beacon.txt","focus":"bokeh","beta":1.5}]}"#,
        "",
    )?;
    assert!(m2.starts_with("HTTP/1.1 200 "), "{m2}");
    assert!(m2.contains("\"valid_mounts\":[]"), "{m2}");
    assert!(m2.contains("FOVEA_KV_CAP_NOPE_DIMMER"), "{m2}");

    // M4: loopback Host / Origin / Sec-Fetch-Site / text/plain hardening on /v1/completions and gated chat
    for (label, host, extra, want) in [
        ("completions foreign Host", "evil.example:8787", "Content-Type: application/json\r\n", 403),
        ("completions Origin", &addr, "Origin: https://evil.example\r\nContent-Type: application/json\r\n", 403),
        ("completions Sec-Fetch-Site", &addr, "Sec-Fetch-Site: cross-site\r\nContent-Type: application/json\r\n", 403),
        ("completions text/plain", &addr, "Content-Type: text/plain\r\n", 415),
    ] {
        let body = r#"{"prompt":"Hi","max_tokens":1,"anamnesis":{"recall":"off","trace":true}}"#;
        let raw = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: {host}\r\n{extra}Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let r = http_call(&addr, raw.as_bytes())?;
        assert!(r.starts_with(&format!("HTTP/1.1 {want} ")), "{label}: {r}");
    }
    for (label, host, extra, want) in [
        ("gated chat foreign Host", "evil.example:8787", "Content-Type: application/json\r\n", 403),
        ("gated chat Origin", &addr, "Origin: https://evil.example\r\nContent-Type: application/json\r\n", 403),
        ("gated chat Sec-Fetch-Site", &addr, "Sec-Fetch-Site: cross-site\r\nContent-Type: application/json\r\n", 403),
        ("gated chat text/plain", &addr, "Content-Type: text/plain\r\n", 415),
    ] {
        let body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":1,"anamnesis":{"recall":"off","trace":true}}"#;
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\n{extra}Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let r = http_call(&addr, raw.as_bytes())?;
        assert!(r.starts_with(&format!("HTTP/1.1 {want} ")), "{label}: {r}");
    }

    // L2: streaming /v1/chat/completions includes anamnesis trace metadata on final SSE chunk
    let l2 = post(
        &addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Say ok."}],"stream":true,"max_tokens":4,"anamnesis":{"recall":"off","trace":true}}"#,
        "",
    )?;
    assert!(l2.starts_with("HTTP/1.1 200 "), "{l2}");
    assert!(l2.contains("\"anamnesis\""), "{l2}");
    assert!(l2.ends_with("data: [DONE]\n\n"), "{l2}");

    stop_server(srv)?;

    // M1 & M3 live regression server: 16 fillers + work/trap_beta/beta/alpha/secret.txt
    let work = root.0.join("work");
    let fillers = work.join("fillers");
    let trap_alpha = work.join("trap_alpha").join("alpha");
    let trap_beta_sub = work.join("trap_beta").join("beta").join("alpha");
    fs::create_dir_all(&fillers)?;
    fs::create_dir_all(&trap_alpha)?;
    fs::create_dir_all(&trap_beta_sub)?;
    let mut mount_names = Vec::new();
    for i in 0..16 {
        let fname = format!("f{i:02}.txt");
        fs::write(fillers.join(&fname), format!("Filler note number {i}."))?;
        mount_names.push(format!("\"fillers:{fname}:sharp\""));
    }
    fs::write(trap_alpha.join("public.txt"), "Alpha public beacon code is HELIOS-3310.")?;
    fs::write(trap_beta_sub.join("secret.txt"), "Beta nested secret key is TITAN-9901.")?;

    let (srv2, addr2, startup2) = start_server(
        &cfg_on,
        &model,
        &[
            "--loom",
            "--index",
            fillers.to_str().ok_or("fillers")?,
            "--index",
            trap_alpha.to_str().ok_or("trap_alpha")?,
            "--index",
            work.join("trap_beta").join("beta").to_str().ok_or("trap_beta")?,
        ],
    )?;
    assert!(startup2.contains("open_nvidia_fds=0"), "{startup2}");

    // M1: 16 manual mounts + recall=auto must succeed (no PoolFull)
    let m1_body = format!(
        r#"{{"prompt":"Alpha public beacon code is","max_tokens":2,"temperature":0,"anamnesis":{{"recall":"auto","mounts":[{}],"trace":true}}}}"#,
        mount_names.join(",")
    );
    let m1 = post(&addr2, "/v1/completions", &m1_body, "")?;
    assert!(m1.starts_with("HTTP/1.1 200 "), "{m1}");

    // M3: allow:["alpha"] must NOT include beta/alpha/secret.txt
    let m3_a = post(&addr2, "/v1/anamnesis/gate", r#"{"allow":["alpha"]}"#, "")?;
    assert!(m3_a.starts_with("HTTP/1.1 200 "), "{m3_a}");
    assert!(m3_a.contains("public.txt"), "{m3_a}");
    assert!(!m3_a.contains("secret.txt"), "{m3_a}");
    assert!(m3_a.contains("\"available_count\":1"), "{m3_a}");

    // M3: allow:["work/"] must NOT match ancestor filesystem dir above pack roots
    let m3_b = post(&addr2, "/v1/anamnesis/gate", r#"{"allow":["work/"]}"#, "")?;
    assert!(m3_b.starts_with("HTTP/1.1 200 "), "{m3_b}");
    assert!(m3_b.contains("\"available_count\":0"), "{m3_b}");

    // P1-2 live (Audit #1 Blocker #1): strict pack-scoped "alpha/" / "Alpha/" matching
    // MUST exclude pack3:alpha/secret.txt on allow AND keep it permitted on standalone deny.
    for pat in ["alpha/", "Alpha/"] {
        let allow_slash = post(
            &addr2,
            "/v1/anamnesis/gate",
            &format!(r#"{{"allow":["{pat}"]}}"#),
            "",
        )?;
        assert!(allow_slash.starts_with("HTTP/1.1 200 "), "{pat}: {allow_slash}");
        assert!(allow_slash.contains("\"available_count\":1"), "{pat}: {allow_slash}");
        assert!(allow_slash.contains("public.txt"), "{pat}: {allow_slash}");
        assert!(!allow_slash.contains("secret.txt"), "{pat}: {allow_slash}");

        let deny_slash = post(
            &addr2,
            "/v1/anamnesis/gate",
            &format!(r#"{{"deny":["{pat}"]}}"#),
            "",
        )?;
        assert!(deny_slash.starts_with("HTTP/1.1 200 "), "{pat}: {deny_slash}");
        assert!(deny_slash.contains("\"available_count\":17"), "{pat}: {deny_slash}");
        assert!(deny_slash.contains("\"blocked_count\":1"), "{pat}: {deny_slash}");
        assert!(deny_slash.contains("secret.txt"), "{pat}: {deny_slash}");
        assert!(!deny_slash.contains("public.txt"), "{pat}: {deny_slash}");
    }
    // Live exfiltration check: chat completion with allow:["alpha/"] must NOT mount secret.txt
    let no_leak_chat = post(
        &addr2,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"What is the Beta nested secret key?"}],"max_tokens":16,"anamnesis":{"allow":["alpha/"],"trace":true}}"#,
        "",
    )?;
    assert!(no_leak_chat.starts_with("HTTP/1.1 200 "), "{no_leak_chat}");
    assert!(!no_leak_chat.contains("TITAN-9901"), "{no_leak_chat}");
    assert!(!no_leak_chat.contains("secret.txt"), "{no_leak_chat}");

    // Explicit pack qualification `beta/alpha/` and `beta:alpha/` selects beta's subdir cleanly.
    for pat in ["beta/alpha/", "beta:alpha/"] {
        let beta_sub = post(
            &addr2,
            "/v1/anamnesis/gate",
            &format!(r#"{{"allow":["{pat}"]}}"#),
            "",
        )?;
        assert!(beta_sub.starts_with("HTTP/1.1 200 "), "{pat}: {beta_sub}");
        assert!(beta_sub.contains("\"available_count\":1"), "{pat}: {beta_sub}");
        assert!(beta_sub.contains("secret.txt"), "{pat}: {beta_sub}");
        assert!(!beta_sub.contains("public.txt"), "{pat}: {beta_sub}");
    }

    let p1_2_ci_slash = post(&addr2, "/v1/anamnesis/gate", r#"{"allow":["Alpha/public.txt"]}"#, "")?;
    assert!(p1_2_ci_slash.starts_with("HTTP/1.1 200 "), "{p1_2_ci_slash}");
    assert!(p1_2_ci_slash.contains("\"available_count\":1"), "{p1_2_ci_slash}");
    assert!(p1_2_ci_slash.contains("public.txt"), "{p1_2_ci_slash}");

    let p1_2_ci_colon = post(&addr2, "/v1/anamnesis/gate", r#"{"allow":["Alpha:public.txt"]}"#, "")?;
    assert!(p1_2_ci_colon.starts_with("HTTP/1.1 200 "), "{p1_2_ci_colon}");
    assert!(p1_2_ci_colon.contains("\"available_count\":1"), "{p1_2_ci_colon}");
    assert!(p1_2_ci_colon.contains("public.txt"), "{p1_2_ci_colon}");

    // P2-5 live: empty-body POST /v1/anamnesis/gate without Content-Type parses as {}.
    let empty_gate = http_call(
        &addr2,
        format!("POST /v1/anamnesis/gate HTTP/1.1\r\nHost: {addr2}\r\nContent-Length: 0\r\n\r\n")
            .as_bytes(),
    )?;
    assert!(empty_gate.starts_with("HTTP/1.1 200 "), "{empty_gate}");
    assert!(empty_gate.contains("\"recall\":\"auto\""), "{empty_gate}");

    // P2-5 live: `anamnesis ctl gate` hits POST /v1/anamnesis/gate.
    let ctl_gate = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .args([
            "ctl",
            "--url",
            &format!("http://{addr2}"),
            "--json",
            "gate",
            "--recall",
            "manual",
            "--allow",
            "alpha/",
            "--deny",
            "secret.txt",
            "--mount",
            "alpha:public.txt:sharp",
        ])
        .output()?;
    let ctl_stdout = String::from_utf8_lossy(&ctl_gate.stdout);
    assert!(
        ctl_gate.status.success(),
        "ctl gate failed: {}",
        String::from_utf8_lossy(&ctl_gate.stderr)
    );
    assert!(ctl_stdout.contains("\"recall\":\"manual\""), "{ctl_stdout}");
    assert!(ctl_stdout.contains("alpha:public.txt:sharp"), "{ctl_stdout}");

    stop_server(srv2)?;
    Ok(())
}
