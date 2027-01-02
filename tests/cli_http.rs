// SPDX-License-Identifier: MIT
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{Shutdown, TcpStream},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn request(addr: &str, bytes: &[u8]) -> std::io::Result<String> {
    let mut s = TcpStream::connect(addr)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    s.write_all(bytes)?;
    s.shutdown(Shutdown::Write)?;
    let mut out = String::new();
    s.read_to_string(&mut out)?;
    Ok(out)
}
#[test]
fn real_http() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let docs = env::temp_dir().join(format!("anamnesis-cli-http-{}", std::process::id()));
    fs::create_dir(&docs)?;
    struct Docs(std::path::PathBuf);
    impl Drop for Docs {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let docs = Docs(docs);
    fs::write(
        docs.0.join("deployment.txt"),
        "Station Vega deployment record. The Station Vega docking beacon code is FALCON-5521.\n",
    )?;
    fs::write(
        docs.0.join("inventory.txt"),
        "Warehouse inventory lists twelve boxes of copper wire.",
    )?;
    use std::os::unix::fs::PermissionsExt;
    let private = docs.0.join("private.txt");
    fs::write(&private, "")?;
    fs::set_permissions(&private, fs::Permissions::from_mode(0o000))?;
    let enforce_permissions = fs::File::open(&private).is_err();
    let mut warned = false;
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anamnesis"));
    let config = docs.0.join(".config.toml");
    let model_dir = std::path::Path::new(&model)
        .parent()
        .ok_or("model parent")?;
    fs::write(
        &config,
        format!(
            "model_dirs = [{:?}]\ndefault_model={model:?}",
            model_dir.to_str().ok_or("model dir")?
        ),
    )?;
    cmd.args([
        "serve",
        "--config",
        config.to_str().ok_or("config path")?,
        "--model",
        &model,
        "--max-tokens",
        "24",
        "--bind",
        "127.0.0.1:0",
        "--index",
    ])
    .arg(&docs.0);
    if let Ok(p) = env::var("ANAMNESIS_TEST_PROFILE") {
        cmd.env("FOVEA_KV_PROFILE", p);
    }
    let mut server = Server(cmd.stderr(Stdio::piped()).spawn()?);
    let mut lines = BufReader::new(server.0.stderr.take().ok_or("missing stderr")?).lines();
    let addr = loop {
        let line = lines.next().ok_or("server exited")??;
        warned |= line.contains("skipping") && line.contains("private.txt");
        println!("{line}");
        if let Some(a) = line.strip_prefix("listening on ") {
            break a.to_string();
        }
    };
    assert!(!enforce_permissions || warned);
    let empty = r#"{"messages":[{"role":"user","content":"","tool_calls":null}],"max_tokens":null,"tools":null,"stream":null}"#;
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{empty}",
        empty.len()
    );
    let reply = request(&addr, raw.as_bytes())?;
    println!("{reply}");
    assert!(reply.starts_with("HTTP/1.1 200 "));
    assert!(reply.contains("\"skipped\":true"));
    assert!(reply.contains("\"band2_tokens_saved\":0"));
    let replies = thread::scope(|scope| {
        let one = scope.spawn(|| request(&addr, b"GET /health HTTP/1.1\r\nHost: local\r\n\r\n"));
        let two = request(&addr, b"GET /v1/models HTTP/1.1\r\nHost: local\r\n\r\n");
        (one.join(), two)
    });
    let health = replies.0.map_err(|_| "health worker failed")??;
    let models = replies.1?;
    println!("{health}\n{models}");
    assert!(health.contains("\"indexed_docs\":2"));
    assert!(models.contains("\"owned_by\":\"anamnesis\""));
    for (raw, code) in [
        ("GET /missing HTTP/1.1\r\nHost: local\r\n\r\n", 404),
        (
            "GET /v1/chat/completions HTTP/1.1\r\nHost: local\r\n\r\n",
            405,
        ),
        (
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: 1\r\n\r\n{",
            400,
        ),
        (
            "POST / HTTP/1.1\r\nHost: local\r\nContent-Length: 8388608\r\n\r\n",
            413,
        ),
        (
            "POST / HTTP/1.1\r\nHost: local\r\nTransfer-Encoding: chunked\r\n\r\n",
            501,
        ),
        ("GET /health HTTP/1.1\r\nTruncated", 400),
    ] {
        let r = request(&addr, raw.as_bytes())?;
        println!("{}", r.lines().next().unwrap_or("missing response"));
        assert!(r.starts_with(&format!("HTTP/1.1 {code} ")));
    }
    for stream in [false, true] {
        let body=format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"What is the Station Vega docking beacon code? Respond with just the code.\"}}],\"stream\":{stream}}}");
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let r = request(&addr, raw.as_bytes())?;
        println!("{r}");
        assert!(r.starts_with("HTTP/1.1 200 "));
        if stream {
            assert!(r.contains("chat.completion.chunk"));
            assert!(r.ends_with("data: [DONE]\n\n"));
            let mut abandoned = TcpStream::connect(&addr)?;
            abandoned.write_all(raw.as_bytes())?;
            drop(abandoned);
        } else {
            assert!(r.contains("FALCON-5521"));
            assert!(r.contains("deployment.txt@SHARP"));
            assert!(r.contains("inventory.txt@BOKEH+"));
            assert!(!r.contains("\"band2_tokens_saved\":0"));
        }
    }
    assert!(
        request(&addr, b"GET /health HTTP/1.1\r\nHost: local\r\n\r\n")?
            .starts_with("HTTP/1.1 200 ")
    );
    exercise_controls(&addr, &docs.0, &model)?;
    assert!(Command::new("kill")
        .args(["-TERM", &server.0.id().to_string()])
        .status()?
        .success());
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(s) = server.0.try_wait()? {
            assert!(s.success());
            break;
        }
        if Instant::now() > deadline {
            return Err("server shutdown timeout".into());
        }
        thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

fn exercise_controls(addr: &str, dir: &std::path::Path, model: &str) -> Result<()> {
    let ctl = |args: &[&str], ok: bool| -> Result<String> {
        let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .env("ANAMNESIS_URL", format!("http://{addr}"))
            .arg("ctl")
            .args(args)
            .output()?;
        let text = format!(
            "{}{}",
            String::from_utf8(out.stdout)?,
            String::from_utf8(out.stderr)?
        );
        println!("$ anamnesis ctl {}\n{text}", args.join(" "));
        assert_eq!(out.status.success(), ok, "{text}");
        Ok(text)
    };
    let call = |path: &str, data: &str| -> Result<String> {
        Ok(request(
            addr,
            format!(
                "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{data}",
                data.len()
            )
            .as_bytes(),
        )?)
    };
    let body = r#"{"enabled":false}"#;
    for (label, host, headers, want) in [
        (
            "origin",
            "localhost",
            "Origin: https://evil.example\r\nContent-Type: text/plain\r\n",
            403,
        ),
        (
            "fetch site",
            "localhost",
            "Sec-Fetch-Site: cross-site\r\nContent-Type: application/json\r\n",
            403,
        ),
        (
            "noncanonical fetch site",
            "localhost",
            "Sec-Fetch-Site: NONE\r\nContent-Type: application/json\r\n",
            403,
        ),
        (
            "nonlocal host",
            "evil.attacker.example:8080",
            "Content-Type: application/json\r\n",
            403,
        ),
        ("plain", "localhost", "Content-Type: text/plain\r\n", 415),
        (
            "form",
            "localhost",
            "Content-Type: application/x-www-form-urlencoded\r\n",
            415,
        ),
        (
            "multipart",
            "localhost",
            "Content-Type: multipart/form-data\r\n",
            415,
        ),
        ("missing media type", "localhost", "", 415),
        (
            "local JSON",
            "[::1]:8080",
            "Sec-Fetch-Site: none\r\nContent-Type: Application/JSON; charset=utf-8\r\n",
            200,
        ),
    ] {
        let frame=format!("POST /v1/anamnesis/python HTTP/1.1\r\nHost: {host}\r\n{headers}Content-Length: {}\r\n\r\n{body}",body.len());
        let reply = request(addr, frame.as_bytes())?;
        println!(
            "control headers {label}: {}",
            reply.lines().next().unwrap_or_default()
        );
        assert!(reply.starts_with(&format!("HTTP/1.1 {want} ")));
        assert!(if want == 200 {
            reply.contains("\"python_enabled\":false")
        } else {
            reply.contains("\"error\"")
        });
    }
    assert!(ctl(&["status"], true)?.contains("2 docs"));
    assert!(ctl(&["models"], true)?.contains("Qwen3-0.6B"));
    let ingestion = dir.join(".ingestion");
    fs::create_dir(&ingestion)?;
    let dir = ingestion.as_path();
    let note = dir.join("message.md");
    fs::write(&note, "The Station Silica access code is MARLIN-6802.\n")?;
    let chat = r#"{"messages":[{"role":"user","content":"What is the Station Silica access code? Reply with just the code."}]}"#;
    let before = call("/v1/chat/completions", chat)?;
    assert!(!before.contains("MARLIN-6802"));
    ctl(&["ingest", note.to_str().ok_or("path")?], true)?;
    assert!(ctl(&["packs"], true)?.contains("message.md"));
    assert!(ctl(&["find", "Station", "Silica"], true)?.contains("message.md"));
    assert!(ctl(&["find", "--", "--allow-remote-control"], true)?.contains("◈ anamnesis · find"));
    assert!(
        ctl(&["system", "--", "Use", "--verbose", "mode"], true)?.contains("Use --verbose mode")
    );
    ctl(
        &["system", "Answer from the current record when available."],
        true,
    )?;
    ctl(&["mount", "message.md"], true)?;
    println!("before ingest: {before}");
    let after = call("/v1/chat/completions", chat)?;
    println!("{after}");
    assert!(after.contains("MARLIN-6802") && after.contains("message.md@SHARP"));
    let prompt_tokens = |s: &str| {
        s.split_once("\"prompt_tokens\":")
            .and_then(|(_, s)| s.split(',').next())
            .and_then(|s| s.parse::<u64>().ok())
    };
    assert!(prompt_tokens(&before).is_some());
    assert_eq!(prompt_tokens(&before), prompt_tokens(&after));
    for text in ["/packs", "/ingest /etc/passwd"] {
        let reply = call(
            "/v1/chat/completions",
            &format!(r#"{{"messages":[{{"role":"user","content":"{text}"}}],"max_tokens":1}}"#),
        )?;
        println!("{text} -> {reply}");
        assert!(reply.contains("chat.completion") && reply.starts_with("HTTP/1.1 200 "));
    }
    assert!(ctl(&["--json", "status"], true)?.contains("\"indexed_docs\":3"));
    ctl(&["unmount"], true)?;
    ctl(&["python", "on"], true)?;
    ctl(&["python", "off"], true)?;
    ctl(
        &[
            "tap",
            "on",
            dir.join("tap.sock").to_str().ok_or("tap socket")?,
        ],
        true,
    )?;
    ctl(&["tap", "off"], true)?;
    ctl(&["system", "Use", "evidence."], true)?;
    ctl(&["model", model], true)?;
    ctl(&["model", "missing-123"], false)?;
    let status = ctl(&["--json", "status"], true)?;
    assert!(
        status.contains("\"indexed_docs\":3")
            && status.contains(model)
            && status.contains("Use evidence.")
    );
    fs::write(dir.join("invalid"), [0xff])?;
    fs::write(dir.join("large"), vec![b'a'; 1048577])?;
    std::os::unix::fs::symlink("message.md", dir.join("alias"))?;
    assert!(Command::new("mkfifo")
        .arg(dir.join("pipe"))
        .status()?
        .success());
    for name in ["invalid", "large", "pipe", "alias", "absent"] {
        ctl(&["ingest", dir.join(name).to_str().ok_or("path")?], false)?;
    }
    ctl(&["index", note.to_str().ok_or("path")?], false)?;
    let folder = dir.join("sub");
    fs::create_dir(&folder)?;
    fs::write(folder.join("sample.rs"), "fn main() {}")?;
    for cmd in ["index", "ingest"] {
        assert!(ctl(&["--json", cmd, folder.to_str().ok_or("path")?], true)?
            .contains("\"ingested_files\":1"));
    }
    for (cmd, body, code) in [
        ("status", "{}", 405),
        ("missing", "{}", 404),
        ("python", "{}", 400),
        ("python", r#"{"enabled":"yes"}"#, 400),
        ("tap", r#"{"enabled":false,"junk":1}"#, 400),
        ("tap", r#"{"enabled":true,"socket":"bad\u0000.sock"}"#, 400),
        ("tap", r#"{"enabled":true,"socket":"bad\u009b.sock"}"#, 400),
        ("ingest", "{", 400),
        ("unmount", "", 200),
    ] {
        assert!(
            call(&format!("/v1/anamnesis/{cmd}"), body)?.starts_with(&format!("HTTP/1.1 {code} "))
        );
    }
    Ok(())
}

#[test]
fn real_local_python_and_caller_tools() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anamnesis"));
    cmd.args([
        "serve",
        "--model",
        &model,
        "--python",
        "--max-tokens",
        "96",
        "--bind",
        "127.0.0.1:0",
    ]);
    if let Ok(profile) = env::var("ANAMNESIS_TEST_PROFILE") {
        cmd.env("FOVEA_KV_PROFILE", profile);
    }
    let mut server = Server(cmd.stderr(Stdio::piped()).spawn()?);
    let mut lines = BufReader::new(server.0.stderr.take().ok_or("missing stderr")?).lines();
    let addr = loop {
        let line = lines.next().ok_or("server exited")??;
        println!("{line}");
        if let Some(addr) = line.strip_prefix("listening on ") {
            break addr.to_owned();
        }
    };
    let complete = |prompt: &str, limit: u32| -> Result<(String, u64)> {
        let body = format!("{{{prompt},\"max_tokens\":{limit}}}");
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let reply = request(&addr, raw.as_bytes())?;
        println!("{reply}");
        assert!(reply.starts_with("HTTP/1.1 200 "));
        let count = reply
            .split_once("\"prompt_tokens\":")
            .ok_or("missing usage")?
            .1
            .split([',', '}'])
            .next()
            .ok_or("missing prompt token count")?
            .parse()?;
        Ok((reply, count))
    };
    let math = r#""messages":[{"role":"user","content":"Calculate 12345 * 6789 using Python."}]"#;
    let (_, initial) = complete(math, 1)?;
    let (reply, with_feedback) = complete(math, 96)?;
    assert!(reply.contains("\"content\":\"83810205\""));
    // Only appending the local tool response adds prompt tokens within a turn.
    assert!(with_feedback > initial);

    let caller = r#""messages":[{"role":"system","content":"You are a tool-calling assistant. Use the requested function and JSON arguments."},{"role":"user","content":"Call the run_python tool to print 313*79. Begin your answer with <tool_call> on its own line."}],"tools":[{"type":"function","function":{"name":"run_python","description":"Calculate using Python.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}]"#;
    let (_, initial) = complete(caller, 1)?;
    let (reply, without_feedback) = complete(caller, 96)?;
    assert!(reply.contains("\"finish_reason\":\"tool_calls\""));
    assert!(reply.contains("\"name\":\"run_python\""));
    assert_eq!(initial, without_feedback);
    Ok(())
}

#[test]
fn real_instruct_repl_calls_python_once_for_arithmetic() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_4B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_4B not set");
        return Ok(());
    };
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anamnesis"));
    cmd.args(["repl", "--model", &model, "--python", "--max-tokens", "128"]);
    if let Ok(profile) = env::var("ANAMNESIS_TEST_PROFILE_4B") {
        cmd.env("FOVEA_KV_PROFILE", profile);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child.stdin.take().ok_or("missing stdin")?.write_all(
        b"Calculate 9876543 * 7654321 using Python and print the result.\n/clear\nWhat is the capital of France? One word.\n/quit\n",
    )?;
    let result = child.wait_with_output()?;
    let stdout = String::from_utf8(result.stdout)?;
    let stderr = String::from_utf8(result.stderr)?;
    println!("{stdout}\n{stderr}");
    assert!(result.status.success());
    assert_eq!(stderr.matches("[band1]").count(), 2);
    let (arithmetic, geography) = stdout
        .split_once("cleared /clear")
        .ok_or("missing turn boundary")?;
    assert_eq!(arithmetic.matches("run_python").count(), 1);
    let (call, answer) = arithmetic
        .split_once("</tool_call>")
        .ok_or("missing tool call")?;
    assert!(call.contains("print("));
    assert!(answer.replace(',', "").contains("75598230492303"));
    assert_eq!(geography.trim(), "Paris");
    Ok(())
}
