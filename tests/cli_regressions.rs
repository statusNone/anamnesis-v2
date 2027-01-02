// SPDX-License-Identifier: MIT
#[allow(dead_code)]
#[path = "cli_support/mod.rs"]
mod support;

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    process::{Child, ChildStdin, Stdio},
    thread,
    time::Duration,
};
use support::{Result, Sandbox};

fn model_06b() -> Option<String> {
    match std::env::var("ANAMNESIS_TEST_MODEL_06B") {
        Ok(p) if !p.is_empty() && std::path::Path::new(&p).is_file() => Some(p),
        _ => {
            eprintln!("[SKIPPED: missing model fixture] set ANAMNESIS_TEST_MODEL_06B");
            None
        }
    }
}

fn spawn_repl(
    s: &Sandbox,
    model: &str,
    shelf: &std::path::Path,
) -> Result<(
    Child,
    ChildStdin,
    BufReader<std::process::ChildStdout>,
    BufReader<std::process::ChildStderr>,
)> {
    let mut cmd = s.command();
    cmd.args([
        "repl",
        "--model",
        model,
        "--index",
        shelf.to_str().ok_or("utf8")?,
        "--no-color",
        "--threads",
        "4",
        "--max-tokens",
        "24",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let stdin = child.stdin.take().ok_or("stdin")?;
    let stdout = BufReader::new(child.stdout.take().ok_or("stdout")?);
    let stderr = BufReader::new(child.stderr.take().ok_or("stderr")?);
    Ok((child, stdin, stdout, stderr))
}

fn read_until(reader: &mut dyn BufRead, needle: &str) -> Result<String> {
    let mut collected = String::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(format!("unexpected EOF waiting for {needle:?}: {collected}").into());
        }
        collected.push_str(&line);
        if line.contains(needle) {
            return Ok(collected);
        }
    }
}

fn send_line(stdin: &mut ChildStdin, line: &str) -> Result<()> {
    writeln!(stdin, "{line}")?;
    stdin.flush()?;
    Ok(())
}

#[test]
fn multi_file_edit_in_same_pack_refreshes_cleanly() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let alpha = shelf.join("alpha.txt");
    let beta = shelf.join("beta.txt");
    fs::write(&alpha, "Facility Alpha coolant valve code is QUARTZ-1111.\n")?;
    fs::write(&beta, "Facility Beta turbine relay code is JASPER-2222.\n")?;

    let (mut child, mut stdin, mut stdout, mut stderr) = spawn_repl(&s, &model, &shelf)?;
    send_line(&mut stdin, "/find Facility Alpha coolant valve code")?;
    let _ = read_until(&mut stdout, "pack1:alpha.txt")?;

    // Edit BOTH files in the same pack simultaneously.
    fs::write(&alpha, "Facility Alpha coolant valve code is TOPAZ-3333.\n")?;
    fs::write(&beta, "Facility Beta turbine relay code is BERYL-4444.\n")?;

    send_line(&mut stdin, "/find Facility Alpha coolant valve code")?;
    let out_a = read_until(&mut stdout, "pack1:alpha.txt")?;
    assert!(
        out_a.contains("refreshed"),
        "expected alpha refresh notice: {out_a}"
    );

    send_line(&mut stdin, "/find Facility Beta turbine relay code")?;
    let out_b = read_until(&mut stdout, "pack1:beta.txt")?;
    // First /find may already refresh beta while checking the shortlist, or second /find refreshes it.
    assert!(
        out_a.contains("pack1:beta.txt") || out_b.contains("refreshed"),
        "expected beta refreshed during first or second /find:\nout_a={out_a}\nout_b={out_b}"
    );

    send_line(
        &mut stdin,
        "What is the Facility Beta turbine relay code? Reply with just the code.",
    )?;
    let _ = read_until(&mut stderr, "[band1]")?;
    send_line(&mut stdin, "/quit")?;
    drop(stdin);
    let mut rest = String::new();
    stdout.read_to_string(&mut rest)?;
    assert!(child.wait()?.success());
    assert!(rest.contains("BERYL-4444"), "{rest}");
    Ok(())
}

#[test]
fn mount_down_remount_evicts_previous_page_zero_bleed() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let doc_a = shelf.join("doc_a.txt");
    let doc_b = shelf.join("doc_b.txt");
    fs::write(
        &doc_a,
        "Archive A header line.\nArchive A vault code is ZIRCON-4242.\nArchive A footer padding line.\n",
    )?;
    fs::write(
        &doc_b,
        "Archive B memo. Daily schedule notes only. No vault code is recorded in this memo.\n",
    )?;

    let mut cmd = s.command();
    cmd.args([
        "repl",
        "--model",
        &model,
        "--index",
        shelf.to_str().ok_or("utf8")?,
        "--no-color",
        "--threads",
        "4",
        "--max-tokens",
        "24",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    {
        let mut stdin = child.stdin.take().ok_or("stdin")?;
        write!(
            stdin,
            "/mount doc_a.txt\n/down 20\n/mount doc_b.txt\nWhat is the Archive A vault code? If not shown, reply UNKNOWN.\n/quit\n"
        )?;
        stdin.flush()?;
    }
    let out = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stderr.contains("doc_b.txt") && !stderr.contains("doc_a.txt"),
        "expected only doc_b mounted in [band1], got stderr:\n{stderr}\nstdout:\n{stdout}"
    );
    assert!(
        !stdout.contains("ZIRCON-4242"),
        "doc_a secret bled into doc_b turn:\n{stdout}\nstderr:\n{stderr}"
    );
    Ok(())
}

#[test]
fn pinned_tab_grow_and_shrink_refresh() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let file = shelf.join("grow.txt");
    fs::write(&file, "Initial log entry: sector summary header line.\n")?; // 49 bytes

    let (mut child, mut stdin, mut stdout, mut stderr) = spawn_repl(&s, &model, &shelf)?;
    send_line(&mut stdin, "/mount grow.txt")?;
    let _ = read_until(&mut stdout, "grow.txt")?;

    // Grow past original 49-byte EOF with new answer at bytes 50..100+.
    fs::write(
        &file,
        "Initial log entry: sector summary header line.\nAdded line: the vault override code is SAPPHIRE-5555.\n",
    )?;
    send_line(
        &mut stdin,
        "What is the vault override code? Reply with just the code.",
    )?;
    let bar_grow = read_until(&mut stderr, "[band1]")?;
    assert!(bar_grow.contains("refreshed="), "{bar_grow}");

    // Shrink dramatically below prior byte_end and verify safe clamp + new answer.
    fs::write(&file, "Code is RUBY-9090.\n")?;
    send_line(&mut stdin, "/clear")?;
    let out_grow = read_until(&mut stdout, "cleared /clear")?;
    assert!(
        out_grow.contains("SAPPHIRE-5555"),
        "expected grown suffix code in stdout:\n{out_grow}"
    );
    send_line(&mut stdin, "What is the code? Reply with just the code.")?;
    let _ = read_until(&mut stderr, "[band1]")?;

    send_line(&mut stdin, "/quit")?;
    drop(stdin);
    let mut rest = String::new();
    stdout.read_to_string(&mut rest)?;
    assert!(child.wait()?.success());
    assert!(
        rest.contains("RUBY-9090"),
        "expected shrunk file code in stdout:\n{rest}"
    );
    Ok(())
}

fn free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn http_post(port: u16, path: &str, body: &str) -> Result<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes())?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp)?;
    Ok(resp)
}

#[test]
fn loom_gated_chat_auto_refreshes_after_edit() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let file = shelf.join("beacon.txt");
    fs::write(&file, "Outpost Atlas beacon code is EMBER-1010.\n")?;
    let port = free_port()?;

    let mut child = s
        .command()
        .args([
            "serve",
            "--loom",
            "--model",
            &model,
            "--index",
            shelf.to_str().ok_or("utf8")?,
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--threads",
            "4",
            "--max-tokens",
            "24",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;

    let mut ready = false;
    for _ in 0..120 {
        if let Ok(mut st) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = st.write_all(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            );
            let mut buf = String::new();
            let _ = st.read_to_string(&mut buf);
            if buf.contains("200 OK") {
                ready = true;
                break;
            }
        }
        thread::sleep(Duration::from_millis(250));
    }
    if !ready {
        let _ = child.kill();
        let _ = child.wait();
        return Err("serve --loom did not become ready".into());
    }

    // Edit indexed file in place before gated chat request.
    fs::write(&file, "Outpost Atlas beacon code is COBALT-8080.\n")?;
    let body = r#"{"model":"default","messages":[{"role":"user","content":"What is the Outpost Atlas beacon code? Reply with just the code."}],"max_tokens":24,"temperature":0}"#;
    let resp = http_post(port, "/v1/chat/completions", body);
    let _ = child.kill();
    let _ = child.wait();
    let resp = resp?;
    assert!(resp.contains("200 OK"), "unexpected HTTP status:\n{resp}");
    assert!(
        resp.contains("COBALT-8080"),
        "expected refreshed code in loom-gated response:\n{resp}"
    );
    Ok(())
}

fn spawn_loom_server(
    s: &Sandbox,
    model: &str,
    shelf: &std::path::Path,
    direct_paging: bool,
) -> Result<(Child, u16)> {
    let port = free_port()?;
    let mut cmd = s.command();
    let bind = format!("127.0.0.1:{port}");
    cmd.args([
        "serve",
        "--loom",
        "--model",
        model,
        "--index",
        shelf.to_str().ok_or("utf8")?,
        "--bind",
        &bind,
        "--threads",
        "4",
        "--max-tokens",
        "24",
    ]);
    if direct_paging {
        cmd.arg("--direct-paging");
    }
    let mut child = cmd
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    for _ in 0..120 {
        if let Ok(mut st) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = st.write_all(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            );
            let mut buf = String::new();
            let _ = st.read_to_string(&mut buf);
            if buf.contains("200 OK") {
                return Ok((child, port));
            }
        }
        thread::sleep(Duration::from_millis(250));
    }
    let _ = child.kill();
    let _ = child.wait();
    Err("serve --loom did not become ready".into())
}

#[test]
fn filtered_loom_gate_auto_refreshes_after_edit() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let alpha = shelf.join("alpha.txt");
    let beta = shelf.join("beta.txt");
    fs::write(&alpha, "Outpost Alpha beacon code is EMBER-1010.\n")?;
    fs::write(&beta, "Outpost Beta memo. Daily notes only.\n")?;

    let (mut child, port) = spawn_loom_server(&s, &model, &shelf, false)?;
    fs::write(&alpha, "Outpost Alpha beacon code is COBALT-8080.\n")?;
    let body = r#"{"model":"default","messages":[{"role":"user","content":"What is the Outpost Alpha beacon code? Reply with just the code."}],"max_tokens":24,"temperature":0,"anamnesis":{"recall":"auto","allow":["alpha.txt"],"trace":true}}"#;
    let resp = http_post(port, "/v1/chat/completions", body);
    let _ = child.kill();
    let _ = child.wait();
    let resp = resp?;
    assert!(resp.contains("200 OK"), "unexpected HTTP status:\n{resp}");
    assert!(
        resp.contains("COBALT-8080"),
        "expected refreshed code in filtered loom response:\n{resp}"
    );
    assert!(
        resp.contains("\"refreshed_pages\":[\"pack1:alpha.txt\"]"),
        "expected refreshed_pages populated:\n{resp}"
    );
    Ok(())
}

#[test]
fn filtered_loom_direct_paging_auto_refreshes_after_edit() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let alpha = shelf.join("alpha.txt");
    fs::write(&alpha, "Outpost Alpha beacon code is EMBER-1010.\n")?;
    fs::write(
        shelf.join("beta.txt"),
        "Outpost Beta harbor schedule and cargo inventory notes.\n",
    )?;
    fs::write(
        shelf.join("gamma.txt"),
        "Outpost Gamma weather observations and pressure chart.\n",
    )?;
    fs::write(
        shelf.join("delta.txt"),
        "Outpost Delta turbine maintenance checklist.\n",
    )?;
    fs::write(
        shelf.join("epsilon.txt"),
        "Outpost Epsilon kitchen supply manifest.\n",
    )?;

    let (mut child, port) = spawn_loom_server(&s, &model, &shelf, true)?;
    fs::write(&alpha, "Outpost Alpha beacon code is PERIDOT-9292.\n")?;
    let body = r#"{"model":"default","messages":[{"role":"user","content":"What is the Outpost Alpha beacon code? Reply with just the code."}],"max_tokens":24,"temperature":0,"anamnesis":{"recall":"auto","allow":["alpha.txt","beta.txt","gamma.txt"],"trace":true}}"#;
    let resp = http_post(port, "/v1/chat/completions", body);
    let _ = child.kill();
    let _ = child.wait();
    let resp = resp?;
    assert!(resp.contains("200 OK"), "unexpected HTTP status:\n{resp}");
    assert!(
        resp.contains("PERIDOT-9292"),
        "expected refreshed code in filtered direct-paging response:\n{resp}"
    );
    assert!(
        resp.contains("\"refreshed_pages\":[\"pack1:alpha.txt\"]"),
        "expected refreshed_pages populated under direct paging:\n{resp}"
    );
    Ok(())
}

#[test]
fn tab_navigation_survives_find_refresh() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let doc_a = shelf.join("doc_a.txt");
    let doc_b = shelf.join("doc_b.txt");
    let padding = "Routine inspection log line confirming nominal operation.\n".repeat(40);
    fs::write(
        &doc_a,
        format!("Header log block ALPHA.\n{padding}Archive A beacon code is AMBER-1234.\n"),
    )?;
    fs::write(
        &doc_b,
        "Archive B memo. Daily schedule notes only.\n",
    )?;

    let (mut child, mut stdin, mut stdout, mut stderr) = spawn_repl(&s, &model, &shelf)?;
    send_line(&mut stdin, "/mount doc_a.txt")?;
    let _ = read_until(&mut stdout, "doc_a.txt")?;
    // Edit doc_a.txt (different length & hash), trigger /find refresh, then exercise /down, /up, /mount b, /back.
    fs::write(
        &doc_a,
        format!("Header log block UPDATED.\n{padding}Archive A beacon code is ONYX-7788.\nTail extra line.\n"),
    )?;
    send_line(&mut stdin, "/find Header log block")?;
    let find_out = read_until(&mut stdout, "[0..")?;
    assert!(
        find_out.contains("refreshed") && find_out.contains("pack1:doc_a.txt"),
        "expected /find refresh of doc_a.txt:\n{find_out}"
    );
    send_line(&mut stdin, "/down 100")?;
    let down_out = read_until(&mut stdout, "● SHARP doc_a.txt")?;
    assert!(down_out.contains("[100.."), "expected /down 100 to pan: {down_out}");
    send_line(&mut stdin, "/up 100")?;
    let up_out = read_until(&mut stdout, "● SHARP doc_a.txt")?;
    assert!(up_out.contains("[0.."), "expected /up 100 to pan back to start: {up_out}");
    send_line(&mut stdin, "/mount doc_b.txt")?;
    let _ = read_until(&mut stdout, "doc_b.txt")?;
    send_line(&mut stdin, "/back")?;
    let _ = read_until(&mut stdout, "● SHARP doc_a.txt")?;
    // Pan to the tail window so the refreshed beacon code sits inside the active viewport.
    send_line(&mut stdin, "/down 1200")?;
    let _ = read_until(&mut stdout, "● SHARP doc_a.txt")?;
    send_line(
        &mut stdin,
        "What is the Archive A beacon code? Reply with just the code.",
    )?;
    let _ = read_until(&mut stderr, "[band1]")?;
    send_line(&mut stdin, "/quit")?;
    drop(stdin);
    let mut rest = String::new();
    stdout.read_to_string(&mut rest)?;
    let mut err_buf = String::new();
    stderr.read_to_string(&mut err_buf)?;
    assert!(child.wait()?.success(), "rest:\n{rest}\nstderr:\n{err_buf}");
    assert!(
        !err_buf.contains("NotFound"),
        "tab_pointers desync triggered NotFound:\nstderr:\n{err_buf}\nstdout:\n{rest}"
    );
    assert!(
        rest.contains("ONYX-7788"),
        "expected refreshed doc_a content served after /down /up /back:\n{rest}\nstderr:\n{err_buf}"
    );
    Ok(())
}

#[test]
fn bulk_ten_file_edit_refreshes_in_single_find() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    for i in 0..10 {
        fs::write(
            shelf.join(format!("f{i:02}.txt")),
            format!("Module M{i:02} calibration register value is OLD-{i:02}00.\n"),
        )?;
    }

    let (mut child, mut stdin, mut stdout, mut stderr) = spawn_repl(&s, &model, &shelf)?;
    send_line(&mut stdin, "/find Module M07 calibration register")?;
    let _ = read_until(&mut stdout, "pack1:f07.txt")?;

    // Edit ALL 10 files simultaneously (> old MAX_REFRESH_PER_CALL = 8).
    for i in 0..10 {
        fs::write(
            shelf.join(format!("f{i:02}.txt")),
            format!("Module M{i:02} calibration register value is NEW-{i:02}99.\n"),
        )?;
    }

    send_line(&mut stdin, "/find Module M07 calibration register")?;
    let out = read_until(&mut stdout, "pack1:f07.txt")?;
    send_line(&mut stdin, "/quit")?;
    drop(stdin);
    let mut err_buf = String::new();
    stderr.read_to_string(&mut err_buf)?;
    assert!(child.wait()?.success());
    assert!(
        !err_buf.contains("PointerStale"),
        "bulk 10-file edit should refresh in a single /find:\nstderr:\n{err_buf}\nstdout:\n{out}"
    );
    assert!(out.contains("refreshed"), "expected refresh notice:\n{out}");
    Ok(())
}

#[test]
fn deleted_sibling_does_not_abort_valid_find_but_direct_query_fails_closed() -> Result<()> {
    let Some(model) = model_06b() else {
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let alpha = shelf.join("alpha.txt");
    let dead = shelf.join("dead.txt");
    fs::write(&alpha, "Facility Alpha coolant valve code is QUARTZ-1111.\n")?;
    fs::write(&dead, "Facility Dead sector beacon code is PHANTOM-9999.\n")?;

    let (mut child, mut stdin, mut stdout, mut stderr) = spawn_repl(&s, &model, &shelf)?;
    send_line(&mut stdin, "/find Facility Alpha coolant valve code")?;
    let _ = read_until(&mut stdout, "pack1:alpha.txt")?;

    // Edit alpha.txt AND delete unrelated sibling dead.txt.
    fs::write(&alpha, "Facility Alpha coolant valve code is TOPAZ-3333.\n")?;
    fs::remove_file(&dead)?;

    send_line(&mut stdin, "/find Facility Alpha coolant valve code")?;
    let valid_out = read_until(&mut stdout, "pack1:alpha.txt")?;
    assert!(
        valid_out.contains("refreshed"),
        "expected alpha refreshed cleanly:\n{valid_out}"
    );

    // Direct query for deleted dead.txt MUST still fail closed with SourceMissing and 0 leaks.
    send_line(&mut stdin, "/find Facility Dead sector beacon code")?;
    let err_line = read_until(&mut stderr, "error:")?;
    send_line(&mut stdin, "/quit")?;
    drop(stdin);
    let mut rest = String::new();
    stdout.read_to_string(&mut rest)?;
    assert!(child.wait()?.success());
    assert!(
        err_line.contains("SourceMissing"),
        "expected SourceMissing on direct query for deleted file:\n{err_line}"
    );
    assert!(
        !rest.contains("PHANTOM-9999"),
        "deleted file secret leaked:\n{rest}"
    );
    Ok(())
}
