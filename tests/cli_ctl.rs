// SPDX-License-Identifier: MIT
use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    thread,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[test]
fn invalid_authorities_and_options() -> Result<()> {
    for url in [
        "https://localhost",
        "http://localhost/path",
        "http://example:bad",
        "http://host:65536",
        "http://host:80\r\nInjected: x",
        "http://name@host",
        "http://[::1]/",
        "http://host?x",
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .args(["ctl", "--url", url, "status"])
            .output()?;
        assert!(!out.status.success());
    }
    let addr = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
    let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .env("ANAMNESIS_URL", format!("http://{addr}"))
        .args(["ctl", "status"])
        .output()?;
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("refused"));
    for args in [
        vec!["setup", "--json"],
        vec!["ctl", "status", "--model"],
        vec!["repl", "--allow-remote-control"],
        vec!["models", "--url", "bogus"],
    ] {
        assert!(!Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .args(args)
            .output()?
            .status
            .success());
    }
    Ok(())
}
#[test]
fn json_and_server_errors() -> Result<()> {
    for (status, data, success) in [
        ("200 OK", "{\"ok\":true}", true),
        (
            "403 Forbidden",
            "{\"error\":{\"message\":\"disabled\"}}",
            false,
        ),
    ] {
        let l = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", l.local_addr()?);
        let server = thread::spawn(move || -> std::io::Result<()> {
            let (mut s, _) = l.accept()?;
            let mut bytes = Vec::new();
            while !bytes.ends_with(b"\r\n\r\n") {
                let mut one = [0];
                s.read_exact(&mut one)?;
                bytes.push(one[0]);
            }
            assert!(bytes.starts_with(b"GET /v1/anamnesis/status HTTP/1.1\r\n"));
            write!(
                s,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
                data.len()
            )
        });
        let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .args(["ctl", "--url", &url, "--json", "status"])
            .output()?;
        server.join().map_err(|_| "server thread failed")??;
        assert_eq!(out.status.success(), success);
        if success {
            assert_eq!(String::from_utf8(out.stdout)?, format!("{data}\n"));
        } else {
            assert!(String::from_utf8(out.stderr)?.contains("disabled"));
        }
    }
    Ok(())
}

#[test]
fn literal_query_and_json_media_type() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let url = format!("http://{addr}");
    let server = thread::spawn(move || -> std::io::Result<()> {
        use std::io::{BufRead, BufReader};
        let (mut stream, _) = listener.accept()?;
        stream.set_read_timeout(Some(std::time::Duration::from_secs(5)))?;
        let mut reader = BufReader::new(&stream);
        let mut first = String::new();
        if reader.read_line(&mut first)? == 0 {
            return Err(std::io::Error::other("ctl exited before writing a request"));
        }
        assert_eq!(first, "POST /v1/anamnesis/find HTTP/1.1\r\n");
        let mut headers = String::new();
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" {
                break;
            }
            headers.push_str(&line);
        }
        assert!(headers.contains("Content-Type: application/json\r\n"));
        let expected = br#"{"query":"--allow-remote-control"}"#;
        let mut bytes = vec![0; expected.len()];
        reader.read_exact(&mut bytes)?;
        assert_eq!(bytes, expected);
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        )
    });
    let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .args([
            "ctl",
            "--url",
            &url,
            "--json",
            "find",
            "--",
            "--allow-remote-control",
        ])
        .output()?;
    if !out.status.success() {
        // A parse failure can precede connect. Wake accept so the fixture can exit.
        drop(std::net::TcpStream::connect(addr));
    }
    server.join().map_err(|_| "request validation failed")??;
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"{}\n");
    Ok(())
}

#[test]
fn short_help_and_tap_off_validation() -> Result<()> {
    for sub in ["setup", "models", "repl", "serve", "ctl"] {
        let out = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
            .args([sub, "-h"])
            .output()?;
        assert!(out.status.success(), "{sub} -h failed");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("anamnesis setup"),
            "{sub} -h missing help text"
        );
    }
    let bad_tap = Command::new(env!("CARGO_BIN_EXE_anamnesis"))
        .args(["ctl", "tap", "off", "/tmp/x.sock"])
        .output()?;
    assert!(!bad_tap.status.success());
    assert!(String::from_utf8_lossy(&bad_tap.stderr).contains("off takes no socket"));
    Ok(())
}
