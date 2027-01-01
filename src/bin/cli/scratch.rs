use super::json::{parse_json, parse_json_prefix, JsonValue as J};
use super::Result;
use std::{
    io::{ErrorKind, Read},
    os::fd::OwnedFd,
    os::unix::net::UnixStream,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

pub const HINT: &str = "\nFor offline calculations, call Python by emitting exactly this format:\n<tool_call>\n{\"name\":\"run_python\",\"arguments\":{\"code\":\"print(...)\"}}\n</tool_call>";
pub fn strip_think(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    let mut depth = 0usize;
    while let Some(start) = rest.find('<') {
        if depth == 0 {
            out.push_str(&rest[..start]);
        }
        rest = &rest[start..];
        if let Some(tail) = rest.strip_prefix("<think>") {
            depth += 1;
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix("</think>") {
            depth = depth.saturating_sub(1);
            rest = tail;
        } else {
            if depth == 0 {
                out.push('<');
            }
            rest = &rest[1..];
        }
    }
    if depth == 0 {
        out.push_str(rest);
    }
    out
}
pub fn calls(text: &str) -> Result<(String, Vec<(String, J)>)> {
    let mut out = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((before, block)) = rest.split_once("<tool_call>") {
        out.push_str(before);
        let block = block.trim_start();
        let tail = if let Some(xml) = block.strip_prefix("<run_python>") {
            let (code, tail) = xml
                .split_once("</run_python>")
                .ok_or("incomplete run_python")?;
            calls.push((
                "run_python".into(),
                J::obj(vec![("code".into(), J::str(code))]),
            ));
            tail.trim_start()
        } else {
            let (obj, end) = parse_json_prefix(block)?;
            let name = obj
                .get("name")
                .and_then(J::as_str)
                .ok_or("tool_call needs name")?;
            let args = obj.get("arguments").ok_or("tool_call needs arguments")?;
            if args.as_object().is_none() {
                return Err("tool arguments must be an object".into());
            }
            calls.push((name.to_owned(), args.clone()));
            &block[end..]
        };
        rest = tail
            .strip_prefix("</tool_call>")
            .ok_or("incomplete tool_call")?;
    }
    out.push_str(rest);
    Ok((out, calls))
}

/// Qwen may omit the opening tag. Require one complete JSON object and the final closing tag.
pub fn omitted_opening_call(text: &str) -> Option<(String, J)> {
    let body = text.trim().strip_suffix("</tool_call>")?;
    let call = parse_json(body.trim()).ok()?;
    let name = call.get("name")?.as_str()?;
    let args = call.get("arguments")?;
    args.as_object()?;
    Some((name.to_owned(), args.clone()))
}

/// A tool response needs at least one more generation step.
pub fn pending_calls(text: &str, remaining: u64) -> Result<Vec<(String, J)>> {
    if remaining == 0 {
        return Ok(Vec::new());
    }
    let clean = strip_think(text);
    if clean.contains("<tool_call>") {
        if let Ok((_, calls)) = calls(&clean) {
            return Ok(calls);
        }
    }
    Ok(omitted_opening_call(&clean)
        .filter(|(name, _)| name == "run_python")
        .into_iter()
        .collect())
}

pub fn python(code: &str) -> Result<String> {
    run(Path::new("/usr/bin/bwrap"), code, Duration::from_secs(5), 6)
}

fn run(wrapper: &Path, code: &str, timeout: Duration, cpu_secs: u64) -> Result<String> {
    const LIMIT: usize = 8192;
    let bootstrap = format!(
        concat!(
            "import os,resource,sys\n",
            "resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20))\n",
            "resource.setrlimit(resource.RLIMIT_FSIZE,(16<<20,16<<20))\n",
            "resource.setrlimit(resource.RLIMIT_CPU,({cpu},{cpu}))\n",
            "resource.setrlimit(resource.RLIMIT_NPROC,(1,1))\n",
            "os.execv(sys.executable,[sys.executable,'-I','-u','-c',sys.argv[1]])"
        ),
        cpu = cpu_secs
    );
    let mut cmd = Command::new(wrapper);
    cmd.env_clear()
        .args(["--unshare-all", "--die-with-parent", "--new-session"]);
    for p in ["/usr", "/bin", "/lib", "/lib64", "/etc/alternatives"] {
        if Path::new(p).exists() {
            cmd.args(["--ro-bind", p, p]);
        }
    }
    cmd.args([
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        "67108864",
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--",
        // Apply all rlimits after bwrap creates its namespace so spawn stays
        // posix_spawn-safe inside CUDA-initialized processes (no pre_exec fork).
        "/usr/bin/python3",
        "-I",
        "-u",
        "-c",
        &bootstrap,
        code,
    ]);
    let (mut reader, writer) = UnixStream::pair()?;
    reader.set_nonblocking(true)?;
    cmd.stdin(Stdio::null())
        .stdout(OwnedFd::from(writer.try_clone()?))
        .stderr(OwnedFd::from(writer));
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("sandbox unavailable ({}): {e}", wrapper.display()))?;
    drop(cmd);
    let start = Instant::now();
    let mut data = Vec::new();
    let mut buf = [0; 2048];
    let result = (|| -> Result<String> {
        loop {
            if start.elapsed() >= timeout {
                return Err("python wall-clock timeout".into());
            }
            match reader.read(&mut buf) {
                Ok(0) => {
                    if let Some(status) = child.try_wait()? {
                        let output = String::from_utf8_lossy(&data).into_owned();
                        if !status.success() {
                            return Err(format!("sandbox failed ({status}): {output}").into());
                        }
                        return Ok(output);
                    }
                }
                Ok(n) => {
                    if data.len() + n > LIMIT {
                        return Err("python output exceeds 8192 bytes".into());
                    }
                    data.extend_from_slice(&buf[..n]);
                    continue;
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) => return Err(e.into()),
            }
            thread::sleep(Duration::from_millis(5));
        }
    })();
    if result.is_err() {
        let _ = child.kill();
        child.wait()?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blocks() -> Result<()> {
        assert_eq!(strip_think("a<think>x</think>b<think>incomplete"), "ab");
        assert_eq!(strip_think("a<think>x<think>y</think>z</think>b"), "ab");
        let (content, c) = calls("a<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>b")?;
        assert_eq!(content, "ab");
        assert_eq!(c[0].0, "x");
        assert!(calls("<tool_call>{}</tool_call>").is_err());
        Ok(())
    }
    #[test]
    fn quoted_end_tags_survive_python_roundtrip() -> Result<()> {
        let input = r#"<tool_call>{"name":"run_python","arguments":{"code":"print('</tool_call>', '\"</tool_call>\"')"}}</tool_call> tail"#;
        let (tail, calls) = calls(input)?;
        assert_eq!(tail, " tail");
        let code = calls[0]
            .1
            .get("code")
            .and_then(J::as_str)
            .ok_or("missing code")?;
        let output = python(code)?;
        println!("sandbox output: {output}");
        assert_eq!(output, "</tool_call> \"</tool_call>\"\n");
        Ok(())
    }
    #[test]
    fn qwen_local_call_requires_a_complete_python_envelope() -> Result<()> {
        let envelope = r#"{"name":"run_python","arguments":{"code":"print('</tool_call>')"}}
</tool_call>"#;
        let calls = pending_calls(&format!("<think>draft</think>{envelope}"), 1)?;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "run_python");
        assert_eq!(
            calls[0].1.get("code").and_then(J::as_str),
            Some("print('</tool_call>')")
        );
        assert_eq!(
            pending_calls(
                &envelope.replace("print('</tool_call>')", "print('<tool_call>')"),
                1
            )?
            .len(),
            1
        );
        assert!(pending_calls(envelope, 0)?.is_empty());
        assert!(pending_calls(&envelope.replace("run_python", "external"), 1)?.is_empty());
        for ignored in [
            r#"{"name":"run_python","arguments":null}</tool_call>"#,
            "Mention <tool_call> in prose.",
        ] {
            assert!(pending_calls(ignored, 1)?.is_empty());
        }
        Ok(())
    }
    #[test]
    fn exhausted_budget_skips_tool_dispatch() -> Result<()> {
        let text =
            r#"<tool_call>{"name":"run_python","arguments":{"code":"print(4)"}}</tool_call>"#;
        assert!(pending_calls(text, 0)?.is_empty());
        assert_eq!(pending_calls(text, 1)?.len(), 1);
        Ok(())
    }
    #[test]
    fn sandbox_resource_limits() -> Result<()> {
        let probe = r#"import os, resource, errno
v=os.statvfs('/tmp')
capacity=v.f_blocks*v.f_frsize
print('tmpfs bytes',capacity)
assert 0 < capacity <= 64<<20
for name, cap in [('AS',512<<20), ('FSIZE',16<<20), ('CPU',6), ('NPROC',1)]:
    limits=resource.getrlimit(getattr(resource,'RLIMIT_'+name))
    print(name,limits)
    assert limits==(cap,cap)
try:
    bytearray(1<<30)
except MemoryError:
    print('MemoryError')
else:
    raise RuntimeError('allocation exceeded limit')
try:
    with open('/tmp/large','wb') as f: f.truncate((64<<20)+1)
except OSError as e:
    assert e.errno==errno.EFBIG
    print('EFBIG')
else:
    raise RuntimeError('file size exceeded limit')
try:
    for i in range(5):
        with open('/tmp/part'+str(i),'wb') as f:
            for _ in range(13): f.write(bytes(1<<20))
except OSError as e:
    assert e.errno==errno.ENOSPC
    print('ENOSPC')
else:
    raise RuntimeError('tmpfs capacity exceeded')
"#;
        let output = python(probe)?;
        println!("{output}");
        assert!(output.contains("MemoryError\nEFBIG"));
        Ok(())
    }
    #[test]
    fn sandbox() -> Result<()> {
        assert_eq!(python("print(2+2)")?, "4\n");
        let f = format!("/tmp/anamnesis-sandbox-{}", std::process::id());
        assert!(!Path::new(&f).exists());
        python(&format!("open('{f}','w').write('private')"))?;
        assert!(!Path::new(&f).exists());
        assert!(python("open('/home/host-write','w')").is_err());
        assert!(python("import socket; socket.create_connection(('1.1.1.1',80),1)").is_err());
        assert!(python("print('x'*9000)").is_err());
        let timeout = run(
            Path::new("/usr/bin/bwrap"),
            "while True: pass",
            Duration::from_millis(150),
            6,
        );
        assert!(timeout
            .err()
            .is_some_and(|e| e.to_string().contains("timeout")));
        assert!(run(
            Path::new("/nonexistent/bwrap"),
            "print(4)",
            Duration::from_secs(1),
            6,
        )
        .is_err());
        // Verify RLIMIT_CPU kills a busy loop cleanly before the wall-clock timeout.
        let cpu_limit = run(
            Path::new("/usr/bin/bwrap"),
            "while True: pass",
            Duration::from_secs(5),
            1,
        );
        let cpu_err = cpu_limit.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(
            cpu_err.contains("sandbox failed") && !cpu_err.contains("timeout"),
            "expected RLIMIT_CPU kill, got: {cpu_err}"
        );
        Ok(())
    }
}
