use super::{
    control::{method, obj},
    json::{parse_json, JsonValue as J, MAX_JSON_BYTES},
    ui, Result,
};
use std::{
    env,
    io::{Read, Write},
    net::{Ipv6Addr, TcpStream, ToSocketAddrs},
    time::{Duration, Instant},
};

fn authority(url: &str) -> Result<String> {
    let s = url
        .strip_prefix("http://")
        .ok_or("expected http://host[:port]")?;
    let (host, port) = if s.starts_with('[') {
        let (ip, rest) = s.split_once(']').ok_or("invalid IPv6 host")?;
        ip[1..].parse::<Ipv6Addr>()?;
        (
            &s[..ip.len() + 1],
            if rest.is_empty() {
                None
            } else {
                Some(rest.strip_prefix(':').ok_or("invalid authority")?)
            },
        )
    } else {
        let (host, port) = s.split_once(':').map_or((s, None), |(h, p)| (h, Some(p)));
        if host.is_empty()
            || !host.split('.').all(|label| {
                !label.is_empty()
                    && !label.starts_with('-')
                    && !label.ends_with('-')
                    && label
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
        {
            return Err("invalid URL host".into());
        }
        (host, port)
    };
    let port = port.unwrap_or("80");
    if !port.bytes().all(|b| b.is_ascii_digit()) || port.parse::<u16>()? == 0 {
        return Err("invalid URL port".into());
    }
    Ok(format!("{host}:{port}"))
}
pub fn payload(cmd: &str, args: &[String]) -> Result<J> {
    let val = |k, v: &str| obj([(k, J::str(v))]);
    Ok(match (cmd, args) {
        ("packs" | "status" | "models" | "unmount", []) => obj([]),
        ("find" | "system", [_, ..]) => val(
            if cmd == "system" { "prompt" } else { "query" },
            &args.join(" "),
        ),
        ("mount", [_, ..]) => val("target", &args.join(" ")),
        ("model" | "index" | "ingest", [v]) => val(
            match cmd {
                "model" => "model",
                "index" => "dir",
                _ => "path",
            },
            v,
        ),
        ("python", [state]) | ("tap", [state]) | ("tap", [state, _]) => {
            let on = match state.as_str() {
                "on" => true,
                "off" => false,
                _ => return Err("expected on or off".into()),
            };
            if let Some(s) = args.get(1) {
                if !on {
                    return Err("usage: ctl tap on|off [socket] (off takes no socket)".into());
                }
                obj([("enabled", J::Bool(on)), ("socket", J::str(s))])
            } else {
                obj([("enabled", J::Bool(on))])
            }
        }
        _ => return Err(format!("invalid command or arguments: {cmd} (see --help)").into()),
    })
}
fn gate_payload(mut args: impl Iterator<Item = String>) -> Result<J> {
    let mut model: Option<String> = None;
    let mut recall: Option<String> = None;
    let mut allow: Vec<String> = Vec::new();
    let mut deny: Vec<String> = Vec::new();
    let mut mounts: Vec<String> = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--model" => {
                if model.replace(value()?).is_some() {
                    return Err("duplicate --model".into());
                }
            }
            "--recall" => {
                if recall.replace(value()?).is_some() {
                    return Err("duplicate --recall".into());
                }
            }
            "--allow" => allow.push(value()?),
            "--deny" => deny.push(value()?),
            "--mount" => mounts.push(value()?),
            _ => {
                return Err(format!(
                    "unknown ctl gate option {arg} (expected --model, --recall, --allow, --deny, or --mount)"
                )
                .into())
            }
        }
    }
    let mut fields = Vec::new();
    if let Some(m) = model {
        fields.push(("model".into(), J::str(m)));
    }
    if let Some(r) = recall {
        fields.push(("recall".into(), J::str(r)));
    }
    if !allow.is_empty() {
        fields.push((
            "allow".into(),
            J::arr(allow.into_iter().map(J::str).collect()),
        ));
    }
    if !deny.is_empty() {
        fields.push((
            "deny".into(),
            J::arr(deny.into_iter().map(J::str).collect()),
        ));
    }
    if !mounts.is_empty() {
        fields.push((
            "mounts".into(),
            J::arr(mounts.into_iter().map(J::str).collect()),
        ));
    }
    Ok(J::obj(fields))
}
fn ingest_payload(cmd: &str, mut args: impl Iterator<Item = String>) -> Result<J> {
    let mut path: Option<String> = None;
    let mut bank: Option<String> = None;
    let mut temp = false;
    let mut after_sep = false;
    while let Some(arg) = args.next() {
        if !after_sep {
            match arg.as_str() {
                "--" => {
                    after_sep = true;
                    continue;
                }
                "--temp" => {
                    temp = true;
                    continue;
                }
                "--bank" => {
                    let v = args.next().ok_or("missing value for --bank")?;
                    if bank.replace(v).is_some() {
                        return Err("duplicate --bank".into());
                    }
                    continue;
                }
                _ if arg.starts_with("--") => {
                    return Err(format!(
                        "unexpected option {arg} for ctl {cmd} (expected --bank <name>, --temp, or --)"
                    )
                    .into());
                }
                _ => {}
            }
        }
        if path.replace(arg).is_some() {
            return Err(format!("invalid command or arguments: {cmd} (see --help)").into());
        }
    }
    let target = path.ok_or_else(|| format!("invalid command or arguments: {cmd} (see --help)"))?;
    let key = if cmd == "index" { "dir" } else { "path" };
    let mut fields = vec![(key.into(), J::str(target))];
    if let Some(b) = bank {
        fields.push(("bank".into(), J::str(b)));
    }
    if temp {
        fields.push(("temp".into(), J::Bool(true)));
    }
    Ok(J::obj(fields))
}
pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut url = env::var("ANAMNESIS_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    let mut json = false;
    let mut no_color = false;
    let cmd = loop {
        match args.next().as_deref() {
            Some("--json") => json = true,
            Some("--no-color") => no_color = true,
            Some("--url") => url = args.next().ok_or("--url needs a value")?,
            Some("--help" | "-h") => {
                println!("{}", super::HELP);
                return Ok(());
            }
            Some(c) => break c.to_string(),
            None => return Err("ctl needs a command".into()),
        }
    };
    let (method, value) = if cmd == "gate" {
        ("POST", gate_payload(args)?)
    } else if matches!(cmd.as_str(), "ingest" | "index") {
        ("POST", ingest_payload(&cmd, args)?)
    } else {
        let mut operands = Vec::new();
        for arg in args.by_ref() {
            if arg == "--" {
                break;
            }
            if arg.starts_with("--") {
                return Err(
                    "unexpected option after ctl command (use -- before literal arguments)".into(),
                );
            }
            operands.push(arg);
        }
        operands.extend(args);
        let method = method(&cmd).ok_or("unknown ctl command")?;
        let value = payload(&cmd, &operands)?;
        (method, value)
    };
    let body = if method == "GET" {
        String::new()
    } else {
        value.to_json_string()
    };
    let host = authority(&url)?;
    let wait = Duration::from_secs(if cmd == "model" { 120 } else { 10 });
    let mut stream = None;
    let mut last = None;
    for addr in host.to_socket_addrs()? {
        match TcpStream::connect_timeout(&addr, wait) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last = Some(e),
        }
    }
    let mut s =
        stream.ok_or_else(|| last.map_or_else(|| "no host addresses".into(), |e| e.to_string()))?;
    let deadline = Instant::now() + wait;
    s.set_write_timeout(Some(wait))?;
    write!(s,"{method} /v1/anamnesis/{cmd} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len())?;
    let mut bytes = Vec::new();
    let mut buf = [0; 8192];
    loop {
        let left = deadline
            .checked_duration_since(Instant::now())
            .ok_or("HTTP response timeout")?;
        s.set_read_timeout(Some(left))?;
        let n = s.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if bytes.len() + n > MAX_JSON_BYTES + 16388 {
            return Err("HTTP response too large".into());
        }
        bytes.extend_from_slice(&buf[..n]);
    }
    let reply = std::str::from_utf8(&bytes)?;
    let (headers, data) = reply.split_once("\r\n\r\n").ok_or("missing HTTP headers")?;
    if headers.len() > 16384 || data.len() > MAX_JSON_BYTES {
        return Err("HTTP response too large".into());
    }
    let mut lines = headers.split("\r\n");
    let mut status = lines.next().ok_or("missing status")?.split(' ');
    if status.next() != Some("HTTP/1.1") {
        return Err("invalid HTTP version".into());
    }
    let code = status.next().ok_or("missing status code")?.parse::<u16>()?;
    let mut length = None;
    for line in lines {
        let (k, v) = line.split_once(':').ok_or("invalid HTTP header")?;
        if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err("unsupported HTTP encoding".into());
        }
        if k.eq_ignore_ascii_case("content-length")
            && length.replace(v.trim().parse::<usize>()?).is_some()
        {
            return Err("duplicate HTTP length".into());
        }
    }
    if length.is_some_and(|n| n != data.len()) {
        return Err("HTTP length mismatch".into());
    }
    let v = parse_json(data)?;
    if !(200..300).contains(&code) {
        return Err(format!(
            "HTTP {code}: {}",
            v.get("error")
                .and_then(|e| e.get("message"))
                .and_then(J::as_str)
                .unwrap_or("server error")
        )
        .into());
    }
    if json {
        println!("{data}");
    } else {
        ui::display(&cmd, &v, ui::color(no_color));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctl_payload_and_gate_args() -> Result<()> {
        assert_eq!(
            payload("mount", &["my".into(), "doc.txt".into()])?.get("target").and_then(J::as_str),
            Some("my doc.txt")
        );
        assert!(payload("tap", &["off".into(), "/tmp/t.sock".into()]).is_err());
        assert_eq!(
            payload("tap", &["on".into(), "/tmp/t.sock".into()])?.get("socket").and_then(J::as_str),
            Some("/tmp/t.sock")
        );
        let g = gate_payload(
            [
                "--model",
                "m@alpha",
                "--recall",
                "manual",
                "--allow",
                "alpha/",
                "--deny",
                "secret.txt",
                "--mount",
                "alpha:a.txt:sharp",
            ]
            .into_iter()
            .map(String::from),
        )?;
        assert_eq!(g.get("model").and_then(J::as_str), Some("m@alpha"));
        assert_eq!(g.get("recall").and_then(J::as_str), Some("manual"));
        assert_eq!(g.get("allow").and_then(J::as_array).map(|a| a.len()), Some(1));
        assert_eq!(g.get("deny").and_then(J::as_array).map(|a| a.len()), Some(1));
        assert_eq!(g.get("mounts").and_then(J::as_array).map(|a| a.len()), Some(1));
        assert!(gate_payload(["--bogus".into()].into_iter()).is_err());
        Ok(())
    }
}
