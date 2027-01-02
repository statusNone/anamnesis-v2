use super::{
    backend_lib,
    catalog::GateReport,
    config::Config,
    control::{self, obj},
};
use super::{
    engine::{Engine, Messages},
    json::{parse_json, JsonValue as J},
    loom, scratch, Result,
};
use std::{
    io::{ErrorKind, Read, Write},
    net::{TcpListener, TcpStream},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
static STOP: AtomicBool = AtomicBool::new(false);
pub(super) fn is_stopping() -> bool {
    STOP.load(Ordering::Relaxed)
}
extern "C" fn stop(_: i32) {
    STOP.store(true, Ordering::Relaxed);
}
unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}
#[derive(Default)]
struct ControlHeaders {
    browser: bool,
    local_host: bool,
    json: Option<bool>,
}

fn loopback_host(authority: &str) -> bool {
    // Only syntactic IP literals and localhost are trusted. Never resolve Host.
    if let Ok(addr) = authority.parse::<std::net::SocketAddr>() {
        return addr.ip().is_loopback();
    }
    if let Ok(addr) = authority.parse::<std::net::Ipv4Addr>() {
        return addr.is_loopback();
    }
    if let Some(ip) = authority
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
    {
        return ip
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    let (host, port) = authority
        .split_once(':')
        .map_or((authority, None), |(h, p)| (h, Some(p)));
    host.eq_ignore_ascii_case("localhost")
        && port.is_none_or(|p| p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok())
}
fn json_media_type(value: &str) -> bool {
    let mut parts = value.split(';');
    parts
        .next()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"))
        && parts.all(|p| {
            p.trim().split_once('=').is_some_and(|(name, v)| {
                let v = v.trim();
                http_token(name.trim())
                    && http_token(
                        v.strip_prefix('"')
                            .and_then(|v| v.strip_suffix('"'))
                            .unwrap_or(v),
                    )
            })
        })
}
struct Request {
    control_headers: ControlHeaders,
    method: String,
    path: String,
    body: Vec<u8>,
}
fn http_token(token: &str) -> bool {
    !token.is_empty()
        && token
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == 96 || b"!#$%&'*+-.^_|~".contains(&c))
}
#[cfg(test)]
fn read_request(s: &mut TcpStream) -> std::result::Result<Request, u16> {
    use super::json::MAX_JSON_BYTES;
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut data = Vec::new();
    let mut buf = [0; 8192];
    let mut read = |dest: &mut Vec<u8>| {
        if STOP.load(Ordering::Relaxed) {
            return Err(400u16);
        }
        let left = deadline
            .checked_duration_since(Instant::now())
            .ok_or(400u16)?;
        s.set_read_timeout(Some(left)).map_err(|_| 400u16)?;
        let n = s.read(&mut buf).map_err(|_| 400u16)?;
        if n == 0 {
            return Err(400u16);
        }
        dest.extend_from_slice(&buf[..n]);
        Ok(())
    };
    let mut search = 0;
    let end = loop {
        if let Some(i) = data[search..].windows(4).position(|w| w == b"\r\n\r\n") {
            break search + i;
        }
        if data.len() > 16384 {
            return Err(400);
        }
        search = data.len().saturating_sub(3);
        read(&mut data)?;
    };
    if end > 16384 {
        return Err(400);
    }
    let header = std::str::from_utf8(&data[..end]).map_err(|_| 400u16)?;
    let mut lines = header.split("\r\n");
    let mut request = lines.next().ok_or(400u16)?.split(' ');
    let method = request.next().ok_or(400u16)?.to_string();
    let path = request.next().ok_or(400u16)?.to_string();
    if !http_token(&method)
        || !path.starts_with('/')
        || !path.bytes().all(|c| c.is_ascii_graphic() && c != b'#')
        || request.next() != Some("HTTP/1.1")
        || request.next().is_some()
    {
        return Err(400);
    }
    let mut length = None;
    let mut host = false;
    let mut control_headers = ControlHeaders::default();
    for line in lines {
        let (k, v) = line.split_once(':').ok_or(400u16)?;
        if !http_token(k) || v.bytes().any(|c| (c < 32 && c != 9) || c == 127) {
            return Err(400);
        }
        let v = v.trim_matches([' ', '\t']);
        if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err(501);
        }
        if k.eq_ignore_ascii_case("host") {
            if host || v.is_empty() || !v.bytes().all(|c| c.is_ascii_graphic()) {
                return Err(400);
            }
            host = true;
            control_headers.local_host = loopback_host(v);
        }
        if k.eq_ignore_ascii_case("origin")
            || (k.eq_ignore_ascii_case("sec-fetch-site") && v != "none")
        {
            control_headers.browser = true;
        }
        if k.eq_ignore_ascii_case("content-type") {
            control_headers.json = Some(control_headers.json.is_none() && json_media_type(v));
        }
        if k.eq_ignore_ascii_case("content-length") {
            if length.is_some() || v.is_empty() || !v.bytes().all(|c| c.is_ascii_digit()) {
                return Err(400);
            }
            let n = v.parse::<usize>().map_err(|_| 413u16)?;
            if n > MAX_JSON_BYTES {
                return Err(413);
            }
            length = Some(n);
        }
    }
    if !host || (method == "POST" && length.is_none()) {
        return Err(400);
    }
    let len = length.unwrap_or(0);
    let mut body = data.split_off(end + 4);
    while body.len() < len {
        read(&mut body)?;
    }
    body.truncate(len);
    Ok(Request {
        control_headers,
        method,
        path,
        body,
    })
}
fn response(s: &mut TcpStream, code: u16, value: J) -> Result<()> {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        415 => "Unsupported Media Type",
        413 => "Payload Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let body = value.to_json_string();
    write!(s,"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len())?;
    Ok(())
}
fn error(s: &mut TcpStream, code: u16, message: &str) -> Result<()> {
    response(
        s,
        code,
        obj([("error", obj([("message", J::str(message))]))]),
    )
}
struct Chat {
    model: Option<String>,
    messages: Messages,
    budget: u32,
    stream: bool,
    tools: Option<J>,
    has_anamnesis: bool,
    gate_patch: Option<loom::GatePatch>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    stop: Vec<String>,
}
fn chat(body: &[u8], max: u32, base_model: &str, loom_enabled: bool) -> std::result::Result<Chat, (u16, String)> {
    let req = parse_json(std::str::from_utf8(body).map_err(|e| (400u16, e.to_string()))?)
        .map_err(|e| (400u16, e))?;
    let model = match req.get("model") {
        None | Some(J::Null) => None,
        Some(v) => Some(
            v.as_str()
                .filter(|s| !s.trim().is_empty() && !s.contains('\0'))
                .ok_or_else(|| (400u16, "model must be a non-empty string".into()))?
                .to_owned(),
        ),
    };
    let has_anamnesis = req.get("anamnesis").is_some_and(|v| !matches!(v, J::Null));
    let has_gate_alias = model
        .as_deref()
        .and_then(|m| loom::split_model_gate(m, base_model))
        .is_some();
    if !loom_enabled && (has_anamnesis || has_gate_alias) {
        return Err((403, loom::LOOM_DISABLED_MSG.into()));
    }
    let gate_patch = match req.get("anamnesis") {
        None | Some(J::Null) => None,
        Some(v) => Some(loom::parse_gate_patch(v, true).map_err(|e| (400u16, e.to_string()))?),
    };
    let mut messages = Vec::new();
    for m in req
        .get("messages")
        .and_then(J::as_array)
        .ok_or_else(|| (400u16, "messages array required".into()))?
    {
        let raw_role = m
            .get("role")
            .and_then(J::as_str)
            .ok_or_else(|| (400u16, "role required".into()))?;
        let role = match raw_role {
            "developer" => "system",
            "system" | "assistant" | "user" | "tool" => raw_role,
            _ => return Err((400, "unsupported role".into())),
        };
        let mut text = match m.get("content") {
            Some(J::Str(s)) => s.clone(),
            Some(J::Array(parts)) => {
                let mut acc = String::new();
                for part in parts {
                    let ty = part.get("type").and_then(J::as_str).unwrap_or("");
                    if ty != "text" {
                        return Err((400, "only text content parts are supported".into()));
                    }
                    let t = part
                        .get("text")
                        .and_then(J::as_str)
                        .ok_or_else(|| (400u16, "text content part requires string text".into()))?;
                    acc.push_str(t);
                }
                acc
            }
            Some(J::Null) | None if role == "assistant" => String::new(),
            _ => return Err((400, "string or text-array content required".into())),
        };
        if let Some(calls) = m
            .get("tool_calls")
            .filter(|value| !matches!(value, J::Null))
        {
            for call in calls
                .as_array()
                .ok_or_else(|| (400u16, "tool_calls must be array".into()))?
            {
                let f = call
                    .get("function")
                    .ok_or_else(|| (400u16, "missing function".into()))?;
                let args = parse_json(
                    f.get("arguments")
                        .and_then(J::as_str)
                        .ok_or_else(|| (400u16, "missing arguments".into()))?,
                )
                .map_err(|e| (400u16, e))?;
                let call = obj([
                    (
                        "name",
                        J::str(
                            f.get("name")
                                .and_then(J::as_str)
                                .ok_or_else(|| (400u16, "missing tool name".into()))?,
                        ),
                    ),
                    ("arguments", args),
                ]);
                text.push_str(&format!("<tool_call>{}</tool_call>", call.to_json_string()));
            }
        }
        if text.contains('\0') {
            return Err((400, "NUL in message".into()));
        }
        messages.push((role.into(), text));
    }
    if !messages.iter().any(|(r, _)| r == "user") {
        return Err((400, "a user message is required".into()));
    }
    let stream = req
        .get("stream")
        .filter(|value| !matches!(value, J::Null))
        .map(|s| s.as_bool().ok_or((400u16, "stream must be boolean".into())))
        .transpose()?
        .unwrap_or(false);
    let temperature = if let Some(t) = req.get("temperature").filter(|v| !matches!(v, J::Null)) {
        let f = t
            .as_f64()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .ok_or((400u16, "temperature must be a finite number >= 0.0".into()))?;
        let tf = f as f32;
        if !tf.is_finite() || tf < 0.0 {
            return Err((400u16, "temperature out of range".into()));
        }
        Some(tf)
    } else {
        None
    };
    let top_p = if let Some(p) = req.get("top_p").filter(|v| !matches!(v, J::Null)) {
        let f = p
            .as_f64()
            .filter(|x| x.is_finite() && *x > 0.0 && *x <= 1.0)
            .ok_or((400u16, "top_p must be in (0.0, 1.0]".into()))?;
        let pf = f as f32;
        if !pf.is_finite() || !(pf > 0.0 && pf <= 1.0) {
            return Err((400u16, "top_p out of range".into()));
        }
        Some(pf)
    } else {
        None
    };
    let stop = if let Some(stop_v) = req.get("stop").filter(|v| !matches!(v, J::Null)) {
        match stop_v {
            J::Str(s) if !s.is_empty() && !s.contains('\0') => vec![s.clone()],
            J::Array(arr)
                if arr.len() <= 16
                    && arr
                        .iter()
                        .all(|item| item.as_str().is_some_and(|s| !s.is_empty() && !s.contains('\0'))) =>
            {
                arr.iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            }
            _ => {
                return Err((
                    400u16,
                    "stop must be a non-empty string or array of up to 16 non-empty strings".into(),
                ))
            }
        }
    } else {
        Vec::new()
    };
    let budget_field = if req.get("max_completion_tokens").is_some_and(|v| !matches!(v, J::Null)) {
        req.get("max_completion_tokens")
    } else {
        req.get("max_tokens")
    };
    let budget = budget_field
        .filter(|value| !matches!(value, J::Null))
        .map(|n| {
            n.as_u64()
                .filter(|n| *n > 0)
                .ok_or((400u16, "positive max_tokens required".into()))
        })
        .transpose()?
        .unwrap_or(max.into())
        .min(max.into()) as u32;
    let tools = req
        .get("tools")
        .filter(|value| !matches!(value, J::Null))
        .cloned();
    if tools.as_ref().is_some_and(|v| v.as_array().is_none()) {
        return Err((400, "tools must be an array".into()));
    }
    Ok(Chat {
        model,
        messages,
        budget,
        stream,
        tools: tools.filter(|v| v.as_array().is_some_and(|a| !a.is_empty())),
        has_anamnesis,
        gate_patch,
        temperature,
        top_p,
        stop,
    })
}
fn native_calls(answer: &str, tools: &J) -> (String, Vec<(String, J)>) {
    let text = scratch::strip_think(answer);
    if text.contains("<tool_call>") {
        if let Ok(calls) = scratch::calls(&text) {
            return calls;
        }
    }
    // Qwen can emit a complete function object followed by the closing tag
    // when the request primes the opening tag. Only accept advertised names.
    if let Some((name, args)) = scratch::omitted_opening_call(&text) {
        let declared = tools.as_array().into_iter().flatten().any(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(J::as_str)
                == Some(name.as_str())
        });
        if declared {
            return (String::new(), vec![(name, args)]);
        }
    }
    (text, Vec::new())
}
const REMOTE_ERROR: &str =
    "control endpoints disabled on non-loopback bind; pass --allow-remote-control to opt in";
fn control_gate(
    bind: std::net::SocketAddr,
    allow_remote: bool,
    cmd: &str,
    verb: &str,
    headers: &ControlHeaders,
    has_body: bool,
) -> std::result::Result<(), (u16, &'static str)> {
    if !bind.ip().is_loopback() && !allow_remote {
        return Err((403, REMOTE_ERROR));
    }
    if headers.browser {
        return Err((403, "browser requests to control endpoints are forbidden"));
    }
    if !allow_remote && !headers.local_host {
        return Err((403, "loopback Host required for control endpoints"));
    }
    let expected = if cmd == "gate" {
        Some("POST")
    } else {
        control::method(cmd)
    };
    match expected {
        None => Err((404, "unknown control endpoint")),
        Some(m) if m != verb => Err((405, "method not allowed")),
        Some("POST") if has_body && headers.json != Some(true) => {
            Err((415, "application/json required for control requests"))
        }
        _ => Ok(()),
    }
}
fn loom_trace_json(
    gate: &loom::MemoryGate,
    report: &GateReport,
    mounted_pages: &[String],
    saved: u32,
) -> J {
    obj([
        ("recall", J::str(report.recall.as_str())),
        (
            "gate",
            obj([
                ("allow", gate.allow_json()),
                ("deny", gate.deny_json()),
                (
                    "available_pages",
                    J::arr(report.available_pages.iter().map(J::str).collect()),
                ),
                ("available_count", J::uint(report.available_count as u64)),
                ("blocked_count", J::uint(report.blocked_count as u64)),
            ]),
        ),
        (
            "mounted_pages",
            J::arr(mounted_pages.iter().map(J::str).collect()),
        ),
        ("band2_tokens_saved", J::uint(u64::from(saved))),
    ])
}
fn loom_request_guard(
    bind: std::net::SocketAddr,
    allow_remote: bool,
    headers: &ControlHeaders,
    has_body: bool,
) -> std::result::Result<(), (u16, &'static str)> {
    if headers.browser {
        return Err((403, "browser requests to Loom endpoints are forbidden"));
    }
    if !allow_remote && bind.ip().is_loopback() && !headers.local_host {
        return Err((403, "loopback Host required for Loom endpoints"));
    }
    if has_body && headers.json != Some(true) {
        return Err((415, "application/json required for Loom requests"));
    }
    Ok(())
}
fn handle_gate_preview(
    e: &Engine,
    config: &Config,
    req: &Request,
    s: &mut TcpStream,
) -> Result<()> {
    if !e.opts.loom {
        return response(s, 403, loom::loom_disabled_json());
    }
    if !req.body.is_empty() && req.control_headers.json != Some(true) {
        return error(s, 415, "application/json required for control requests");
    }
    let result = (|| -> Result<J> {
        let body = if req.body.is_empty() {
            obj([])
        } else {
            parse_json(std::str::from_utf8(&req.body)?)?
        };
        let (model, patch) = loom::parse_gate_preview_request(&body)?;
        let alias = model
            .as_deref()
            .and_then(|m| loom::split_model_gate(m, &e.opts.model))
            .map(|g| loom::resolve_alias_gate(g, config))
            .transpose()?;
        let gate = loom::MemoryGate::compose(alias, patch)?;
        let report = e.lib.preview_gate(e.kv.backend_caps(), &gate);
        Ok(obj([
            ("recall", J::str(report.recall.as_str())),
            (
                "available_pages",
                J::arr(report.available_pages.iter().map(J::str).collect()),
            ),
            ("available_count", J::uint(report.available_count as u64)),
            ("blocked_count", J::uint(report.blocked_count as u64)),
            (
                "unmatched_deny",
                J::arr(report.unmatched_deny.iter().map(J::str).collect()),
            ),
            (
                "valid_mounts",
                J::arr(report.valid_mounts.iter().map(J::str).collect()),
            ),
            (
                "blocked_mounts",
                J::arr(
                    report
                        .blocked_mounts
                        .iter()
                        .map(|(page, reason)| {
                            obj([("page", J::str(page)), ("reason", J::str(reason))])
                        })
                        .collect(),
                ),
            ),
        ]))
    })();
    match result {
        Ok(v) => response(s, 200, v),
        Err(err) => error(s, 400, &err.to_string()),
    }
}
fn handle_completions(
    e: &mut Engine,
    config: &Config,
    bind: std::net::SocketAddr,
    req: &Request,
    s: &mut TcpStream,
    id: u64,
) -> Result<()> {
    if !e.opts.loom {
        return response(s, 403, loom::loom_disabled_json());
    }
    if let Err((code, msg)) =
        loom_request_guard(bind, e.opts.allow_remote, &req.control_headers, !req.body.is_empty())
    {
        return error(s, code, msg);
    }
    let parsed = (|| -> Result<(loom::CompletionRequest, loom::MemoryGate, String)> {
        let body = parse_json(std::str::from_utf8(&req.body)?)?;
        let mut c = loom::parse_completion_request(&body, e.opts.max_tokens)?;
        // Enforce one consistent server `--max-tokens` cap policy across both endpoints (M17).
        if c.max_tokens > e.opts.max_tokens {
            c.max_tokens = e.opts.max_tokens;
        }
        if e.backend_lib_display().is_some() && c.temperature > 1e-6 {
            return Err(
                "callback backends currently support greedy sampling only (pass temperature: 0)"
                    .into(),
            );
        }
        let alias_name = c
            .model
            .as_deref()
            .and_then(|m| loom::split_model_gate(m, &e.opts.model));
        let alias = alias_name
            .map(|g| loom::resolve_alias_gate(g, config))
            .transpose()?;
        let gate = loom::MemoryGate::compose(alias, c.gate_patch.clone())?;
        // Validate mounts, gate rules, and backend capabilities BEFORE writing SSE 200 headers.
        e.lib.validate_gate(e.kv.backend_caps(), &gate)?;
        let model_id = c
            .model
            .clone()
            .unwrap_or_else(|| e.opts.model.clone());
        Ok((c, gate, model_id))
    })();
    let (c, gate, model_id) = match parsed {
        Ok(v) => v,
        Err(err) => return error(s, 400, &err.to_string()),
    };
    let created = J::uint(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs());
    let completion_id = J::str(format!("cmpl-{}-{id}", std::process::id()));
    let model = J::str(&model_id);
    if c.stream {
        write!(
            s,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )?;
        s.flush()?;
    }
    let emit_err = std::cell::RefCell::new(None::<String>);
    let res = e.complete_raw(&c, &gate, |choice_idx, text_piece, step_lps, finish| {
        if STOP.load(Ordering::Relaxed) {
            return Err("server stopping".into());
        }
        if !c.stream {
            return Ok(());
        }
        // Defer final chunk with finish_reason so trace metadata can be attached once.
        if finish.is_some() {
            return Ok(());
        }
        let lp_json = match c.logprobs {
            Some(top_k) if !step_lps.is_empty() => loom::ChoiceLogprobs {
                steps: step_lps.to_vec(),
                top_k,
            }
            .to_json(),
            _ => J::Null,
        };
        let value = obj([
            ("id", completion_id.clone()),
            ("object", J::str("text_completion")),
            ("created", created.clone()),
            ("model", model.clone()),
            (
                "choices",
                J::arr(vec![obj([
                    ("index", J::uint(choice_idx as u64)),
                    ("text", J::str(text_piece)),
                    ("logprobs", lp_json),
                    ("finish_reason", J::Null),
                ])]),
            ),
        ]);
        if let Err(err) = write!(s, "data: {}\n\n", value.to_json_string()).and_then(|()| s.flush())
        {
            *emit_err.borrow_mut() = Some(err.to_string());
            return Err(err.into());
        }
        Ok(())
    });
    let out = match res {
        Ok(o) => o,
        Err(err) if !c.stream => return error(s, 400, &err.to_string()),
        Err(err) => {
            if emit_err.borrow().is_none() {
                writeln!(
                    s,
                    "data: {}\n\ndata: [DONE]\n",
                    obj([("error", obj([("message", J::str(err.to_string()))]))]).to_json_string()
                )?;
            }
            return Ok(());
        }
    };
    if c.stream {
        let final_choices: Vec<J> = out
            .choices
            .iter()
            .map(|ch| {
                obj([
                    ("index", J::uint(ch.index as u64)),
                    ("text", J::str("")),
                    ("logprobs", J::Null),
                    ("finish_reason", J::str(ch.finish)),
                ])
            })
            .collect();
        let mut payload = vec![
            ("id".into(), completion_id),
            ("object".into(), J::str("text_completion")),
            ("created".into(), created),
            ("model".into(), model),
            ("choices".into(), J::arr(final_choices)),
        ];
        if gate.trace || out.paging.is_some() {
            let mut t = if gate.trace {
                loom_trace_json(&gate, &out.report, &out.mount.pages, out.mount.saved)
            } else {
                obj([])
            };
            if let (Some(p), J::Object(ref mut fields)) = (&out.paging, &mut t) {
                fields.push(("pagination".into(), p.to_json()));
            }
            payload.push(("anamnesis".into(), t));
        }
        write!(s, "data: {}\n\ndata: [DONE]\n\n", J::obj(payload).to_json_string())?;
        s.flush()?;
        return Ok(());
    }
    let choices: Vec<J> = out
        .choices
        .iter()
        .map(|ch| {
            obj([
                ("index", J::uint(ch.index as u64)),
                ("text", J::str(&ch.text)),
                (
                    "logprobs",
                    ch.logprobs
                        .as_ref()
                        .map(loom::ChoiceLogprobs::to_json)
                        .unwrap_or(J::Null),
                ),
                ("finish_reason", J::str(ch.finish)),
            ])
        })
        .collect();
    let usage = obj([
        ("prompt_tokens", J::uint(out.prompt_tokens)),
        ("completion_tokens", J::uint(out.completion_tokens)),
        (
            "total_tokens",
            J::uint(out.prompt_tokens + out.completion_tokens),
        ),
    ]);
    let mut fields = vec![
        ("id".into(), completion_id),
        ("object".into(), J::str("text_completion")),
        ("created".into(), created),
        ("model".into(), model),
        ("choices".into(), J::arr(choices)),
        ("usage".into(), usage),
    ];
    if gate.trace || out.paging.is_some() {
        let mut t = if gate.trace {
            loom_trace_json(&gate, &out.report, &out.mount.pages, out.mount.saved)
        } else {
            obj([])
        };
        if let (Some(p), J::Object(ref mut fields)) = (&out.paging, &mut t) {
            fields.push(("pagination".into(), p.to_json()));
        }
        fields.push(("anamnesis".into(), t));
    }
    response(s, 200, J::obj(fields))
}
fn dispatch_request(
    e: &mut Engine,
    config: &Config,
    bind: std::net::SocketAddr,
    s: &mut TcpStream,
    req: Request,
    id: u64,
) -> Result<()> {
    if let Some(cmd) = req.path.strip_prefix("/v1/anamnesis/") {
        if let Err((code, msg)) = control_gate(
            bind,
            e.opts.allow_remote,
            cmd,
            &req.method,
            &req.control_headers,
            !req.body.is_empty(),
        ) {
            return error(s, code, msg);
        }
        if cmd == "gate" {
            return handle_gate_preview(e, config, &req, s);
        }
        let result = (|| -> Result<J> {
            let data = if req.body.is_empty() && (req.method == "GET" || cmd == "unmount") {
                obj([])
            } else {
                parse_json(std::str::from_utf8(&req.body)?)?
            };
            control::execute(e, config, cmd, &data)
        })();
        return match result {
            Ok(v) => response(s, 200, v),
            Err(err) => error(s, 400, &err.to_string()),
        };
    }
    let model = J::str(&e.opts.model);
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            return response(
                s,
                200,
                obj([
                    ("status", J::str("ok")),
                    ("model", model),
                    ("backend", J::str(e.kv.backend_name())),
                    (
                        "backend_caps",
                        J::arr(
                            backend_lib::caps_labels(e.kv.backend_caps())
                                .into_iter()
                                .map(J::str)
                                .collect(),
                        ),
                    ),
                    (
                        "backend_lib",
                        e.backend_lib_display().map(J::str).unwrap_or(J::Null),
                    ),
                    ("indexed_docs", J::uint(e.lib.count() as u64)),
                    ("band1_enabled", J::Bool(true)),
                    ("direct_paging_enabled", J::Bool(e.opts.direct_paging)),
                    ("tap_enabled", J::Bool(e.tap.is_some())),
                    ("python_enabled", J::Bool(e.opts.python)),
                    ("loom_enabled", J::Bool(e.opts.loom)),
                ]),
            )
        }
        ("GET", "/v1/models") => {
            return response(s, 200, loom::model_list_json(&e.opts.model, config, e.opts.loom))
        }
        ("POST", "/v1/completions") => return handle_completions(e, config, bind, &req, s, id),
        ("POST", "/v1/chat/completions") => {}
        (_, "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/completions") => {
            return error(s, 405, "method not allowed")
        }
        _ => return error(s, 404, "unknown path"),
    }
    // M7: Enforce loopback Host, browser Origin, and application/json on ALL POST routes
    // of a loopback listener — including plain /v1/chat/completions without `"anamnesis":{}`.
    if !e.opts.allow_remote && bind.ip().is_loopback() {
        if let Err((code, msg)) =
            loom_request_guard(bind, e.opts.allow_remote, &req.control_headers, !req.body.is_empty())
        {
            return error(s, code, msg);
        }
    }
    let c = match chat(&req.body, e.opts.max_tokens, &e.opts.model, e.opts.loom) {
        Ok(c) => c,
        Err((403, _)) => return response(s, 403, loom::loom_disabled_json()),
        Err((code, err)) => return error(s, code, &err),
    };
    let eff_temp = c.temperature.unwrap_or(e.opts.temp);
    if e.backend_lib_display().is_some() && eff_temp > 1e-6 {
        return error(
            s,
            400,
            "callback backends currently support greedy sampling only (pass temperature: 0)",
        );
    }
    let alias_name = if e.opts.loom {
        c.model
            .as_deref()
            .and_then(|m| loom::split_model_gate(m, &e.opts.model))
    } else {
        None
    };
    let use_loom_gate = e.opts.loom && (c.has_anamnesis || alias_name.is_some());
    if use_loom_gate {
        if let Err((code, msg)) = loom_request_guard(
            bind,
            e.opts.allow_remote,
            &req.control_headers,
            !req.body.is_empty(),
        ) {
            return error(s, code, msg);
        }
    }
    let composed_gate = if use_loom_gate {
        let alias = match alias_name
            .map(|g| loom::resolve_alias_gate(g, config))
            .transpose()
        {
            Ok(a) => a,
            Err(err) => return error(s, 400, &err.to_string()),
        };
        let gate = match loom::MemoryGate::compose(alias, c.gate_patch.clone()) {
            Ok(g) => g,
            Err(err) => return error(s, 400, &err.to_string()),
        };
        // Validate mounts, gate rules, and backend capabilities BEFORE writing SSE 200 headers.
        if let Err(err) = e.lib.validate_gate(e.kv.backend_caps(), &gate) {
            return error(s, 400, &err.to_string());
        }
        Some(gate)
    } else {
        None
    };
    let response_model = if use_loom_gate {
        c.model.as_deref().map(J::str).unwrap_or_else(|| model.clone())
    } else {
        model.clone()
    };
    let created = J::uint(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs());
    let completion_id = J::str(format!("chatcmpl-{}-{id}", std::process::id()));
    let chunk = |s: &mut TcpStream, delta: J, finish: J, trace: Option<J>| -> Result<()> {
        let mut fields = vec![
            ("id".into(), completion_id.clone()),
            ("created".into(), created.clone()),
            ("model".into(), response_model.clone()),
            ("object".into(), J::str("chat.completion.chunk")),
            (
                "choices".into(),
                J::arr(vec![obj([
                    ("index", J::uint(0)),
                    ("delta", delta),
                    ("finish_reason", finish),
                ])]),
            ),
        ];
        if let Some(t) = trace {
            fields.push(("anamnesis".into(), t));
        }
        write!(s, "data: {}\n\n", J::obj(fields).to_json_string())?;
        s.flush()?;
        Ok(())
    };
    let passthrough = c.tools.is_some();
    let buffer = passthrough || e.opts.python;
    if c.stream {
        write!(s,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        chunk(s, obj([("role", J::str("assistant"))]), J::Null, None)?;
    }
    let turn_params = super::engine::TurnParams {
        temperature: c.temperature,
        top_p: c.top_p,
        stop: &c.stop,
    };
    let a = if let Some(gate) = composed_gate.as_ref() {
        e.turn_gated_with_params(&c.messages, c.tools.as_ref(), c.budget, gate, turn_params, |piece| {
            if STOP.load(Ordering::Relaxed) {
                return Err("server stopping".into());
            }
            if c.stream && !buffer {
                chunk(s, obj([("content", J::str(piece))]), J::Null, None)?;
            }
            Ok(())
        })
        .map(|(ans, rep)| (ans, Some(rep)))
    } else {
        e.turn_with_params(&c.messages, c.tools.as_ref(), c.budget, turn_params, |piece| {
            if STOP.load(Ordering::Relaxed) {
                return Err("server stopping".into());
            }
            if c.stream && !buffer {
                chunk(s, obj([("content", J::str(piece))]), J::Null, None)?;
            }
            Ok(())
        })
        .map(|ans| (ans, None))
    };
    let (a, gate_report) = match a {
        Ok(a) => a,
        Err(err) if !c.stream => return error(s, 400, &err.to_string()),
        Err(err) => {
            writeln!(
                s,
                "data: {}\n\ndata: [DONE]\n",
                obj([("error", obj([("message", J::str(err.to_string()))]))]).to_json_string()
            )?;
            return Ok(());
        }
    };
    let (content, calls) = match c.tools.as_ref().filter(|_| passthrough) {
        Some(tools) => native_calls(&a.text, tools),
        None => (a.text, Vec::new()),
    };
    let mut message = vec![
        ("role".into(), J::str("assistant")),
        ("content".into(), J::str(&content)),
    ];
    let finish = if calls.is_empty() {
        a.finish
    } else {
        "tool_calls"
    };
    if c.stream && buffer && !content.is_empty() {
        chunk(s, obj([("content", J::str(&content))]), J::Null, None)?;
    }
    if !calls.is_empty() {
        let mut out = Vec::new();
        for (i, (name, args)) in calls.into_iter().enumerate() {
            let mut fields = vec![
                ("id".into(), J::str(format!("call-{id}-{i}"))),
                ("type".into(), J::str("function")),
                (
                    "function".into(),
                    obj([
                        ("name", J::str(name)),
                        ("arguments", J::str(args.to_json_string())),
                    ]),
                ),
            ];
            if c.stream {
                fields.push(("index".into(), J::uint(i as u64)));
            }
            out.push(J::obj(fields));
        }
        if c.stream {
            chunk(s, obj([("tool_calls", J::arr(out))]), J::Null, None)?;
        } else {
            message.push(("tool_calls".into(), J::arr(out)));
        }
    }
    if c.stream {
        let trace = match (composed_gate.as_ref(), gate_report.as_ref()) {
            (Some(gate), Some(report)) if gate.trace => {
                let mut t = loom_trace_json(gate, report, &a.mount.pages, a.mount.saved);
                if let (Some(p), J::Object(ref mut fields)) = (&a.paging, &mut t) {
                    fields.push(("pagination".into(), p.to_json()));
                }
                Some(t)
            }
            _ => a.paging.as_ref().map(|p| obj([("pagination", p.to_json())])),
        };
        chunk(s, obj([]), J::str(finish), trace)?;
        s.write_all(b"data: [DONE]\n\n")?;
        return Ok(());
    }
    let mut metric_fields = vec![
        (
            "mounted_pages".into(),
            J::arr(a.mount.pages.iter().map(J::str).collect()),
        ),
        (
            "mounted_page_ids".into(),
            J::arr(a.mount.ids.iter().map(J::str).collect()),
        ),
        ("mount_us".into(), J::uint(a.mount.us as u64)),
        ("void_score".into(), J::num(a.mount.void.into())),
        ("skipped".into(), J::Bool(a.mount.skipped)),
        ("band2_tokens_saved".into(), J::uint(a.mount.saved.into())),
        ("reused_pages".into(), J::uint(a.mount.reused as u64)),
        (
            "refreshed_pages".into(),
            J::arr(a.mount.refreshed.iter().map(J::str).collect()),
        ),
        ("tok_per_sec".into(), J::num(a.speed)),
    ];
    if let Some(p) = &a.paging {
        metric_fields.push(("pagination".into(), p.to_json()));
    }
    if let (Some(gate), Some(report)) = (composed_gate.as_ref(), gate_report.as_ref()) {
        if gate.trace {
            metric_fields.push(("recall".into(), J::str(report.recall.as_str())));
            metric_fields.push((
                "gate".into(),
                obj([
                    ("allow", gate.allow_json()),
                    ("deny", gate.deny_json()),
                    (
                        "available_pages",
                        J::arr(report.available_pages.iter().map(J::str).collect()),
                    ),
                    ("available_count", J::uint(report.available_count as u64)),
                    ("blocked_count", J::uint(report.blocked_count as u64)),
                ]),
            ));
        }
    }
    let metrics = J::obj(metric_fields);
    let usage = obj([
        ("prompt_tokens", J::uint(a.prompt)),
        ("completion_tokens", J::uint(a.tokens)),
        ("total_tokens", J::uint(a.prompt + a.tokens)),
    ]);
    response(
        s,
        200,
        obj([
            ("id", completion_id),
            ("created", created),
            ("object", J::str("chat.completion")),
            ("model", response_model),
            (
                "choices",
                J::arr(vec![obj([
                    ("index", J::uint(0)),
                    ("message", J::obj(message)),
                    ("finish_reason", J::str(finish)),
                ])]),
            ),
            ("usage", usage),
            ("anamnesis", metrics),
        ]),
    )
}
fn is_transient_accept_err(err: &std::io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(23 | 24 | 71 | 103 | 104 | 110)
    ) || matches!(
        err.kind(),
        ErrorKind::ConnectionAborted | ErrorKind::ConnectionReset | ErrorKind::TimedOut
    )
}
fn parse_buffered_request(data: &[u8]) -> std::result::Result<Option<Request>, u16> {
    let Some(end) = data.windows(4).position(|w| w == b"\r\n\r\n") else {
        return if data.len() > 16384 {
            Err(400)
        } else {
            Ok(None)
        };
    };
    if end > 16384 {
        return Err(400);
    }
    let header = std::str::from_utf8(&data[..end]).map_err(|_| 400u16)?;
    let mut lines = header.split("\r\n");
    let first = lines.next().ok_or(400u16)?;
    let mut parts = first.split(' ');
    let method = parts.next().ok_or(400u16)?;
    let path = parts.next().ok_or(400u16)?;
    let version = parts.next().ok_or(400u16)?;
    if parts.next().is_some()
        || !matches!(version, "HTTP/1.1" | "HTTP/1.0")
        || !http_token(method)
        || !path.starts_with('/')
        || path.contains('\0')
    {
        return Err(400);
    }
    let mut length = None;
    let mut content_type = None;
    let mut hosts = 0usize;
    let mut local_host = false;
    let mut browser = false;
    for line in lines {
        let (k, v) = line.split_once(':').ok_or(400u16)?;
        if !http_token(k) {
            return Err(400);
        }
        let v = v.trim();
        if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err(400);
        } else if k.eq_ignore_ascii_case("content-length") {
            if length.is_some() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err(400);
            }
            let n = v.parse::<usize>().map_err(|_| 400u16)?;
            if n > 4 << 20 {
                return Err(413);
            }
            length = Some(n);
        } else if k.eq_ignore_ascii_case("content-type") {
            if content_type.is_some() {
                return Err(400);
            }
            content_type = Some(json_media_type(v));
        } else if k.eq_ignore_ascii_case("host") {
            hosts += 1;
            local_host = loopback_host(v);
        } else if k.eq_ignore_ascii_case("origin")
            || k.eq_ignore_ascii_case("sec-fetch-site")
            || k.eq_ignore_ascii_case("sec-fetch-mode")
            || k.eq_ignore_ascii_case("sec-fetch-dest")
        {
            browser = true;
        }
    }
    let need = length.unwrap_or(0);
    let body_start = end + 4;
    if data.len() < body_start + need {
        return Ok(None);
    }
    Ok(Some(Request {
        control_headers: ControlHeaders {
            local_host: hosts == 1 && local_host,
            browser,
            json: content_type,
        },
        method: method.into(),
        path: path.into(),
        body: data[body_start..body_start + need].to_vec(),
    }))
}
pub fn serve(e: &mut Engine, config: &Config) -> Result<()> {
    const MAX_PENDING: usize = 32;
    unsafe {
        signal(2, stop);
        signal(15, stop);
    }
    let listener = TcpListener::bind(&e.opts.bind)?;
    listener.set_nonblocking(true)?;
    eprintln!("listening on {}", listener.local_addr()?);
    let bind = listener.local_addr()?;
    let mut id = 0u64;
    let mut pending: Vec<(TcpStream, Vec<u8>, Instant)> = Vec::new();
    while !STOP.load(Ordering::Relaxed) {
        // Accept any ready sockets without blocking so idle connections never stall /health (M16).
        loop {
            match listener.accept() {
                Ok((s, _)) => {
                    if pending.len() >= MAX_PENDING {
                        let mut s = s;
                        let _ = s.set_nonblocking(false);
                        let _ = error(&mut s, 503, "too many pending connections");
                        continue;
                    }
                    if s.set_nonblocking(true).is_ok() {
                        pending.push((s, Vec::new(), Instant::now() + Duration::from_secs(3)));
                    }
                }
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if is_transient_accept_err(&err) => {
                    eprintln!("warning: transient accept error: {err}");
                    thread::sleep(Duration::from_millis(50));
                    break;
                }
                Err(err) => return Err(err.into()),
            }
        }
        let now = Instant::now();
        let mut ready: Vec<(TcpStream, Request)> = Vec::new();
        let mut keep: Vec<(TcpStream, Vec<u8>, Instant)> = Vec::with_capacity(pending.len());
        let mut tmp = [0u8; 8192];
        for (mut s, mut buf, deadline) in pending.drain(..) {
            if now >= deadline {
                let _ = s.set_nonblocking(false);
                let _ = error(&mut s, 408, "request timeout");
                continue;
            }
            let mut failed = false;
            let mut eof = false;
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => {
                        if buf.is_empty() {
                            failed = true;
                        }
                        eof = true;
                        break;
                    }
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if buf.len() > (4 << 20) + 16384 {
                            let _ = s.set_nonblocking(false);
                            let _ = error(&mut s, 413, "request too large");
                            failed = true;
                            break;
                        }
                    }
                    Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                continue;
            }
            match parse_buffered_request(&buf) {
                Ok(Some(req)) => ready.push((s, req)),
                Ok(None) if eof => {}
                Ok(None) => keep.push((s, buf, deadline)),
                Err(code) => {
                    let _ = s.set_nonblocking(false);
                    let _ = error(&mut s, code, "invalid or unsupported HTTP framing");
                }
            }
        }
        pending = keep;
        for (mut s, req) in ready {
            id += 1;
            let _ = s.set_nonblocking(false);
            let _ = s.set_write_timeout(Some(Duration::from_secs(2)));
            if let Err(err) = dispatch_request(e, config, bind, &mut s, req, id) {
                eprintln!("request {id}: {err}");
            }
        }
        if pending.is_empty() {
            thread::sleep(Duration::from_millis(10));
        } else {
            thread::sleep(Duration::from_millis(2));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Shutdown;
    #[test]
    fn control_authority_and_media_type() {
        for host in [
            "localhost",
            "LOCALHOST:1234",
            "127.0.0.1",
            "127.0.0.2:80",
            "[::1]",
            "[::1]:80",
        ] {
            assert!(loopback_host(host), "{host}");
        }
        for host in [
            "example.org",
            "localhost:abc",
            "localhost:65536",
            "127.0.0.1.example.org",
            "::1",
            "[::2]",
            "localhost:",
        ] {
            assert!(!loopback_host(host), "{host}");
        }
        assert!(json_media_type("APPLICATION/JSON; charset=\"utf-8\""));
        assert!(!json_media_type("application/json, text/plain"));
    }
    #[test]
    fn m17_chat_validates_openai_params_and_developer_role() {
        // Negative temperature rejected (M17).
        assert!(chat(
            br#"{"messages":[{"role":"user","content":"hi"}],"temperature":-1}"#,
            16,
            "m",
            false
        )
        .is_err());
        // Invalid top_p rejected (M17).
        assert!(chat(
            br#"{"messages":[{"role":"user","content":"hi"}],"top_p":1.5}"#,
            16,
            "m",
            false
        )
        .is_err());
        // max_completion_tokens honored and clamped to server max (M17).
        let c = chat(
            br#"{"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"hello"}]}],"max_completion_tokens":5,"stop":["END"]}"#,
            16,
            "m",
            false,
        )
        .unwrap();
        assert_eq!(c.budget, 5);
        assert_eq!(c.messages[0], ("system".into(), "Be brief.".into()));
        assert_eq!(c.messages[1], ("user".into(), "hello".into()));
        // Transient accept errors backed off instead of killing serve loop (M16).
        assert!(is_transient_accept_err(&std::io::Error::from_raw_os_error(24)));
        assert!(is_transient_accept_err(&std::io::Error::from_raw_os_error(23)));
        assert!(is_transient_accept_err(&std::io::Error::from_raw_os_error(104)));
    }
    #[test]
    fn bound_address_gate() -> Result<()> {
        let headers = ControlHeaders {
            local_host: true,
            ..Default::default()
        };
        let bind = "0.0.0.0:8080".parse()?;
        for cmd in ["status", "unknown"] {
            assert_eq!(
                control_gate(bind, false, cmd, "GET", &headers, false),
                Err((403, REMOTE_ERROR))
            );
        }
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let mut client = TcpStream::connect(listener.local_addr()?)?;
        let (mut server, _) = listener.accept()?;
        let (code, message) = control_gate(bind, false, "status", "GET", &headers, false)
            .expect_err("non-loopback controls disabled");
        error(&mut server, code, message)?;
        server.shutdown(Shutdown::Write)?;
        let mut reply = String::new();
        client.read_to_string(&mut reply)?;
        println!("{reply}");
        assert!(reply.starts_with("HTTP/1.1 403 Forbidden"));
        assert!(reply.ends_with(&format!(r#"{{"error":{{"message":"{REMOTE_ERROR}"}}}}"#)));
        assert!(control_gate(bind, true, "status", "GET", &headers, false).is_ok());
        let foreign_host = ControlHeaders::default();
        assert!(control_gate(bind, true, "status", "GET", &foreign_host, false).is_ok());
        let browser = ControlHeaders {
            browser: true,
            ..Default::default()
        };
        assert!(matches!(
            control_gate(bind, true, "status", "GET", &browser, false),
            Err((403, _))
        ));

        assert_eq!(
            control_gate(bind, true, "status", "POST", &headers, false)
                .err()
                .map(|e| e.0),
            Some(405)
        );
        assert!(control_gate("[::1]:0".parse()?, false, "status", "GET", &headers, false).is_ok());
        // Empty POST /v1/anamnesis/gate passes control_gate without Content-Type.
        assert!(control_gate(
            "127.0.0.1:8080".parse()?,
            false,
            "gate",
            "POST",
            &headers,
            false
        )
        .is_ok());
        Ok(())
    }
    #[test]
    fn chat_treats_null_anamnesis_as_absent() -> Result<()> {
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"anamnesis":null}"#;
        let c_off = chat(body, 64, "m.gguf", false).map_err(|(_, e)| e)?;
        assert!(!c_off.has_anamnesis);
        assert!(c_off.gate_patch.is_none());
        let c_on = chat(body, 64, "m.gguf", true).map_err(|(_, e)| e)?;
        assert!(!c_on.has_anamnesis);
        assert!(c_on.gate_patch.is_none());
        Ok(())
    }
    #[test]
    fn framing() -> Result<()> {
        for (request, wanted) in [
            (
                "POST / HTTP/1.1\r\nHost: local\r\nContent-Length: 4194305\r\n\r\n",
                413,
            ),
            (
                "POST / HTTP/1.1\r\nHost: local\r\nTransfer-Encoding: chunked\r\n\r\n",
                501,
            ),
            ("POST / HTTP/1.1\r\nHost: local\r\n\r\n", 400),
            (
                "POST / HTTP/1.1\r\nHost: local\r\nContent-Length: 2\r\n\r\nx",
                400,
            ),
            (
                "POST / HTTP/1.1\r\nHost: local\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx",
                400,
            ),
            ("GET / HTTP/1.1\r\nmalformed\r\n\r\n", 400),
            ("GET /health HTTP/1.1\r\nHost: local\r\n\r\n", 200),
        ] {
            let l = TcpListener::bind("127.0.0.1:0")?;
            let mut c = TcpStream::connect(l.local_addr()?)?;
            c.write_all(request.as_bytes())?;
            c.shutdown(Shutdown::Write)?;
            let (mut peer, _) = l.accept()?;
            assert_eq!(read_request(&mut peer).err().unwrap_or(200), wanted);
        }
        Ok(())
    }

    #[test]
    fn completions_pagination_metadata_and_streaming_shape() {
        use super::super::engine::{DirectPagingHopSummary, DirectPagingSummary};
        let summary = DirectPagingSummary {
            enabled: true,
            abstained: false,
            answered: true,
            max_hops: 3,
            header_style: "calm_closeness",
            min_z: 0.0,
            winning_hop: Some(1),
            hops: vec![
                DirectPagingHopSummary {
                    hop: 1,
                    total_hops: 2,
                    session_id: "pack1:s1.txt".into(),
                    page: "pack1:s1.txt@SHARP".into(),
                    z_score: 2.5,
                    tier: "strong",
                    header: "[excerpt 1/2 | 2027-01-01 | match: strong (+2.5σ)]".into(),
                    is_swap: false,
                    refused: true,
                    op_us: 1.3,
                    tokens_saved: 30,
                    line_span: None,
                },
                DirectPagingHopSummary {
                    hop: 2,
                    total_hops: 2,
                    session_id: "pack1:s2.txt".into(),
                    page: "pack1:s2.txt@SHARP".into(),
                    z_score: 1.6,
                    tier: "moderate",
                    header: "[excerpt 2/2 | 2027-01-01 | match: moderate (+1.6σ)]".into(),
                    is_swap: true,
                    refused: false,
                    op_us: 1.4,
                    tokens_saved: 35,
                    line_span: None,
                },
            ],
        };
        let payload = obj([("pagination", summary.to_json())]).to_json_string();
        assert!(payload.contains("\"pagination\""));
        assert!(payload.contains("\"abstained\":false"));
        assert!(payload.contains("\"answered\":true"));
        assert!(payload.contains("\"winning_hop\":1"));
        assert!(payload.contains("2027-01-01"));
        assert!(payload.contains("\"refused\":true"));
        assert!(payload.contains("\"is_swap\":true"));
    }

    #[test]
    fn response_reason_phrases_include_408_and_503() -> Result<()> {
        for (code, expected) in [
            (408, "HTTP/1.1 408 Request Timeout\r\n"),
            (503, "HTTP/1.1 503 Service Unavailable\r\n"),
        ] {
            let l = TcpListener::bind("127.0.0.1:0")?;
            let mut c = TcpStream::connect(l.local_addr()?)?;
            let (mut s, _) = l.accept()?;
            error(&mut s, code, "test")?;
            s.shutdown(Shutdown::Write)?;
            let mut reply = String::new();
            c.read_to_string(&mut reply)?;
            assert!(reply.starts_with(expected), "code={code} reply={reply}");
        }
        Ok(())
    }
}
