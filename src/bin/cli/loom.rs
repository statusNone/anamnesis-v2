// SPDX-License-Identifier: MIT
//! Stateless Loom primitives: `MemoryGate`, alias composition, mount specs,
//! `logprobs` (f64 log-softmax), and stop-sequence matching.
use super::{
    config::Config,
    json::{JsonValue as J, MAX_JSON_BYTES},
    toml::GateSettings,
    Result,
};
use std::collections::BTreeSet;

pub const MAX_MOUNTS: usize = 16;
pub const MAX_PROMPT_BYTES: usize = 256 * 1024;
pub const MAX_COMPLETION_TOKENS: usize = 4096;
pub const MAX_N: usize = 8;
pub const MAX_STOP_SEQS: usize = 8;
pub const MAX_LOGPROBS: usize = 20;
pub const LOOM_DISABLED_MSG: &str =
    "Loom mode is disabled; start with --loom or set loom = true in config.toml";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecallMode {
    Auto,
    Manual,
    Off,
}

impl RecallMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Manual => "manual",
            Self::Off => "off",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "manual" => Ok(Self::Manual),
            "off" => Ok(Self::Off),
            _ => Err(format!("invalid recall mode {s:?}; expected auto, manual, or off").into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusMode {
    Sharp,
    Bokeh,
    Off,
}

impl FocusMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sharp => "sharp",
            Self::Bokeh => "bokeh",
            Self::Off => "off",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "sharp" => Ok(Self::Sharp),
            "bokeh" => Ok(Self::Bokeh),
            "off" => Ok(Self::Off),
            _ => Err(format!("invalid focus mode {s:?}; expected sharp, bokeh, or off").into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MountSpec {
    pub page: String,
    pub focus: FocusMode,
    pub beta: Option<f32>,
}

impl MountSpec {
    pub fn parse_str(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed != raw {
            return Err(format!("invalid mount specification {raw:?}").into());
        }
        if raw.chars().any(char::is_control) {
            return Err("control character in mount specification".into());
        }
        if raw.starts_with(':') || raw.ends_with(':') || raw.contains("::") {
            return Err(format!("invalid mount specification {raw:?}").into());
        }
        let colons = raw.bytes().filter(|&b| b == b':').count();
        if colons > 2 {
            return Err(format!("too many ':' separators in mount specification {raw:?}").into());
        }
        if colons == 2 {
            let (page, focus_s) = raw
                .rsplit_once(':')
                .ok_or_else(|| format!("invalid mount specification {raw:?}"))?;
            let focus = FocusMode::parse(focus_s)?;
            if page.is_empty() {
                return Err(format!("empty page in mount specification {raw:?}").into());
            }
            return Ok(Self {
                page: page.to_owned(),
                focus,
                beta: None,
            });
        }
        if colons == 1 {
            let (page, suffix) = raw
                .rsplit_once(':')
                .ok_or_else(|| format!("invalid mount specification {raw:?}"))?;
            if page.is_empty() || suffix.is_empty() {
                return Err(format!("invalid mount specification {raw:?}").into());
            }
            if let Ok(focus) = FocusMode::parse(suffix) {
                return Ok(Self {
                    page: page.to_owned(),
                    focus,
                    beta: None,
                });
            }
        }
        Ok(Self {
            page: raw.to_owned(),
            focus: FocusMode::Sharp,
            beta: None,
        })
    }

    pub fn from_json(v: &J) -> Result<Self> {
        match v {
            J::Str(s) => Self::parse_str(s),
            J::Object(fields) => {
                let mut seen = BTreeSet::new();
                for (k, _) in fields {
                    if !matches!(k.as_str(), "page" | "focus" | "beta") || !seen.insert(k.as_str())
                    {
                        return Err(format!("unexpected or duplicate mount field {k:?}").into());
                    }
                }
                let page = v
                    .get("page")
                    .and_then(J::as_str)
                    .filter(|s| {
                        !s.trim().is_empty()
                            && !s.chars().any(char::is_control)
                            && *s == s.trim()
                    })
                    .ok_or("mount requires non-empty string field 'page'")?
                    .to_owned();
                let focus = match v.get("focus") {
                    None => FocusMode::Sharp,
                    Some(f) => FocusMode::parse(
                        f.as_str()
                            .ok_or("mount 'focus' must be a string (sharp|bokeh|off)")?,
                    )?,
                };
                let beta = match v.get("beta") {
                    None | Some(J::Null) => None,
                    Some(b) => {
                        let val = b
                            .as_f64()
                            .filter(|x| x.is_finite() && *x >= 0.0)
                            .ok_or("mount 'beta' must be a finite non-negative number")?;
                        let f = val as f32;
                        if !f.is_finite() || f < 0.0 {
                            return Err("mount 'beta' out of f32 range".into());
                        }
                        Some(f)
                    }
                };
                if focus == FocusMode::Off && beta.is_some() {
                    return Err("mount 'beta' cannot be set when focus is 'off'".into());
                }
                Ok(Self { page, focus, beta })
            }
            _ => Err("mount entry must be a string or object".into()),
        }
    }

    pub fn label(&self) -> String {
        match self.beta {
            Some(b) => format!("{}:{}:beta={b}", self.page, self.focus.as_str()),
            None => format!("{}:{}", self.page, self.focus.as_str()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MemoryGate {
    pub recall: RecallMode,
    /// Conjunction of allow-lists. Empty means all indexed pages allowed;
    /// any inner empty `Vec` denies all pages.
    pub allow_layers: Vec<Vec<String>>,
    pub deny: Vec<String>,
    pub mounts: Vec<MountSpec>,
    pub trace: bool,
}

impl Default for MemoryGate {
    fn default() -> Self {
        Self {
            recall: RecallMode::Auto,
            allow_layers: Vec::new(),
            deny: Vec::new(),
            mounts: Vec::new(),
            trace: false,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct GatePatch {
    pub recall: Option<RecallMode>,
    pub allow: Option<Vec<String>>,
    pub deny: Vec<String>,
    pub mounts: Option<Vec<MountSpec>>,
    pub trace: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct PageEntry {
    pub pack_id: String,
    pub pack_slug: Option<String>,
    pub orig_bank_id: Option<String>,
    pub pointer_hex: String,
    pub pool_id: String,
    pub rel_path: String,
    pub full_path: String,
    pub canonical_label: String,
}

fn strip_ascii_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &s[prefix.len()..])
}

fn matches_scoped_subpath(rel_path: &str, sub: &str) -> bool {
    sub.is_empty() || rel_path == sub || (sub.ends_with('/') && rel_path.starts_with(sub))
}

impl PageEntry {
    #[cfg(test)]
    pub fn matches_pattern(&self, raw_pattern: &str) -> bool {
        self.matches_pattern_in(raw_pattern, &[])
    }

    /// Evaluate `raw_pattern` against `self`, treating any leading `<seg>/` that
    /// matches any mounted pack's `pack_id`, original `bank_id` (e.g. `hr.v2`), or `pack_slug`
    /// (ASCII case-insensitively) strictly as a pack-scoped selector (never falling back to `self.rel_path`).
    pub fn matches_pattern_in(&self, raw_pattern: &str, pack_names: &[String]) -> bool {
        let pat = raw_pattern.trim();
        if pat.is_empty() {
            return false;
        }
        if pat.eq_ignore_ascii_case(&self.pack_id) {
            return true;
        }
        if self
            .orig_bank_id
            .as_deref()
            .is_some_and(|bid| pat.eq_ignore_ascii_case(bid))
        {
            return true;
        }
        if self
            .pack_slug
            .as_deref()
            .is_some_and(|slug| pat.eq_ignore_ascii_case(slug))
        {
            return true;
        }
        if pat == self.canonical_label
            || pat == self.pool_id
            || pat.eq_ignore_ascii_case(&self.pointer_hex)
            || pat == self.full_path
        {
            return true;
        }
        for scope in [
            Some(self.pack_id.as_str()),
            self.orig_bank_id.as_deref(),
            self.pack_slug.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(rest) = strip_ascii_prefix_ci(pat, scope) {
                if let Some(sub) = rest.strip_prefix(':') {
                    if matches_scoped_subpath(&self.rel_path, sub) {
                        return true;
                    }
                }
                if let Some(sub) = rest.strip_prefix('/') {
                    if matches_scoped_subpath(&self.rel_path, sub) {
                        return true;
                    }
                }
            }
        }
        if let Some((head, _)) = pat.split_once('/') {
            let head_is_mounted_pack = pack_names
                .iter()
                .any(|name| head.eq_ignore_ascii_case(name))
                || head.eq_ignore_ascii_case(&self.pack_id)
                || self
                    .orig_bank_id
                    .as_deref()
                    .is_some_and(|bid| head.eq_ignore_ascii_case(bid))
                || self
                    .pack_slug
                    .as_deref()
                    .is_some_and(|slug| head.eq_ignore_ascii_case(slug));
            if head_is_mounted_pack {
                return false;
            }
        }
        if pat == self.rel_path {
            return true;
        }
        if pat.ends_with('/') {
            // Restrict directory prefix matching strictly inside the pack root (never ancestor dirs).
            return self.rel_path.starts_with(pat);
        }
        // Bare pattern matches an exact filename only (never directory segments inside unrelated packs).
        if !pat.contains('/') && !pat.contains(':') {
            if let Some(file_name) = self.rel_path.rsplit('/').next() {
                if pat == file_name {
                    return true;
                }
            }
        }
        false
    }
}

impl MemoryGate {
    pub fn off() -> Self {
        Self {
            recall: RecallMode::Off,
            allow_layers: vec![Vec::new()],
            deny: Vec::new(),
            mounts: Vec::new(),
            trace: false,
        }
    }

    pub fn from_settings(s: &GateSettings) -> Result<Self> {
        let recall = match s.recall.as_deref() {
            None => RecallMode::Auto,
            Some(r) => RecallMode::parse(r)?,
        };
        let mut allow_layers = Vec::new();
        if let Some(allow) = &s.allow {
            for pat in allow {
                validate_pattern(pat, "allow")?;
            }
            allow_layers.push(allow.clone());
        }
        let deny = s.deny.clone().unwrap_or_default();
        for pat in &deny {
            validate_pattern(pat, "deny")?;
        }
        let mut mounts = Vec::new();
        if let Some(list) = &s.mounts {
            if list.len() > MAX_MOUNTS {
                return Err(format!("too many mounts (max {MAX_MOUNTS})").into());
            }
            for item in list {
                mounts.push(MountSpec::parse_str(item)?);
            }
        }
        Ok(Self {
            recall,
            allow_layers,
            deny,
            mounts,
            trace: s.trace.unwrap_or(false),
        })
    }

    #[cfg(test)]
    pub fn permits(&self, entry: &PageEntry) -> bool {
        self.permits_in(entry, &[])
    }

    pub fn permits_in(&self, entry: &PageEntry, pack_names: &[String]) -> bool {
        if self
            .deny
            .iter()
            .any(|p| entry.matches_pattern_in(p, pack_names))
        {
            return false;
        }
        self.allow_layers.iter().all(|layer| {
            layer
                .iter()
                .any(|p| entry.matches_pattern_in(p, pack_names))
        })
    }

    pub fn compose(alias: Option<MemoryGate>, patch: Option<GatePatch>) -> Result<Self> {
        let Some(alias) = alias else {
            let mut gate = Self::default();
            if let Some(p) = patch {
                gate.recall = p.recall.unwrap_or(RecallMode::Auto);
                if let Some(allow) = p.allow {
                    gate.allow_layers.push(allow);
                }
                gate.deny = p.deny;
                gate.mounts = p.mounts.unwrap_or_default();
                gate.trace = p.trace.unwrap_or(false);
            }
            return Ok(gate);
        };
        let Some(p) = patch else {
            return Ok(alias);
        };
        // Never widen recall past the alias gate.
        let recall = match (alias.recall, p.recall) {
            (RecallMode::Off, Some(RecallMode::Auto | RecallMode::Manual)) => {
                return Err("cannot widen recall mode past @off gate alias".into());
            }
            (RecallMode::Manual, Some(RecallMode::Auto)) => {
                return Err("cannot widen recall mode past manual gate alias".into());
            }
            (base, None) => base,
            (_, Some(next)) => next,
        };
        // Never widen allow past the alias gate.
        let mut allow_layers = alias.allow_layers;
        if let Some(req_allow) = p.allow {
            if allow_layers.iter().any(Vec::is_empty) && !req_allow.is_empty() {
                return Err("cannot widen allow list past empty gate alias".into());
            }
            allow_layers.push(req_allow);
        }
        let mut deny = alias.deny;
        for d in p.deny {
            if !deny.contains(&d) {
                deny.push(d);
            }
        }
        let mounts = p.mounts.unwrap_or(alias.mounts);
        let trace = p.trace.unwrap_or(alias.trace);
        Ok(Self {
            recall,
            allow_layers,
            deny,
            mounts,
            trace,
        })
    }

    pub fn allow_json(&self) -> J {
        if self.allow_layers.is_empty() {
            J::Null
        } else if self.allow_layers.len() == 1 {
            J::arr(self.allow_layers[0].iter().map(J::str).collect())
        } else {
            J::arr(
                self.allow_layers
                    .iter()
                    .map(|l| J::arr(l.iter().map(J::str).collect()))
                    .collect(),
            )
        }
    }

    pub fn deny_json(&self) -> J {
        J::arr(self.deny.iter().map(J::str).collect())
    }
}

pub fn validate_gate_name(name: &str) -> std::result::Result<(), String> {
    if name.is_empty() || name.len() > 48 {
        return Err(format!("invalid gate name {name:?}: expected 1..=48 characters"));
    }
    if name == "off" {
        return Err("gate name \"off\" is reserved for the built-in @off alias".into());
    }
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return Err("empty gate name".into());
    };
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return Err(format!(
            "invalid gate name {name:?}: must start with lowercase letter or digit"
        ));
    }
    if !bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-') {
        return Err(format!(
            "invalid gate name {name:?}: allowed characters are a-z, 0-9, '_', '-'"
        ));
    }
    Ok(())
}

pub fn validate_pattern(s: &str, field: &str) -> Result<()> {
    if s.trim().is_empty() || s.chars().any(char::is_control) {
        return Err(format!("invalid empty or control-character entry in {field}").into());
    }
    if s.chars().any(|c| matches!(c, '*' | '?' | '[' | ']')) {
        return Err(format!(
            "unsupported glob wildcard in {field} pattern {s:?}; use an exact filename, pack id, or trailing '/' directory prefix"
        )
        .into());
    }
    Ok(())
}

fn parse_string_array(v: &J, field: &str) -> Result<Vec<String>> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{field} must be an array of strings"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("{field} entries must be strings"))?;
        validate_pattern(s, field)?;
        out.push(s.to_owned());
    }
    Ok(out)
}

pub fn parse_gate_patch(v: &J, allow_trace: bool) -> Result<GatePatch> {
    let J::Object(fields) = v else {
        return Err("anamnesis gate must be a JSON object".into());
    };
    let mut seen = BTreeSet::new();
    for (k, _) in fields {
        let allowed = matches!(k.as_str(), "recall" | "allow" | "deny" | "mounts")
            || (allow_trace && k == "trace");
        if !allowed || !seen.insert(k.as_str()) {
            return Err(format!("unexpected or duplicate field {k:?} in anamnesis gate").into());
        }
    }
    let recall = match v.get("recall") {
        None => None,
        Some(r) => Some(RecallMode::parse(
            r.as_str().ok_or("recall must be a string")?,
        )?),
    };
    let allow = match v.get("allow") {
        None => None,
        Some(a) => Some(parse_string_array(a, "allow")?),
    };
    let deny = match v.get("deny") {
        None => Vec::new(),
        Some(d) => parse_string_array(d, "deny")?,
    };
    let mounts = match v.get("mounts") {
        None => None,
        Some(m) => {
            let arr = m.as_array().ok_or("mounts must be an array")?;
            if arr.len() > MAX_MOUNTS {
                return Err(format!("mounts exceeds maximum of {MAX_MOUNTS} entries").into());
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(MountSpec::from_json(item)?);
            }
            Some(out)
        }
    };
    let trace = match v.get("trace") {
        None => None,
        Some(t) => Some(t.as_bool().ok_or("trace must be a boolean")?),
    };
    Ok(GatePatch {
        recall,
        allow,
        deny,
        mounts,
        trace,
    })
}

/// Extract an optional `@<gate>` suffix from a model string.
/// Returns `(has_gate_suffix, gate_name_opt)`.
pub fn split_model_gate<'a>(model: &'a str, base_model: &str) -> Option<&'a str> {
    if let Some(gate) = model
        .strip_prefix(base_model)
        .and_then(|rest| rest.strip_prefix('@'))
    {
        return Some(gate);
    }
    if let Some(stem) = std::path::Path::new(base_model)
        .file_stem()
        .and_then(|s| s.to_str())
    {
        if let Some(gate) = model
            .strip_prefix(stem)
            .and_then(|rest| rest.strip_prefix('@'))
        {
            return Some(gate);
        }
    }
    // Also detect `@<gate>` when the client omitted the exact prefix match.
    let (_, tail) = model.rsplit_once('@')?;
    if !base_model.ends_with(&format!("@{tail}")) && model != base_model {
        return Some(tail);
    }
    None
}

pub fn resolve_alias_gate(gate_name: &str, config: &Config) -> Result<MemoryGate> {
    if gate_name == "off" {
        return Ok(MemoryGate::off());
    }
    let Some(settings) = config.gates.get(gate_name) else {
        return Err(format!("unknown gate alias @{gate_name}").into());
    };
    MemoryGate::from_settings(settings)
}

pub fn model_list_json(base_model: &str, config: &Config, loom: bool) -> J {
    let mut entries = vec![J::obj(vec![
        ("id".into(), J::str(base_model)),
        ("object".into(), J::str("model")),
        ("owned_by".into(), J::str("anamnesis")),
    ])];
    if loom {
        entries.push(J::obj(vec![
            ("id".into(), J::str(format!("{base_model}@off"))),
            ("object".into(), J::str("model")),
            ("owned_by".into(), J::str("anamnesis")),
        ]));
        for name in config.gates.keys() {
            entries.push(J::obj(vec![
                ("id".into(), J::str(format!("{base_model}@{name}"))),
                ("object".into(), J::str("model")),
                ("owned_by".into(), J::str("anamnesis")),
            ]));
        }
    }
    J::obj(vec![
        ("object".into(), J::str("list")),
        ("data".into(), J::arr(entries)),
    ])
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub prompt: String,
    pub model: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub n: usize,
    pub stop: Vec<String>,
    pub echo: bool,
    pub stream: bool,
    pub logprobs: Option<usize>,
    pub gate_patch: Option<GatePatch>,
}

pub fn parse_completion_request(req: &J, max_default: u32) -> Result<CompletionRequest> {
    let J::Object(fields) = req else {
        return Err("request body must be a JSON object".into());
    };
    let mut seen = BTreeSet::new();
    for (k, _) in fields {
        if !matches!(
            k.as_str(),
            "prompt"
                | "model"
                | "max_tokens"
                | "temperature"
                | "top_p"
                | "n"
                | "stop"
                | "echo"
                | "stream"
                | "logprobs"
                | "anamnesis"
        ) || !seen.insert(k.as_str())
        {
            return Err(format!("unexpected or duplicate field {k:?}").into());
        }
    }
    let prompt = req
        .get("prompt")
        .and_then(J::as_str)
        .ok_or("prompt string is required")?;
    if prompt.is_empty() {
        return Err("prompt must be non-empty".into());
    }
    if prompt.len() > MAX_PROMPT_BYTES || prompt.len() > MAX_JSON_BYTES {
        return Err(format!("prompt exceeds {MAX_PROMPT_BYTES} bytes").into());
    }
    if prompt.contains('\0') {
        return Err("NUL byte in prompt".into());
    }
    let model = match req.get("model") {
        None | Some(J::Null) => None,
        Some(m) => {
            let s = m
                .as_str()
                .filter(|s| !s.trim().is_empty() && !s.contains('\0'))
                .ok_or("model must be a non-empty string")?;
            Some(s.to_owned())
        }
    };
    let default_max = (max_default as usize).min(MAX_COMPLETION_TOKENS);
    let max_tokens = match req.get("max_tokens") {
        None | Some(J::Null) => default_max,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or("max_tokens must be a non-negative integer")?;
            if n > MAX_COMPLETION_TOKENS as u64 {
                return Err(format!("max_tokens exceeds cap of {MAX_COMPLETION_TOKENS}").into());
            }
            n as usize
        }
    } as u32;
    let temperature = match req.get("temperature") {
        None | Some(J::Null) => 1.0f32,
        Some(v) => {
            let f = v
                .as_f64()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or("temperature must be a finite number >= 0.0")?;
            let t = f as f32;
            if !t.is_finite() || t < 0.0 {
                return Err("temperature out of range".into());
            }
            t
        }
    };
    let top_p = match req.get("top_p") {
        None | Some(J::Null) => 1.0f32,
        Some(v) => {
            let f = v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0 && *x <= 1.0)
                .ok_or("top_p must be in (0.0, 1.0]")?;
            let p = f as f32;
            if !p.is_finite() || !(p > 0.0 && p <= 1.0) {
                return Err("top_p out of range".into());
            }
            p
        }
    };
    let n = match req.get("n") {
        None | Some(J::Null) => 1usize,
        Some(v) => {
            let val = v.as_u64().ok_or("n must be an integer in 1..=8")?;
            if !(1..=MAX_N as u64).contains(&val) {
                return Err(format!("n must be in 1..={MAX_N}").into());
            }
            val as usize
        }
    };
    let stop = match req.get("stop") {
        None | Some(J::Null) => Vec::new(),
        Some(J::Str(s)) => {
            if s.is_empty() || s.contains('\0') {
                return Err("stop sequence must be non-empty without NUL".into());
            }
            vec![s.clone()]
        }
        Some(J::Array(items)) => {
            if items.len() > MAX_STOP_SEQS {
                return Err(format!("stop accepts at most {MAX_STOP_SEQS} sequences").into());
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item
                    .as_str()
                    .filter(|s| !s.is_empty() && !s.contains('\0'))
                    .ok_or("stop entries must be non-empty strings without NUL")?;
                out.push(s.to_owned());
            }
            out
        }
        Some(_) => return Err("stop must be a string or array of strings".into()),
    };
    let echo = match req.get("echo") {
        None | Some(J::Null) => false,
        Some(v) => v.as_bool().ok_or("echo must be boolean")?,
    };
    let stream = match req.get("stream") {
        None | Some(J::Null) => false,
        Some(v) => v.as_bool().ok_or("stream must be boolean")?,
    };
    let logprobs = match req.get("logprobs") {
        None | Some(J::Null) => None,
        Some(v) => {
            let k = v
                .as_u64()
                .ok_or("logprobs must be an integer in 0..=20 or null")?;
            if k > MAX_LOGPROBS as u64 {
                return Err(format!("logprobs must be in 0..={MAX_LOGPROBS}").into());
            }
            Some(k as usize)
        }
    };
    let gate_patch = match req.get("anamnesis") {
        None | Some(J::Null) => None,
        Some(v) => Some(parse_gate_patch(v, true)?),
    };
    Ok(CompletionRequest {
        prompt: prompt.to_owned(),
        model,
        max_tokens,
        temperature,
        top_p,
        n,
        stop,
        echo,
        stream,
        logprobs,
        gate_patch,
    })
}

pub fn parse_gate_preview_request(req: &J) -> Result<(Option<String>, Option<GatePatch>)> {
    let J::Object(fields) = req else {
        return Err("request body must be a JSON object".into());
    };
    let mut seen = BTreeSet::new();
    for (k, _) in fields {
        if !matches!(k.as_str(), "model" | "recall" | "allow" | "deny" | "mounts")
            || !seen.insert(k.as_str())
        {
            return Err(format!("unexpected or duplicate field {k:?}").into());
        }
    }
    let model = match req.get("model") {
        None | Some(J::Null) => None,
        Some(m) => Some(
            m.as_str()
                .filter(|s| !s.trim().is_empty() && !s.contains('\0'))
                .ok_or("model must be a non-empty string")?
                .to_owned(),
        ),
    };
    let gate_fields: Vec<(String, J)> = fields
        .iter()
        .filter(|(k, _)| k != "model")
        .cloned()
        .collect();
    let patch = if gate_fields.is_empty() {
        None
    } else {
        Some(parse_gate_patch(&J::Object(gate_fields), false)?)
    };
    Ok((model, patch))
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepLogprob {
    pub token: String,
    pub logprob: f64,
    pub top: Vec<(String, f64)>,
    pub text_offset: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ChoiceLogprobs {
    pub steps: Vec<StepLogprob>,
    pub top_k: usize,
}

impl ChoiceLogprobs {
    pub fn to_json(&self) -> J {
        let tokens = J::arr(self.steps.iter().map(|s| J::str(&s.token)).collect());
        let token_logprobs = J::arr(self.steps.iter().map(|s| J::num(s.logprob)).collect());
        let top_logprobs = if self.top_k > 0 {
            J::arr(
                self.steps
                    .iter()
                    .map(|s| {
                        J::obj(
                            s.top
                                .iter()
                                .map(|(tok, lp)| (tok.clone(), J::num(*lp)))
                                .collect(),
                        )
                    })
                    .collect(),
            )
        } else {
            J::Null
        };
        let text_offset = J::arr(
            self.steps
                .iter()
                .map(|s| J::uint(s.text_offset as u64))
                .collect(),
        );
        J::obj(vec![
            ("tokens".into(), tokens),
            ("token_logprobs".into(), token_logprobs),
            ("top_logprobs".into(), top_logprobs),
            ("text_offset".into(), text_offset),
        ])
    }
}

/// Exact f64 log-softmax (`z_i - logsumexp(z)`) over the full logits slice.
pub fn compute_step_logprob(
    logits: &[f32],
    chosen_id: i32,
    top_k: usize,
    text_offset: usize,
    detok: impl Fn(i32) -> Result<String>,
) -> Result<StepLogprob> {
    if logits.is_empty() {
        return Err("empty logits vector".into());
    }
    let idx = usize::try_from(chosen_id).map_err(|_| "negative token id")?;
    if idx >= logits.len() {
        return Err("chosen token id out of logits bounds".into());
    }
    let mut max_z = f64::NEG_INFINITY;
    for &z in logits {
        let z64 = f64::from(z);
        if !z64.is_finite() {
            return Err("non-finite logit".into());
        }
        if z64 > max_z {
            max_z = z64;
        }
    }
    let mut sum_exp = 0.0f64;
    for &z in logits {
        sum_exp += (f64::from(z) - max_z).exp();
    }
    let lse = max_z + sum_exp.ln();
    let logprob = f64::from(logits[idx]) - lse;
    let token = detok(chosen_id)?;
    let mut top = Vec::new();
    if top_k > 0 {
        let k = top_k.min(logits.len());
        let mut best: Vec<(usize, f32)> = Vec::with_capacity(k);
        for (i, &z) in logits.iter().enumerate() {
            if best.len() < k {
                best.push((i, z));
                if best.len() == k {
                    best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                }
            } else if let Some(last) = best.last() {
                if z > last.1 || (z == last.1 && i < last.0) {
                    best.pop();
                    let pos = best
                        .iter()
                        .position(|item| z > item.1 || (z == item.1 && i < item.0))
                        .unwrap_or(best.len());
                    best.insert(pos, (i, z));
                }
            }
        }
        best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut seen = BTreeSet::new();
        for (i, z) in best {
            let s = detok(i as i32)?;
            if seen.insert(s.clone()) {
                top.push((s, f64::from(z) - lse));
            }
        }
    }
    Ok(StepLogprob {
        token,
        logprob,
        top,
        text_offset,
    })
}

/// Find earliest occurrence of any stop sequence in `text`.
pub fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(best.map_or(pos, |b| b.min(pos)));
        }
    }
    best
}

/// Length of the longest suffix of `text` that is a strict prefix of any stop sequence.
pub fn stop_holdback_len(text: &str, stops: &[String]) -> usize {
    let mut max_hold = 0usize;
    for stop in stops {
        let cap = stop.len().saturating_sub(1).min(text.len());
        for len in (1..=cap).rev() {
            if len <= max_hold {
                break;
            }
            if text.is_char_boundary(text.len() - len)
                && stop.starts_with(&text[text.len() - len..])
            {
                max_hold = len;
                break;
            }
        }
    }
    max_hold
}

#[derive(Debug)]
struct HeldSpan {
    start: usize,
    end: usize,
    steps: Vec<StepLogprob>,
}

/// Byte-aligned holdback buffer for stop-sequence matching and exact `logprobs` emission.
#[derive(Debug, Default)]
pub struct HoldbackBuffer {
    pub held: String,
    spans: Vec<HeldSpan>,
}

impl HoldbackBuffer {
    pub fn push(&mut self, text: &str, steps: Vec<StepLogprob>) {
        if text.is_empty() && steps.is_empty() {
            return;
        }
        let start = self.held.len();
        self.held.push_str(text);
        let end = self.held.len();
        self.spans.push(HeldSpan { start, end, steps });
    }

    pub fn is_empty(&self) -> bool {
        self.held.is_empty() && self.spans.is_empty()
    }

    /// Resolve against `stops` during generation. Returns `(emitted_text, committed_steps, matched_stop)`.
    pub fn take_safe(&mut self, stops: &[String]) -> (String, Vec<StepLogprob>, bool) {
        if stops.is_empty() {
            return self.flush_all(stops);
        }
        if let Some(stop_pos) = find_earliest_stop(&self.held, stops) {
            let emitted = self.held[..stop_pos].to_owned();
            let mut out_steps = Vec::new();
            for span in self.spans.drain(..) {
                // Never leak tokens overlapping or following the stripped stop sequence.
                if span.end <= stop_pos {
                    out_steps.extend(span.steps);
                }
            }
            self.held.clear();
            return (emitted, out_steps, true);
        }
        let hold = stop_holdback_len(&self.held, stops);
        let mut emit_len = self.held.len().saturating_sub(hold);
        if emit_len == 0 {
            return (String::new(), Vec::new(), false);
        }
        // Snap back to a whole token span boundary so no partial token is emitted before stop resolution.
        for span in &self.spans {
            if span.start < emit_len && span.end > emit_len {
                emit_len = span.start;
                break;
            }
        }
        if emit_len == 0 {
            return (String::new(), Vec::new(), false);
        }
        let emitted = self.held[..emit_len].to_owned();
        self.held.drain(..emit_len);
        let mut out_steps = Vec::new();
        let mut kept = Vec::new();
        for mut span in self.spans.drain(..) {
            if span.end <= emit_len {
                out_steps.extend(span.steps);
            } else {
                span.start = span.start.saturating_sub(emit_len);
                span.end = span.end.saturating_sub(emit_len);
                kept.push(span);
            }
        }
        self.spans = kept;
        (emitted, out_steps, false)
    }

    /// Flush all remaining buffered bytes and `StepLogprob` entries on EOF / `max_tokens`.
    pub fn flush_all(&mut self, stops: &[String]) -> (String, Vec<StepLogprob>, bool) {
        if !stops.is_empty() {
            if let Some(stop_pos) = find_earliest_stop(&self.held, stops) {
                let emitted = self.held[..stop_pos].to_owned();
                let mut out_steps = Vec::new();
                for span in self.spans.drain(..) {
                    if span.end <= stop_pos {
                        out_steps.extend(span.steps);
                    }
                }
                self.held.clear();
                return (emitted, out_steps, true);
            }
        }
        let emitted = std::mem::take(&mut self.held);
        let mut out_steps = Vec::new();
        for span in self.spans.drain(..) {
            out_steps.extend(span.steps);
        }
        (emitted, out_steps, false)
    }
}

pub fn loom_disabled_json() -> J {
    J::obj(vec![(
        "error".into(),
        J::obj(vec![
            ("message".into(), J::str(LOOM_DISABLED_MSG)),
            ("type".into(), J::str("loom_disabled")),
        ]),
    )])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    fn entry(pack_id: &str, slug: &str, rel: &str, hex: &str) -> PageEntry {
        PageEntry {
            pack_id: pack_id.into(),
            pack_slug: Some(slug.into()),
            orig_bank_id: None,
            pointer_hex: hex.into(),
            pool_id: format!("{pack_id}_{hex}"),
            rel_path: rel.into(),
            full_path: format!("/tmp/{slug}/{rel}"),
            canonical_label: format!("{pack_id}:{rel}"),
        }
    }

    #[test]
    fn gate_matching_and_deny_precedence() {
        let alpha = entry("pack1", "alpha", "docs/fact.txt", "aaaa");
        let beta = entry("pack2", "beta", "notes/other.txt", "bbbb");

        let allow_alpha = MemoryGate {
            allow_layers: vec![vec!["alpha".into()]],
            ..Default::default()
        };
        assert!(allow_alpha.permits(&alpha));
        assert!(!allow_alpha.permits(&beta));

        // Ensure short pattern "a" does not substring-match "alpha" or "beta".
        let allow_a = MemoryGate {
            allow_layers: vec![vec!["a".into()]],
            ..Default::default()
        };
        assert!(!allow_a.permits(&alpha));
        assert!(!allow_a.permits(&beta));

        // Deny always overrides allow.
        let deny_override = MemoryGate {
            allow_layers: vec![vec!["alpha".into()]],
            deny: vec!["alpha:docs/fact.txt".into()],
            ..Default::default()
        };
        assert!(!deny_override.permits(&alpha));

        // Empty allow permits nothing.
        let empty = MemoryGate::off();
        assert!(!empty.permits(&alpha));
        assert!(!empty.permits(&beta));

        // M3: bare pack pattern "alpha" must NOT match unrelated pack's subdir beta/alpha/secret.txt
        let beta_alpha_sub = PageEntry {
            pack_id: "pack2".into(),
            pack_slug: Some("beta".into()),
            orig_bank_id: None,
            pointer_hex: "cccc".into(),
            pool_id: "pack2_cccc".into(),
            rel_path: "alpha/secret.txt".into(),
            full_path: "/tmp/work/trap_beta/beta/alpha/secret.txt".into(),
            canonical_label: "pack2:alpha/secret.txt".into(),
        };
        assert!(!allow_alpha.permits(&beta_alpha_sub));

        // H5: pack_id/<subpath> ("work/private/") and original dotted bank_id ("hr.v2") match strictly!
        let work_priv = PageEntry {
            pack_id: "work".into(),
            pack_slug: Some("proj".into()),
            orig_bank_id: Some("work".into()),
            pointer_hex: "dddd".into(),
            pool_id: "work_dddd".into(),
            rel_path: "private/b.txt".into(),
            full_path: "/tmp/proj/private/b.txt".into(),
            canonical_label: "work:private/b.txt".into(),
        };
        let work_pub = PageEntry {
            pack_id: "work".into(),
            pack_slug: Some("proj".into()),
            orig_bank_id: Some("work".into()),
            pointer_hex: "eeee".into(),
            pool_id: "work_eeee".into(),
            rel_path: "public/a.txt".into(),
            full_path: "/tmp/proj/public/a.txt".into(),
            canonical_label: "work:public/a.txt".into(),
        };
        let hr_dotted = PageEntry {
            pack_id: "hr_v2".into(),
            pack_slug: Some("other".into()),
            orig_bank_id: Some("hr.v2".into()),
            pointer_hex: "ffff".into(),
            pool_id: "hr_v2_ffff".into(),
            rel_path: "salary.txt".into(),
            full_path: "/tmp/other/salary.txt".into(),
            canonical_label: "hr_v2:salary.txt".into(),
        };
        let pnames = vec!["work".into(), "proj".into(), "hr_v2".into(), "hr.v2".into(), "other".into()];
        assert!(work_priv.matches_pattern_in("work/private/", &pnames));
        assert!(!work_pub.matches_pattern_in("work/private/", &pnames));
        assert!(hr_dotted.matches_pattern_in("hr.v2", &pnames));
        assert!(hr_dotted.matches_pattern_in("hr.v2/salary.txt", &pnames));
        assert!(validate_pattern("private/*", "deny").is_err());
        assert!(validate_pattern("a?.txt", "deny").is_err());
        assert!(validate_pattern("[ab].txt", "deny").is_err());

        // M3: ancestor directory "work/" outside pack root must NOT match
        let allow_ancestor = MemoryGate {
            allow_layers: vec![vec!["work/".into()]],
            ..Default::default()
        };
        assert!(!allow_ancestor.permits(&beta_alpha_sub));

        // Pack-qualified subdir filter DOES match inside beta only.
        let allow_beta_sub = MemoryGate {
            allow_layers: vec![vec!["beta:alpha/".into()]],
            ..Default::default()
        };
        assert!(allow_beta_sub.permits(&beta_alpha_sub));
        assert!(!allow_beta_sub.permits(&alpha));

        // P1-2: "alpha/" matches all pages in alpha (both allow and deny), and slug matching is ASCII CI.
        let allow_alpha_slash = MemoryGate {
            allow_layers: vec![vec!["alpha/".into()]],
            ..Default::default()
        };
        assert!(allow_alpha_slash.permits(&alpha));
        assert!(!allow_alpha_slash.permits(&beta));

        let deny_alpha_slash = MemoryGate {
            deny: vec!["alpha/".into()],
            ..Default::default()
        };
        assert!(!deny_alpha_slash.permits(&alpha));
        assert!(deny_alpha_slash.permits(&beta));

        let alpha_doc = entry("pack1", "alpha", "doc.txt", "dddd");
        for pat in [
            "Alpha",
            "Alpha:",
            "Alpha/",
            "Alpha:doc.txt",
            "Alpha/doc.txt",
            "PACK1:",
            "PACK1:doc.txt",
        ] {
            assert!(
                alpha_doc.matches_pattern(pat),
                "expected {pat:?} to match alpha:doc.txt"
            );
            assert!(
                !beta.matches_pattern(pat),
                "expected {pat:?} NOT to match beta:notes/other.txt"
            );
        }
        assert!(alpha.matches_pattern("Alpha:docs/"));
        assert!(alpha.matches_pattern("Alpha/docs/"));
        assert!(alpha.matches_pattern("PACK1:docs/"));
        assert!(!alpha_doc.matches_pattern("Alpha/other.txt"));
        assert!(!alpha_doc.matches_pattern("Alpha:other.txt"));

        // Audit #1 Blocker #1: when `alpha` is mounted in the catalog, `alpha/`, `Alpha/`,
        // and `alpha/secret.txt` MUST be strictly pack-scoped and NEVER match `beta:alpha/secret.txt`.
        let pack_names: Vec<String> = ["pack1", "alpha", "pack2", "beta"]
            .into_iter()
            .map(String::from)
            .collect();
        for pat in ["alpha/", "Alpha/", "alpha/secret.txt", "Alpha/secret.txt"] {
            let allow_pat = MemoryGate {
                allow_layers: vec![vec![pat.into()]],
                ..Default::default()
            };
            assert!(
                !allow_pat.permits_in(&beta_alpha_sub, &pack_names),
                "cross-pack leak for allow={pat:?}"
            );
            let deny_pat = MemoryGate {
                deny: vec![pat.into()],
                ..Default::default()
            };
            assert!(
                deny_pat.permits_in(&beta_alpha_sub, &pack_names),
                "collateral deny for deny={pat:?}"
            );
        }
        for pat in ["alpha/", "Alpha/"] {
            let allow_pat = MemoryGate {
                allow_layers: vec![vec![pat.into()]],
                ..Default::default()
            };
            assert!(allow_pat.permits_in(&alpha, &pack_names));
            assert!(!allow_pat.permits_in(&beta, &pack_names));
            let deny_pat = MemoryGate {
                deny: vec![pat.into()],
                ..Default::default()
            };
            assert!(!deny_pat.permits_in(&alpha, &pack_names));
            assert!(deny_pat.permits_in(&beta, &pack_names));
        }
        // Explicit pack qualification `beta/alpha/` and `beta:alpha/` still selects beta's subdir.
        for pat in ["beta/alpha/", "beta:alpha/", "Beta/alpha/"] {
            let allow_pat = MemoryGate {
                allow_layers: vec![vec![pat.into()]],
                ..Default::default()
            };
            assert!(allow_pat.permits_in(&beta_alpha_sub, &pack_names));
            assert!(!allow_pat.permits_in(&alpha, &pack_names));
            assert!(!allow_pat.permits_in(&beta, &pack_names));
        }
        // Non-pack directory prefix `docs/` still matches subdirectories inside packs.
        let allow_docs = MemoryGate {
            allow_layers: vec![vec!["docs/".into()]],
            ..Default::default()
        };
        assert!(allow_docs.permits_in(&alpha, &pack_names));
        assert!(!allow_docs.permits_in(&beta, &pack_names));
    }

    #[test]
    fn gate_composition_never_widens() -> Result<()> {
        let alpha = entry("pack1", "alpha", "a.txt", "1111");
        let alpha_secret = entry("pack1", "alpha", "secret.txt", "2222");
        let beta = entry("pack2", "beta", "b.txt", "3333");

        let alias = MemoryGate {
            recall: RecallMode::Auto,
            allow_layers: vec![vec!["alpha".into()]],
            deny: vec!["alpha:secret.txt".into()],
            mounts: Vec::new(),
            trace: false,
        };
        let patch = GatePatch {
            recall: Some(RecallMode::Auto),
            allow: Some(vec!["alpha".into(), "beta".into()]),
            deny: vec!["pack2:b.txt".into()],
            mounts: None,
            trace: Some(true),
        };
        let composed = MemoryGate::compose(Some(alias), Some(patch))?;
        assert!(composed.permits(&alpha));
        assert!(!composed.permits(&alpha_secret));
        assert!(!composed.permits(&beta));
        assert!(composed.trace);

        // Cannot widen @off recall or empty allow.
        assert!(MemoryGate::compose(
            Some(MemoryGate::off()),
            Some(GatePatch {
                recall: Some(RecallMode::Auto),
                ..Default::default()
            })
        )
        .is_err());
        assert!(MemoryGate::compose(
            Some(MemoryGate::off()),
            Some(GatePatch {
                allow: Some(vec!["alpha".into()]),
                ..Default::default()
            })
        )
        .is_err());

        // Cannot widen manual recall to auto.
        let manual = MemoryGate {
            recall: RecallMode::Manual,
            ..Default::default()
        };
        assert!(MemoryGate::compose(
            Some(manual),
            Some(GatePatch {
                recall: Some(RecallMode::Auto),
                ..Default::default()
            })
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn mount_spec_validation() -> Result<()> {
        assert_eq!(
            MountSpec::parse_str("alpha:doc.txt:bokeh")?,
            MountSpec {
                page: "alpha:doc.txt".into(),
                focus: FocusMode::Bokeh,
                beta: None
            }
        );
        assert_eq!(
            MountSpec::parse_str("alpha:doc.txt")?,
            MountSpec {
                page: "alpha:doc.txt".into(),
                focus: FocusMode::Sharp,
                beta: None
            }
        );
        assert_eq!(
            MountSpec::parse_str("abcd:sharp")?,
            MountSpec {
                page: "abcd".into(),
                focus: FocusMode::Sharp,
                beta: None
            }
        );
        for bad in ["", " ", ":sharp", "foo:", "a::b", "a:b:fuzzy", "a:b:c:sharp"] {
            assert!(MountSpec::parse_str(bad).is_err(), "{bad}");
        }
        let ok_obj = parse_json(r#"{"page":"alpha:a.txt","focus":"bokeh","beta":0.75}"#)?;
        assert_eq!(MountSpec::from_json(&ok_obj)?.beta, Some(0.75));
        for bad_json in [
            r#"{"page":"a","beta":-0.1}"#,
            r#"{"page":"a","focus":"off","beta":0.5}"#,
            r#"{"page":"a","focus":"blur"}"#,
            r#"{"page":"a","extra":1}"#,
            r#"{"page":""}"#,
        ] {
            assert!(
                MountSpec::from_json(&parse_json(bad_json)?).is_err(),
                "{bad_json}"
            );
        }
        Ok(())
    }

    #[test]
    fn model_gate_splitting() {
        let base = "/models/Qwen3-0.6B-Q8_0.gguf";
        assert_eq!(split_model_gate(base, base), None);
        assert_eq!(split_model_gate(&format!("{base}@off"), base), Some("off"));
        assert_eq!(
            split_model_gate(&format!("{base}@alpha_only"), base),
            Some("alpha_only")
        );
        assert_eq!(split_model_gate("Qwen3-0.6B-Q8_0@off", base), Some("off"));
        assert_eq!(split_model_gate("other@gate", base), Some("gate"));
        let at_base = "/models/org@v1.gguf";
        assert_eq!(split_model_gate(at_base, at_base), None);
        assert_eq!(
            split_model_gate(&format!("{at_base}@off"), at_base),
            Some("off")
        );
    }

    #[test]
    fn completion_request_validation_and_defaults() -> Result<()> {
        let req = parse_completion_request(&parse_json(r#"{"prompt":"Hello"}"#)?, 128)?;
        assert_eq!(req.temperature, 1.0);
        assert_eq!(req.top_p, 1.0);
        assert_eq!(req.n, 1);
        assert_eq!(req.max_tokens, 128);
        assert_eq!(req.logprobs, None);
        assert!(!req.echo && !req.stream);

        let zero = parse_completion_request(
            &parse_json(r#"{"prompt":"Hi","max_tokens":0,"logprobs":5,"stop":"END","n":2}"#)?,
            128,
        )?;
        assert_eq!(zero.max_tokens, 0);
        assert_eq!(zero.logprobs, Some(5));
        assert_eq!(zero.stop, vec!["END"]);
        assert_eq!(zero.n, 2);

        for bad in [
            r#"{}"#,
            r#"{"prompt":""}"#,
            r#"{"prompt":123}"#,
            r#"{"prompt":"x","temperature":-0.1}"#,
            r#"{"prompt":"x","top_p":0.0}"#,
            r#"{"prompt":"x","top_p":1.1}"#,
            r#"{"prompt":"x","n":0}"#,
            r#"{"prompt":"x","n":9}"#,
            r#"{"prompt":"x","max_tokens":4097}"#,
            r#"{"prompt":"x","logprobs":-1}"#,
            r#"{"prompt":"x","logprobs":21}"#,
            r#"{"prompt":"x","logprobs":1.5}"#,
            r#"{"prompt":"x","stop":[""]}"#,
            r#"{"prompt":"x","stop":["1","2","3","4","5","6","7","8","9"]}"#,
            r#"{"prompt":"x","unknown":true}"#,
            r#"{"prompt":"x","anamnesis":{"bogus":1}}"#,
        ] {
            assert!(
                parse_completion_request(&parse_json(bad)?, 128).is_err(),
                "{bad}"
            );
        }
        let too_big = format!(r#"{{"prompt":"{}"}}"#, "a".repeat(MAX_PROMPT_BYTES + 1));
        assert!(parse_completion_request(&parse_json(&too_big)?, 128).is_err());
        Ok(())
    }

    #[test]
    fn log_softmax_math_and_stops() -> Result<()> {
        // Numerically shifted huge logits verify exact f64 log-softmax.
        let logits = [1000.0f32, 1001.0f32, 999.0f32];
        let step = compute_step_logprob(&logits, 1, 3, 4, |id| Ok(format!("t{id}")))?;
        let sum_prob: f64 = step.top.iter().map(|(_, lp)| lp.exp()).sum();
        assert!((sum_prob - 1.0).abs() < 1e-12, "sum_prob={sum_prob}");
        assert_eq!(step.top[0].0, "t1");
        assert!((step.logprob - step.top[0].1).abs() < 1e-15);
        assert_eq!(step.text_offset, 4);

        let k0 = compute_step_logprob(&logits, 0, 0, 0, |id| Ok(format!("t{id}")))?;
        assert!(k0.top.is_empty());
        assert!(ChoiceLogprobs {
            steps: vec![k0],
            top_k: 0
        }
        .to_json()
        .get("top_logprobs")
        .is_some_and(|v| matches!(v, J::Null)));

        assert!(compute_step_logprob(&[], 0, 1, 0, |_| Ok("x".into())).is_err());
        assert!(compute_step_logprob(&[f32::NAN, 1.0], 1, 1, 0, |_| Ok("x".into())).is_err());
        assert!(compute_step_logprob(&[1.0], 2, 1, 0, |_| Ok("x".into())).is_err());

        let stops = vec!["END".to_string(), "STOP!".to_string()];
        assert_eq!(find_earliest_stop("abcSTENDSTOP!", &stops), Some(5));
        assert_eq!(stop_holdback_len("hello ST", &stops), 2);
        assert_eq!(stop_holdback_len("hello E", &stops), 1);
        assert_eq!(stop_holdback_len("hello Z", &stops), 0);
        Ok(())
    }

    #[test]
    fn holdback_buffer_preserves_offsets_and_strips_stop_tokens() {
        let lp = |tok: &str, off: usize| StepLogprob {
            token: tok.into(),
            logprob: -0.5,
            top: vec![(tok.into(), -0.5)],
            text_offset: off,
        };

        // Holdback then flush keeps exact offsets [0, 6, 7]
        let mut hb = HoldbackBuffer::default();
        let stops = vec![" Paris.ZZZZ".to_string()];
        hb.push(" Paris", vec![lp(" Paris", 0)]);
        assert_eq!(hb.take_safe(&stops), (String::new(), Vec::new(), false));
        hb.push(".", vec![lp(".", 6)]);
        assert_eq!(hb.take_safe(&stops), (String::new(), Vec::new(), false));
        hb.push(" The", vec![lp(" The", 7)]);
        let (emitted, steps, stopped) = hb.take_safe(&stops);
        assert!(!stopped);
        assert_eq!(emitted, " Paris. The");
        let offsets: Vec<usize> = steps.iter().map(|s| s.text_offset).collect();
        let toks: Vec<&str> = steps.iter().map(|s| s.token.as_str()).collect();
        assert_eq!(toks, [" Paris", ".", " The"]);
        assert_eq!(offsets, [0, 6, 7]);

        // Multi-token stop match strips "." prefix token so logprobs.tokens == choice.text
        let mut hb2 = HoldbackBuffer::default();
        let stops2 = vec![". The".to_string()];
        hb2.push(" Paris", vec![lp(" Paris", 0)]);
        hb2.push(".", vec![lp(".", 6)]);
        hb2.push(" The", vec![lp(" The", 7)]);
        let (emitted2, steps2, stopped2) = hb2.take_safe(&stops2);
        assert!(stopped2);
        assert_eq!(emitted2, " Paris");
        let joined: String = steps2.iter().map(|s| s.token.as_str()).collect();
        assert_eq!(joined, emitted2);

        // EOF flush preserves all held-back logprobs
        let mut hb3 = HoldbackBuffer::default();
        hb3.push(" Paris", vec![lp(" Paris", 0)]);
        hb3.push(".", vec![lp(".", 6)]);
        let (emitted3, steps3, stopped3) = hb3.flush_all(&stops);
        assert!(!stopped3);
        assert_eq!(emitted3, " Paris.");
        assert_eq!(steps3.len(), 2);
        assert_eq!(steps3[1].text_offset, 6);

        // Single token containing partial stop prefix snaps back instead of splitting
        let mut hb4 = HoldbackBuffer::default();
        let stops4 = vec![".ZZZ".to_string()];
        hb4.push(" Paris.", vec![lp(" Paris.", 0)]);
        assert_eq!(hb4.take_safe(&stops4), (String::new(), Vec::new(), false));
        hb4.push(" The", vec![lp(" The", 7)]);
        let (emitted4, steps4, stopped4) = hb4.take_safe(&stops4);
        assert!(!stopped4);
        assert_eq!(emitted4, " Paris. The");
        assert_eq!(steps4.len(), 2);
        assert_eq!(steps4[0].text_offset, 0);
        assert_eq!(steps4[1].text_offset, 7);
    }
}
