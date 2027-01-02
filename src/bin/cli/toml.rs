// SPDX-License-Identifier: MIT
//! CLI TOML schemas restricted to single-line strings, booleans, integers, floats,
//! string arrays, `[pagination]`, and `[gates.<name>]` tables.
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaginationSettings {
    pub enabled: Option<bool>,
    pub max_hops: Option<u64>,
    pub header_style: Option<String>,
    pub min_z: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BankSettings {
    pub file: Option<String>,
    pub default: Option<String>,
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TelemetrySettings {
    pub log_states: Option<bool>,
    pub path: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetrievalSettings {
    pub hybrid_lexical: Option<bool>,
    pub rosetta: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GateSettings {
    pub recall: Option<String>,
    pub allow: Option<Vec<String>>,
    pub deny: Option<Vec<String>>,
    pub mounts: Option<Vec<String>>,
    pub trace: Option<bool>,
}

#[derive(Default)]
pub struct Settings {
    pub model_dirs: Option<Vec<String>>,
    pub default_model: Option<String>,
    pub profiles_dir: Option<String>,
    pub default_index_dirs: Option<Vec<String>>,
    pub loom: Option<bool>,
    pub backend_lib: Option<String>,
    pub backend_symbol: Option<String>,
    pub backend_loops: Option<u64>,
    pub pagination: Option<PaginationSettings>,
    pub bank: Option<BankSettings>,
    pub telemetry: Option<TelemetrySettings>,
    pub retrieval: Option<RetrievalSettings>,
    pub wsig_layer_pinned: Option<bool>,
    pub gates: BTreeMap<String, GateSettings>,
}

struct Parser<'a> {
    rest: &'a str,
    line: usize,
}

type Result<T> = std::result::Result<T, String>;

pub fn parse(input: &str) -> Result<Settings> {
    let normalized = input.replace("\r\n", "\n");
    let mut p = Parser {
        rest: &normalized,
        line: 1,
    };
    p.settings().map_err(|e| format!("line {}: {e}", p.line))
}

pub fn receipt_fields(input: &str) -> Result<BTreeMap<String, String>> {
    let normalized = input.replace("\r\n", "\n");
    let mut parser = Parser {
        rest: &normalized,
        line: 1,
    };
    let mut fields = BTreeMap::new();
    parser
        .fields(|key, p| {
            if !matches!(
                key,
                "repo_dir" | "fovea_kv_dir" | "prefix" | "backend" | "installed_sha"
            ) {
                return Err(format!("unknown receipt key {key}"));
            }
            let value = p.string()?;
            if value.chars().any(char::is_control) {
                return Err(format!("control character in {key}"));
            }
            if fields.insert(key.to_owned(), value).is_some() {
                return Err(format!("duplicate receipt key {key}"));
            }
            Ok(())
        })
        .map_err(|e| format!("receipt line {}: {e}", parser.line))?;
    Ok(fields)
}

impl Parser<'_> {
    fn take(&mut self, prefix: char) -> bool {
        if let Some(rest) = self.rest.strip_prefix(prefix) {
            self.rest = rest;
            self.line += usize::from(prefix == '\n');
            true
        } else {
            false
        }
    }

    fn spaces(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t']);
    }

    fn comment(&mut self) -> Result<()> {
        if self.take('#') {
            let (comment, tail) = self
                .rest
                .split_at(self.rest.find('\n').unwrap_or(self.rest.len()));
            if comment.chars().any(forbidden) {
                return Err("control character in comment".into());
            }
            self.rest = tail;
        }
        Ok(())
    }

    fn whitespace(&mut self) -> Result<()> {
        loop {
            self.spaces();
            self.comment()?;
            if !self.take('\n') {
                return Ok(());
            }
        }
    }

    fn next(&mut self) -> Result<char> {
        let c = self.rest.chars().next().ok_or("unexpected end of input")?;
        self.rest = &self.rest[c.len_utf8()..];
        Ok(c)
    }

    fn escape(&mut self) -> Result<char> {
        Ok(match self.next()? {
            '\\' => '\\',
            '"' => '"',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'b' => '\u{8}',
            'f' => '\u{c}',
            kind @ ('u' | 'U') => {
                let width = if kind == 'u' { 4 } else { 8 };
                let digits = self
                    .rest
                    .get(..width)
                    .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or("invalid Unicode escape")?;
                self.rest = &self.rest[width..];
                u32::from_str_radix(digits, 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or("invalid Unicode scalar")?
            }
            _ => return Err("invalid string escape".into()),
        })
    }

    fn string(&mut self) -> Result<String> {
        let quote = self.next()?;
        if !matches!(quote, '"' | '\'') {
            return Err("expected a quoted string".into());
        }
        let mut value = String::new();
        loop {
            let c = self.next().map_err(|_| "unclosed string")?;
            if c == quote {
                return Ok(value);
            }
            if forbidden(c) {
                return Err("control character or newline in string".into());
            }
            value.push(if c == '\\' && quote == '"' {
                self.escape()?
            } else {
                c
            });
        }
    }

    fn array(&mut self) -> Result<Vec<String>> {
        if !self.take('[') {
            return Err("expected string array".into());
        }
        let mut items = Vec::new();
        loop {
            self.whitespace()?;
            if self.take(']') {
                return Ok(items);
            }
            items.push(self.string()?);
            self.whitespace()?;
            if self.take(']') {
                return Ok(items);
            }
            if !self.take(',') {
                return Err("expected comma or closing bracket".into());
            }
        }
    }

    fn boolean(&mut self) -> Result<bool> {
        if let Some(rest) = self.rest.strip_prefix("true") {
            self.rest = rest;
            Ok(true)
        } else if let Some(rest) = self.rest.strip_prefix("false") {
            self.rest = rest;
            Ok(false)
        } else {
            Err("expected boolean true or false".into())
        }
    }

    fn uint(&mut self) -> Result<u64> {
        let end = self
            .rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(self.rest.len());
        if end == 0 {
            return Err("expected unsigned integer".into());
        }
        let (digits, rest) = self.rest.split_at(end);
        let value = digits
            .parse::<u64>()
            .map_err(|_| "unsigned integer out of range")?;
        self.rest = rest;
        Ok(value)
    }

    fn float(&mut self) -> Result<f64> {
        let bytes = self.rest.as_bytes();
        let mut i = 0;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let int_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == int_start {
            return Err("expected finite float".into());
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            let frac_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == frac_start {
                return Err("expected digits after decimal point".into());
            }
        }
        if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
            i += 1;
            if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                i += 1;
            }
            let exp_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == exp_start {
                return Err("expected digits in float exponent".into());
            }
        }
        let token = &self.rest[..i];
        let value = token
            .parse::<f64>()
            .map_err(|_| "float value out of range")?;
        if !value.is_finite() {
            return Err("expected finite float".into());
        }
        self.rest = &self.rest[i..];
        Ok(value)
    }

    fn table_header(&mut self) -> Result<String> {
        if !self.take('[') {
            return Err("expected '['".into());
        }
        self.spaces();
        let end = self
            .rest
            .find(']')
            .ok_or("unclosed table header")?;
        let name = self.rest[..end].trim_matches([' ', '\t']);
        if name.is_empty() || name.chars().any(forbidden) {
            return Err("invalid table header".into());
        }
        let name = name.to_owned();
        self.rest = &self.rest[end + 1..];
        self.spaces();
        self.comment()?;
        if !self.rest.is_empty() && !self.take('\n') {
            return Err("unexpected text after table header".into());
        }
        Ok(name)
    }

    fn parse_key_eq(&mut self) -> Result<String> {
        let end = self
            .rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(self.rest.len());
        let (key, rest) = self.rest.split_at(end);
        self.rest = rest;
        self.spaces();
        if key.is_empty() || !self.take('=') {
            return Err("expected key = value".into());
        }
        self.spaces();
        Ok(key.to_owned())
    }

    fn finish_line(&mut self) -> Result<()> {
        self.spaces();
        self.comment()?;
        if !self.rest.is_empty() && !self.take('\n') {
            return Err("unexpected text after value".into());
        }
        Ok(())
    }

    fn fields(&mut self, mut value: impl FnMut(&str, &mut Self) -> Result<()>) -> Result<()> {
        loop {
            self.whitespace()?;
            if self.rest.is_empty() {
                return Ok(());
            }
            let key = self.parse_key_eq()?;
            value(&key, self)?;
            self.finish_line()?;
        }
    }

    fn settings(&mut self) -> Result<Settings> {
        enum Table {
            Root,
            Pagination,
            Bank,
            Telemetry,
            Retrieval,
            Gate(String),
        }
        let mut s = Settings::default();
        let mut current = Table::Root;
        loop {
            self.whitespace()?;
            if self.rest.is_empty() {
                return Ok(s);
            }
            if self.rest.starts_with('[') {
                let header = self.table_header()?;
                if header == "pagination" {
                    if s.pagination.is_some() {
                        return Err("duplicate table [pagination]".into());
                    }
                    s.pagination = Some(PaginationSettings::default());
                    current = Table::Pagination;
                    continue;
                }
                if header == "bank" {
                    if s.bank.is_some() {
                        return Err("duplicate table [bank]".into());
                    }
                    s.bank = Some(BankSettings::default());
                    current = Table::Bank;
                    continue;
                }
                if header == "retrieval" {
                    if s.retrieval.is_some() {
                        return Err("duplicate table [retrieval]".into());
                    }
                    s.retrieval = Some(RetrievalSettings::default());
                    current = Table::Retrieval;
                    continue;
                }
                if header == "telemetry" {
                    if s.telemetry.is_some() {
                        return Err("duplicate table [telemetry]".into());
                    }
                    s.telemetry = Some(TelemetrySettings::default());
                    current = Table::Telemetry;
                    continue;
                }
                let Some(name) = header.strip_prefix("gates.") else {
                    return Err(format!("unknown table [{header}]"));
                };
                super::loom::validate_gate_name(name)?;
                if s.gates.contains_key(name) {
                    return Err(format!("duplicate gate table [gates.{name}]"));
                }
                s.gates.insert(name.to_owned(), GateSettings::default());
                current = Table::Gate(name.to_owned());
                continue;
            }
            let key = self.parse_key_eq()?;
            match &current {
                Table::Pagination => {
                    let pag = s
                        .pagination
                        .as_mut()
                        .ok_or("missing pagination table state")?;
                    match key.as_str() {
                        "enabled" if pag.enabled.is_none() => pag.enabled = Some(self.boolean()?),
                        "max_hops" if pag.max_hops.is_none() => pag.max_hops = Some(self.uint()?),
                        "header_style" if pag.header_style.is_none() => {
                            pag.header_style = Some(self.string()?)
                        }
                        "min_z" if pag.min_z.is_none() => pag.min_z = Some(self.float()?),
                        "enabled" | "max_hops" | "header_style" | "min_z" => {
                            return Err(format!("duplicate key {key} in [pagination]"))
                        }
                        _ => return Err(format!("unknown key {key} in [pagination]")),
                    }
                }
                Table::Bank => {
                    let bank = s.bank.as_mut().ok_or("missing bank table state")?;
                    match key.as_str() {
                        "file" if bank.file.is_none() => bank.file = Some(self.string()?),
                        "default" if bank.default.is_none() => {
                            bank.default = Some(self.string()?)
                        }
                        "strict" if bank.strict.is_none() => bank.strict = Some(self.boolean()?),
                        "file" | "default" | "strict" => {
                            return Err(format!("duplicate key {key} in [bank]"))
                        }
                        _ => return Err(format!("unknown key {key} in [bank]")),
                    }
                }
                Table::Telemetry => {
                    let tel = s.telemetry.as_mut().ok_or("missing telemetry table state")?;
                    match key.as_str() {
                        "log_states" if tel.log_states.is_none() => {
                            tel.log_states = Some(self.boolean()?)
                        }
                        "path" if tel.path.is_none() => tel.path = Some(self.string()?),
                        "log_states" | "path" => {
                            return Err(format!("duplicate key {key} in [telemetry]"))
                        }
                        _ => return Err(format!("unknown key {key} in [telemetry]")),
                    }
                }
                Table::Retrieval => {
                    let retrieval = s
                        .retrieval
                        .as_mut()
                        .ok_or("missing retrieval table state")?;
                    match key.as_str() {
                        "hybrid_lexical" if retrieval.hybrid_lexical.is_none() => {
                            retrieval.hybrid_lexical = Some(self.boolean()?)
                        }
                        "hybrid_lexical" => {
                            return Err(format!("duplicate key {key} in [retrieval]"))
                        }
                        "rosetta" if retrieval.rosetta.is_none() => {
                            retrieval.rosetta = Some(self.boolean()?)
                        }
                        "rosetta" => {
                            return Err(format!("duplicate key {key} in [retrieval]"))
                        }
                        _ => return Err(format!("unknown key {key} in [retrieval]")),
                    }
                }
                Table::Gate(gate_name) => {
                    let gate = s
                        .gates
                        .get_mut(gate_name.as_str())
                        .ok_or_else(|| format!("missing gate state for {gate_name}"))?;
                    match key.as_str() {
                        "recall" if gate.recall.is_none() => gate.recall = Some(self.string()?),
                        "allow" if gate.allow.is_none() => gate.allow = Some(self.array()?),
                        "deny" if gate.deny.is_none() => gate.deny = Some(self.array()?),
                        "mounts" if gate.mounts.is_none() => gate.mounts = Some(self.array()?),
                        "trace" if gate.trace.is_none() => gate.trace = Some(self.boolean()?),
                        "recall" | "allow" | "deny" | "mounts" | "trace" => {
                            return Err(format!("duplicate key {key} in [gates.{gate_name}]"))
                        }
                        _ => return Err(format!("unknown key {key} in [gates.{gate_name}]")),
                    }
                }
                Table::Root => match key.as_str() {
                    "model_dirs" if s.model_dirs.is_none() => s.model_dirs = Some(self.array()?),
                    "default_index_dirs" if s.default_index_dirs.is_none() => {
                        s.default_index_dirs = Some(self.array()?)
                    }
                    "default_model" if s.default_model.is_none() => {
                        s.default_model = Some(self.string()?)
                    }
                    "profiles_dir" if s.profiles_dir.is_none() => {
                        s.profiles_dir = Some(self.string()?)
                    }
                    "loom" if s.loom.is_none() => s.loom = Some(self.boolean()?),
                    "backend_lib" if s.backend_lib.is_none() => {
                        s.backend_lib = Some(self.string()?)
                    }
                    "backend_symbol" if s.backend_symbol.is_none() => {
                        s.backend_symbol = Some(self.string()?)
                    }
                    "backend_loops" if s.backend_loops.is_none() => {
                        s.backend_loops = Some(self.uint()?)
                    }
                    "wsig_layer_pinned" if s.wsig_layer_pinned.is_none() => {
                        s.wsig_layer_pinned = Some(self.boolean()?)
                    }
                    "model_dirs"
                    | "default_index_dirs"
                    | "default_model"
                    | "profiles_dir"
                    | "loom"
                    | "backend_lib"
                    | "backend_symbol"
                    | "backend_loops"
                    | "wsig_layer_pinned" => return Err(format!("duplicate key {key}")),
                    _ => return Err(format!("unknown key {key}")),
                },
            }
            self.finish_line()?;
        }
    }
}

fn forbidden(c: char) -> bool {
    (c < ' ' && c != '\t') || c == '\u{7f}'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_arrays_and_comments() -> Result<()> {
        let settings = parse(
            r#"# initial comment
model_dirs = [ "line\n\t\b\f\r", # comment
    'a\path#1', "\u2603\U0001F41F", "\\\"", ]
default_model = "model#1" # trailing
profiles_dir = 'raw "quotes"'
default_index_dirs = []
"#,
        )?;
        assert_eq!(
            settings.model_dirs.unwrap_or_default(),
            ["line\n\t\u{8}\u{c}\r", r"a\path#1", "☃🐟", "\\\""]
        );
        assert_eq!(settings.default_model.as_deref(), Some("model#1"));
        assert_eq!(settings.profiles_dir.as_deref(), Some("raw \"quotes\""));
        Ok(())
    }

    #[test]
    fn malformed_values_fail_with_line_numbers() {
        for input in [
            "model_dirs = 'x'",
            "model_dirs=[",
            "model_dirs=['a' 'b']",
            "model_dirs=[1]",
            "default_model=[]",
            "default_model='unclosed",
            "profiles_dir=\"raw\u{01}\"",
            "default_model = 'a' junk",
            " = 'x'",
            "unknown = 'x'",
            r#"default_model="\x20""#,
            r#"default_model="\ud800""#,
            r#"default_model="\U00110000""#,
            r#"default_model="\uabc""#,
            "default_model='a'\n default_model='b'",
        ] {
            let line = if input.contains('\n') { 3 } else { 2 };
            assert!(
                matches!(parse(&format!("# comment\n{input}")),Err(e) if e.starts_with(&format!("line {line}:"))),
                "{input}"
            );
        }
    }

    #[test]
    fn loom_and_named_gates() -> Result<()> {
        let s = parse(
            r#"
loom = true

[gates.alpha_only]
recall = "auto"
allow = ["alpha"]
deny = ["alpha:secret.txt"]
mounts = ["alpha:doc1.txt", "alpha:doc2.txt:bokeh", "pack1:x:sharp"]
trace = true

[gates.manual-1]
recall = "manual"
allow = []
"#,
        )?;
        assert_eq!(s.loom, Some(true));
        let alpha = s.gates.get("alpha_only").ok_or("missing alpha_only")?;
        assert_eq!(alpha.recall.as_deref(), Some("auto"));
        assert_eq!(alpha.allow.as_deref(), Some(&["alpha".to_string()][..]));
        assert_eq!(
            alpha.deny.as_deref(),
            Some(&["alpha:secret.txt".to_string()][..])
        );
        assert_eq!(alpha.trace, Some(true));
        assert_eq!(alpha.mounts.as_ref().map(Vec::len), Some(3));
        assert_eq!(
            s.gates.get("manual-1").and_then(|g| g.recall.as_deref()),
            Some("manual")
        );

        for bad in [
            "loom = 'true'",
            "loom = true\nloom = false",
            "[gates.off]\nrecall = 'off'",
            "[gates.Bad]\nrecall = 'auto'",
            "[gates.-bad]\nrecall = 'auto'",
            "[gates.a]\n[gates.a]",
            "[other]\nx = 'y'",
            "[gates.a]\nunknown = 'x'",
            "[gates.a]\ntrace = 'yes'",
            "[gates.a]\nrecall = 'auto'\nrecall = 'off'",
            &format!("[gates.{}]\nrecall = 'auto'", "a".repeat(49)),
        ] {
            assert!(parse(bad).is_err(), "expected error for:\n{bad}");
        }
        assert!(receipt_fields("[gates.a]\n").is_err());
        Ok(())
    }

    #[test]
    fn pagination_table_parsing_and_validation() -> Result<()> {
        assert!(parse("loom = false\n")?.pagination.is_none());
        let s = parse(
            r#"
[pagination]
enabled = true
max_hops = 3
header_style = "calm_closeness"
min_z = -0.25
"#,
        )?;
        let pag = s.pagination.ok_or("missing pagination")?;
        assert_eq!(pag.enabled, Some(true));
        assert_eq!(pag.max_hops, Some(3));
        assert_eq!(pag.header_style.as_deref(), Some("calm_closeness"));
        assert_eq!(pag.min_z, Some(-0.25));

        let int_and_exp = parse(
            r#"
[pagination]
enabled = false
header_style = "plain"
min_z = 0
"#,
        )?;
        assert_eq!(int_and_exp.pagination.and_then(|p| p.min_z), Some(0.0));
        let exp = parse("[pagination]\nmin_z = 1.5e-2\n")?;
        assert_eq!(exp.pagination.and_then(|p| p.min_z), Some(0.015));

        for bad in [
            "[pagination]\n[pagination]\n",
            "[pagination]\nenabled = true\nenabled = false\n",
            "[pagination]\nunknown = 1\n",
            "[pagination]\nenabled = 'yes'\n",
            "[pagination]\nmax_hops = -1\n",
            "[pagination]\nmin_z = nan\n",
            "[pagination]\nmin_z = inf\n",
            "[pagination]\nmin_z = -inf\n",
            "[pagination]\nmin_z = 1.\n",
            "[pagination]\nmin_z = .5\n",
            "[pagination]\nmin_z = 1e\n",
        ] {
            assert!(parse(bad).is_err(), "expected error for:\n{bad}");
        }
        assert!(parse("[retrieval]\n")?.retrieval.unwrap().hybrid_lexical.is_none());
        assert_eq!(
            parse("[retrieval]\nhybrid_lexical = true\n")?
                .retrieval
                .and_then(|r| r.hybrid_lexical),
            Some(true)
        );
        assert_eq!(
            parse("[retrieval]\nrosetta = true\n")?
                .retrieval
                .and_then(|r| r.rosetta),
            Some(true)
        );
        for bad in [
            "[retrieval]\n[retrieval]\n",
            "[retrieval]\nhybrid_lexical = true\nhybrid_lexical = false\n",
            "[retrieval]\nrosetta = true\nrosetta = false\n",
            "[retrieval]\nhybrid_lexical = 'yes'\n",
            "[retrieval]\nunknown = true\n",
        ] {
            assert!(parse(bad).is_err(), "expected error for:\n{bad}");
        }
        Ok(())
    }
}
