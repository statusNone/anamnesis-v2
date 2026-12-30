// SPDX-License-Identifier: MIT
//! CLI TOML schemas restricted to single-line strings and string arrays.
use std::collections::BTreeMap;
#[derive(Default)]
pub struct Settings {
    pub model_dirs: Option<Vec<String>>,
    pub default_model: Option<String>,
    pub profiles_dir: Option<String>,
    pub default_index_dirs: Option<Vec<String>>,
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

    fn fields(&mut self, mut value: impl FnMut(&str, &mut Self) -> Result<()>) -> Result<()> {
        loop {
            self.whitespace()?;
            if self.rest.is_empty() {
                return Ok(());
            }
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
            value(key, self)?;
            self.spaces();
            self.comment()?;
            if !self.rest.is_empty() && !self.take('\n') {
                return Err("unexpected text after value".into());
            }
        }
    }

    fn settings(&mut self) -> Result<Settings> {
        let mut s = Settings::default();
        self.fields(|key, p| {
            match key {
                "model_dirs" if s.model_dirs.is_none() => s.model_dirs = Some(p.array()?),
                "default_index_dirs" if s.default_index_dirs.is_none() => {
                    s.default_index_dirs = Some(p.array()?)
                }
                "default_model" if s.default_model.is_none() => s.default_model = Some(p.string()?),
                "profiles_dir" if s.profiles_dir.is_none() => s.profiles_dir = Some(p.string()?),
                "model_dirs" | "default_index_dirs" | "default_model" | "profiles_dir" => {
                    return Err(format!("duplicate key {key}"))
                }
                _ => return Err(format!("unknown key {key}")),
            }
            Ok(())
        })?;
        Ok(s)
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
}
