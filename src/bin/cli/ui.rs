use super::json::JsonValue as J;
use std::{
    env,
    io::{self, IsTerminal},
    path::Path,
};

pub fn color(disabled: bool) -> bool {
    terminal_color(disabled, io::stdout().is_terminal())
}
pub fn terminal_color(disabled: bool, tty: bool) -> bool {
    !disabled && tty && env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}
pub fn accent(s: &str, color: bool) -> String {
    if color {
        format!("\x1b[1;36m{s}\x1b[0m")
    } else {
        s.into()
    }
}
pub use super::config::table_text as safe;
pub fn path(p: &Path) -> String {
    let shortened = env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .and_then(|h| p.strip_prefix(h).ok())
        .map(|tail| Path::new("~").join(tail));
    safe(&shortened.as_deref().unwrap_or(p).to_string_lossy())
}
fn counted(n: &str, unit: &str) -> String {
    format!("{n} {unit}{}", if n == "1" { "" } else { "s" })
}
fn show(v: &J) -> String {
    match v {
        J::Null => "○".into(),
        J::Str(s) => safe(s),
        J::Bool(b) => if *b { "on" } else { "off" }.into(),
        J::Array(a) => a.iter().map(show).collect::<Vec<_>>().join(", "),
        v => v.to_json_string(),
    }
}
fn field(v: &J, k: &str) -> String {
    v.get(k).map(show).unwrap_or_default()
}
pub fn display(cmd: &str, v: &J, color: bool) {
    println!(
        "{}\n  ──────────────────────────────",
        accent(&format!("◈ anamnesis · {cmd}"), color)
    );
    let f = |k| field(v, k);
    match cmd {
        "status" => {
            let caps = f("backend_caps");
            let backend_line = if caps.is_empty() {
                f("backend")
            } else {
                format!("{} · {caps}", f("backend"))
            };
            let mut rows = vec![
                ("model", f("model_stem")),
                ("path", path(Path::new(&f("model")))),
                ("backend", backend_line),
            ];
            if let Some(J::Str(lib)) = v.get("backend_lib") {
                rows.push(("backend lib", path(Path::new(lib))));
            }
            rows.extend([
                ("context", f("ctx")),
                (
                    "memory",
                    format!(
                        "{} · {}",
                        counted(&f("indexed_docs"), "doc"),
                        counted(&f("indexed_packs"), "pack")
                    ),
                ),
                ("focus", f("pinned_page")),
                ("tabs", format!("{} open · {}", f("tab_count"), f("active_tab"))),
                ("last mounted", f("last_mounted_pages")),
                (
                    "saved",
                    format!(
                        "{} · {}",
                        counted(&f("band2_tokens_saved_total"), "token"),
                        counted(&f("turns"), "turn")
                    ),
                ),
                ("python", f("python_enabled")),
                (
                    "loom",
                    format!(
                        "{} · {}",
                        f("loom_enabled"),
                        counted(&f("gates_count"), "gate")
                    ),
                ),
                (
                    "paging",
                    v.get("pagination")
                        .map(|p| {
                            format!(
                                "{} · max_hops={} · {} · min_z={}",
                                field(p, "enabled"),
                                field(p, "max_hops"),
                                field(p, "header_style"),
                                field(p, "min_z"),
                            )
                        })
                        .unwrap_or_else(|| "off".into()),
                ),
                (
                    "routing",
                    format!(
                        "jepa={} · rosetta={} · compass={} · telemetry={}",
                        f("jepa_v5_loaded"),
                        f("rosetta_loaded"),
                        f("compass_attached"),
                        f("telemetry_enabled"),
                    ),
                ),
                ("tap", format!("{} · {}", f("tap_enabled"), f("tap_socket"))),
                ("system", f("system_prompt")),
            ]);
            for (label, value) in rows {
                println!("  {label:<14}  {value}");
            }
        }
        "find" => {
            if let Some(refreshed) = v
                .get("refreshed")
                .and_then(J::as_array)
                .filter(|a| !a.is_empty())
            {
                let names = refreshed.iter().map(show).collect::<Vec<_>>().join(", ");
                println!("  ↻ refreshed {names}");
            }
            println!(
                "  void {} · {}",
                format_args!(
                    "{:.3}",
                    v.get("void_score").and_then(J::as_f64).unwrap_or(0.)
                ),
                if v.get("skipped") == Some(&J::Bool(true)) {
                    "skip"
                } else {
                    "mount"
                }
            );
            for (i, row) in v
                .get("candidates")
                .and_then(J::as_array)
                .into_iter()
                .flatten()
                .enumerate()
            {
                let score = match row.get("score") {
                    Some(J::Number(n)) => *n,
                    _ => 0.,
                };
                let n = (score.clamp(0., 1.) * 5.).round() as usize;
                println!(
                    "  {}  {}{}  {:>7.3}  {}  [{}..{}]  {}",
                    if i == 0 { "●" } else { "◐" },
                    "▓".repeat(n),
                    "░".repeat(5 - n),
                    score,
                    field(row, "doc"),
                    field(row, "start"),
                    field(row, "end"),
                    field(row, "pointer_id")
                );
            }
        }
        "packs" | "models" => {
            if let Some(rows) = v.as_array() {
                if rows.is_empty() {
                    println!("  ○ empty");
                }
                for r in rows {
                    if cmd == "packs" {
                        println!(
                            "  {:<12}  {}  ·  {}",
                            field(r, "id"),
                            counted(&field(r, "docs"), "doc"),
                            field(r, "doc_names")
                        );
                    } else {
                        println!(
                            "  {:<36} {:>12} bytes  ·  {}",
                            field(r, "stem"),
                            field(r, "size_bytes"),
                            path(Path::new(&field(r, "path")))
                        );
                    }
                }
            }
        }
        "ingest" | "index" => println!(
            "  ✓ ingested {} from {} · {} · indexed_docs={}",
            counted(&f("ingested_files"), "file"),
            path(Path::new(&f("source"))),
            f("pack_id"),
            f("indexed_docs")
        ),
        _ => {
            if let J::Object(items) = v {
                for (k, v) in items {
                    println!("  {:<14}  {}", safe(k), show(v));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_home_does_not_prefix_relative_path() {
        fn format_with_home(p: &Path, home: Option<&std::ffi::OsStr>) -> String {
            let shortened = home
                .filter(|h| !h.is_empty())
                .and_then(|h| p.strip_prefix(h).ok())
                .map(|tail| Path::new("~").join(tail));
            safe(&shortened.as_deref().unwrap_or(p).to_string_lossy())
        }
        assert_eq!(format_with_home(Path::new("foo"), Some("".as_ref())), "foo");
        assert_eq!(
            format_with_home(Path::new("/home/u/foo"), Some("/home/u".as_ref())),
            "~/foo"
        );
    }
}
