use super::{
    backend_lib,
    config::{expand, Config},
    engine::Engine,
    json::JsonValue as J,
    scratch, tap, Result, DEFAULT_TAP_DGRAM_SOCKET,
};
use anamnesis_v2::{PackPointerId, SourceRef, ViewportConfig};
use std::path::Path;

pub fn obj<const N: usize>(fields: [(&str, J); N]) -> J {
    J::obj(fields.into_iter().map(|(k, v)| (k.into(), v)).collect())
}
pub fn method(cmd: &str) -> Option<&'static str> {
    match cmd {
        "packs" | "models" | "status" => Some("GET"),
        "mount" | "unmount" | "tap" | "index" | "ingest" | "find" | "model" | "system"
        | "python" => Some("POST"),
        _ => None,
    }
}
fn pointer(e: &Engine, id: &PackPointerId) -> String {
    let name = e
        .lib
        .catalog
        .pack(&id.pack_id)
        .and_then(|p| p.index().get(&id.pointer_id))
        .and_then(|r| match &r.source {
            SourceRef::LocalFile { rel_path, .. } => Some(rel_path.clone()),
            _ => None,
        })
        .unwrap_or_else(|| id.pointer_id.to_hex());
    format!("{}:{name}", id.pack_id)
}
pub fn execute(e: &mut Engine, c: &Config, cmd: &str, body: &J) -> Result<J> {
    let keys: &[&str] = match cmd {
        "mount" => &["target"],
        "model" => &["model"],
        "system" => &["prompt"],
        "index" => &["dir"],
        "ingest" => &["path"],
        "find" => &["query"],
        "tap" => &["enabled", "socket"],
        "python" => &["enabled"],
        _ => &[],
    };
    let J::Object(fields) = body else {
        return Err("expected JSON object".into());
    };
    let mut seen = std::collections::BTreeSet::new();
    for (key, _) in fields {
        if !keys.contains(&key.as_str()) || !seen.insert(key) {
            return Err(format!("unexpected or duplicate field {key:?}").into());
        }
    }
    let string = |key: &str| -> Result<&str> {
        body.get(key)
            .and_then(J::as_str)
            .filter(|s| !s.trim().is_empty() && !s.contains('\0'))
            .ok_or_else(|| format!("expected nonempty string {key}").into())
    };
    let enabled = || {
        body.get("enabled")
            .and_then(J::as_bool)
            .ok_or("expected boolean enabled")
    };
    let pin = |e: &Engine| {
        e.lib
            .pin
            .as_ref()
            .map(|id| J::str(pointer(e, id)))
            .unwrap_or(J::Null)
    };
    Ok(match cmd {
        "status" => obj([
            ("model", J::str(&e.opts.model)),
            (
                "model_stem",
                J::str(
                    Path::new(&e.opts.model)
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy(),
                ),
            ),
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
            ("ctx", J::uint(e.opts.ctx.into())),
            (
                "indexed_packs",
                J::uint(e.lib.catalog.mounted_packs().count() as u64),
            ),
            ("indexed_docs", J::uint(e.lib.count() as u64)),
            ("pinned_page", pin(e)),
            (
                "last_mounted_pages",
                J::arr(e.last_pages.iter().map(J::str).collect()),
            ),
            (
                "active_tab",
                e.tabs
                    .active()
                    .map(|t| J::str(&t.session_id))
                    .unwrap_or(J::Null),
            ),
            ("tab_count", J::uint(e.tabs.len() as u64)),
            ("tabs", e.tabs_json()),
            ("band2_tokens_saved_total", J::uint(e.saved)),
            ("turns", J::uint(e.turns)),
            ("python_enabled", J::Bool(e.opts.python)),
            ("loom_enabled", J::Bool(e.opts.loom)),
            ("direct_paging_enabled", J::Bool(e.opts.direct_paging)),
            (
                "pagination",
                obj([
                    ("enabled", J::Bool(e.opts.direct_paging)),
                    (
                        "max_hops",
                        J::uint(e.opts.direct_paging_cfg.max_hops as u64),
                    ),
                    (
                        "header_style",
                        J::str(e.opts.direct_paging_cfg.header_style.as_str()),
                    ),
                    ("min_z", J::num(f64::from(e.opts.direct_paging_cfg.min_z))),
                    (
                        "last",
                        e.last_paging
                            .as_ref()
                            .map(|p| p.to_json())
                            .unwrap_or(J::Null),
                    ),
                ]),
            ),
            ("gates_count", J::uint(c.gates.len() as u64)),
            (
                "gate_names",
                J::arr(c.gates.keys().map(J::str).collect()),
            ),
            ("tap_enabled", J::Bool(e.tap.is_some())),
            (
                "tap_socket",
                e.opts.tap.as_ref().map(J::str).unwrap_or(J::Null),
            ),
            ("system_prompt", J::str(&e.opts.system)),
        ]),
        "packs" => J::arr(
            e.lib
                .catalog
                .mounted_packs()
                .map(|p| {
                    obj([
                        ("id", J::str(p.id())),
                        ("docs", J::uint(p.index().len() as u64)),
                        (
                            "doc_names",
                            J::arr(
                                p.index()
                                    .records()
                                    .iter()
                                    .map(|r| match &r.source {
                                        SourceRef::LocalFile { rel_path, .. } => J::str(rel_path),
                                        _ => J::str(r.pointer_id.to_hex()),
                                    })
                                    .collect(),
                            ),
                        ),
                    ])
                })
                .collect(),
        ),
        "models" => {
            let default = c.resolve(None).ok();
            J::arr(
                c.discover()
                    .into_iter()
                    .map(|m| {
                        obj([
                            ("stem", J::str(m.stem)),
                            ("size_bytes", J::uint(m.bytes)),
                            ("path", J::str(m.path.to_string_lossy())),
                            (
                                "dir",
                                J::str(m.path.parent().unwrap_or(Path::new(".")).to_string_lossy()),
                            ),
                            ("is_default", J::Bool(default.as_ref() == Some(&m.path))),
                        ])
                    })
                    .collect(),
            )
        }
        "find" => {
            let q = string("query")?;
            let (hits, sig) = e.lib.rank(&mut e.kv, q)?;
            let skipped = e.lib.pin.is_none()
                && (hits.is_empty() || sig.is_void(-0.15) || sig.bm25_peak <= 0.);
            let mut rows = Vec::new();
            for h in hits {
                let vp = e.lib.catalog.materialize_viewport(
                    &h.id,
                    q,
                    None,
                    ViewportConfig::default(),
                )?;
                rows.push(obj([
                    ("doc", J::str(pointer(e, &h.id))),
                    ("pointer_id", J::str(h.id.pointer_id.to_hex())),
                    ("score", J::num(h.z_score)),
                    ("start", J::uint(vp.state.center_start)),
                    ("end", J::uint(vp.state.center_end)),
                ]));
            }
            obj([
                ("candidates", J::arr(rows)),
                ("void_score", J::num(sig.void_score.into())),
                ("skipped", J::Bool(skipped)),
            ])
        }
        "mount" => {
            let prev_pin = e.lib.pin.clone();
            e.lib.pin(&mut e.kv, string("target")?)?;
            if let Err(err) = e.record_pinned_tab() {
                e.lib.pin = prev_pin;
                return Err(err);
            }
            obj([("pinned", pin(e))])
        }
        "unmount" => {
            e.kv.stream_reset()?;
            e.kv.pool_clear()?;
            e.lib.pin = None;
            obj([("pinned", J::Null)])
        }
        "ingest" | "index" => {
            let dir = cmd == "index";
            let path = expand(string(if dir { "dir" } else { "path" })?)?;
            let before = e.lib.count();
            e.lib.ingest(&mut e.kv, &path, dir)?;
            let source = path.to_string_lossy().into_owned();
            e.sources.push((path, dir));
            obj([
                ("source", J::str(source)),
                ("ingested_files", J::uint((e.lib.count() - before) as u64)),
                ("indexed_docs", J::uint(e.lib.count() as u64)),
                (
                    "pack_id",
                    J::str(format!("pack{}", e.lib.catalog.mounted_packs().count())),
                ),
            ])
        }
        "model" => {
            let requested = string("model")?;
            let model_str =
                super::resolve_model_for_backend(c, Some(requested), e.opts.backend_lib.is_some())?;
            let mut opts = e.opts.clone();
            if let Some(canon) = e.backend_lib_display() {
                opts.backend_lib = Some(canon.to_owned());
            }
            opts.model = model_str;
            opts.profiles_dir = c.profiles_dir.clone();
            let mut next = Engine::open(opts)?;
            for (p, dir) in &e.sources {
                next.lib.ingest(&mut next.kv, p, *dir)?;
            }
            next.sources = e.sources.clone();
            next.tabs = e.tabs.clone();
            next.tab_pointers = e.tab_pointers.clone();
            next.turns = e.turns;
            next.saved = e.saved;
            *e = next;
            obj([("model", J::str(&e.opts.model))])
        }
        "system" => {
            let prompt = string("prompt")?;
            e.kv.stream_reset()?;
            e.kv.pool_clear()?;
            e.opts.system = prompt.into();
            obj([("system_prompt", J::str(prompt))])
        }
        "python" => {
            let on = enabled()?;
            if on {
                scratch::python("pass")?;
            }
            e.opts.python = on;
            obj([("python_enabled", J::Bool(on))])
        }
        "tap" => {
            let on = enabled()?;
            let path = if body.get("socket").is_some() {
                string("socket")?
            } else {
                DEFAULT_TAP_DGRAM_SOCKET
            };
            let expanded = expand(path)?;
            let path = expanded.to_str().ok_or("socket path requires UTF-8")?;
            e.tap = if on {
                let backend_name = e.kv.backend_name();
                let fallback = e
                    .backend_lib_display()
                    .map(|_| backend_name.as_str());
                Some(tap::Tap::new(
                    path,
                    &e.opts.model,
                    e.kv.model_info()?,
                    fallback,
                )?)
            } else {
                None
            };
            e.opts.tap = on.then(|| path.into());
            obj([
                ("tap_enabled", J::Bool(on)),
                (
                    "tap_socket",
                    e.opts.tap.as_ref().map(J::str).unwrap_or(J::Null),
                ),
            ])
        }
        _ => return Err("unknown control command".into()),
    })
}
