use super::{
    backend_lib,
    config::{expand, Config},
    engine::Engine,
    json::JsonValue as J,
    scratch, tap, Result, DEFAULT_TAP_DGRAM_SOCKET,
};
use anamnesis_v2::{
    validate_bank_id, Bank, PackPointerId, PlacementReport, SourceRef, ViewportConfig,
};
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
        "index" => &["dir", "bank", "temp"],
        "ingest" => &["path", "bank", "temp"],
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
            ("hybrid_lexical", J::Bool(e.lib.hybrid_lexical)),
            ("bank_strict", J::Bool(e.lib.bank_strict)),
            (
                "bank_v2",
                e.lib
                    .bank_v2_stats
                    .as_ref()
                    .map(|s| {
                        obj([
                            ("schema_version", J::num(s.schema_version as f64)),
                            ("active_basins", J::uint(s.active_basins as u64)),
                            ("inbox_basins", J::uint(s.inbox_basins as u64)),
                            (
                                "pointer_basin_edges",
                                J::uint(s.pointer_basin_edges as u64),
                            ),
                            ("basin_bridges", J::uint(s.basin_bridges as u64)),
                            ("pointer_bridges", J::uint(s.pointer_bridges as u64)),
                        ])
                    })
                    .unwrap_or(J::Null),
            ),
            ("compass_attached", J::Bool(e.compass.is_some())),
            ("jepa_v5_loaded", J::Bool(e.jepa_v5.is_some())),
            ("rosetta_loaded", J::Bool(e.rosetta_passport.is_some())),
            ("telemetry_enabled", J::Bool(e.telemetry.is_some())),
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
            e.lib.last_read_telemetry = None;
            let (hits, sig, refreshed) = e.lib.rank_with_refresh(&mut e.kv, q)?;
            let skipped = e.lib.pin.is_none() && (hits.is_empty() || sig.is_void(-0.15));
            let telem_mount = super::catalog::Mounts {
                pages: hits.iter().take(1).map(|h| pointer(e, &h.id)).collect(),
                void: sig.void_score,
                skipped,
                ..Default::default()
            };
            e.record_state_telemetry(&telem_mount);
            let mut rows = Vec::new();
            for h in hits {
                let hint = e.lib.last_winning_spans.get(&h.id).copied();
                let vp = e.lib.materialize_viewport_bank(
                    &e.lib.catalog,
                    &h.id,
                    q,
                    hint,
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
                (
                    "refreshed",
                    J::arr(refreshed.into_iter().map(J::str).collect()),
                ),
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
            e.clear_pool()?;
            e.lib.pin = None;
            obj([("pinned", J::Null)])
        }
        "ingest" | "index" => {
            let dir = cmd == "index";
            let path = expand(string(if dir { "dir" } else { "path" })?)?;
            let is_temp = match body.get("temp") {
                None => false,
                Some(v) => v.as_bool().ok_or("expected boolean temp")?,
            };
            let explicit_bank = if body.get("bank").is_some() {
                let b = string("bank")?;
                validate_bank_id(b)?;
                Some(b.to_owned())
            } else {
                None
            };
            let source = path.to_string_lossy().into_owned();
            let before = e.lib.count();

            // Addendum #3: `--temp` mounts strictly in ephemeral RAM (zero writes to .bank!).
            if is_temp || e.opts.bank_file.is_none() {
                e.lib.ingest(&mut e.kv, &path, dir)?;
                e.sources.push((path, dir));
                let mut fields = vec![
                    ("source".into(), J::str(source)),
                    (
                        "ingested_files".into(),
                        J::uint((e.lib.count() - before) as u64),
                    ),
                    ("indexed_docs".into(), J::uint(e.lib.count() as u64)),
                    (
                        "pack_id".into(),
                        J::str(format!("pack{}", e.lib.catalog.mounted_packs().count())),
                    ),
                ];
                if is_temp {
                    fields.push(("temp".into(), J::Bool(true)));
                }
                return Ok(J::obj(fields));
            }

            // Addendum #2: bank-backed persistent ingestion (strictly read-only on FS).
            let bank_path = e
                .opts
                .bank_file
                .clone()
                .ok_or("missing active bank_file")?;
            let ty = std::fs::symlink_metadata(&path)?.file_type();
            if ty.is_symlink() {
                return Err("expected a regular file or directory (symlink rejected)".into());
            }
            if dir && !ty.is_dir() {
                return Err("expected a directory".into());
            }
            if !dir && !ty.is_dir() && !ty.is_file() {
                return Err("expected a regular file or directory".into());
            }
            let is_single_file = !dir && ty.is_file();

            let bank = Bank::open_or_create(&bank_path)?;
            let leaf_id = match explicit_bank {
                Some(id) => id,
                None => bank.derive_leaf_id_for_path(&path, is_single_file)?,
            };
            let report = if is_single_file {
                bank.sync_single_file_leaf(&leaf_id, &path)?
            } else {
                // Preserve existing exclude_globs when refreshing an already-registered directory leaf.
                bank.add_or_refresh_fs_leaf(&leaf_id, &path, None)?;
                bank.sync_bank(&leaf_id)?
            };

            // Sample text strictly read-only to compute zero-training placement against other leaves.
            let sample_text = collect_sample_text_for_leaf(&bank, &leaf_id, 16 * 1024)?;
            let placement = bank.place_content_excluding(&sample_text, &[&leaf_id])?;
            let parent_groups = bank.list_parent_groups_for(&placement.matching_nodes)?;
            drop(bank);

            let (pack_id, _doc_count) = e.lib.mount_bank_leaf_refresh(&bank_path, &leaf_id)?;
            if !e
                .runtime_bank_mounts
                .iter()
                .any(|(bp, lid)| bp == &bank_path && lid == &leaf_id)
            {
                e.runtime_bank_mounts.push((bank_path.clone(), leaf_id.clone()));
            }
            e.refresh_compass_landmarks();
            let ingested = report.added.saturating_add(report.updated);
            J::obj(vec![
                ("source".into(), J::str(source)),
                ("ingested_files".into(), J::uint(ingested as u64)),
                ("indexed_docs".into(), J::uint(e.lib.count() as u64)),
                ("pack_id".into(), J::str(pack_id)),
                ("temp".into(), J::Bool(false)),
                ("bank_id".into(), J::str(&leaf_id)),
                (
                    "bank_file".into(),
                    J::str(bank_path.to_string_lossy()),
                ),
                (
                    "placement".into(),
                    placement_json(&placement, &parent_groups),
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
            for (bp, lid) in &e.runtime_bank_mounts {
                let _ = next.lib.mount_bank_leaf_refresh(bp, lid)?;
            }
            next.refresh_compass_landmarks();
            next.sources = e.sources.clone();
            next.runtime_bank_mounts = e.runtime_bank_mounts.clone();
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
            e.clear_pool()?;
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

fn collect_sample_text_for_leaf(bank: &Bank, leaf_id: &str, max_bytes: usize) -> Result<String> {
    let Some(node) = bank.get_node(leaf_id)? else {
        return Ok(String::new());
    };
    let Some(root) = node.root_path.as_deref() else {
        return Ok(String::new());
    };
    let mut policy = anamnesis_v2::RootPolicy::new();
    policy.register_root(anamnesis_v2::ROOT_WORKSPACE, root)?;
    let ptrs = bank.list_pointers(leaf_id)?;
    let mut out = String::new();
    for p in ptrs {
        if out.len() >= max_bytes {
            break;
        }
        let budget = max_bytes.saturating_sub(out.len()) as u64;
        if let Ok((bytes, _)) = policy.read_all_under_root_bounded(
            anamnesis_v2::ROOT_WORKSPACE,
            &p.rel_path,
            anamnesis_v2::BANK_MAX_FILE_CAP,
        ) {
            let slice_len = (bytes.len() as u64).min(budget) as usize;
            let s = String::from_utf8_lossy(&bytes[..slice_len]);
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&s);
        }
    }
    Ok(out)
}

fn placement_json(report: &PlacementReport, parent_groups: &[String]) -> J {
    let matches = report.matching_nodes.iter().map(J::str).collect();
    let groups = parent_groups.iter().map(J::str).collect();
    let scores = report
        .scores
        .iter()
        .map(|s| {
            J::obj(vec![
                ("bank_id".into(), J::str(&s.bank_id)),
                ("centroid_cos".into(), J::num(f64::from(s.centroid_cos))),
                ("max_ptr_cos".into(), J::num(f64::from(s.max_ptr_cos))),
                ("bm25_overlap".into(), J::num(f64::from(s.bm25_overlap))),
                (
                    "z_score".into(),
                    s.z_score
                        .map(|z| J::num(f64::from(z)))
                        .unwrap_or(J::Null),
                ),
                ("fit".into(), J::str(s.fit.as_str())),
                ("fits".into(), J::Bool(s.fits)),
            ])
        })
        .collect();
    J::obj(vec![
        ("verdict".into(), J::str(report.verdict.as_str())),
        ("matches".into(), J::arr(matches)),
        ("parent_groups".into(), J::arr(groups)),
        (
            "recommended_action".into(),
            J::str(&report.recommended_action),
        ),
        ("scores".into(), J::arr(scores)),
    ])
}
