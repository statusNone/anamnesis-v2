// SPDX-License-Identifier: MIT
//! CLI handler for `anamnesis bank ...` pure routing atlas commands.

use super::{config, json::JsonValue as J, ui, Result};
use anamnesis_v2::{
    default_bank_path, default_sessions_dir, Bank, PlacementReport, SyncReport,
};
use std::path::{Path, PathBuf};

fn resolve_bank_file(explicit: Option<&Path>, cfg_default: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Some(p) = cfg_default {
        return Ok(p.to_path_buf());
    }
    Ok(default_bank_path()?)
}

fn parse_csv_ids(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn print_sync_report(r: &SyncReport) {
    let geom = match (r.mu_cos, r.sigma_cos, r.p10_cos) {
        (Some(mu), Some(sig), Some(p10)) => {
            format!(" · mu={mu:.3} sigma={sig:.3} p10={p10:.3}")
        }
        _ => String::new(),
    };
    println!(
        "  {} [{}] +{} ~{} ={} -{} ({} ptrs){geom}",
        ui::safe(&r.bank_id),
        r.kind.as_str(),
        r.added,
        r.updated,
        r.unchanged,
        r.deleted,
        r.doc_count
    );
}

fn placement_to_json(report: &PlacementReport) -> J {
    let scores = report
        .scores
        .iter()
        .map(|s| {
            J::obj(vec![
                ("bank_id".into(), J::str(&s.bank_id)),
                ("kind".into(), J::str(s.kind.as_str())),
                ("centroid_cos".into(), J::num(f64::from(s.centroid_cos))),
                ("max_ptr_cos".into(), J::num(f64::from(s.max_ptr_cos))),
                ("mu_cos".into(), J::num(s.mu_cos)),
                ("sigma_cos".into(), J::num(s.sigma_cos)),
                ("p10_cos".into(), J::num(s.p10_cos)),
                (
                    "z_score".into(),
                    s.z_score
                        .map(|z| J::num(f64::from(z)))
                        .unwrap_or(J::Null),
                ),
                ("bm25_overlap".into(), J::num(f64::from(s.bm25_overlap))),
                ("doc_count".into(), J::uint(s.doc_count)),
                ("fit".into(), J::str(s.fit.as_str())),
                ("fits".into(), J::Bool(s.fits)),
            ])
        })
        .collect();
    let matching = report.matching_nodes.iter().map(J::str).collect();
    J::obj(vec![
        ("verdict".into(), J::str(report.verdict.as_str())),
        ("matching_nodes".into(), J::arr(matching)),
        (
            "recommended_action".into(),
            J::str(&report.recommended_action),
        ),
        ("scores".into(), J::arr(scores)),
    ])
}

fn print_placement(report: &PlacementReport) {
    println!(
        "verdict: {} ({})",
        report.verdict.as_str(),
        ui::safe(&report.recommended_action)
    );
    for s in &report.scores {
        let z = s
            .z_score
            .map(|v| format!("{v:+.2}"))
            .unwrap_or_else(|| "n/a".into());
        println!(
            "  {:<20} [{:<7}] fit={:<19} max_cos={:.3} cent_cos={:.3} z={} p10={:.3} lex={:.2} n={}",
            ui::safe(&s.bank_id),
            s.kind.as_str(),
            s.fit.as_str(),
            s.max_ptr_cos,
            s.centroid_cos,
            z,
            s.p10_cos,
            s.bm25_overlap,
            s.doc_count
        );
    }
}

const BANK_HELP: &str = "anamnesis bank <command> [options]
  add <name> <dir> [--bank-file <path>] [--exclude-glob <glob>]...
  add-session <name> [--log <path>] [--bank-file <path>]
  group <name> --include <a,b,...> [--exclude <c,...>] [--bank-file <path>]
  remove <name> [--bank-file <path>]
  sync [name] [--bank-file <path>]
  tree [name] [--bank-file <path>]
  inspect [--bank-file <path>] [--json]
  basins [name] [--bank-file <path>] [--json]
  bridges [src_id] [--bank-file <path>] [--json]
  place (<file> | --text <snippet>) [--bank-file <path>] [--json]
  export [--bank-file <path>]";

pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let sub = args.next().unwrap_or_else(|| "--help".into());
    if matches!(sub.as_str(), "--help" | "-h" | "help") {
        println!("{BANK_HELP}");
        return Ok(());
    }

    let cfg_default = config::Config::load(None).ok().and_then(|c| c.bank_file);
    let mut bank_file_opt: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut exclude_globs: Vec<String> = Vec::new();
    let mut log_path: Option<PathBuf> = None;
    let mut include_ids: Vec<String> = Vec::new();
    let mut exclude_ids: Vec<String> = Vec::new();
    let mut text_snippet: Option<String> = None;
    let mut as_json = false;

    while let Some(arg) = args.next() {
        let mut val = || {
            args.next()
                .ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{BANK_HELP}");
                return Ok(());
            }
            "--bank-file" => bank_file_opt = Some(config::expand(&val()?)?),
            "--exclude-glob" => exclude_globs.push(val()?),
            "--log" => log_path = Some(config::expand(&val()?)?),
            "--include" => include_ids.extend(parse_csv_ids(&val()?)),
            "--exclude" => exclude_ids.extend(parse_csv_ids(&val()?)),
            "--text" => text_snippet = Some(val()?),
            "--json" => as_json = true,
            _ if arg.starts_with('-') => {
                return Err(format!("unknown bank option {arg} (see `anamnesis bank --help`)").into());
            }
            _ => positional.push(arg),
        }
    }

    let bank_path = resolve_bank_file(bank_file_opt.as_deref(), cfg_default.as_deref())?;

    match sub.as_str() {
        "add" => {
            if positional.len() != 2 {
                return Err("usage: anamnesis bank add <name> <dir> [--bank-file <path>] [--exclude-glob <glob>]...".into());
            }
            let name = &positional[0];
            let dir = config::expand(&positional[1])?;
            let bank = Bank::open_or_create(&bank_path)?;
            let globs_opt = if exclude_globs.is_empty() {
                None
            } else {
                Some(exclude_globs.as_slice())
            };
            let node = bank.add_or_refresh_fs_leaf(name, &dir, globs_opt)?;
            println!(
                "✓ added fs leaf {} -> {} ({})",
                ui::safe(&node.id),
                ui::path(node.root_path.as_deref().unwrap_or(&dir)),
                ui::path(&bank_path)
            );
            Ok(())
        }
        "add-session" => {
            if positional.len() != 1 {
                return Err("usage: anamnesis bank add-session <name> [--log <path>] [--bank-file <path>]".into());
            }
            let name = &positional[0];
            let log = match log_path {
                Some(p) => p,
                None => default_sessions_dir()?.join(format!("{name}.jsonl")),
            };
            let bank = Bank::open_or_create(&bank_path)?;
            let node = bank.add_session_leaf(name, &log)?;
            println!(
                "✓ added session leaf {} -> {} ({})",
                ui::safe(&node.id),
                ui::path(node.root_path.as_deref().unwrap_or(&log)),
                ui::path(&bank_path)
            );
            Ok(())
        }
        "group" => {
            if positional.len() != 1 || include_ids.is_empty() {
                return Err("usage: anamnesis bank group <name> --include <a,b,...> [--exclude <c,...>] [--bank-file <path>]".into());
            }
            let name = &positional[0];
            let inc_refs: Vec<&str> = include_ids.iter().map(String::as_str).collect();
            let exc_refs: Vec<&str> = exclude_ids.iter().map(String::as_str).collect();
            let bank = Bank::open_or_create(&bank_path)?;
            let node = bank.set_group(name, &inc_refs, &exc_refs)?;
            println!(
                "✓ group {} (include=[{}], exclude=[{}])",
                ui::safe(&node.id),
                inc_refs.join(","),
                exc_refs.join(",")
            );
            Ok(())
        }
        "remove" => {
            if positional.len() != 1 {
                return Err("usage: anamnesis bank remove <name> [--bank-file <path>]".into());
            }
            let name = &positional[0];
            let bank = Bank::open_existing(&bank_path)?;
            if bank.remove_node(name)? {
                println!("✓ removed node {} (user files untouched)", ui::safe(name));
            } else {
                return Err(format!("bank node {name:?} not found").into());
            }
            Ok(())
        }
        "sync" => {
            if positional.len() > 1 {
                return Err("usage: anamnesis bank sync [name] [--bank-file <path>]".into());
            }
            let bank = Bank::open_existing(&bank_path)?;
            let reports = match positional.first() {
                Some(name) => bank.sync_subtree(name)?,
                None => bank.sync_all()?,
            };
            println!(
                "synced {} leaf node{} in {}",
                reports.len(),
                if reports.len() == 1 { "" } else { "s" },
                ui::path(&bank_path)
            );
            for r in &reports {
                print_sync_report(r);
            }
            Ok(())
        }
        "tree" => {
            if positional.len() > 1 {
                return Err("usage: anamnesis bank tree [name] [--bank-file <path>]".into());
            }
            let bank = Bank::open_readonly(&bank_path)?;
            let tree = bank.format_tree(positional.first().map(String::as_str))?;
            print!("{tree}");
            if let Ok(stats) = bank.stats_v2() {
                if stats.schema_version >= 2 {
                    println!(
                        "v2 routing: schema={} active_basins={} inbox_basins={} pointer_edges={} basin_bridges={} pointer_bridges={}",
                        stats.schema_version,
                        stats.active_basins,
                        stats.inbox_basins,
                        stats.pointer_basin_edges,
                        stats.basin_bridges,
                        stats.pointer_bridges
                    );
                }
            }
            Ok(())
        }
        "inspect" => {
            if !positional.is_empty() {
                return Err("usage: anamnesis bank inspect [--bank-file <path>] [--json]".into());
            }
            let bank = Bank::open_readonly(&bank_path)?;
            let stats = bank.stats_v2()?;
            let nodes = bank.list_nodes()?;
            let edges = bank.list_edges()?;
            if as_json {
                println!(
                    "{}",
                    J::obj(vec![
                        ("schema_version".into(), J::num(stats.schema_version as f64)),
                        ("nodes".into(), J::uint(nodes.len() as u64)),
                        ("edges".into(), J::uint(edges.len() as u64)),
                        ("active_basins".into(), J::uint(stats.active_basins as u64)),
                        ("inbox_basins".into(), J::uint(stats.inbox_basins as u64)),
                        (
                            "pointer_basin_edges".into(),
                            J::uint(stats.pointer_basin_edges as u64),
                        ),
                        ("basin_bridges".into(), J::uint(stats.basin_bridges as u64)),
                        (
                            "pointer_bridges".into(),
                            J::uint(stats.pointer_bridges as u64),
                        ),
                    ])
                    .to_json_string()
                );
            } else {
                println!(
                    "bank v{} · {} nodes · {} edges · basins={} active / {} inbox · ptr_edges={} · bridges={} basin / {} ptr",
                    stats.schema_version,
                    nodes.len(),
                    edges.len(),
                    stats.active_basins,
                    stats.inbox_basins,
                    stats.pointer_basin_edges,
                    stats.basin_bridges,
                    stats.pointer_bridges
                );
            }
            Ok(())
        }
        "basins" => {
            if positional.len() > 1 {
                return Err("usage: anamnesis bank basins [name] [--bank-file <path>] [--json]".into());
            }
            let bank = Bank::open_readonly(&bank_path)?;
            let basins = bank.list_basins(positional.first().map(String::as_str))?;
            if as_json {
                let rows = basins
                    .iter()
                    .map(|b| {
                        J::obj(vec![
                            ("basin_id".into(), J::str(&b.basin_id)),
                            ("bank_id".into(), J::str(&b.bank_id)),
                            ("status".into(), J::str(b.status.as_str())),
                            ("doc_count".into(), J::uint(b.doc_count)),
                            ("mu_cos".into(), J::num(b.mu_cos)),
                            ("sigma_cos".into(), J::num(b.sigma_cos)),
                            ("p10_cos".into(), J::num(b.p10_cos)),
                            ("cone_tau_init".into(), J::num(b.cone_tau_init)),
                        ])
                    })
                    .collect();
                println!("{}", J::arr(rows).to_json_string());
            } else {
                for b in &basins {
                    println!(
                        "  {} [{}] bank={} n={} mu={:.3} sigma={:.3} p10={:.3} tau={:.3}",
                        ui::safe(&b.basin_id),
                        b.status.as_str(),
                        ui::safe(&b.bank_id),
                        b.doc_count,
                        b.mu_cos,
                        b.sigma_cos,
                        b.p10_cos,
                        b.cone_tau_init
                    );
                }
            }
            Ok(())
        }
        "bridges" => {
            if positional.len() > 1 {
                return Err("usage: anamnesis bank bridges [src_id] [--bank-file <path>] [--json]".into());
            }
            let bank = Bank::open_readonly(&bank_path)?;
            let bridges = bank.list_bridges(positional.first().map(String::as_str))?;
            if as_json {
                let rows = bridges
                    .iter()
                    .map(|br| {
                        J::obj(vec![
                            ("src_type".into(), J::str(br.src_type.as_str())),
                            ("src_id".into(), J::str(&br.src_id)),
                            ("dst_id".into(), J::str(&br.dst_id)),
                            ("weight_csls".into(), J::num(br.weight_csls)),
                            ("gate".into(), J::str(br.gate.as_str())),
                            ("verified_score".into(), J::num(br.verified_score)),
                        ])
                    })
                    .collect();
                println!("{}", J::arr(rows).to_json_string());
            } else {
                for br in &bridges {
                    println!(
                        "  {} {} -> {} [{}] csls={:+.3} score={:+.3}",
                        br.src_type.as_str(),
                        ui::safe(&br.src_id),
                        ui::safe(&br.dst_id),
                        br.gate.as_str(),
                        br.weight_csls,
                        br.verified_score
                    );
                }
            }
            Ok(())
        }
        "place" => {
            let bank = Bank::open_readonly(&bank_path)?;
            let report = match (text_snippet, positional.as_slice()) {
                (Some(snippet), []) => bank.place_content(&snippet)?,
                (None, [file]) => bank.place_file(config::expand(file)?)?,
                _ => {
                    return Err("usage: anamnesis bank place (<file> | --text <snippet>) [--bank-file <path>] [--json]".into());
                }
            };
            if as_json {
                println!("{}", placement_to_json(&report).to_json_string());
            } else {
                print_placement(&report);
            }
            Ok(())
        }
        "export" => {
            if !positional.is_empty() {
                return Err("usage: anamnesis bank export [--bank-file <path>]".into());
            }
            let bank = Bank::open_readonly(&bank_path)?;
            print!("{}", bank.export_toml()?);
            Ok(())
        }
        other => Err(format!("unknown bank command {other:?} (see `anamnesis bank --help`)").into()),
    }
}
