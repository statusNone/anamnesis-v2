// SPDX-License-Identifier: MIT
use anamnesis_v2::{
    check_coherency, count_open_nvidia_fds, AnamnesisV2Engine, BirthRole, CoherencyStatus,
    EngineConfig, MountMode, TierPolicy, ROOT_WORKSPACE,
};
use fovea_kv::{Config, GenConfig, GenResult, PageMode};
use std::{env, error::Error, fs, io, path::PathBuf, time::Instant};

const QUESTION: &str = "What is the Station Vega docking beacon code?";
const OLD: &str = "FALCON-5521";
const NEW: &str = "RAVENS-7310";

fn ask(
    engine: &mut AnamnesisV2Engine,
    cfg: &GenConfig,
    expected: &str,
) -> Result<GenResult, Box<dyn Error>> {
    let prompt = format!("<|im_start|>user\n{QUESTION} Respond with just the code, or UNKNOWN if no record is available.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n");
    let (answer, _) = engine.generate_and_reinforce(&prompt, cfg)?;
    println!("  model: {:?}", answer.text.trim());
    let text = answer.text.trim();
    let full_sentence = format!("The Station Vega docking beacon code is {expected}.");
    if text != expected && (expected == "UNKNOWN" || text != full_sentence) {
        return Err(format!("Expected {expected}, observed {:?}", answer.text.trim()).into());
    }
    Ok(answer)
}

fn main() -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let mut args = env::args().skip(1);
    let mut native = Config::new(args.next().ok_or("missing model")?);
    let profile = args.next().ok_or("missing profile")?;
    let workspace = PathBuf::from(args.next().ok_or("missing temporary workspace")?);
    native.ngl = 0;
    native.threads = 6;
    native.band1_max_slots = 3;
    let mut cfg = EngineConfig::cpu_default(native, workspace.join("warm"));
    cfg.tier_policy = TierPolicy::bounded_warm(0);
    cfg.profile_path = Some(profile.into());
    cfg.logical_roots
        .push((ROOT_WORKSPACE.into(), workspace.clone()));
    let mut engine = AnamnesisV2Engine::open(cfg)?;
    engine.set_sinks_text("<|im_start|>system\nAnswer from the current deployment record. When no record is available, reply UNKNOWN.<|im_end|>\n")?;
    // Use the same measured answer budget for all three conditions.
    let mut gold_len = 0;
    for gold in ["UNKNOWN", OLD, NEW] {
        gold_len = gold_len.max(engine.fovea().tokenize(gold, false)?.len());
    }
    let generation = GenConfig {
        max_tokens: (gold_len + 12) as u32,
        capture_eplh: false,
        capture_wsig: false,
        ..GenConfig::default()
    };
    println!("2. Closed book (no mounted pages)");
    let baseline = ask(&mut engine, &generation, "UNKNOWN")?;
    let record = |code| {
        format!("Station Vega deployment record. The Station Vega docking beacon code is {code}.\n")
    };
    let path = workspace.join("deployment.txt");
    let first = record(OLD);
    fs::write(&path, &first)?;
    let id = engine.ingest_local_file(&path, None, BirthRole::External, false)?;
    let distractor = workspace.join("inventory.txt");
    fs::write(
        &distractor,
        "Warehouse inventory lists twelve boxes of copper wire.",
    )?;
    engine.ingest_local_file(&distractor, None, BirthRole::External, false)?;
    let (hits, present) = engine.index().search_with_void(QUESTION, None, None, 1)?;
    let (_, void) = engine
        .index()
        .search_with_void("Jurassic ammonite fossils", None, None, 1)?;
    let winner = hits.first().ok_or("no retrieval hit")?.hit.pointer_id;
    if winner != id {
        return Err("retrieval missed deployment record".into());
    }
    engine.recall_and_mount(winner, MountMode::Sharp, 0)?;
    println!("3. SHARP recall (same question)");
    let recalled = ask(&mut engine, &generation, OLD)?;
    let mass: f64 = recalled
        .page_gaze
        .iter()
        .map(|entry| entry.raw_mass)
        .fold(0.0, |a, b| a + b);
    let base_mass: f64 = baseline
        .page_gaze
        .iter()
        .map(|entry| entry.raw_mass)
        .fold(0.0, |a, b| a + b);
    if mass <= base_mass {
        return Err("no measured Band-1 gaze increase".into());
    }

    println!("4. Temporal supersession");
    fs::write(&path, record(NEW))?;
    let stale = check_coherency(
        engine.index().get(&id).ok_or("missing pointer")?,
        engine.policy(),
        true,
    )?;
    if !matches!(stale, CoherencyStatus::Stale { .. }) {
        return Err("expected stale revision".into());
    }
    let refresh = engine
        .refresh_if_stale(id, true)?
        .ok_or("missing revision")?;
    let old = engine.fovea().pool_get_page_meta(
        refresh
            .old_bokeh_page_id
            .as_ref()
            .ok_or("missing history")?,
    )?;
    let new = engine.fovea().pool_get_page_meta(&refresh.new_page_id)?;
    if old.mode != PageMode::Bokeh
        || old.rope_delta != engine.bokeh_delta()
        || new.mode != PageMode::Sharp
        || new.rope_delta != 0
    {
        return Err("unexpected page placement".into());
    }
    println!(
        "  Stale ({:.2} µs), old BOKEH +{}, current SHARP +0",
        stale.elapsed_us(),
        old.rope_delta
    );
    ask(&mut engine, &generation, NEW)?;
    println!("5. SatGate evidence (BM25 and deterministic text sketches)");
    for (label, signal) in [("present", present), ("void", void)] {
        println!(
            "  {label}: bm25_peak={:.4} dense_peak={:.4} presence_score={:.4} void_score={:.4}",
            signal.bm25_peak, signal.dense_peak, signal.presence_score, signal.void_score
        );
    }
    if present.presence_score <= void.presence_score {
        return Err("no void separation".into());
    }
    let fds = count_open_nvidia_fds();
    if fds != 0 {
        return Err(format!("open_nvidia_fds={fds}").into());
    }
    println!("6. Summary (ngl=0, open_nvidia_fds={fds})");
    println!(
        "  Band-2 excerpt tokens   0 (raw text RAG: {})",
        engine.fovea().tokenize(&first, false)?.len()
    );
    println!("  Band-1 gaze mass        {base_mass:.6} → {mass:.6}");
    println!("  Stale check             {:.2} µs", stale.elapsed_us());
    println!(
        "  Void score difference   {:.4}",
        void.void_score - present.void_score
    );
    println!(
        "  Model demo elapsed      {:.3} s",
        started.elapsed().as_secs_f64()
    );
    if args.next().as_deref() == Some("--interactive") {
        println!("Type a query to inspect live retrieval scores, or press Enter to exit.");
        loop {
            let mut query = String::new();
            io::stdin().read_line(&mut query)?;
            if query.trim().is_empty() {
                break;
            }
            let (_, signal) = engine
                .index()
                .search_with_void(query.trim(), None, None, 1)?;
            println!("{signal:?}");
        }
    }
    Ok(())
}
