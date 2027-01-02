// SPDX-License-Identifier: MIT
mod cli_support;
use cli_support::*;
use std::{
    env, fs,
    io::Write,
    os::unix::fs::{symlink, PermissionsExt},
    process::{Output, Stdio},
};

fn input(s: &Sandbox, args: &[&str], script: &str) -> Result<Output> {
    let mut cmd = s.command();
    if let Ok(p) = env::var("ANAMNESIS_TEST_PROFILE") {
        cmd.env("FOVEA_KV_PROFILE", p);
    }
    let mut child = cmd
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(script.as_bytes())?;
    }
    Ok(child.wait_with_output()?)
}

#[test]
fn setup_roundtrip_and_atomic_replace() -> Result<()> {
    let s = Sandbox::new()?;
    let dir = s.0.join("models\"x");
    fs::create_dir(&dir)?;
    fs::write(dir.join("star.gguf"), "")?;
    s.config("model_dirs=[]")?;
    symlink("test.toml", s.0.join("alias"))?;
    let out = input(
        &s,
        &["setup", "--config", "alias"],
        "+~/models\"x\n1\n~/profiles\n[]\nY\n",
    )?;
    println!("{}", output(&out));
    assert!(out.status.success());
    assert!(!s.0.join("alias").is_symlink());
    assert_eq!(fs::read_to_string(s.0.join("test.toml"))?, "model_dirs=[]");
    assert_eq!(
        fs::metadata(s.0.join("alias"))?.permissions().mode() & 0o777,
        0o644
    );
    let listing = s.run(&["models", "--config", "alias"])?;
    assert!(listing.status.success() && output(&listing).contains("(default)"));
    Ok(())
}
#[test]
fn setup_cancel_and_invalid_targets() -> Result<()> {
    let s = Sandbox::new()?;
    let args = ["setup", "--config", "new/sub/config"];
    for script in ["", "\n\n\n\n", "\n\n\n\nn\n"] {
        assert!(input(&s, &args, script)?.status.success());
        assert!(!s.0.join("new").exists());
    }
    for script in ["foo\u{1b}\n", "\n\n~otheruser/cache\n"] {
        assert!(!input(&s, &args, script)?.status.success());
        assert!(!s.0.join("new").exists());
    }
    assert!(input(&s, &args, "\n\n\n\n\n")?.status.success());
    assert!(s.0.join("new/sub/config").is_file());
    fifo(&s.0.join("pipe"))?;
    for dest in [".", "pipe"] {
        assert!(!input(&s, &["setup", "--config", dest], "\n\n\n\n\n")?
            .status
            .success());
    }
    Ok(())
}
#[test]
fn repl_reload_swap_and_save() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let dir = std::path::Path::new(&model)
        .parent()
        .ok_or("missing model parent")?;
    let s = Sandbox::new()?;
    s.config("model_dirs=[]")?;
    fifo(&s.0.join("pipe"))?;
    fs::write(
        s.0.join("note"),
        "Station Vega deployment record. The Station Vega docking beacon code is FALCON-7219.",
    )?;
    fs::create_dir(s.0.join("ambiguous"))?;
    for name in ["duplicate-a.gguf", "duplicate-b.gguf", "invalid.gguf"] {
        fs::write(s.0.join("ambiguous").join(name), "invalid GGUF")?;
    }
    let script = format!(
        "/setup
{}, ~/ambiguous
none

[]
y
/models
/ingest ~/note
/model Qwen3-0.6B-Q8_0
/model no-such-model
/model duplicate
/model invalid
/python on
/python off
/system Give just the code.
/system
/find Station Vega
/mount note
What is the Station Vega docking beacon code?
/save ~/session.md
/save .
/save pipe
/status
/exit
",
        dir.display()
    );
    let out = input(
        &s,
        &[
            "repl",
            "--config",
            "test.toml",
            "--model",
            &model,
            "--max-tokens",
            "32",
        ],
        &script,
    )?;
    let text = output(&out);
    println!("{text}");
    assert!(out.status.success());
    for expected in [
        "Qwen3-0.6B-Q8_0",
        "unsupported GGUF header",
        "ambiguous model",
        "no model matching",
        "◈ anamnesis · model",
        "pack1:note",
        "○",
        "✓ saved ~/session.md",
    ] {
        assert!(text.contains(expected), "{expected}");
    }
    assert_eq!(text.matches("open_nvidia_fds=0").count(), 2);
    assert_eq!(
        text.matches("destination must be a regular file").count(),
        2
    );
    let md = fs::read_to_string(s.0.join("session.md"))?;
    assert!(
        md.contains("## User\n\nWhat is")
            && md.contains("## Assistant\n\n")
            && md.contains("FALCON-7219")
            && !md.contains("<think>")
    );
    Ok(())
}

#[test]
fn tap_arguments_and_pack_qualified_mount() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let s = Sandbox::new()?;
    for folder in ["a", "b"] {
        fs::create_dir(s.0.join(folder))?;
        fs::write(
            s.0.join(folder).join("note"),
            format!("Record from {folder}"),
        )?;
    }
    let script="\t/tap\ton  ~/tap one.sock\n/status\n/tap off\n/tap off ~/invalid.sock\n\t/status\n/tap ~/short.sock\n/tap on ~/bad\u{1b}.sock\n/status\n/tap off\n/ingest\t~/a/note\n/ingest ~/b/note\n/mount pack2:note\n/status\n/quit\n";
    let out = input(&s, &["repl", "--model", &model], script)?;
    let stdout = String::from_utf8(out.stdout)?;
    let stderr = String::from_utf8(out.stderr)?;
    println!("{stdout}{stderr}");
    assert!(out.status.success());
    let fields = |key: &str| {
        stdout
            .lines()
            .map(str::trim_start)
            .filter_map(|l| l.strip_prefix(key)?.strip_prefix(' ').map(str::trim))
            .collect::<Vec<_>>()
    };
    let first = s.0.join("tap one.sock");
    let short = s.0.join("short.sock");
    assert_eq!(
        fields("tap_socket"),
        [
            first.to_string_lossy(),
            "○".into(),
            short.to_string_lossy(),
            "○".into()
        ]
    );
    assert_eq!(
        fields("tap"),
        [
            format!("on · {}", first.display()),
            "off · ○".into(),
            format!("on · {}", short.display()),
            "off · ○".into()
        ]
    );
    assert_eq!(fields("pinned"), ["pack2:note"]);
    assert!(stderr.contains("usage: /tap [on [socket] | off | <socket>]"));
    assert!(stderr.contains("control character in path"));
    assert!(!stderr.contains("[band1]"));
    Ok(())
}

#[test]
fn telemetry_color_follows_stderr() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let s = Sandbox::new()?;
    fs::write(s.0.join("input"), "Hi\n/quit\n")?;
    for (redirect, tty) in [("2>capture", false), (">capture", true)] {
        let mut cmd = std::process::Command::new("script");
        cmd.current_dir(&s.0)
            .env("HOME", &s.0)
            .env("XDG_CONFIG_HOME", s.0.join("config"))
            .env("XDG_CACHE_HOME", s.0.join("cache"))
            .env_remove("NO_COLOR")
            .env("ANAM_BIN", env!("CARGO_BIN_EXE_anamnesis"))
            .env("MODEL", &model);
        if let Ok(profile) = env::var("ANAMNESIS_TEST_PROFILE") {
            cmd.env("FOVEA_KV_PROFILE", profile);
        }
        let shell =
            format!("exec \"$ANAM_BIN\" repl --model \"$MODEL\" --max-tokens 1 <input {redirect}");
        let out = cmd.args(["-qec", &shell, "/dev/null"]).output()?;
        assert!(out.status.success());
        let data = if tty {
            out.stdout
        } else {
            fs::read(s.0.join("capture"))?
        };
        let bar = String::from_utf8(data)?
            .lines()
            .find(|l| l.contains("[band1]"))
            .ok_or("missing telemetry")?
            .to_owned();
        println!("stderr tty={tty}, telemetry={bar:?}");
        assert_eq!(bar.contains('\x1b'), tty);
    }
    Ok(())
}

#[test]
fn setup_preserves_pagination_table() -> Result<()> {
    let s = Sandbox::new()?;
    s.config(
        "model_dirs = []\n\n[pagination]\nenabled = true\nmax_hops = 2\nheader_style = \"plain\"\nmin_z = 0.5\n",
    )?;
    let out = input(&s, &["setup", "--config", "test.toml"], "\n\n\n\nY\n")?;
    assert!(out.status.success(), "{}", output(&out));
    let saved = fs::read_to_string(s.0.join("test.toml"))?;
    for expected in [
        "[pagination]",
        "enabled = true",
        "max_hops = 2",
        "header_style = \"plain\"",
        "min_z = 0.5",
    ] {
        assert!(saved.contains(expected), "missing {expected} in:\n{saved}");
    }
    Ok(())
}

#[test]
fn repl_find_auto_refreshes_edit_and_fails_closed_on_symlink_or_delete() -> Result<()> {
    let Ok(model) = env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let s = Sandbox::new()?;
    let shelf = s.0.join("shelf");
    fs::create_dir(&shelf)?;
    let outside = s.0.join("outside.txt");
    fs::write(&outside, "Outside secret code is OMEGA-9999.\n")?;
    let file = shelf.join("status.txt");
    let old = "Station Vega deployment record. The Station Vega docking beacon code is FALCON-5521.\n";
    let new = "Station Vega deployment record. The Station Vega docking beacon code is RAVENS-7310.\n";
    assert_eq!(old.len(), new.len());
    fs::write(&file, old)?;

    let mut cmd = s.command();
    cmd.args([
        "repl",
        "--model",
        &model,
        "--index",
        shelf.to_str().ok_or("utf8")?,
        "--no-color",
        "--threads",
        "4",
        "--max-tokens",
        "24",
    ])
    .stdin(std::process::Stdio::piped())
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::piped());
    let mut child = cmd.spawn()?;
    let mut stdin = child.stdin.take().ok_or("stdin")?;
    let mut stdout = std::io::BufReader::new(child.stdout.take().ok_or("stdout")?);
    let mut stderr = std::io::BufReader::new(child.stderr.take().ok_or("stderr")?);
    use std::io::BufRead;

    let read_until = |reader: &mut dyn BufRead, needle: &str| -> Result<String> {
        let mut collected = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                return Err(format!("unexpected EOF waiting for {needle:?}: {collected}").into());
            }
            collected.push_str(&line);
            if line.contains(needle) {
                return Ok(collected);
            }
        }
    };
    let pointer_hex = |block: &str| -> Result<String> {
        block
            .split_whitespace()
            .find(|t| t.len() == 32 && t.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_owned)
            .ok_or_else(|| format!("missing pointer id in:\n{block}").into())
    };

    writeln!(stdin, "/find Station Vega docking beacon code")?;
    stdin.flush()?;
    let first = read_until(&mut stdout, "pack1:status.txt")?;
    let pid1 = pointer_hex(&first)?;

    writeln!(stdin, "/clear")?;
    stdin.flush()?;
    let _ = read_until(&mut stdout, "cleared /clear")?;

    fs::write(&file, new)?;
    writeln!(stdin, "/find Station Vega docking beacon code")?;
    stdin.flush()?;
    let _ = read_until(&mut stdout, "refreshed")?;
    let second = read_until(&mut stdout, "pack1:status.txt")?;
    let pid2 = pointer_hex(&second)?;
    assert_ne!(pid1, pid2, "pointer ID must update after same-length edit");

    // Verify updated content is served and turn 2 reuses Band-1 warm page.
    writeln!(
        stdin,
        "What is the Station Vega docking beacon code? Reply with just the code."
    )?;
    stdin.flush()?;
    let ans1 = read_until(&mut stdout, "RAVENS-7310")?;
    assert!(ans1.contains("RAVENS-7310"));
    let _ = read_until(&mut stderr, "[band1]")?;

    writeln!(stdin, "Repeat the Station Vega docking beacon code only.")?;
    stdin.flush()?;
    let ans2 = read_until(&mut stdout, "RAVENS-7310")?;
    assert!(ans2.contains("RAVENS-7310"));
    let bar2 = read_until(&mut stderr, "[band1]")?;
    assert!(bar2.contains("warm=1"), "expected warm reuse bar: {bar2}");

    // Out-of-root symlink must fail closed.
    fs::remove_file(&file)?;
    std::os::unix::fs::symlink(&outside, &file)?;
    writeln!(stdin, "/find Station Vega docking beacon code")?;
    stdin.flush()?;
    let sym_err = read_until(&mut stderr, "error:")?;
    assert!(sym_err.contains("error:"), "{sym_err}");

    // Deleted file must fail closed.
    fs::remove_file(&file)?;
    writeln!(stdin, "/find Station Vega docking beacon code")?;
    stdin.flush()?;
    let del_err = read_until(&mut stderr, "error:")?;
    assert!(del_err.contains("error:"), "{del_err}");

    writeln!(stdin, "/quit")?;
    stdin.flush()?;
    assert!(child.wait()?.success());
    Ok(())
}

#[test]
fn setup_preserves_v114_config_keys() -> Result<()> {
    let s = Sandbox::new()?;
    let tel = s.0.join("logs/state_reads.jsonl");
    let cfg = format!(
        "model_dirs = []\n\
         wsig_layer_pinned = true\n\
         [bank]\n\
         strict = true\n\
         [telemetry]\n\
         log_states = true\n\
         path = \"{}\"\n",
        tel.display()
    );
    s.config(&cfg)?;
    let out = input(&s, &["setup", "--config", "test.toml"], "\n\n\n\nY\n")?;
    assert!(out.status.success(), "{}", output(&out));
    let saved = fs::read_to_string(s.0.join("test.toml"))?;
    assert!(saved.contains("wsig_layer_pinned = true"), "dropped wsig_layer_pinned:\n{saved}");
    assert!(saved.contains("strict = true"), "dropped [bank].strict:\n{saved}");
    assert!(saved.contains("log_states = true"), "dropped [telemetry].log_states:\n{saved}");
    assert!(saved.contains(&tel.display().to_string()), "dropped [telemetry].path:\n{saved}");
    Ok(())
}

#[test]
fn setup_rosetta_calibrates_reloads_and_tampered_jepa_fails_closed() -> Result<()> {
    let include_dir = std::path::Path::new("../fovea-kv/include");
    if !include_dir.is_dir() {
        return Ok(());
    }
    let s = Sandbox::new()?;
    let so_path = s.0.join("libmock_backend.so");
    let cc = std::process::Command::new("cc")
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-O2",
            "-I",
            include_dir.to_str().ok_or("utf8")?,
            "-o",
            so_path.to_str().ok_or("utf8")?,
            "tests/fixtures/mock_backend.c",
            "-lm",
        ])
        .status()?;
    assert!(cc.success(), "mock_backend.c failed to compile");

    let model_file = s.0.join("mock_model.gguf");
    fs::write(&model_file, b"GGUF-mock-model-payload-for-rosetta-calibration-v114")?;
    let data_home = s.0.join("data");
    let models_dir = data_home.join("anamnesis/models");
    let tel_path = s.0.join("state_reads.jsonl");
    let cfg = format!(
        "model_dirs = []\n\
         [telemetry]\n\
         log_states = true\n\
         path = \"{}\"\n",
        tel_path.display()
    );
    s.config(&cfg)?;

    // 1. Non-interactive setup --rosetta calibrates ANMX0002 <model_fingerprint>.anmx + provisions JEPA v5!
    // Use --anchors-max 32 for fast mock test; verifies ANMX0002 receipt is stamped with verified=false.
    let mut cal_cmd = s.command();
    cal_cmd.env("XDG_DATA_HOME", &data_home).args([
        "setup",
        "--config",
        "test.toml",
        "--rosetta",
        "--anchors-max",
        "32",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--models-dir",
        models_dir.to_str().ok_or("utf8")?,
    ]);
    let cal_out = cal_cmd.output()?;
    assert!(cal_out.status.success(), "setup --rosetta failed:\n{}", output(&cal_out));
    let fp = anamnesis_v2::model_fingerprint_hex(&model_file)?;
    let anmx = models_dir.join(anamnesis_v2::passport_filename(&fp));
    let jepa = models_dir.join("jepa-v5-wpk256.f4.bin");
    assert!(anmx.is_file(), "missing Rosetta passport {}", anmx.display());
    assert!(jepa.is_file(), "missing provisioned JEPA v5 {}", jepa.display());
    let cal_passport = anamnesis_v2::RosettaPassport::load(&anmx)?;
    assert_eq!(cal_passport.format_label(), "ANMX0002");
    assert!(!cal_passport.is_verified(), "32-anchor mock passport must fail held-out gate");
    assert_eq!(fs::metadata(&models_dir)?.permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(&anmx)?.permissions().mode() & 0o777, 0o600);
    assert_eq!(fs::metadata(&jepa)?.permissions().mode() & 0o777, 0o600);

    let docs = s.0.join("docs");
    fs::create_dir_all(&docs)?;
    fs::write(docs.join("a.md"), "Distributed consensus raft quorum leader election snapshot.\n")?;
    fs::write(docs.join("b.md"), "Ceramic kiln temperature ramp schedule pottery glaze.\n")?;

    // 2a. Fail-closed: with --rosetta, unverified 32-anchor ANMX0002 MUST auto-disable BOTH rosetta and jepa!
    let mut cmd_fc = s.command();
    cmd_fc.env("XDG_DATA_HOME", &data_home).args([
        "repl",
        "--config",
        "test.toml",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--index",
        docs.to_str().ok_or("utf8")?,
        "--rosetta",
        "--temp",
        "0",
    ]);
    let mut child_fc = cmd_fc
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child_fc.stdin.take() {
        stdin.write_all(b"/status\n/find distributed raft quorum\n/quit\n")?;
    }
    let out_fc = child_fc.wait_with_output()?;
    let text_fc = output(&out_fc);
    assert!(out_fc.status.success(), "{text_fc}");
    assert!(text_fc.contains("jepa=off") && text_fc.contains("rosetta=off"), "unverified passport must fail closed:\n{text_fc}");
    assert!(text_fc.contains("[rosetta] auto-disabled"), "missing 1-line notice:\n{text_fc}");

    // 2b. Replace with a verified ANMX0002 passport (matching layer L1 and n_embd=256) -> auto-enables BOTH!
    let mock_info_dim = cal_passport.src_dim();
    let v2_verified = anamnesis_v2::RosettaMapV2::new(
        mock_info_dim,
        anamnesis_v2::HUB_ANCHORS_DIM,
        format!("model:{fp}:L1"),
        "hub:qwen3_4b_l12".into(),
        None,
        None,
        {
            let mut w = vec![0.0f32; anamnesis_v2::HUB_ANCHORS_DIM * mock_info_dim];
            for i in 0..anamnesis_v2::HUB_ANCHORS_DIM.min(mock_info_dim) {
                w[i * mock_info_dim + i] = 1.0;
            }
            w
        },
        anamnesis_v2::WeightFormat::F16,
        anamnesis_v2::RosettaGateReceipt {
            verified: true,
            n_fit: 824,
            n_val: 200,
            effective_rank: 256,
            lambda: 1.0,
            val_top1: 0.90,
            val_margin: 0.40,
            val_mean_cos: 0.85,
            val_span_energy: 0.90,
        },
    )?;
    anamnesis_v2::save_passport_v2_f16(&v2_verified, &models_dir, &fp)?;

    // 2b-default. Single-model default WITHOUT --rosetta MUST stay rosetta=off, jepa=off
    // even when a verified cached passport exists on disk, printing a 1-line opt-in note!
    let mut cmd_def = s.command();
    cmd_def.env("XDG_DATA_HOME", &data_home).args([
        "repl",
        "--config",
        "test.toml",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--index",
        docs.to_str().ok_or("utf8")?,
        "--temp",
        "0",
    ]);
    let mut child_def = cmd_def
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child_def.stdin.take() {
        stdin.write_all(b"/status\n/quit\n")?;
    }
    let out_def = child_def.wait_with_output()?;
    let text_def = output(&out_def);
    assert!(out_def.status.success(), "{text_def}");
    assert!(
        text_def.contains("rosetta=off") && text_def.contains("jepa=off"),
        "default startup without --rosetta must stay off:\n{text_def}"
    );
    assert!(
        text_def.contains("available via --rosetta"),
        "missing 1-line opt-in notice for verified cached passport:\n{text_def}"
    );

    // 2b. Opt-in with --rosetta enables verified ANMX0002 + JEPA v5!
    let mut cmd_on = s.command();
    cmd_on.env("XDG_DATA_HOME", &data_home).args([
        "repl",
        "--config",
        "test.toml",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--index",
        docs.to_str().ok_or("utf8")?,
        "--rosetta",
        "--temp",
        "0",
    ]);
    let mut child = cmd_on
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(b"/status\n/find distributed raft quorum\n/quit\n")?;
    }
    let out_on = child.wait_with_output()?;
    let text_on = output(&out_on);
    assert!(out_on.status.success(), "{text_on}");
    assert!(text_on.contains("jepa=on"), "{text_on}");
    assert!(text_on.contains("rosetta=on"), "{text_on}");
    assert!(tel_path.is_file(), "state_reads.jsonl was not written");
    assert_eq!(fs::metadata(&tel_path)?.permissions().mode() & 0o777, 0o600);
    let tel_text = fs::read_to_string(&tel_path)?;
    assert!(!tel_text.trim().is_empty());
    assert!(!tel_text.contains("\"wpk_norm\":0.000000"), "placeholder zero wpk_norm in:\n{tel_text}");
    assert!(!tel_text.contains("raft quorum"), "raw query prose leaked into telemetry:\n{tel_text}");

    // 3. --no-jepa --no-rosetta cleanly disables both and changes live /find dense scores.
    let mut cmd_off = s.command();
    cmd_off.env("XDG_DATA_HOME", &data_home).args([
        "repl",
        "--config",
        "test.toml",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--index",
        docs.to_str().ok_or("utf8")?,
        "--temp",
        "0",
        "--no-jepa",
        "--no-rosetta",
    ]);
    let mut child_off = cmd_off
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child_off.stdin.take() {
        stdin.write_all(b"/status\n/find distributed raft quorum\n/quit\n")?;
    }
    let out_off = child_off.wait_with_output()?;
    let text_off = output(&out_off);
    assert!(out_off.status.success(), "{text_off}");
    assert!(text_off.contains("jepa=off"), "{text_off}");
    assert!(text_off.contains("rosetta=off"), "{text_off}");
    // Extract displayed /find lines to confirm JEPA v5 + Rosetta actually changed live scores!
    let find_scores = |t: &str| -> Vec<String> {
        t.lines()
            .filter(|l| l.contains("pack1:"))
            .map(|l| l.trim().to_owned())
            .collect()
    };
    let s_on = find_scores(&text_on);
    let s_off = find_scores(&text_off);
    assert!(!s_on.is_empty() && !s_off.is_empty(), "missing /find rows:\non={text_on}\noff={text_off}");
    assert_ne!(
        s_on, s_off,
        "expected JEPA v5 + Rosetta to transform live retrieval scores vs --no-jepa --no-rosetta"
    );

    // 4. 1-bit tampered jepa-v5-wpk256.f4.bin MUST fail closed when opted in with --rosetta!
    let mut raw = fs::read(&jepa)?;
    raw[100] ^= 0x01;
    fs::write(&jepa, &raw)?;
    let mut cmd_bad = s.command();
    cmd_bad.env("XDG_DATA_HOME", &data_home).args([
        "repl",
        "--config",
        "test.toml",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--rosetta",
        "--temp",
        "0",
    ]);
    let mut child_bad = cmd_bad
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child_bad.stdin.take() {
        stdin.write_all(b"/quit\n")?;
    }
    let out_bad = child_bad.wait_with_output()?;
    let text_bad = output(&out_bad);
    assert_eq!(
        out_bad.status.code(),
        Some(1),
        "tampered JEPA v5 must exit cleanly with code 1 (not SIGSEGV): {:?}\n{text_bad}",
        out_bad.status
    );
    assert!(
        text_bad.contains("SHA-256") && text_bad.contains("JPV50001"),
        "expected JPV50001 SHA-256 error message:\n{text_bad}"
    );
    Ok(())
}

fn compile_mock_backend(s: &Sandbox) -> Result<Option<std::path::PathBuf>> {
    let include_dir = std::path::Path::new("../fovea-kv/include");
    if !include_dir.is_dir() {
        return Ok(None);
    }
    let so_path = s.0.join("libmock_backend.so");
    let cc = std::process::Command::new("cc")
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-O2",
            "-I",
            include_dir.to_str().ok_or("utf8")?,
            "-o",
            so_path.to_str().ok_or("utf8")?,
            "tests/fixtures/mock_backend.c",
            "-lm",
        ])
        .status()?;
    assert!(cc.success(), "mock_backend.c failed to compile");
    Ok(Some(so_path))
}

fn parse_jsonl_field_f64(line: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\":");
    let rest = line.split_once(&needle)?.1;
    let tok: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
        .collect();
    tok.parse::<f64>().ok()
}

#[test]
fn r1_r2_r3_exact_match_ranking_bank_z_and_mismatched_passport() -> Result<()> {
    let s = Sandbox::new()?;
    let Some(so_path) = compile_mock_backend(&s)? else {
        return Ok(());
    };
    let model_file = s.0.join("mock_model.gguf");
    fs::write(&model_file, b"GGUF-mock-model-r1-r2-r3-regression-v114")?;
    let data_home = s.0.join("data");
    let models_dir = data_home.join("anamnesis/models");
    let docs = s.0.join("docs");
    fs::create_dir_all(&docs)?;
    let doc_a = "Distributed consensus raft quorum leader election snapshot log.";
    let doc_b = "Ceramic kiln temperature ramp schedule pottery stoneware glaze.";
    fs::write(docs.join("doc_a.md"), format!("{doc_a}\n"))?;
    fs::write(docs.join("doc_b.md"), format!("{doc_b}\n"))?;
    let tel_path = s.0.join("tel_r1.jsonl");
    s.config(&format!(
        "model_dirs = []\n\
         [telemetry]\n\
         log_states = true\n\
         path = \"{}\"\n",
        tel_path.display()
    ))?;

    // Helper: run `repl` with extra flags, execute `/status` + `/find <query>` + `/quit`.
    let run_find = |extra: &[&str], query: &str, tel: &std::path::Path| -> Result<(String, String)> {
        let _ = fs::remove_file(tel);
        let mut cmd = s.command();
        cmd.env("XDG_DATA_HOME", &data_home)
            .args([
                "repl",
                "--config",
                "test.toml",
                "--model",
                model_file.to_str().ok_or("utf8")?,
                "--backend-lib",
                so_path.to_str().ok_or("utf8")?,
                "--index",
                docs.to_str().ok_or("utf8")?,
                "--temp",
                "0",
            ])
            .args(extra);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            writeln!(stdin, "/status\n/find {query}\n/quit")?;
        }
        let out = child.wait_with_output()?;
        let text = output(&out);
        assert!(out.status.success(), "repl failed:\n{text}");
        let tel_text = fs::read_to_string(tel).unwrap_or_default();
        Ok((text, tel_text))
    };

    // R1 (a): fresh uncalibrated HOME defaults to `jepa=off, rosetta=off` (native SubAnchor+CSLS)!
    let (out_a, tel_a) = run_find(&[], doc_a, &tel_path)?;
    assert!(
        out_a.contains("jepa=off") && out_a.contains("rosetta=off"),
        "fresh uncalibrated startup must stay off:\n{out_a}"
    );
    // R1 (a1): opting in with --rosetta on fresh HOME fails closed with `[rosetta] auto-disabled`!
    let (out_a1, _) = run_find(&["--rosetta"], doc_a, &tel_path)?;
    assert!(
        out_a1.contains("jepa=off")
            && out_a1.contains("rosetta=off")
            && out_a1.contains("[rosetta] auto-disabled"),
        "opted-in --rosetta on fresh uncalibrated HOME must fail closed:\n{out_a1}"
    );
    let rows_a: Vec<&str> = out_a.lines().filter(|l| l.contains("pack1:")).collect();
    assert!(!rows_a.is_empty(), "missing /find rows:\n{out_a}");
    assert!(
        rows_a[0].contains("doc_a.md"),
        "R1 (a) native SubAnchor+CSLS failed exact match! rows={rows_a:?}\nfull:\n{out_a}"
    );
    let score_a = parse_jsonl_field_f64(tel_a.trim(), "csls_score").unwrap_or(-99.0);
    assert!(score_a > 0.5, "R1 (a) expected dense_score > 0.5, got {score_a} in {tel_a}");

    // R1 (a2): `--force-jepa` opt-in override enables JEPA v5 without a passport.
    let (out_fj, _) = run_find(&["--force-jepa"], doc_a, &tel_path)?;
    assert!(
        out_fj.contains("jepa=on") && out_fj.contains("rosetta=off"),
        "--force-jepa override failed:\n{out_fj}"
    );

    // Calibrate Rosetta passport with 32-anchor mock (`verified=false` -> auto-disabled unless --force-rosetta).
    let mut cal_cmd = s.command();
    cal_cmd.env("XDG_DATA_HOME", &data_home).args([
        "setup",
        "--config",
        "test.toml",
        "--rosetta",
        "--anchors-max",
        "32",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--models-dir",
        models_dir.to_str().ok_or("utf8")?,
    ]);
    let cal_out = cal_cmd.output()?;
    assert!(cal_out.status.success(), "{}", output(&cal_out));

    // R1 (b): `--force-rosetta` enables unverified passport + JEPA v5 for ablation.
    let (out_b, tel_b) = run_find(&["--force-rosetta"], doc_a, &tel_path)?;
    assert!(out_b.contains("jepa=on") && out_b.contains("rosetta=on"), "{out_b}");
    let rows_b: Vec<&str> = out_b.lines().filter(|l| l.contains("pack1:")).collect();
    assert!(
        rows_b.first().is_some_and(|r| r.contains("doc_a.md")),
        "R1 (b) jepa+rosetta failed exact match! rows={rows_b:?}\nfull:\n{out_b}"
    );
    let score_b = parse_jsonl_field_f64(tel_b.trim(), "csls_score").unwrap_or(-99.0);
    assert!(score_b > 0.5, "R1 (b) expected dense_score > 0.5, got {score_b} in {tel_b}");

    // R1 (c): `--no-jepa --no-rosetta`
    let (out_c, tel_c) = run_find(&["--no-jepa", "--no-rosetta"], doc_a, &tel_path)?;
    assert!(out_c.contains("jepa=off") && out_c.contains("rosetta=off"), "{out_c}");
    let rows_c: Vec<&str> = out_c.lines().filter(|l| l.contains("pack1:")).collect();
    assert!(
        rows_c.first().is_some_and(|r| r.contains("doc_a.md")),
        "R1 (c) --no-jepa failed exact match! rows={rows_c:?}\nfull:\n{out_c}"
    );
    let score_c = parse_jsonl_field_f64(tel_c.trim(), "csls_score").unwrap_or(-99.0);
    assert!(score_c > 0.5, "R1 (c) expected dense_score > 0.5, got {score_c} in {tel_c}");

    // R3: mismatched-layer `.anmx` passport (L99 vs mock backend L1) MUST NOT be applied!
    let fp = anamnesis_v2::model_fingerprint_hex(&model_file)?;
    let d = anamnesis_v2::HUB_ANCHORS_DIM;
    let mut eye_flat = vec![0.0f32; d * d];
    for i in 0..d {
        eye_flat[i * d + i] = 1.0;
    }
    let bad_map = anamnesis_v2::ProcrustesMap::new(
        d,
        format!("model:{fp}:L99"),
        "hub:qwen3_4b_l12".into(),
        eye_flat.clone(),
    )?;
    anamnesis_v2::save_passport_f16(&bad_map, &models_dir, &fp)?;
    let (out_mm, _) = run_find(&["--rosetta"], doc_a, &tel_path)?;
    assert!(
        out_mm.contains("rosetta=off") && out_mm.contains("jepa=off") && out_mm.contains("disagrees with active L1"),
        "R3 mismatched-layer passport was silently applied!\n{out_mm}"
    );

    // R3b: legacy ANMX0001 passport matching active layer MUST STILL fail closed without --force-rosetta!
    let legacy_map = anamnesis_v2::ProcrustesMap::new(
        d,
        format!("model:{fp}:L1"),
        "hub:qwen3_4b_l12".into(),
        eye_flat,
    )?;
    anamnesis_v2::save_passport_f16(&legacy_map, &models_dir, &fp)?;
    let (out_leg, _) = run_find(&["--rosetta"], doc_a, &tel_path)?;
    assert!(
        out_leg.contains("rosetta=off") && out_leg.contains("jepa=off"),
        "legacy ANMX0001 without held-out gate must fail closed!\n{out_leg}"
    );

    // R1 + R2: `.bank` FS (`TextSketch512`) exact match scores positive `z_score > 0`
    // and crisp 3-doc bank + noisy 50-doc bridged bank never returns lower-z ahead of higher-z!
    let crisp_dir = s.0.join("crisp");
    let noisy_dir = s.0.join("noisy");
    fs::create_dir_all(&crisp_dir)?;
    fs::create_dir_all(&noisy_dir)?;
    fs::write(crisp_dir.join("c1.md"), format!("{doc_a}\n"))?;
    fs::write(crisp_dir.join("c2.md"), "Distributed consensus raft quorum append entries heartbeat.\n")?;
    fs::write(crisp_dir.join("c3.md"), "Distributed consensus raft quorum term vote persistence.\n")?;
    for i in 0..50 {
        fs::write(
            noisy_dir.join(format!("n{i:02}.md")),
            format!(
                "Distributed consensus raft quorum generic noisy filler shard topic_{i} alpha_{i} beta_{i} gamma_{i}.\n"
            ),
        )?;
    }
    let bank_path = s.0.join("r2.bank");
    let bank = anamnesis_v2::Bank::open_or_create(&bank_path)?;
    bank.add_fs_leaf("crisp", &crisp_dir, &[])?;
    bank.add_fs_leaf("noisy", &noisy_dir, &[])?;
    bank.sync_all()?;
    drop(bank);

    let tel_bank = s.0.join("tel_bank.jsonl");
    let mut bcmd = s.command();
    bcmd.env("XDG_DATA_HOME", &data_home).args([
        "repl",
        "--config",
        "test.toml",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--bank",
        bank_path.to_str().ok_or("utf8")?,
        "--no-rosetta",
        "--temp",
        "0",
        "--log-states",
    ]);
    s.config(&format!(
        "model_dirs = []\n\
         [telemetry]\n\
         log_states = true\n\
         path = \"{}\"\n",
        tel_bank.display()
    ))?;
    let mut bchild = bcmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = bchild.stdin.take() {
        writeln!(stdin, "/find {doc_a}\n/quit")?;
    }
    let bout = bchild.wait_with_output()?;
    let btext = output(&bout);
    assert!(bout.status.success(), "{btext}");
    let btel = fs::read_to_string(&tel_bank)?;
    let bz = parse_jsonl_field_f64(btel.trim(), "z_score").unwrap_or(-99.0);
    assert!(
        bz > 0.0,
        "R1 `.bank` exact TextSketch match MUST score z_score > 0 (got {bz})!\ntel={btel}\nout={btext}"
    );
    let brows: Vec<&str> = btext
        .lines()
        .filter(|l| l.contains("crisp:") || l.contains("noisy:"))
        .collect();
    assert!(
        brows.first().is_some_and(|r| r.contains("crisp:c1.md")),
        "R2 crisp exact match c1.md must rank #1! rows={brows:?}\nfull:\n{btext}"
    );
    Ok(())
}

#[test]
fn n3_live_utf8_eof_append_pan_down_up() -> Result<()> {
    let s = Sandbox::new()?;
    let Some(so_path) = compile_mock_backend(&s)? else {
        return Ok(());
    };
    let model_file = s.0.join("mock_model.gguf");
    fs::write(&model_file, b"GGUF-mock-model-n3-utf8-pan-v114")?;
    let docs = s.0.join("docs");
    fs::create_dir_all(&docs)?;
    let log_file = docs.join("utf8.log");
    fs::write(
        &log_file,
        "line 1 alpha header\nline 2 beta record\nline 3 gamma café\nline 4 delta résumé\n",
    )?;
    let data_home = s.0.join("data");
    s.config("model_dirs = []\n")?;

    let mut cmd = s.command();
    cmd.env("XDG_DATA_HOME", &data_home).args([
        "repl",
        "--config",
        "test.toml",
        "--model",
        model_file.to_str().ok_or("utf8")?,
        "--backend-lib",
        so_path.to_str().ok_or("utf8")?,
        "--index",
        docs.to_str().ok_or("utf8")?,
        "--no-rosetta",
        "--no-color",
        "--temp",
        "0",
    ]);
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdin = child.stdin.take().ok_or("stdin")?;
    let mut stdout = std::io::BufReader::new(child.stdout.take().ok_or("stdout")?);
    use std::io::BufRead;
    let read_until = |reader: &mut dyn BufRead, needle: &str| -> Result<String> {
        let mut collected = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Err(format!("unexpected EOF waiting for {needle:?}: {collected}").into());
            }
            collected.push_str(&line);
            if line.contains(needle) {
                return Ok(collected);
            }
        }
    };

    writeln!(stdin, "/mount utf8.log")?;
    stdin.flush()?;
    let _ = read_until(&mut stdout, "utf8.log")?;

    // Append multi-byte UTF-8 lines directly to EOF while tab is mounted.
    let mut f = fs::OpenOptions::new().append(true).open(&log_file)?;
    writeln!(f, "line 5 café — 🚀✨ 日本語")?;
    writeln!(f, "line 6 अंतिम — ΩΔΦ")?;
    f.sync_all()?;
    drop(f);

    writeln!(stdin, "/down 60")?;
    stdin.flush()?;
    let down_out = read_until(&mut stdout, "lines ")?;
    assert!(
        down_out.contains("lines 1-6 of 6"),
        "expected updated 6-line span after /down:\n{down_out}"
    );

    writeln!(stdin, "/up 60")?;
    stdin.flush()?;
    // Wait for /up response (either another `lines ` pan or `already at top of document`)
    let mut up_line = String::new();
    stdout.read_line(&mut up_line)?;
    assert!(
        up_line.contains("already at top of document") || up_line.contains("lines "),
        "unexpected /up response:\n{up_line}"
    );

    writeln!(stdin, "/quit")?;
    stdin.flush()?;
    let out = child.wait_with_output()?;
    assert!(out.status.success(), "{}", output(&out));
    Ok(())
}

#[test]
fn s1_setup_rosetta_early_wsig_error_exits_cleanly_without_sigsegv() -> Result<()> {
    let s = Sandbox::new()?;
    let Some(so_path) = compile_mock_backend(&s)? else {
        return Ok(());
    };
    let model_file = s.0.join("mock_model.gguf");
    fs::write(&model_file, b"GGUF-mock-model-s1-fail-wsig-v114")?;
    let data_home = s.0.join("data");
    let models_dir = data_home.join("anamnesis/models");
    let marker = s.0.join("destroy_order.log");
    s.config("model_dirs = []\n")?;

    let mut cmd = s.command();
    cmd.env("XDG_DATA_HOME", &data_home)
        .env("MOCK_BACKEND_DESTROY_MARKER", &marker)
        .args([
            "setup",
            "--config",
            "test.toml",
            "--rosetta",
            "--model",
            model_file.to_str().ok_or("utf8")?,
            "--backend-lib",
            so_path.to_str().ok_or("utf8")?,
            "--backend-symbol",
            "mock_open_fail_wsig",
            "--models-dir",
            models_dir.to_str().ok_or("utf8")?,
        ]);
    let out = cmd.output()?;
    let text = output(&out);
    assert_eq!(
        out.status.code(),
        Some(1),
        "setup --rosetta early wsig error must exit cleanly with code 1 (not SIGSEGV): {:?}\n{text}",
        out.status
    );
    assert!(
        !text.trim().is_empty(),
        "expected error message on stderr/stdout for failing wsig"
    );
    let trace = fs::read_to_string(&marker)?;
    let lines: Vec<&str> = trace.lines().collect();
    assert_eq!(
        lines,
        vec!["destroy", "dtor"],
        "vtable.destroy MUST execute before dlclose destructor on early `?` error: {lines:?}"
    );
    Ok(())
}
