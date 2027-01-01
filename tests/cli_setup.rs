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
