// SPDX-License-Identifier: MIT
mod cli_support;
use cli_support::*;
use std::{fs, os::unix::fs::symlink, path::Path, process::Command};
#[test]
fn config_file_boundaries() -> Result<()> {
    let s = Sandbox::new()?;
    let default = s.run(&["models"])?;
    assert!(default.status.success() && output(&default).contains("cache/anamnesis/models"));
    let empty_paths = s.run(&["models", "--paths"])?;
    assert!(empty_paths.status.success() && empty_paths.stdout.is_empty());
    let list = |file: &str| s.run(&["models", "--config", file]);
    assert!(!list("missing")?.status.success());
    assert!(!list(".")?.status.success());
    fifo(&s.0.join("pipe"))?;
    assert!(!list("pipe")?.status.success());
    s.config(&" ".repeat(65537))?;
    assert!(output(&list("test.toml")?).contains("64 KiB"));
    s.config("model_dirs=['~/models']")?;
    symlink("test.toml", s.0.join("alias"))?;
    assert!(output(&list("alias")?).contains(&s.0.join("models").display().to_string()));
    assert!(!s
        .command()
        .env_remove("HOME")
        .args(["models", "--config", "alias"])
        .status()?
        .success());
    Ok(())
}

#[test]
fn discovery_and_resolution() -> Result<()> {
    let s = Sandbox::new()?;
    fs::create_dir_all(s.0.join("a/sub"))?;
    fs::create_dir_all(s.0.join("b/nested/deeper"))?;
    fs::write(s.0.join("b/nested/deeper/hidden.gguf"), "")?;
    for path in [
        "a/sub/Qwen3-0.6B-Q8_0.GGUF",
        "a/Qwen3-4B.gguf",
        "b/Qwen3-4B.gguf",
        "local",
    ] {
        fs::write(s.0.join(path), "invalid GGUF")?;
    }
    symlink("..", s.0.join("a/sub/loop"))?;
    fifo(&s.0.join("a/pipe.gguf"))?;
    s.config("model_dirs=['~/a','missing','a/sub','a','b']\ndefault_model='qwen3-0.6b'")?;
    let list = output(&s.run(&["models", "--config", "test.toml"])?);
    assert_eq!(
        list,
        concat!(
            "~/a (1 model)\n  Qwen3-4B            0.0 MiB\n\n",
            "~/a/sub (1 model)\n* Qwen3-0.6B-Q8_0     0.0 MiB  (default)\n\n",
            "~/b (1 model)\n  Qwen3-4B            0.0 MiB\n",
        )
    );
    let paths = s.run(&["models", "--paths", "--no-color", "--config", "test.toml"])?;
    assert!(paths.status.success());
    let expected = [
        "a/Qwen3-4B.gguf",
        "a/sub/Qwen3-0.6B-Q8_0.GGUF",
        "b/Qwen3-4B.gguf",
    ]
    .map(|p| format!("{}\n", s.0.join(p).display()))
    .concat();
    assert_eq!(paths.stdout, expected.as_bytes());
    for name in ["qwen3-0.6b", "qWeN3-0.6B-Q8_0.gGuF", "local", "./local"] {
        let out = s.run(&["serve", "--config", "test.toml", "-m", name])?;
        assert!(
            output(&out).contains("unsupported GGUF header"),
            "{}",
            output(&out)
        );
    }
    assert!(output(&s.run(&["repl", "--config", "test.toml"])?).contains("unsupported GGUF header"));
    for name in ["qwen3", "Qwen3-4b"] {
        let out = s.run(&["repl", "--config", "test.toml", "--model", name])?;
        let text = output(&out);
        assert!(
            !out.status.success()
                && text.contains("ambiguous")
                && text.contains("a/Qwen3-4B.gguf")
                && text.contains("b/Qwen3-4B.gguf")
        );
    }
    let missing = s.run(&["repl", "--config", "test.toml", "-m", "other"])?;
    assert!(!missing.status.success() && output(&missing).contains("anamnesis models"));
    Ok(())
}

#[test]
fn cpu_profile_lifecycle() -> Result<()> {
    let Ok(model) = std::env::var("ANAMNESIS_TEST_MODEL_06B") else {
        eprintln!("[SKIPPED: missing model fixture] ANAMNESIS_TEST_MODEL_06B not set");
        return Ok(());
    };
    let s = Sandbox::new()?;
    let run = |profile: Option<&Path>| -> Result<String> {
        let mut cmd = s.command();
        cmd.args(["repl", "--config", "test.toml", "-m", &model]);
        if let Some(path) = profile {
            cmd.env("FOVEA_KV_PROFILE", path);
        }
        let out = cmd.output()?;
        assert!(out.status.success(), "{}", output(&out));
        assert!(output(&out).contains("open_nvidia_fds=0"));
        Ok(output(&out))
    };
    s.config("profiles_dir='cache'")?;
    assert!(run(None)?.contains("[profile] saved"));
    let cache = s.0.join("cache");
    let files = fs::read_dir(&cache)?.collect::<std::io::Result<Vec<_>>>()?;
    assert_eq!(files.len(), 1);
    let path = files[0].path();
    let warm = run(None)?;
    assert!(warm.contains("[profile] loaded") && !warm.contains("calibrating"));
    let saved = s.0.join("saved.json");
    fs::copy(&path, &saved)?;
    fs::write(&path, "{}")?;
    assert!(run(None)?.contains("rejected cached profile"));
    fs::remove_file(&path)?;
    symlink(&saved, &path)?;
    let before = fs::read(&saved)?;
    assert!(run(None)?.contains("rejected cached profile"));
    assert!(!path.is_symlink());
    assert_eq!(before, fs::read(&saved)?);
    s.config("profiles_dir='saved.json/subdir'")?;
    assert!(run(None)?.contains("could not cache profile"));
    let explicit = run(Some(&saved))?;
    assert!(!explicit.contains("calibrating") && !explicit.contains("could not cache"));
    assert_eq!(fs::read_dir(cache)?.count(), 1);
    Ok(())
}

#[test]
fn terminal_colors_respect_flag_and_environment() -> Result<()> {
    let s = Sandbox::new()?;
    fs::write(s.0.join("model.gguf"), "")?;
    s.config("model_dirs=['.']\ndefault_model='model'")?;
    let plain = s.run(&["models", "--config", "test.toml"])?;
    assert!(plain.status.success() && !plain.stdout.contains(&0x1b));
    for (env_value, flag, colored) in [
        (None, "", true),
        (Some(""), "", true),
        (Some("1"), "", false),
        (None, "--no-color", false),
    ] {
        let mut cmd = Command::new("script");
        cmd.current_dir(&s.0)
            .env("HOME", &s.0)
            .env_remove("NO_COLOR")
            .env("ANAMNESIS_BIN", env!("CARGO_BIN_EXE_anamnesis"));
        if let Some(value) = env_value {
            cmd.env("NO_COLOR", value);
        }
        let out = cmd
            .args([
                "-qec",
                &format!(r#""$ANAMNESIS_BIN" models --config test.toml {flag}"#),
                "/dev/null",
            ])
            .output()?;
        assert!(out.status.success(), "{}", output(&out));
        let tty = String::from_utf8(out.stdout)?.replace("\r\n", "\n");
        assert_eq!(tty.contains("\x1b[1;32m"), colored);
        assert_eq!(tty.contains("\x1b[2m"), colored);
        let stripped = tty
            .replace("\x1b[1;32m", "")
            .replace("\x1b[2m", "")
            .replace("\x1b[0m", "");
        assert_eq!(stripped.as_bytes(), plain.stdout);
    }
    Ok(())
}

#[test]
fn pagination_toml_and_cli_flags_validate() -> Result<()> {
    let s = Sandbox::new()?;
    fs::write(s.0.join("model.gguf"), "invalid GGUF")?;
    for (body, needle) in [
        ("[pagination]\nmax_hops = 0\n", "max_hops"),
        ("[pagination]\nheader_style = \"ALLCAPS\"\n", "header_style"),
        ("[pagination]\nmin_z = nan\n", "finite float"),
    ] {
        s.config(body)?;
        let out = s.run(&["models", "--config", "test.toml"])?;
        assert!(!out.status.success(), "expected failure for {body}");
        assert!(output(&out).contains(needle), "{}", output(&out));
    }
    s.config("model_dirs=['.']\ndefault_model='model'\n[pagination]\nenabled = true\nmax_hops = 3\nheader_style = \"calm_closeness\"\nmin_z = 0.0\n")?;
    let bad_flag = s.run(&["repl", "--config", "test.toml", "--max-hops", "0"])?;
    assert!(!bad_flag.status.success() && output(&bad_flag).contains("max_hops"));
    let ok_flags = s.run(&[
        "serve",
        "--config",
        "test.toml",
        "--direct-paging",
        "--max-hops",
        "2",
    ])?;
    // Fails only at GGUF parsing, confirming CLI flag + TOML validation succeeded.
    assert!(
        output(&ok_flags).contains("unsupported GGUF header"),
        "{}",
        output(&ok_flags)
    );
    Ok(())
}
