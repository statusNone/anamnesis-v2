// SPDX-License-Identifier: MIT
use std::{fs, io, path::PathBuf, process::Command};

const BIN: &str = env!("CARGO_BIN_EXE_anamnesis");

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        let out = Command::new("mktemp").arg("-d").output()?;
        if !out.status.success() {
            return Err(io::Error::other("mktemp failed"));
        }
        Ok(Self(PathBuf::from(
            String::from_utf8(out.stdout)
                .map_err(io::Error::other)?
                .trim_end(),
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn build_rejects_invalid_sha() -> io::Result<()> {
    let scratch = Scratch::new()?;
    let dir = &scratch.0;
    fs::create_dir(dir.join("src"))?;
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname='build-sha-test'\nversion='0.1.0'\nedition='2021'\n",
    )?;
    fs::copy("build.rs", dir.join("build.rs"))?;
    fs::write(
        dir.join("src/main.rs"),
        r#"fn main() { println!("{}", env!("ANAMNESIS_BUILD_SHA")); }"#,
    )?;
    for (sha, valid) in [
        (
            "deadbeef0123\ncargo:rustc-env=CARGO_PKG_VERSION=9.9.9",
            false,
        ),
        ("deadbeef0123 ", false),
        ("0123456789ag", false),
        ("deadbeef0123\u{1b}", false),
        ("ABCdef012345-dirty", true),
        ("", true),
    ] {
        let out = Command::new(env!("CARGO"))
            .args(["run", "--offline", "--quiet"])
            .current_dir(dir)
            .env("CARGO_TARGET_DIR", dir.join("target"))
            .env("ANAMNESIS_BUILD_SHA", sha)
            .output()?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), valid, "{stderr}");
        if valid {
            assert_eq!(out.stdout, format!("{sha}\n").as_bytes());
        } else {
            assert!(stderr.contains("invalid ANAMNESIS_BUILD_SHA"), "{stderr}");
            assert!(!stderr.contains("panicked"), "{stderr}");
        }
    }
    Ok(())
}

#[test]
fn update_help_alias() -> io::Result<()> {
    let short = Command::new(BIN).args(["update", "-h"]).output()?;
    let long = Command::new(BIN).args(["update", "--help"]).output()?;
    assert!(short.status.success() && long.status.success());
    assert!(String::from_utf8_lossy(&short.stdout).contains("anamnesis update"));
    assert_eq!(short.stdout, long.stdout);
    Ok(())
}

#[test]
fn flags_are_scoped() -> io::Result<()> {
    for cmd in ["repl", "serve", "models", "update"] {
        let flags: &[&str] = if cmd == "update" {
            &[
                "--bogus",
                "--model",
                "--paths",
                "--config",
                "--bind",
                "--threads",
            ]
        } else {
            &["--check", "--pull", "--force", "--backend"]
        };
        for flag in flags {
            let out = Command::new(BIN).args([cmd, flag]).output()?;
            assert_eq!(out.status.code(), Some(1));
            assert!(String::from_utf8_lossy(&out.stderr).contains("unknown"));
        }
    }
    Ok(())
}

#[test]
fn invalid_receipt_files_fail_closed() -> io::Result<()> {
    let scratch = Scratch::new()?;
    let root = &scratch.0;
    let bin = root.join("bin/anamnesis");
    fs::create_dir(root.join("bin"))?;
    fs::copy(BIN, &bin)?;
    let share = root.join("share/anamnesis");
    fs::create_dir_all(&share)?;
    let file = share.join("install.toml");
    let check = |msg: &str| -> io::Result<()> {
        let out = Command::new("timeout")
            .arg("5")
            .arg(&bin)
            .args(["update", "--check"])
            .env("XDG_DATA_HOME", root.join("xdg"))
            .output()?;
        assert_eq!(out.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&out.stderr).contains(msg));
        Ok(())
    };
    check("no install receipt")?;
    fs::create_dir(&file)?;
    check("regular")?;
    fs::remove_dir(&file)?;
    assert!(Command::new("mkfifo").arg(&file).status()?.success());
    check("regular")?;
    fs::remove_file(&file)?;
    fs::write(&file, vec![b' '; 65537])?;
    check("64 KiB")?;
    fs::rename(&file, root.join("oversized"))?;
    std::os::unix::fs::symlink(root.join("oversized"), &file)?;
    check("os error 40")
}

#[test]
fn local_remote_self_update() -> io::Result<()> {
    let status = Command::new("bash")
        .arg("tests/fixtures/self_update.sh")
        .status()?;
    assert!(status.success());
    Ok(())
}
