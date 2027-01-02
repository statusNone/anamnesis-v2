// SPDX-License-Identifier: MIT
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

fn stub(root: &Path, name: &str, body: &str) -> std::io::Result<()> {
    let p = root.join(name);
    fs::write(&p, format!("#!/usr/bin/env bash\nset -eu\n{body}\n"))?;
    fs::set_permissions(p, fs::Permissions::from_mode(0o755))
}

#[test]
fn both_models_verify_new_and_cached_files() -> std::io::Result<()> {
    let scratch = std::env::temp_dir().join(format!("anamnesis installer {}", std::process::id()));
    fs::create_dir(&scratch)?;
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(scratch.clone());
    stub(
        &scratch,
        "cmake",
        r#"if [[ $1 == --build ]]; then mkdir -p "$2"; touch "$2/libfovea_kv.so"; fi"#,
    )?;
    stub(
        &scratch,
        "cargo",
        r#"mkdir -p "$CARGO_TARGET_DIR/release"; touch "$CARGO_TARGET_DIR/release/anamnesis""#,
    )?;
    stub(
        &scratch,
        "curl",
        r#"for arg in "$@"; do case "$arg" in https://*) echo "$arg" ;; esac; done; echo bad > "${!#}""#,
    )?;
    stub(
        &scratch,
        "sha256sum",
        "tee /dev/stderr | /usr/bin/sha256sum \"$@\"",
    )?;
    for (model, name, rev, digest) in [
        (
            "qwen3-0.6b",
            "Qwen3-0.6B-Q8_0.gguf",
            "23749fefcc72300e3a2ad315e1317431b06b590a",
            "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
        ),
        (
            "qwen3-4b",
            "Qwen3-4B-Q4_K_M.gguf",
            "22c9fc8a8c7700b76a1789366280a6a5a1ad1120",
            "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a",
        ),
    ] {
        let cache = scratch.join("anamnesis/models").join(name);
        for cached in [false, true] {
            if cached {
                fs::write(&cache, "corrupt cache")?;
            }
            let out = Command::new("./install.sh")
                .args(["--backend", "cpu", "--fovea-kv", "../fovea-kv", "--prefix"])
                .arg(scratch.join("prefix"))
                .args(["--download-model", model])
                .env("XDG_CACHE_HOME", &scratch)
                .env("PATH", format!("{}:/usr/bin:/bin", scratch.display()))
                .output()?;
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            println!("{stdout}{stderr}");
            assert!(!out.status.success());
            assert!(stderr.contains(digest) && stdout.contains("FAILED"));
            assert_eq!(stdout.contains(&format!("/resolve/{rev}/{name}")), !cached);
            assert_eq!(cache.exists(), cached);
        }
    }
    Ok(())
}

#[test]
fn cpu_backend_passes_cuda_off_and_targets_v240() -> std::io::Result<()> {
    let scratch = std::env::temp_dir().join(format!("anamnesis-cpu-cmake-{}", std::process::id()));
    fs::create_dir(&scratch)?;
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(scratch.clone());
    let log = scratch.join("cmake.args");
    stub(
        &scratch,
        "cmake",
        &format!(
            "if [[ $1 == --build ]]; then mkdir -p \"$2\"; touch \"$2/libfovea_kv.so\"; else printf '%s\\n' \"$@\" > \"{}\"; fi",
            log.display()
        ),
    )?;
    stub(
        &scratch,
        "cargo",
        r#"mkdir -p "$CARGO_TARGET_DIR/release"; touch "$CARGO_TARGET_DIR/release/anamnesis""#,
    )?;
    let dry = Command::new("./install.sh")
        .args(["--dry-run", "--backend", "cpu", "--fovea-kv", "/nonexistent-check-not-used"])
        .output();
    drop(dry);
    let script = fs::read_to_string("install.sh")?;
    assert!(
        script.contains("--branch v2.4.0"),
        "install.sh must clone fovea-kv v2.4.0"
    );
    assert!(
        !script.contains("v2.3.2"),
        "install.sh must not reference v2.3.2"
    );
    let out = Command::new("./install.sh")
        .args(["--backend", "cpu", "--fovea-kv", "../fovea-kv", "--prefix"])
        .arg(scratch.join("prefix"))
        .env("XDG_CACHE_HOME", &scratch)
        .env("PATH", format!("{}:/usr/bin:/bin", scratch.display()))
        .output()?;
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let cmake_args = fs::read_to_string(&log)?;
    assert!(
        cmake_args.contains("-DFOVEA_KV_ENABLE_CUDA=OFF"),
        "expected CUDA OFF flag in cmake args:\n{cmake_args}"
    );
    Ok(())
}
