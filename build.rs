// SPDX-License-Identifier: MIT
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()?;
    out.status.success().then(|| {
        String::from_utf8_lossy(out.stdout.strip_suffix(b"\n").unwrap_or(&out.stdout)).into_owned()
    })
}

fn checkout_sha(root: &Path) -> Option<String> {
    if !root.join(".git").exists() {
        return None;
    }
    // Changes to tracked inputs can change the dirty suffix without moving HEAD.
    if let Some(output) = git(
        root,
        &[
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
    ) {
        for file in output.split_terminator('\0') {
            if !file.contains(['\r', '\n']) && root.join(file).is_file() {
                println!("cargo:rerun-if-changed={}", root.join(file).display());
            }
        }
    }
    for name in ["HEAD", "index", "packed-refs"]
        .into_iter()
        .map(String::from)
        .chain(git(root, &["symbolic-ref", "-q", "HEAD"]))
    {
        if let Some(path) = git(root, &["rev-parse", "--git-path", &name]) {
            let path = root.join(path);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
    let mut sha = git(root, &["rev-parse", "--short=12", "HEAD"])?;
    if !git(root, &["status", "--porcelain", "--untracked-files=normal"])?.is_empty() {
        sha.push_str("-dirty");
    }
    Some(sha)
}

fn invalid_sha() -> ! {
    eprintln!("invalid ANAMNESIS_BUILD_SHA: expected empty or 12 ASCII hex digits with optional -dirty suffix");
    std::process::exit(1)
}

fn main() {
    let manifest_dir = match env::var("CARGO_MANIFEST_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => return,
    };
    println!("cargo:rerun-if-env-changed=ANAMNESIS_BUILD_SHA");
    let sha = match env::var("ANAMNESIS_BUILD_SHA") {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => checkout_sha(&manifest_dir).unwrap_or_default(),
        Err(env::VarError::NotUnicode(_)) => invalid_sha(),
    };
    let hex = sha.strip_suffix("-dirty").unwrap_or(&sha);
    if !(sha.is_empty() || hex.len() == 12 && hex.bytes().all(|b| b.is_ascii_hexdigit())) {
        invalid_sha();
    }
    println!("cargo:rustc-env=ANAMNESIS_BUILD_SHA={sha}");
    let lib_dir = match env::var("FOVEA_KV_LIB_DIR") {
        Ok(d) if !d.trim().is_empty() => PathBuf::from(d),
        _ => manifest_dir.join("../fovea-kv/build"),
    };
    println!("cargo:rerun-if-env-changed=FOVEA_KV_LIB_DIR");
    println!(
        "cargo:rerun-if-changed={}",
        lib_dir.join("libfovea_kv.so").display()
    );
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=sqlite3");
}
