// SPDX-License-Identifier: MIT
use super::{config, toml, Result, HELP};
use std::{
    env, fs,
    io::ErrorKind,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Command,
};

#[cfg(target_arch = "x86_64")]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW: i32 = 0o100000;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("define Linux O_NOFOLLOW for this architecture");

struct Receipt {
    repo: PathBuf,
    kv: PathBuf,
    prefix: PathBuf,
    backend: String,
    sha: String,
}

fn parse(text: &str) -> Result<Receipt> {
    let mut fields = toml::receipt_fields(text)?;
    let mut field = |key: &str| {
        fields
            .remove(key)
            .ok_or_else(|| format!("missing receipt key {key}"))
    };
    let mut path = |key: &str| -> Result<PathBuf> {
        let p = PathBuf::from(field(key)?);
        if !p.is_absolute() {
            return Err(format!("receipt {key} requires an absolute path").into());
        }
        Ok(p)
    };
    let repo = path("repo_dir")?;
    let kv = path("fovea_kv_dir")?;
    let prefix = path("prefix")?;
    let backend = field("backend")?;
    if !matches!(backend.as_str(), "cuda" | "cpu") {
        return Err("invalid receipt backend".into());
    }
    let sha = field("installed_sha")?;
    let hex = sha.strip_suffix("-dirty").unwrap_or(&sha);
    if !sha.is_empty() && !(hex.len() == 12 && hex.bytes().all(|b| b.is_ascii_hexdigit())) {
        return Err("invalid installed_sha".into());
    }
    Ok(Receipt {
        repo,
        kv,
        prefix,
        backend,
        sha,
    })
}

fn load(path: &Path) -> Result<Option<Receipt>> {
    // Linux O_NONBLOCK | O_NOFOLLOW. Inspect the opened file before reading.
    match fs::OpenOptions::new()
        .read(true)
        .custom_flags(0o4000 | O_NOFOLLOW)
        .open(path)
    {
        Ok(file) => Ok(Some(parse(&config::read_text(file, "install receipt")?)?)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display()).into()),
    }
}

fn discover() -> Result<Receipt> {
    let exe = env::current_exe()?;
    let prefix = exe
        .parent()
        .and_then(Path::parent)
        .ok_or("missing executable prefix")?;
    if let Some(r) = load(&prefix.join("share/anamnesis/install.toml"))? {
        return Ok(r);
    }
    load(&config::base("XDG_DATA_HOME", ".local/share")?.join("install.toml"))?.ok_or_else(|| {
        "no install receipt found; run ./install.sh from your anamnesis-v2 checkout first".into()
    })
}

fn git(repo: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8(
        out.stdout
            .strip_suffix(b"\n")
            .unwrap_or(&out.stdout)
            .to_vec(),
    )?)
}

fn is_ancestor(repo: &Path, older: &str, newer: &str) -> Result<bool> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["merge-base", "--is-ancestor", older, newer])
        .output()?;
    match out.status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => Err(format!(
            "git merge-base failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )
        .into()),
    }
}

fn installer(repo: &Path) -> Result<PathBuf> {
    let script = repo.join("install.sh");
    if !fs::symlink_metadata(&script)?.is_file() {
        return Err("expected regular install.sh".into());
    }
    Ok(script)
}

// Keep auto selection in sync with cuda_available in install.sh.
fn auto_backend() -> &'static str {
    let visible =
        env::var_os("CUDA_VISIBLE_DEVICES").is_none_or(|v| !v.is_empty() && v != "NoDevFiles");
    if visible
        && Path::new("/dev/nvidiactl").exists()
        && env::var_os("PATH").is_some_and(|paths| {
            env::split_paths(&paths).any(|dir| {
                fs::metadata(dir.join("nvcc"))
                    .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            })
        })
    {
        "cuda"
    } else {
        "cpu"
    }
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let (mut check, mut pull, mut force) = (false, false, false);
    let mut backend = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check" => check = true,
            "--pull" => pull = true,
            "--force" => force = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--backend" => {
                let value = args.next().ok_or("missing value for --backend")?;
                if !matches!(value.as_str(), "auto" | "cuda" | "cpu") {
                    return Err("invalid --backend".into());
                }
                backend = Some(value);
            }
            _ => return Err(format!("unknown update option {arg}").into()),
        }
    }
    let r = discover()?;
    installer(&r.repo)?;
    if !r.kv.is_dir() {
        return Err("fovea_kv_dir must be an existing directory".into());
    }
    if !r.repo.join(".git").exists() {
        return Err("repo_dir must be a Git checkout root (missing .git)".into());
    }
    let top = git(&r.repo, &["rev-parse", "--show-toplevel"])?;
    if fs::canonicalize(top)? != fs::canonicalize(&r.repo)? {
        return Err("repo_dir does not match the Git checkout root".into());
    }
    let inspect = || -> Result<(String, bool)> {
        Ok((
            git(&r.repo, &["rev-parse", "--short=12", "HEAD"])?,
            !git(
                &r.repo,
                &["status", "--porcelain", "--untracked-files=normal"],
            )?
            .is_empty(),
        ))
    };
    let (mut head, mut dirty) = inspect()?;
    let mut upstream = None;
    let mut upstream_ahead = false;
    if pull {
        if dirty {
            return Err(
                "working tree has uncommitted changes; commit or stash before --pull".into(),
            );
        }
        if check {
            git(
                &r.repo,
                &["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
            )?;
            git(&r.repo, &["fetch", "--quiet"])?;
            if !is_ancestor(&r.repo, "@{u}", "HEAD")? {
                if !is_ancestor(&r.repo, "HEAD", "@{u}")? {
                    return Err(
                        "cannot fast-forward: local and upstream branches have diverged".into(),
                    );
                }
                upstream_ahead = true;
            }
            upstream = Some(git(&r.repo, &["rev-parse", "--short=12", "@{u}"])?);
        } else {
            git(&r.repo, &["pull", "--ff-only"])?;
            (head, dirty) = inspect()?;
        }
    }
    let installed = match env!("ANAMNESIS_BUILD_SHA") {
        "" => &r.sha,
        sha => sha,
    };
    let target = if dirty { format!("{head}-dirty") } else { head };
    let chosen = match backend.as_deref() {
        Some("auto") => auto_backend(),
        Some(value) => value,
        None => &r.backend,
    };
    let available = installed != target || dirty || chosen != r.backend || upstream_ahead;
    if check {
        println!("installed: {installed}\nrepo HEAD: {target}");
        if let Some(u) = upstream {
            println!("upstream: {u}");
        }
        println!(
            "{}",
            if available {
                "update available"
            } else {
                "up to date"
            }
        );
    } else if !available && !force {
        println!("anamnesis is already up to date ({target})");
    } else {
        let status = Command::new("bash")
            .arg("--")
            .arg(installer(&r.repo)?)
            .arg("--prefix")
            .arg(&r.prefix)
            .arg("--backend")
            .arg(chosen)
            .arg("--fovea-kv")
            .arg(&r.kv)
            .status()?;
        if !status.success() {
            return Err(format!("install.sh failed ({status})").into());
        }
        println!(
            "updated anamnesis: {installed} -> {target} ({})",
            r.prefix.join("bin/anamnesis").display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const GOOD: &str = "repo_dir='/repo'\nfovea_kv_dir='/kv'\nprefix='/p'\nbackend='cpu'\ninstalled_sha='0123456789ab'";
    #[test]
    fn receipt_schema() -> Result<()> {
        assert_eq!(parse(GOOD)?.prefix, Path::new("/p"));
        for bad in [
            format!("{GOOD}\nx='x'"),
            format!("{GOOD}\nbackend='cpu'"),
            GOOD.replace("prefix='/p'", ""),
            GOOD.replace("cpu", "auto"),
            GOOD.replace("/p", ""),
            GOOD.replace("'/p'", r#""/p\n""#),
        ] {
            assert!(parse(&bad).is_err(), "{bad}");
        }
        Ok(())
    }
}
