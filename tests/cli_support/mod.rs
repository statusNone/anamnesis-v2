// SPDX-License-Identifier: MIT
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU32, Ordering},
};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub struct Sandbox(pub PathBuf);
impl Sandbox {
    pub fn new() -> Result<Self> {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "anam-config-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
    pub fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_anamnesis"));
        cmd.current_dir(&self.0)
            .env("HOME", &self.0)
            .env("XDG_CACHE_HOME", self.0.join("cache"))
            .env("XDG_CONFIG_HOME", self.0.join("config"))
            .env_remove("FOVEA_KV_PROFILE");
        cmd
    }
    pub fn run(&self, args: &[&str]) -> Result<Output> {
        Ok(self.command().args(args).output()?)
    }
    pub fn config(&self, text: &str) -> Result<()> {
        Ok(fs::write(self.0.join("test.toml"), text)?)
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
pub fn output(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}
pub fn fifo(path: &Path) -> Result<()> {
    assert!(Command::new("mkfifo").arg(path).status()?.success());
    Ok(())
}
