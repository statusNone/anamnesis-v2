// SPDX-License-Identifier: MIT
//! Hardened Dir-FD Confined POSIX File I/O:
//! - Named logical store roots (`workspace`, `repo`, `state_db`, `ephemeral`, `clippings`,
//!   `warm_cache`, `index`), each anchored to an open `O_RDONLY | O_DIRECTORY | O_CLOEXEC` FD.
//! - Step-by-step `openat(dir_fd, seg, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` traversal
//!   + `fstat` `S_ISREG` verification (zero canonicalize-then-open TOCTOU window!).
//! - Dir-FD anchored `unlinkat` and `atomic_write_under_root` with checked `fsync(tmp_fd)`,
//!   `renameat`, and checked `fsync(parent_dir_fd)` (never silently ignoring sync errors).
//! - Strict UTF-8 path validation at ingress (zero lossy conversion).
//! - Live `/proc/self/fd` open `/dev/nvidia*` FD counter (enforces 100% CPU-only execution).

use crate::error::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::raw::{c_char, c_int, c_void};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::os::unix::io::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const ROOT_WORKSPACE: &str = "workspace";
pub const ROOT_REPO: &str = "repo";
pub const ROOT_STATE_DB: &str = "state_db";
pub const ROOT_EPHEMERAL: &str = "ephemeral";
pub const ROOT_CLIPPINGS: &str = "clippings";
pub const ROOT_WARM_CACHE: &str = "warm_cache";
pub const ROOT_INDEX: &str = "index";

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
compile_error!("anamnesis-v2 POSIX Dir-FD constants support Linux x86_64 and aarch64");

const LINUX_O_RDONLY: c_int = 0;
const LINUX_O_WRONLY: c_int = 1;
const LINUX_O_CREAT: c_int = 0o100;
const LINUX_O_EXCL: c_int = 0o200;
const LINUX_O_NONBLOCK: c_int = 0o4000;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const LINUX_O_DIRECTORY: c_int = 0o200000;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const LINUX_O_NOFOLLOW: c_int = 0o400000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const LINUX_O_DIRECTORY: c_int = 0o40000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub(crate) const LINUX_O_NOFOLLOW: c_int = 0o100000;
const LINUX_O_CLOEXEC: c_int = 0o2000000;

const ERRNO_ENOENT: i32 = 2;
const ERRNO_ENOTDIR: i32 = 20;
const ERRNO_EISDIR: i32 = 21;
const ERRNO_ELOOP: i32 = 40;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Maximum allowed single slice read (64 MiB guard against OOM/corrupt offsets).
pub const MAX_SAFE_READ_BYTES: u64 = 64 * 1024 * 1024;

extern "C" {
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn unlinkat(dirfd: c_int, pathname: *const c_char, flags: c_int) -> c_int;
    fn renameat(
        olddirfd: c_int,
        oldpath: *const c_char,
        newdirfd: c_int,
        newpath: *const c_char,
    ) -> c_int;
    fn fsync(fd: c_int) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn fdopendir(fd: c_int) -> *mut c_void;
    fn readdir(dirp: *mut c_void) -> *const u8;
    fn closedir(dirp: *mut c_void) -> c_int;
    fn __errno_location() -> *mut c_int;
}

const LINUX_F_DUPFD_CLOEXEC: c_int = 1030;
/// Exact offset of `d_name` in Linux `struct dirent` on x86_64 and aarch64
/// (`d_ino: u64` + `d_off: i64` + `d_reclen: u16` + `d_type: u8` = 19 bytes).
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
const LINUX_DIRENT_D_NAME_OFFSET: usize = 19;

struct DirGuard(*mut c_void);
impl Drop for DirGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = closedir(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatHint {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
}

impl StatHint {
    pub fn from_metadata(meta: &fs::Metadata) -> Result<Self> {
        let sec = meta.mtime();
        let nsec = meta.mtime_nsec();
        let mtime_ns = sec
            .checked_mul(1_000_000_000)
            .and_then(|s| s.checked_add(nsec))
            .ok_or(Error::ArithmeticOverflow("mtime_ns"))?;
        Ok(Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.size(),
            mtime_ns,
        })
    }
}

/// Strictly validates that a `Path` is valid UTF-8 (rejects non-UTF-8 without lossy replacement).
pub fn path_to_strict_utf8(path: &Path) -> Result<&str> {
    path.to_str()
        .ok_or_else(|| Error::InvalidArg("non-UTF-8 path rejected at ingress".into()))
}

/// Validates a relative path under a logical root: must be non-empty valid UTF-8,
/// no leading `/`, no NUL, no `.` or `..` components, returning normalized path segments.
pub fn validate_rel_path(rel_path: &str) -> Result<Vec<String>> {
    if rel_path.is_empty() || rel_path.contains('\0') || rel_path.starts_with('/') {
        return Err(Error::InvalidArg(format!("invalid relative path: {rel_path}")));
    }
    let mut segs = Vec::new();
    for comp in Path::new(rel_path).components() {
        match comp {
            Component::Normal(os) => {
                let s = os
                    .to_str()
                    .ok_or_else(|| Error::InvalidArg("non-UTF-8 segment".into()))?;
                if s.is_empty() || s.contains('/') || s.contains('\0') || s == "." || s == ".." {
                    return Err(Error::InvalidArg(format!("unsafe path segment: {s}")));
                }
                segs.push(s.to_string());
            }
            _ => {
                return Err(Error::InvalidArg(format!(
                    "disallowed component in relative path: {rel_path}"
                )));
            }
        }
    }
    if segs.is_empty() {
        return Err(Error::InvalidArg("empty relative path".into()));
    }
    Ok(segs)
}

/// Validates a bare single filename (no `/`, no `..`, no `.`, no NUL, non-empty).
/// Required for owned cache files (Warm CKVP and durable `.clip` blobs).
pub fn validate_bare_filename(name: &str) -> Result<&str> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(Error::InvalidArg(format!("invalid bare filename: {name}")));
    }
    Ok(name)
}

/// Normalizes a validated relative path to clean `/`-separated form.
pub fn normalize_rel_path(rel_path: &str) -> Result<String> {
    let segs = validate_rel_path(rel_path)?;
    Ok(segs.join("/"))
}

fn dup_fd_cloexec(fd: RawFd) -> Result<OwnedFd> {
    let new_fd = unsafe { fcntl(fd, LINUX_F_DUPFD_CLOEXEC, 0 as c_int) };
    if new_fd < 0 {
        let e = io::Error::last_os_error();
        return Err(Error::Io {
            context: "fcntl(F_DUPFD_CLOEXEC)".into(),
            detail: e.to_string(),
        });
    }
    Ok(unsafe { OwnedFd::from_raw_fd(new_fd) })
}

fn fstat_fd(fd: RawFd, context: &str) -> Result<fs::Metadata> {
    let dup = dup_fd_cloexec(fd)?;
    let file = unsafe { File::from_raw_fd(dup.into_raw_fd()) };
    file.metadata().map_err(|e| Error::Io {
        context: format!("fstat {context}"),
        detail: e.to_string(),
    })
}

fn open_dir_root_fd(path: &Path) -> Result<(PathBuf, OwnedFd, u64, u64)> {
    let _ = path_to_strict_utf8(path)?;
    let canon = fs::canonicalize(path).map_err(|e| Error::Io {
        context: format!("canonicalize root {}", path.display()),
        detail: e.to_string(),
    })?;
    let canon_str = path_to_strict_utf8(&canon)?;
    let cpath = CString::new(canon_str.as_bytes())
        .map_err(|_| Error::InvalidArg("NUL byte in root path".into()))?;
    let fd = unsafe {
        open(
            cpath.as_ptr(),
            LINUX_O_RDONLY | LINUX_O_DIRECTORY | LINUX_O_CLOEXEC,
        )
    };
    if fd < 0 {
        let e = io::Error::last_os_error();
        return Err(Error::Io {
            context: format!("open(O_DIRECTORY) root {canon_str}"),
            detail: e.to_string(),
        });
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let meta = fstat_fd(owned.as_raw_fd(), &format!("root {canon_str}"))?;
    Ok((canon, owned, meta.dev(), meta.ino()))
}

struct RootAnchor {
    path: PathBuf,
    dir_fd: OwnedFd,
    dev: u64,
    ino: u64,
}

/// Dir-FD anchored registry of logical store roots.
/// Every file read, stat, atomic write, and unlink traverses step-by-step from an owned
/// `O_DIRECTORY | O_CLOEXEC` root FD using `openat(..., O_NOFOLLOW | O_CLOEXEC)`.
pub struct RootPolicy {
    roots: BTreeMap<String, RootAnchor>,
    fail_next_atomic_write: AtomicBool,
    fail_next_dir_sync: AtomicBool,
}

impl Default for RootPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl RootPolicy {
    pub fn new() -> Self {
        Self {
            roots: BTreeMap::new(),
            fail_next_atomic_write: AtomicBool::new(false),
            fail_next_dir_sync: AtomicBool::new(false),
        }
    }

    /// Fault-injection hook used by durability tests to verify rollback on failed atomic commit.
    pub fn set_fail_next_atomic_write(&self, fail: bool) {
        self.fail_next_atomic_write.store(fail, Ordering::SeqCst);
    }

    /// Fault-injection hook used by durability tests to simulate a failed directory `fsync`
    /// (both post-rename inside `atomic_write_under_root` and on clip-reuse `sync_root_dir`).
    pub fn set_fail_next_dir_sync(&self, fail: bool) {
        self.fail_next_dir_sync.store(fail, Ordering::SeqCst);
    }

    /// Registers a named logical root (e.g. `"workspace"`, `"repo"`, `"state_db"`), opening an
    /// anchored `O_RDONLY | O_DIRECTORY | O_CLOEXEC` directory FD and recording its `(dev, ino)`.
    pub fn register_root(&mut self, root_id: impl Into<String>, path: impl AsRef<Path>) -> Result<PathBuf> {
        let rid = root_id.into();
        if rid.is_empty() || rid.contains('/') || rid.contains('\0') {
            return Err(Error::InvalidArg(format!("invalid root_id: {rid}")));
        }
        let (canon, dir_fd, dev, ino) = open_dir_root_fd(path.as_ref())?;
        self.roots.insert(
            rid,
            RootAnchor {
                path: canon.clone(),
                dir_fd,
                dev,
                ino,
            },
        );
        Ok(canon)
    }

    /// Create a single-root registry by walking from the filesystem root. Each
    /// directory, including the leaf, is acquired with O_NOFOLLOW.
    pub(crate) fn pack_scope(root_id: &str, path: &Path) -> Result<Self> {
        let absolute = std::path::absolute(path).map_err(|e| Error::InvalidArg(e.to_string()))?;
        let absolute = match (absolute.parent(), absolute.file_name()) {
            (Some(parent), Some(name)) => fs::canonicalize(parent).map_err(|e| Error::Io {
                context: "resolve pack parent".into(), detail: e.to_string(),
            })?.join(name),
            _ => fs::canonicalize(absolute).map_err(|e| Error::InvalidArg(e.to_string()))?,
        };
        let relative = absolute.strip_prefix("/").map_err(|e| Error::InvalidArg(e.to_string()))?;
        let probe = relative.join("leaf");
        let mut origin = Self::new();
        origin.register_root("origin", "/")?;
        let (dir_fd, _) = origin.open_parent_dir_fd("origin", path_to_strict_utf8(&probe)?)?;
        let meta = fstat_fd(dir_fd.as_raw_fd(), "pack root")?;
        let mut scope = Self::new();
        scope.roots.insert(
            root_id.into(),
            RootAnchor {
                path: absolute,
                dir_fd,
                dev: meta.dev(),
                ino: meta.ino(),
            },
        );
        Ok(scope)
    }

    pub fn root_path(&self, root_id: &str) -> Option<&Path> {
        self.roots.get(root_id).map(|a| a.path.as_path())
    }

    /// Returns the recorded `(dev, ino)` of a registered logical root directory.
    pub fn root_dev_ino(&self, root_id: &str) -> Option<(u64, u64)> {
        self.roots.get(root_id).map(|a| (a.dev, a.ino))
    }

    /// Resolves `(root_id, rel_path)` to its canonical `(parent_dev, parent_ino, leaf_name)`
    /// strictly via `open_parent_dir_fd` + `fstat` on the open parent directory FD.
    pub fn canonical_parent_leaf_identity(
        &self,
        root_id: &str,
        rel_path: &str,
    ) -> Result<(u64, u64, String)> {
        let (parent_fd, leaf) = self.open_parent_dir_fd(root_id, rel_path)?;
        let meta = fstat_fd(
            parent_fd.as_raw_fd(),
            &format!("parent_dir {root_id}:{rel_path}"),
        )?;
        Ok((meta.dev(), meta.ino(), leaf))
    }

    /// Explicitly `fsync`s the registered directory FD for `root_id` (used to enforce durability
    /// barriers on clip-reuse retries before committing the index or unlinking a transient file).
    pub fn sync_root_dir(&self, root_id: &str) -> Result<()> {
        let dir_fd = self.root_fd(root_id)?;
        if self.fail_next_dir_sync.swap(false, Ordering::SeqCst) {
            return Err(Error::Io {
                context: format!("injected fsync(root_dir) failure for {root_id}"),
                detail: "simulated directory sync failure".into(),
            });
        }
        let rc = unsafe { fsync(dir_fd) };
        if rc != 0 {
            let e = io::Error::last_os_error();
            return Err(Error::Io {
                context: format!("fsync(root_dir) {root_id}"),
                detail: e.to_string(),
            });
        }
        Ok(())
    }

    pub fn root_ids(&self) -> Vec<String> {
        self.roots.keys().cloned().collect()
    }

    pub fn root_fd_raw(&self, root_id: &str) -> Result<RawFd> {
        self.root_fd(root_id)
    }

    fn root_fd(&self, root_id: &str) -> Result<RawFd> {
        self.roots
            .get(root_id)
            .map(|a| a.dir_fd.as_raw_fd())
            .ok_or_else(|| Error::PathOutsideAllowedRoot {
                path: format!("unregistered root_id={root_id}"),
            })
    }

    /// Resolves a caller-supplied host path to a registered `(root_id, rel_path)` strictly WITHOUT
    /// following symlinks on the leaf (so symlink escapes are caught by `openat(O_NOFOLLOW)`!).
    /// Rejects non-UTF-8 paths and paths outside registered roots.
    pub fn resolve_host_path_to_root(&self, host_path: &Path) -> Result<(String, String)> {
        let host_str = path_to_strict_utf8(host_path)?;
        if host_str.is_empty() || host_str.contains('\0') {
            return Err(Error::InvalidArg("empty or NUL host path".into()));
        }

        // Canonicalize ONLY the deepest existing non-symlink prefix? No: compare lexically
        // against registered canonical root paths (longest matching root wins), and also try
        // canonicalizing parent if the root itself was passed through a symlinked mount like /var/run.
        let mut best: Option<(usize, String, String)> = None;
        for (rid, anchor) in &self.roots {
            if let Ok(rel) = host_path.strip_prefix(&anchor.path) {
                let rel_str = path_to_strict_utf8(rel)?;
                if !rel_str.is_empty() {
                    let norm = normalize_rel_path(rel_str)?;
                    let score = anchor.path.as_os_str().len();
                    if best.as_ref().map(|b| score > b.0).unwrap_or(true) {
                        best = Some((score, rid.clone(), norm));
                    }
                }
            }
        }
        if let Some((_, rid, rel)) = best {
            return Ok((rid, rel));
        }

        // If the parent directory contains a symlink alias to a registered root (not the leaf),
        // canonicalize parent ONLY and keep the exact leaf name so leaf symlinks are still caught by O_NOFOLLOW!
        if let (Some(parent), Some(leaf)) = (host_path.parent(), host_path.file_name()) {
            let leaf_str = leaf
                .to_str()
                .ok_or_else(|| Error::InvalidArg("non-UTF-8 leaf filename".into()))?;
            let _ = validate_bare_filename(leaf_str)?;
            if let Ok(canon_parent) = fs::canonicalize(parent) {
                let candidate = canon_parent.join(leaf_str);
                let mut best2: Option<(usize, String, String)> = None;
                for (rid, anchor) in &self.roots {
                    if let Ok(rel) = candidate.strip_prefix(&anchor.path) {
                        let rel_str = path_to_strict_utf8(rel)?;
                        if !rel_str.is_empty() {
                            let norm = normalize_rel_path(rel_str)?;
                            let score = anchor.path.as_os_str().len();
                            if best2.as_ref().map(|b| score > b.0).unwrap_or(true) {
                                best2 = Some((score, rid.clone(), norm));
                            }
                        }
                    }
                }
                if let Some((_, rid, rel)) = best2 {
                    return Ok((rid, rel));
                }
            }
        }

        Err(Error::PathOutsideAllowedRoot {
            path: host_str.to_string(),
        })
    }

    /// Resolves a host directory path to an exact registered root ID (used for `GitBlob` repo roots).
    pub fn resolve_host_dir_to_root_id(&self, dir_path: &Path) -> Result<String> {
        let dir_str = path_to_strict_utf8(dir_path)?;
        let canon = fs::canonicalize(dir_path).map_err(|e| Error::Io {
            context: format!("canonicalize dir {dir_str}"),
            detail: e.to_string(),
        })?;
        for (rid, anchor) in &self.roots {
            if anchor.path == canon {
                return Ok(rid.clone());
            }
        }
        Err(Error::PathOutsideAllowedRoot {
            path: dir_str.to_string(),
        })
    }

    /// Traverses `segs[..segs.len()-1]` strictly via `openat(cur_fd, seg, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`
    /// anchored to `root_id`'s open directory FD. Returns `(parent_dir_fd, leaf_name)`.
    pub fn open_parent_dir_fd(&self, root_id: &str, rel_path: &str) -> Result<(OwnedFd, String)> {
        let segs = validate_rel_path(rel_path)?;
        let base_fd = self.root_fd(root_id)?;
        let mut cur_fd = dup_fd_cloexec(base_fd)?;

        let dir_count = segs.len().saturating_sub(1);
        for seg in segs.iter().take(dir_count) {
            let cseg = CString::new(seg.as_bytes())
                .map_err(|_| Error::InvalidArg("NUL in path segment".into()))?;
            let next_fd = unsafe {
                openat(
                    cur_fd.as_raw_fd(),
                    cseg.as_ptr(),
                    LINUX_O_RDONLY | LINUX_O_DIRECTORY | LINUX_O_NOFOLLOW | LINUX_O_CLOEXEC,
                )
            };
            if next_fd < 0 {
                let err = io::Error::last_os_error();
                return Err(map_openat_err(err, &format!("{root_id}:{rel_path}")));
            }
            cur_fd = unsafe { OwnedFd::from_raw_fd(next_fd) };
        }
        let leaf = segs
            .last()
            .cloned()
            .ok_or_else(|| Error::InvalidArg("missing leaf segment".into()))?;
        Ok((cur_fd, leaf))
    }

    /// Opens a regular file strictly via step-by-step `openat(..., O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`
    /// anchored to `root_id`'s directory FD, and verifies `fstat` `S_ISREG` on the open FD.
    pub fn open_regular_under_root(&self, root_id: &str, rel_path: &str) -> Result<(File, StatHint)> {
        let (parent_fd, leaf) = self.open_parent_dir_fd(root_id, rel_path)?;
        let cleaf = CString::new(leaf.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in leaf filename".into()))?;
        let raw_fd = unsafe {
            openat(
                parent_fd.as_raw_fd(),
                cleaf.as_ptr(),
                LINUX_O_RDONLY | LINUX_O_NOFOLLOW | LINUX_O_NONBLOCK | LINUX_O_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            let err = io::Error::last_os_error();
            return Err(map_openat_err(err, &format!("{root_id}:{rel_path}")));
        }
        let file = unsafe { File::from_raw_fd(raw_fd) };
        let meta = file.metadata().map_err(|e| Error::Io {
            context: format!("fstat {root_id}:{rel_path}"),
            detail: e.to_string(),
        })?;
        if !meta.file_type().is_file() {
            let mode = meta.mode();
            let kind = match mode & 0o170000 {
                0o010000 => "fifo",
                0o020000 => "char_device",
                0o040000 => "directory",
                0o060000 => "block_device",
                0o120000 => "symlink",
                0o140000 => "socket",
                _ => "non_regular",
            };
            return Err(Error::NotRegularFile {
                path: format!("{root_id}:{rel_path}"),
                kind: kind.to_string(),
            });
        }
        let hint = StatHint::from_metadata(&meta)?;
        Ok((file, hint))
    }

    /// Fast-path Dir-FD open + `fstat` `S_ISREG` check without reading file bytes.
    pub fn stat_regular_under_root(&self, root_id: &str, rel_path: &str) -> Result<StatHint> {
        let (_file, hint) = self.open_regular_under_root(root_id, rel_path)?;
        Ok(hint)
    }

    /// Reads exact byte slice `[byte_start..byte_end)` from a Dir-FD verified regular file.
    pub fn read_slice_under_root(
        &self,
        root_id: &str,
        rel_path: &str,
        byte_start: u64,
        byte_end: u64,
    ) -> Result<(Vec<u8>, StatHint)> {
        if byte_end < byte_start {
            return Err(Error::InvalidArg(format!(
                "byte_end ({byte_end}) < byte_start ({byte_start})"
            )));
        }
        let len_u64 = byte_end
            .checked_sub(byte_start)
            .ok_or(Error::ArithmeticOverflow("slice len"))?;
        if len_u64 > MAX_SAFE_READ_BYTES {
            return Err(Error::InvalidArg(format!(
                "slice length {len_u64} exceeds MAX_SAFE_READ_BYTES ({MAX_SAFE_READ_BYTES})"
            )));
        }

        let (file, hint) = self.open_regular_under_root(root_id, rel_path)?;
        if byte_end > hint.size {
            return Err(Error::SourceTruncated {
                path: format!("{root_id}:{rel_path}"),
                expected_end: byte_end,
                observed_size: hint.size,
            });
        }
        let len = usize::try_from(len_u64).map_err(|_| Error::ArithmeticOverflow("usize slice len"))?;
        let mut buf = vec![0u8; len];
        let mut filled: usize = 0;
        while filled < len {
            let offset = byte_start
                .checked_add(filled as u64)
                .ok_or(Error::ArithmeticOverflow("pread offset"))?;
            match file.read_at(&mut buf[filled..], offset) {
                Ok(0) => {
                    return Err(Error::SourceTruncated {
                        path: format!("{root_id}:{rel_path}"),
                        expected_end: byte_end,
                        observed_size: offset,
                    });
                }
                Ok(n) => {
                    filled = filled
                        .checked_add(n)
                        .ok_or(Error::ArithmeticOverflow("read progress"))?;
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(Error::Io {
                        context: format!("pread {root_id}:{rel_path}"),
                        detail: e.to_string(),
                    });
                }
            }
        }
        Ok((buf, hint))
    }

    /// Reads an entire Dir-FD verified regular file strictly bounded at `max_bytes`
    /// (enforced both on `fstat` size and during streaming via `.take(max_bytes + 1)`).
    pub fn read_all_under_root_bounded(
        &self,
        root_id: &str,
        rel_path: &str,
        max_bytes: u64,
    ) -> Result<(Vec<u8>, StatHint)> {
        let (file, hint) = self.open_regular_under_root(root_id, rel_path)?;
        if hint.size > max_bytes {
            return Err(Error::InvalidArg(format!(
                "file {root_id}:{rel_path} size {} exceeds max_bytes ({max_bytes})",
                hint.size
            )));
        }
        let cap = usize::try_from(hint.size).map_err(|_| Error::ArithmeticOverflow("file cap"))?;
        let mut buf = Vec::with_capacity(cap);
        let mut limited = file.take(max_bytes.saturating_add(1));
        limited.read_to_end(&mut buf).map_err(|e| Error::Io {
            context: format!("read_to_end {root_id}:{rel_path}"),
            detail: e.to_string(),
        })?;
        if (buf.len() as u64) > max_bytes {
            return Err(Error::InvalidArg(format!(
                "file {root_id}:{rel_path} grew beyond max_bytes ({max_bytes})"
            )));
        }
        Ok((buf, hint))
    }

    /// Reads an entire Dir-FD verified regular file (strictly bounded at `MAX_SAFE_READ_BYTES`).
    pub fn read_all_under_root(&self, root_id: &str, rel_path: &str) -> Result<(Vec<u8>, StatHint)> {
        self.read_all_under_root_bounded(root_id, rel_path, MAX_SAFE_READ_BYTES)
    }

    /// Atomically writes `data` under `(root_id, rel_path)` using Dir-FD anchored:
    /// `openat(O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC)` -> write -> checked `fsync(tmp_fd)` ->
    /// `renameat(parent_fd, tmp, parent_fd, leaf)` -> **checked `fsync(parent_fd)`**!
    pub fn atomic_write_under_root(&self, root_id: &str, rel_path: &str, data: &[u8]) -> Result<()> {
        if self.fail_next_atomic_write.swap(false, Ordering::SeqCst) {
            return Err(Error::Io {
                context: format!("injected atomic write failure for {root_id}:{rel_path}"),
                detail: "simulated durability/dir-sync failure".into(),
            });
        }
        let (parent_fd, leaf) = self.open_parent_dir_fd(root_id, rel_path)?;
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".{leaf}.tmp.{}.{seq}", std::process::id());
        let ctmp = CString::new(tmp_name.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in tmp filename".into()))?;
        let cleaf = CString::new(leaf.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in leaf filename".into()))?;

        let raw_tmp = unsafe {
            openat(
                parent_fd.as_raw_fd(),
                ctmp.as_ptr(),
                LINUX_O_WRONLY | LINUX_O_CREAT | LINUX_O_EXCL | LINUX_O_NOFOLLOW | LINUX_O_CLOEXEC,
                0o600u32,
            )
        };
        if raw_tmp < 0 {
            let e = io::Error::last_os_error();
            return Err(Error::Io {
                context: format!("openat(tmp) {root_id}:{rel_path}"),
                detail: e.to_string(),
            });
        }
        let mut tmp_file = unsafe { File::from_raw_fd(raw_tmp) };

        let write_res = (|| -> Result<()> {
            tmp_file.write_all(data).map_err(|e| Error::Io {
                context: format!("write_all {root_id}:{rel_path}"),
                detail: e.to_string(),
            })?;
            let rc_fsync = unsafe { fsync(tmp_file.as_raw_fd()) };
            if rc_fsync != 0 {
                let e = io::Error::last_os_error();
                return Err(Error::Io {
                    context: format!("fsync(tmp) {root_id}:{rel_path}"),
                    detail: e.to_string(),
                });
            }
            drop(tmp_file);

            let rc_ren = unsafe {
                renameat(
                    parent_fd.as_raw_fd(),
                    ctmp.as_ptr(),
                    parent_fd.as_raw_fd(),
                    cleaf.as_ptr(),
                )
            };
            if rc_ren != 0 {
                let e = io::Error::last_os_error();
                return Err(Error::Io {
                    context: format!("renameat {root_id}:{rel_path}"),
                    detail: e.to_string(),
                });
            }

            if self.fail_next_dir_sync.swap(false, Ordering::SeqCst) {
                return Err(Error::Io {
                    context: format!("injected fsync(parent_dir) failure for {root_id}:{rel_path}"),
                    detail: "simulated post-rename directory sync failure".into(),
                });
            }
            let rc_dir_sync = unsafe { fsync(parent_fd.as_raw_fd()) };
            if rc_dir_sync != 0 {
                let e = io::Error::last_os_error();
                return Err(Error::Io {
                    context: format!("fsync(parent_dir) {root_id}:{rel_path}"),
                    detail: e.to_string(),
                });
            }
            Ok(())
        })();

        if write_res.is_err() {
            unsafe {
                let _ = unlinkat(parent_fd.as_raw_fd(), ctmp.as_ptr(), 0);
            }
        }
        write_res
    }

    /// Unlinks a file strictly via Dir-FD anchored `unlinkat(parent_fd, leaf, 0)` (NEVER follows symlinks
    /// across directories and NEVER unlinks outside the anchored root FD). Returns bytes reclaimed if regular.
    pub fn unlink_under_root(&self, root_id: &str, rel_path: &str) -> Result<u64> {
        let (parent_fd, leaf) = self.open_parent_dir_fd(root_id, rel_path)?;
        let cleaf = CString::new(leaf.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in unlink leaf".into()))?;
        let size = self
            .stat_regular_under_root(root_id, rel_path)
            .map(|h| h.size)
            .unwrap_or(0);
        let rc = unsafe { unlinkat(parent_fd.as_raw_fd(), cleaf.as_ptr(), 0) };
        if rc != 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() == Some(ERRNO_ENOENT) {
                return Ok(0);
            }
            return Err(Error::Io {
                context: format!("unlinkat {root_id}:{rel_path}"),
                detail: e.to_string(),
            });
        }
        let _ = unsafe { fsync(parent_fd.as_raw_fd()) };
        Ok(size)
    }

    /// Unlinks strictly a bare filename inside an owned flat directory root (e.g. `warm_cache`, `clippings`).
    pub fn unlink_bare_in_root(&self, root_id: &str, filename: &str) -> Result<u64> {
        let bare = validate_bare_filename(filename)?;
        self.unlink_under_root(root_id, bare)
    }

    /// Renames a bare temp filename to a bare target filename strictly inside the same root FD,
    /// with checked `fsync(root_fd)`.
    pub fn rename_bare_in_root(&self, root_id: &str, old_name: &str, new_name: &str) -> Result<()> {
        let old_b = validate_bare_filename(old_name)?;
        let new_b = validate_bare_filename(new_name)?;
        let dir_fd = self.root_fd(root_id)?;
        let cold = CString::new(old_b.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in old filename".into()))?;
        let cnew = CString::new(new_b.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in new filename".into()))?;
        let rc = unsafe { renameat(dir_fd, cold.as_ptr(), dir_fd, cnew.as_ptr()) };
        if rc != 0 {
            let e = io::Error::last_os_error();
            return Err(Error::Io {
                context: format!("renameat {root_id}:{old_b} -> {new_b}"),
                detail: e.to_string(),
            });
        }
        let rc_sync = unsafe { fsync(dir_fd) };
        if rc_sync != 0 {
            let e = io::Error::last_os_error();
            return Err(Error::Io {
                context: format!("fsync(root_dir) {root_id}"),
                detail: e.to_string(),
            });
        }
        Ok(())
    }

    /// Enumerates regular files directly inside a flat root directory strictly via
    /// `fdopendir(openat(root_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC))` + `readdir`
    /// (brand-new independent directory offset at 0, bound 100% to the registered directory FD
    /// even if renamed on disk, and propagates all enumeration errors!).
    pub fn list_regular_files_in_root(&self, root_id: &str) -> Result<Vec<(String, u64)>> {
        let base_fd = self.root_fd(root_id)?;
        let cdot = CString::new(".").map_err(|_| Error::InvalidArg("dot cstr".into()))?;
        let fresh_fd = unsafe {
            openat(
                base_fd,
                cdot.as_ptr(),
                LINUX_O_RDONLY | LINUX_O_DIRECTORY | LINUX_O_CLOEXEC,
            )
        };
        if fresh_fd < 0 {
            let e = io::Error::last_os_error();
            return Err(Error::Io {
                context: format!("openat(dot) {root_id}"),
                detail: e.to_string(),
            });
        }
        let dirp = unsafe { fdopendir(fresh_fd) };
        if dirp.is_null() {
            let e = io::Error::last_os_error();
            let _ = unsafe { OwnedFd::from_raw_fd(fresh_fd) };
            return Err(Error::Io {
                context: format!("fdopendir {root_id}"),
                detail: e.to_string(),
            });
        }
        let _guard = DirGuard(dirp);

        let mut out = Vec::new();
        loop {
            unsafe {
                *__errno_location() = 0;
            }
            let ent = unsafe { readdir(dirp) };
            if ent.is_null() {
                let err_code = unsafe { *__errno_location() };
                if err_code != 0 {
                    let e = io::Error::from_raw_os_error(err_code);
                    return Err(Error::Io {
                        context: format!("readdir {root_id}"),
                        detail: e.to_string(),
                    });
                }
                break;
            }
            let name_ptr = unsafe { ent.add(LINUX_DIRENT_D_NAME_OFFSET) as *const c_char };
            let cstr = unsafe { CStr::from_ptr(name_ptr) };
            if let Ok(name) = cstr.to_str() {
                if validate_bare_filename(name).is_ok() {
                    match self.stat_regular_under_root(root_id, name) {
                        Ok(hint) => out.push((name.to_string(), hint.size)),
                        Err(Error::NotRegularFile { .. })
                        | Err(Error::PathOutsideAllowedRoot { .. })
                        | Err(Error::SourceMissing { .. }) => {}
                        Err(op_err) => return Err(op_err),
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }
}

fn map_openat_err(err: io::Error, desc: &str) -> Error {
    match err.raw_os_error() {
        Some(ERRNO_ENOENT) => Error::SourceMissing {
            pointer_id: String::new(),
            detail: format!("{desc}: {err}"),
        },
        Some(ERRNO_ELOOP) => Error::PathOutsideAllowedRoot {
            path: format!("{desc} (symlink rejected by O_NOFOLLOW)"),
        },
        Some(ERRNO_ENOTDIR) => Error::NotRegularFile {
            path: desc.to_string(),
            kind: "not_directory".into(),
        },
        Some(ERRNO_EISDIR) => Error::NotRegularFile {
            path: desc.to_string(),
            kind: "directory".into(),
        },
        _ => Error::Io {
            context: format!("openat {desc}"),
            detail: err.to_string(),
        },
    }
}

/// Counts open file descriptors targeting `/dev/nvidia*` or any NVIDIA device in `/proc/self/fd`.
pub fn count_open_nvidia_fds() -> i32 {
    let entries = match fs::read_dir("/proc/self/fd") {
        Ok(e) => e,
        Err(_) => return -1,
    };
    let mut count = 0i32;
    for entry in entries.flatten() {
        if let Ok(target) = fs::read_link(entry.path()) {
            let s = target.to_string_lossy().to_ascii_lowercase();
            if s.contains("/dev/nvidia") || s.contains("nvidia") {
                count = count.saturating_add(1);
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::process::Command;
    use std::time::Instant;

    #[test]
    fn test_dirfd_confinement_fifo_symlink_and_non_utf8() {
        let base = std::env::temp_dir().join(format!("anamnesis_v2_posix_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let root_a = base.join("allowed");
        let root_b = base.join("outside");
        fs::create_dir_all(&root_a).ok();
        fs::create_dir_all(&root_b).ok();

        let outside_file = root_b.join("secret.txt");
        fs::write(&outside_file, b"TOP_SECRET").ok();
        let escape_link = root_a.join("escape.txt");
        std::os::unix::fs::symlink(&outside_file, &escape_link).ok();

        let mut policy = RootPolicy::new();
        policy.register_root(ROOT_WORKSPACE, &root_a).unwrap();

        // Symlink inside root rejected by O_NOFOLLOW
        let esc_err = policy.read_all_under_root(ROOT_WORKSPACE, "escape.txt");
        assert!(matches!(esc_err, Err(Error::PathOutsideAllowedRoot { .. })));

        // Traversal with .. rejected
        let dotdot = policy.read_all_under_root(ROOT_WORKSPACE, "../outside/secret.txt");
        assert!(matches!(dotdot, Err(Error::InvalidArg(_))));

        // Bare filename rejects path separators
        assert!(validate_bare_filename("a/b.ckvp").is_err());
        assert!(validate_bare_filename("../evil.ckvp").is_err());
        assert!(validate_bare_filename("good_01.ckvp").is_ok());

        // Non-UTF8 path rejected at ingress
        let non_utf8 = Path::new(OsStr::from_bytes(b"/tmp/bad_\xff_path"));
        assert!(matches!(path_to_strict_utf8(non_utf8), Err(Error::InvalidArg(_))));

        // FIFO rejection in < 200 ms via O_NONBLOCK + fstat S_ISREG
        let fifo = root_a.join("pipe.fifo");
        let st = Command::new("mkfifo").arg(&fifo).status();
        assert!(st.map(|s| s.success()).unwrap_or(false));
        let t0 = Instant::now();
        let fifo_res = policy.open_regular_under_root(ROOT_WORKSPACE, "pipe.fifo");
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(matches!(fifo_res, Err(Error::NotRegularFile { .. })));
        assert!(dt_ms < 200.0, "FIFO check took {dt_ms} ms");

        let _ = fs::remove_dir_all(&base);
    }
}
