// SPDX-License-Identifier: MIT
//! Thin safe FFI wrapper over system `libsqlite3` for the `state.db` session turn log
//! (`StateDbTurn`). Zero crates.io dependencies and RAII `Drop` cleanup.
//!
//! VFS Scope: `open_readonly_under_root` pre-validates `state.db` via Dir-FD
//! `openat(O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` + `fstat S_ISREG` before passing
//! `file:/proc/self/fd/<fd>?immutable=1` to SQLite, and `open_or_create_under_root` passes
//! `/proc/self/fd/<parent_dfd>/<leaf>`. Because system SQLite's default VFS resolves `/proc/self/fd`
//! paths back to their canonical pathname when opening the database and side-files, `state.db`
//! (both read-only production stores and writable test fixtures) requires a stable, trusted directory.

use crate::error::{Error, Result};
use crate::hash::{hex_encode, sha256_bytes};
use crate::posix_io::{validate_bare_filename, RootPolicy};
use std::ffi::{CStr, CString};
use std::fs::File;
use std::os::raw::{c_char, c_int, c_void};
use std::os::unix::io::{AsRawFd, OwnedFd};
use std::ptr;

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
const SQLITE_OPEN_URI: c_int = 0x0000_0040;
const SQLITE_TRANSIENT: isize = -1;

#[repr(C)]
struct Sqlite3 {
    _private: [u8; 0],
}

#[repr(C)]
struct Sqlite3Stmt {
    _private: [u8; 0],
}

#[link(name = "sqlite3")]
extern "C" {
    fn sqlite3_open_v2(
        filename: *const c_char,
        pp_db: *mut *mut Sqlite3,
        flags: c_int,
        z_vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close_v2(db: *mut Sqlite3) -> c_int;
    fn sqlite3_errmsg(db: *mut Sqlite3) -> *const c_char;
    fn sqlite3_exec(
        db: *mut Sqlite3,
        sql: *const c_char,
        callback: *const c_void,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_prepare_v2(
        db: *mut Sqlite3,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut Sqlite3Stmt,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut Sqlite3Stmt, idx: c_int, val: i64) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut Sqlite3Stmt,
        idx: c_int,
        val: *const c_char,
        n_bytes: c_int,
        destructor: isize,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_column_int64(stmt: *mut Sqlite3Stmt, col: c_int) -> i64;
    fn sqlite3_column_text(stmt: *mut Sqlite3Stmt, col: c_int) -> *const u8;
    fn sqlite3_column_bytes(stmt: *mut Sqlite3Stmt, col: c_int) -> c_int;
    fn sqlite3_finalize(stmt: *mut Sqlite3Stmt) -> c_int;
}

#[derive(Debug, Clone)]
pub struct SessionTurn {
    pub turn_id: u64,
    pub role: String,
    pub content: String,
    pub created_at_ns: u64,
    pub content_sha256: String,
}

struct StmtGuard(*mut Sqlite3Stmt);

impl Drop for StmtGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sqlite3_finalize(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

pub struct StateDb {
    db: *mut Sqlite3,
    /// Keeps the `openat(O_NOFOLLOW)`-verified regular file FD alive for `/proc/self/fd/<fd>` RO opens.
    _pinned_fd: Option<File>,
    /// Keeps the `openat(O_DIRECTORY|O_NOFOLLOW)` parent dir FD alive for `/proc/self/fd/<dfd>/<leaf>` RW opens
    /// (including SQLite side-files such as `<leaf>-journal`).
    _pinned_dir_fd: Option<OwnedFd>,
}

impl Drop for StateDb {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe {
                let _ = sqlite3_close_v2(self.db);
            }
            self.db = ptr::null_mut();
        }
        // `_pinned_fd` drops AFTER `sqlite3_close_v2` finishes!
    }
}

impl StateDb {
    /// Creates or opens a writable `state.db` fixture under a registered logical root after
    /// pre-validating the parent directory and existing leaf via Dir-FD `openat(O_NOFOLLOW)` +
    /// `fstat S_ISREG`.
    ///
    /// Note on VFS scope: as with `open_readonly_under_root`, system SQLite's default VFS
    /// resolves `/proc/self/fd` paths back to their canonical pathname when opening the database
    /// and `-journal` side-files, so both read-only production stores and writable fixtures
    /// require a stable, trusted directory.
    pub fn open_or_create_under_root(
        policy: &RootPolicy,
        root_id: &str,
        rel_path: &str,
    ) -> Result<Self> {
        let (parent_fd, leaf) = policy.open_parent_dir_fd(root_id, rel_path)?;
        let bare_leaf = validate_bare_filename(&leaf)?;
        // If file already exists, verify via openat(O_NOFOLLOW) that it is a regular file (not FIFO/symlink!)
        match policy.open_regular_under_root(root_id, rel_path) {
            Ok(_) => {}
            Err(Error::SourceMissing { .. }) => {}
            Err(e) => return Err(e),
        }
        let proc_path = format!("/proc/self/fd/{}/{bare_leaf}", parent_fd.as_raw_fd());
        let cpath = CString::new(proc_path.as_bytes())
            .map_err(|_| Error::InvalidArg("interior NUL in state.db proc path".into()))?;
        let mut db: *mut Sqlite3 = ptr::null_mut();
        let rc = unsafe {
            sqlite3_open_v2(
                cpath.as_ptr(),
                &mut db,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE,
                ptr::null(),
            )
        };
        if rc != SQLITE_OK || db.is_null() {
            let msg = if db.is_null() {
                "sqlite3_open_v2 failed".to_string()
            } else {
                let s = unsafe { CStr::from_ptr(sqlite3_errmsg(db)) }
                    .to_string_lossy()
                    .into_owned();
                unsafe {
                    let _ = sqlite3_close_v2(db);
                }
                s
            };
            return Err(Error::Sqlite {
                code: rc,
                detail: msg,
            });
        }
        let store = Self {
            db,
            _pinned_fd: None,
            _pinned_dir_fd: Some(parent_fd),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Opens an existing `state.db` read-only after pre-validating it via Dir-FD
    /// `openat(O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` + `fstat S_ISREG` and passing
    /// `file:/proc/self/fd/<fd>?immutable=1` to SQLite. Because system SQLite's default VFS
    /// resolves `/proc/self/fd/<fd>` back to its canonical pathname when opening, production
    /// `state.db` files require a stable, trusted directory.
    pub fn open_readonly_under_root(
        policy: &RootPolicy,
        root_id: &str,
        rel_path: &str,
    ) -> Result<Self> {
        let (file, _hint) = policy.open_regular_under_root(root_id, rel_path)?;
        let uri = format!("file:/proc/self/fd/{}?immutable=1", file.as_raw_fd());
        let curi = CString::new(uri.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in sqlite fd URI".into()))?;
        let mut db: *mut Sqlite3 = ptr::null_mut();
        let rc = unsafe {
            sqlite3_open_v2(
                curi.as_ptr(),
                &mut db,
                SQLITE_OPEN_READONLY | SQLITE_OPEN_URI,
                ptr::null(),
            )
        };
        if rc != SQLITE_OK || db.is_null() {
            let msg = if db.is_null() {
                "sqlite3_open_v2(RO/FD) failed".to_string()
            } else {
                let s = unsafe { CStr::from_ptr(sqlite3_errmsg(db)) }
                    .to_string_lossy()
                    .into_owned();
                unsafe {
                    let _ = sqlite3_close_v2(db);
                }
                s
            };
            return Err(Error::Sqlite {
                code: rc,
                detail: msg,
            });
        }
        Ok(Self {
            db,
            _pinned_fd: Some(file),
            _pinned_dir_fd: None,
        })
    }

    fn init_schema(&self) -> Result<()> {
        let sql = CString::new(
            "PRAGMA journal_mode=DELETE;\
             CREATE TABLE IF NOT EXISTS turns (\
               turn_id INTEGER PRIMARY KEY,\
               role TEXT NOT NULL,\
               content TEXT NOT NULL,\
               created_at_ns INTEGER NOT NULL,\
               content_sha256 TEXT NOT NULL\
             );",
        )
        .map_err(|_| Error::InvalidArg("schema SQL NUL".into()))?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        let rc = unsafe {
            sqlite3_exec(
                self.db,
                sql.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                &mut errmsg,
            )
        };
        if rc != SQLITE_OK {
            let msg = if errmsg.is_null() {
                self.last_err()
            } else {
                let s = unsafe { CStr::from_ptr(errmsg) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { sqlite3_free(errmsg as *mut c_void) };
                s
            };
            return Err(Error::Sqlite {
                code: rc,
                detail: msg,
            });
        }
        Ok(())
    }

    fn last_err(&self) -> String {
        if self.db.is_null() {
            return "null sqlite handle".to_string();
        }
        unsafe { CStr::from_ptr(sqlite3_errmsg(self.db)) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn append_turn(
        &self,
        turn_id: u64,
        role: &str,
        content: &str,
        created_at_ns: u64,
    ) -> Result<[u8; 32]> {
        let tid = i64::try_from(turn_id).map_err(|_| Error::ArithmeticOverflow("turn_id"))?;
        let ts = i64::try_from(created_at_ns).map_err(|_| Error::ArithmeticOverflow("created_at_ns"))?;
        let digest = sha256_bytes(content.as_bytes());
        let hex = hex_encode(&digest);

        let sql = CString::new(
            "INSERT INTO turns (turn_id, role, content, created_at_ns, content_sha256) VALUES (?1, ?2, ?3, ?4, ?5);",
        )
        .map_err(|_| Error::InvalidArg("insert SQL NUL".into()))?;

        let mut stmt: *mut Sqlite3Stmt = ptr::null_mut();
        let rc = unsafe { sqlite3_prepare_v2(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            });
        }
        let guard = StmtGuard(stmt);

        let role_len = c_int::try_from(role.len()).map_err(|_| Error::ArithmeticOverflow("role.len"))?;
        let content_len =
            c_int::try_from(content.len()).map_err(|_| Error::ArithmeticOverflow("content.len"))?;
        let hex_len = c_int::try_from(hex.len()).map_err(|_| Error::ArithmeticOverflow("hex.len"))?;

        unsafe {
            self.check_rc(sqlite3_bind_int64(guard.0, 1, tid))?;
            self.check_rc(sqlite3_bind_text(
                guard.0,
                2,
                role.as_ptr() as *const c_char,
                role_len,
                SQLITE_TRANSIENT,
            ))?;
            self.check_rc(sqlite3_bind_text(
                guard.0,
                3,
                content.as_ptr() as *const c_char,
                content_len,
                SQLITE_TRANSIENT,
            ))?;
            self.check_rc(sqlite3_bind_int64(guard.0, 4, ts))?;
            self.check_rc(sqlite3_bind_text(
                guard.0,
                5,
                hex.as_ptr() as *const c_char,
                hex_len,
                SQLITE_TRANSIENT,
            ))?;
            let step_rc = sqlite3_step(guard.0);
            if step_rc != SQLITE_DONE {
                return Err(Error::Sqlite {
                    code: step_rc,
                    detail: self.last_err(),
                });
            }
        }
        Ok(digest)
    }

    pub fn delete_turn(&self, turn_id: u64) -> Result<()> {
        let tid = i64::try_from(turn_id).map_err(|_| Error::ArithmeticOverflow("turn_id"))?;
        let sql = CString::new("DELETE FROM turns WHERE turn_id = ?1;")
            .map_err(|_| Error::InvalidArg("delete SQL NUL".into()))?;
        let mut stmt: *mut Sqlite3Stmt = ptr::null_mut();
        let rc = unsafe { sqlite3_prepare_v2(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            });
        }
        let guard = StmtGuard(stmt);
        unsafe {
            self.check_rc(sqlite3_bind_int64(guard.0, 1, tid))?;
            let step_rc = sqlite3_step(guard.0);
            if step_rc != SQLITE_DONE {
                return Err(Error::Sqlite {
                    code: step_rc,
                    detail: self.last_err(),
                });
            }
        }
        Ok(())
    }

    /// Fetches turns `[turn_id.saturating_sub(lead_in_k) ..= turn_id]` in ascending `turn_id` order.
    /// Returns `Error::SourceMissing` if the target `turn_id` does not exist.
    pub fn fetch_turn_window(&self, turn_id: u64, lead_in_k: u32) -> Result<Vec<SessionTurn>> {
        let start_u64 = turn_id.saturating_sub(lead_in_k as u64);
        let start_i64 = i64::try_from(start_u64).map_err(|_| Error::ArithmeticOverflow("start_id"))?;
        let end_i64 = i64::try_from(turn_id).map_err(|_| Error::ArithmeticOverflow("end_id"))?;

        let sql = CString::new(
            "SELECT turn_id, role, content, created_at_ns, content_sha256 \
             FROM turns WHERE turn_id >= ?1 AND turn_id <= ?2 ORDER BY turn_id ASC;",
        )
        .map_err(|_| Error::InvalidArg("select SQL NUL".into()))?;

        let mut stmt: *mut Sqlite3Stmt = ptr::null_mut();
        let rc = unsafe { sqlite3_prepare_v2(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            });
        }
        let guard = StmtGuard(stmt);

        unsafe {
            self.check_rc(sqlite3_bind_int64(guard.0, 1, start_i64))?;
            self.check_rc(sqlite3_bind_int64(guard.0, 2, end_i64))?;
        }

        let mut out = Vec::new();
        loop {
            let step_rc = unsafe { sqlite3_step(guard.0) };
            if step_rc == SQLITE_ROW {
                let tid_raw = unsafe { sqlite3_column_int64(guard.0, 0) };
                let tid = u64::try_from(tid_raw).map_err(|_| Error::CorruptFormat("negative turn_id".into()))?;
                let role = read_col_string(guard.0, 1)?;
                let content = read_col_string(guard.0, 2)?;
                let ts_raw = unsafe { sqlite3_column_int64(guard.0, 3) };
                let ts = u64::try_from(ts_raw).map_err(|_| Error::CorruptFormat("negative ts".into()))?;
                let sha = read_col_string(guard.0, 4)?;
                out.push(SessionTurn {
                    turn_id: tid,
                    role,
                    content,
                    created_at_ns: ts,
                    content_sha256: sha,
                });
            } else if step_rc == SQLITE_DONE {
                break;
            } else {
                return Err(Error::Sqlite {
                    code: step_rc,
                    detail: self.last_err(),
                });
            }
        }

        if !out.iter().any(|t| t.turn_id == turn_id) {
            return Err(Error::SourceMissing {
                pointer_id: String::new(),
                detail: format!("turn_id={turn_id} not found in state.db"),
            });
        }
        Ok(out)
    }

    fn check_rc(&self, rc: c_int) -> Result<()> {
        if rc == SQLITE_OK {
            Ok(())
        } else {
            Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            })
        }
    }
}

fn read_col_string(stmt: *mut Sqlite3Stmt, col: c_int) -> Result<String> {
    let ptr = unsafe { sqlite3_column_text(stmt, col) };
    let n = unsafe { sqlite3_column_bytes(stmt, col) };
    if ptr.is_null() || n <= 0 {
        return Ok(String::new());
    }
    let len = usize::try_from(n).map_err(|_| Error::ArithmeticOverflow("sqlite column len"))?;
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    Ok(String::from_utf8_lossy(slice).into_owned())
}

/// Deterministic canonical wire format for a `[turn_id - lead_in_k ..= turn_id]` turn window.
pub fn format_turn_window(turns: &[SessionTurn]) -> String {
    let mut s = String::new();
    for t in turns {
        s.push_str(&format!("[turn={} role={}]\n{}\n", t.turn_id, t.role, t.content));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posix_io::ROOT_STATE_DB;
    use std::fs;

    #[test]
    fn test_state_db_dirfd_roundtrip_and_lead_in() {
        let dir = std::env::temp_dir().join(format!("anamnesis_v2_sqlite_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).ok();
        let mut policy = RootPolicy::new();
        policy.register_root(ROOT_STATE_DB, &dir).unwrap();

        let db = StateDb::open_or_create_under_root(&policy, ROOT_STATE_DB, "state.db").unwrap();
        db.append_turn(1, "user", "First turn context", 100).unwrap();
        db.append_turn(2, "assistant", "Second turn note", 200).unwrap();
        db.append_turn(3, "user", "Target fact: code=OMEGA-7741", 300).unwrap();
        drop(db);

        let ro = StateDb::open_readonly_under_root(&policy, ROOT_STATE_DB, "state.db").unwrap();
        let win = ro.fetch_turn_window(3, 2).unwrap();
        assert_eq!(win.len(), 3);
        assert_eq!(win[0].turn_id, 1);
        assert_eq!(win[2].turn_id, 3);
        let formatted = format_turn_window(&win);
        assert!(formatted.contains("OMEGA-7741"));
        drop(ro);

        let _ = fs::remove_dir_all(&dir);
    }
}
