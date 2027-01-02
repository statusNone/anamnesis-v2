// SPDX-License-Identifier: MIT
//! Single-file `anamnesis.bank` Pure Routing Atlas.
//!
//! Stores strictly routing metadata inside a `0600` SQLite WAL database (`application_id = "ANBK"`):
//! - Named DAG nodes (`fs` leaves, `session` `.jsonl` leaves, and `group` internal nodes).
//! - Directed `include`/`exclude` edges with fail-closed cycle rejection on write AND read.
//! - Content-addressed pointers (`rel_path`, byte/line span, `mtime_ns`, `size_bytes`, `sha256_hex`,
//!   unit-normalized FP16 routing vector, `doc_len_tokens`). **ZERO raw prose or KV tensors.**
//! - Per-leaf serialized `ANMB0001` BM25 sidecar blobs for single-shot RAM loading at mount time
//!   (zero per-token SQL queries during generation!).
//! - Per-leaf empirical cosine geometry (`centroid_f16`, `mu_cos`, `sigma_cos`, `p10_cos`, `doc_count`)
//!   for zero-training node placement.

use crate::bm25::Bm25Sidecar;
use crate::error::{Error, Result};
use crate::hash::{f16_to_f32, f32_to_f16, hex_decode_32, hex_encode, sha256_bytes, Sha256};
use crate::index::PointerIndex;
use crate::jepa::DETERMINISTIC_PROJECTOR_FP;
use crate::pointer::{BirthRole, PointerId, PointerRecord, PointerState, SourceRef};
use crate::posix_io::{
    validate_bare_filename, validate_rel_path, RootPolicy, StatHint, ROOT_WORKSPACE,
};
use crate::semantic::{terms, text_to_jepa512_sketch, JepaSourceTag, JEPA_DIM};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
use std::os::raw::{c_char, c_int, c_void};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

type AdjacencyMap = BTreeMap<String, Vec<(i64, String, EdgeMode)>>;

/// SQLite `PRAGMA application_id` = ASCII `"ANBK"`.
pub const BANK_APP_ID: i32 = 0x414E_424B;
/// Legacy v1 SQLite `PRAGMA user_version` (migrated atomically to v2 on writable open).
pub const BANK_USER_VERSION_V1: i32 = 1;
/// Supported SQLite `PRAGMA user_version` (`anamnesis.bank v2`).
pub const BANK_USER_VERSION: i32 = 2;

const BANK_V2_SCHEMA_SQL: &str = "CREATE TABLE IF NOT EXISTS basins (\
    basin_id TEXT PRIMARY KEY,\
    bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,\
    centroid_f16 BLOB NOT NULL,\
    mu_cos REAL NOT NULL,\
    sigma_cos REAL NOT NULL,\
    p10_cos REAL NOT NULL,\
    cone_tau_init REAL NOT NULL,\
    doc_count INTEGER NOT NULL DEFAULT 0,\
    status TEXT NOT NULL CHECK(status IN ('active','inbox'))\
 );\
 CREATE TABLE IF NOT EXISTS pointer_basins (\
    pointer_key TEXT NOT NULL,\
    basin_id TEXT NOT NULL REFERENCES basins(basin_id) ON DELETE CASCADE,\
    delta_w_f16 BLOB NOT NULL,\
    cos_to_basin REAL NOT NULL,\
    PRIMARY KEY (pointer_key, basin_id)\
 );\
 CREATE TABLE IF NOT EXISTS bridges (\
    src_type TEXT NOT NULL CHECK(src_type IN ('basin','pointer')),\
    src_id TEXT NOT NULL,\
    dst_id TEXT NOT NULL,\
    weight_csls REAL NOT NULL,\
    gate TEXT NOT NULL CHECK(gate IN ('keya2','sub_geom','both')),\
    verified_score REAL NOT NULL,\
    PRIMARY KEY (src_type, src_id, dst_id)\
 );";
/// Default filename under `$XDG_DATA_HOME/anamnesis/` (or `~/.local/share/anamnesis/`).
pub const BANK_DEFAULT_FILENAME: &str = "anamnesis.bank";
/// Default routing vector dimension (matches `JEPA_DIM = 512`).
pub const BANK_DEFAULT_DIM: usize = JEPA_DIM;
/// Maximum regular file size ingested for an `fs` leaf (1 MiB, matching CLI catalog).
pub const BANK_MAX_FILE_CAP: u64 = 1 << 20;
/// Maximum session `.jsonl` file size read during sync (64 MiB).
pub const BANK_MAX_SESSION_CAP: u64 = 64 * 1024 * 1024;
/// Maximum filesystem entries inspected during a read-only in-scope relocation check.
pub const BANK_RELOCATE_MAX_ENTRIES: usize = 2048;
/// Maximum length of a bank node ID.
pub const MAX_BANK_ID_LEN: usize = 64;

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_NULL: c_int = 5;
const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
const SQLITE_TRANSIENT: isize = -1;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const LINUX_O_NOFOLLOW: i32 = 0o400000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const LINUX_O_NOFOLLOW: i32 = 0o100000;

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
    fn sqlite3_busy_timeout(db: *mut Sqlite3, ms: c_int) -> c_int;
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
    fn sqlite3_bind_double(stmt: *mut Sqlite3Stmt, idx: c_int, val: f64) -> c_int;
    fn sqlite3_bind_null(stmt: *mut Sqlite3Stmt, idx: c_int) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut Sqlite3Stmt,
        idx: c_int,
        val: *const c_char,
        n_bytes: c_int,
        destructor: isize,
    ) -> c_int;
    fn sqlite3_bind_blob(
        stmt: *mut Sqlite3Stmt,
        idx: c_int,
        val: *const c_void,
        n_bytes: c_int,
        destructor: isize,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_column_type(stmt: *mut Sqlite3Stmt, col: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut Sqlite3Stmt, col: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut Sqlite3Stmt, col: c_int) -> f64;
    fn sqlite3_column_text(stmt: *mut Sqlite3Stmt, col: c_int) -> *const u8;
    fn sqlite3_column_blob(stmt: *mut Sqlite3Stmt, col: c_int) -> *const u8;
    fn sqlite3_column_bytes(stmt: *mut Sqlite3Stmt, col: c_int) -> c_int;
    fn sqlite3_finalize(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_changes(db: *mut Sqlite3) -> c_int;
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

/// Kind of a node in the `anamnesis.bank` routing DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BankKind {
    Fs,
    Session,
    Group,
}

impl BankKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fs => "fs",
            Self::Session => "session",
            Self::Group => "group",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "fs" => Ok(Self::Fs),
            "session" => Ok(Self::Session),
            "group" => Ok(Self::Group),
            other => Err(Error::CorruptFormat(format!("unknown bank kind: {other:?}"))),
        }
    }

    pub fn is_leaf(self) -> bool {
        matches!(self, Self::Fs | Self::Session)
    }
}

/// Mode of a directed DAG edge from a `group` node to a child node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeMode {
    Include,
    Exclude,
}

impl EdgeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Include => "include",
            Self::Exclude => "exclude",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "include" => Ok(Self::Include),
            "exclude" => Ok(Self::Exclude),
            other => Err(Error::CorruptFormat(format!("unknown edge mode: {other:?}"))),
        }
    }
}

/// A DAG node record from the `banks` table.
#[derive(Debug, Clone)]
pub struct BankNode {
    pub id: String,
    pub kind: BankKind,
    pub root_path: Option<PathBuf>,
    pub exclude_globs: Vec<String>,
    pub centroid_f16: Option<Vec<u16>>,
    pub mu_cos: Option<f64>,
    pub sigma_cos: Option<f64>,
    pub p10_cos: Option<f64>,
    pub doc_count: u64,
    pub created_at: i64,
    pub updated_at: i64,
}

/// A directed edge from the `edges` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankEdge {
    pub parent_id: String,
    pub child_id: String,
    pub mode: EdgeMode,
    pub ord: i64,
}

/// A single content-addressed pointer row from the `pointers` table (zero prose!).
#[derive(Debug, Clone)]
pub struct BankPointer {
    pub bank_id: String,
    pub rel_path: String,
    pub byte_start: u64,
    pub byte_end: u64,
    pub line_start: u64,
    pub line_end: u64,
    pub total_lines: u64,
    pub mtime_ns: i64,
    pub size_bytes: u64,
    pub sha256_hex: String,
    pub vec_f16: Vec<u16>,
    pub doc_len_tokens: u64,
    pub updated_at: i64,
}

/// Output of transitive DAG resolution.
#[derive(Debug, Clone)]
pub struct ResolvedBankView {
    pub requested: Vec<String>,
    pub leaves: Vec<BankNode>,
    pub edges_traversed: usize,
    pub excluded_leaves: Vec<String>,
}

/// Summary of an incremental `sync_bank` pass for a single leaf.
#[derive(Debug, Clone)]
pub struct SyncReport {
    pub bank_id: String,
    pub kind: BankKind,
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub deleted: usize,
    pub doc_count: u64,
    pub mu_cos: Option<f64>,
    pub sigma_cos: Option<f64>,
    pub p10_cos: Option<f64>,
}

/// Top-level verdict of zero-training placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementVerdict {
    FitsExisting,
    NeedsNewNode,
}

impl PlacementVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FitsExisting => "fits_existing",
            Self::NeedsNewNode => "needs_new_node",
        }
    }
}

/// Per-leaf empirical fit classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PlacementFit {
    OutOfDistribution = 0,
    Moderate = 1,
    Strong = 2,
}

impl PlacementFit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strong => "strong",
            Self::Moderate => "moderate",
            Self::OutOfDistribution => "out_of_distribution",
        }
    }
}

/// Transparent per-leaf metrics returned by `place_content` / `place_file`.
#[derive(Debug, Clone)]
pub struct LeafPlacementScore {
    pub bank_id: String,
    pub kind: BankKind,
    pub centroid_cos: f32,
    pub max_ptr_cos: f32,
    pub mu_cos: f64,
    pub sigma_cos: f64,
    pub p10_cos: f64,
    /// `None` for newborn leaves (`doc_count < 3`) where population std dev is degenerate.
    pub z_score: Option<f32>,
    pub bm25_overlap: f32,
    pub doc_count: u64,
    pub fit: PlacementFit,
    pub fits: bool,
}

/// Full placement recommendation report.
#[derive(Debug, Clone)]
pub struct PlacementReport {
    pub verdict: PlacementVerdict,
    pub scores: Vec<LeafPlacementScore>,
    pub matching_nodes: Vec<String>,
    pub recommended_action: String,
}

/// Single-file pure routing atlas handle backed by system `libsqlite3`.
pub struct Bank {
    db: *mut Sqlite3,
    path: PathBuf,
    routing_dim: usize,
}

impl Drop for Bank {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe {
                let _ = sqlite3_close_v2(self.db);
            }
            self.db = ptr::null_mut();
        }
    }
}

/// Returns the default `anamnesis.bank` path (`$XDG_DATA_HOME/anamnesis/anamnesis.bank`
/// or `~/.local/share/anamnesis/anamnesis.bank`).
pub fn default_bank_path() -> Result<PathBuf> {
    Ok(default_data_dir()?.join(BANK_DEFAULT_FILENAME))
}

/// Returns the default live session directory (`$XDG_DATA_HOME/anamnesis/sessions`
/// or `~/.local/share/anamnesis/sessions`).
pub fn default_sessions_dir() -> Result<PathBuf> {
    Ok(default_data_dir()?.join("sessions"))
}

fn default_data_dir() -> Result<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(xdg).join("anamnesis"));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(home).join(".local/share/anamnesis"));
    }
    Err(Error::InvalidArg(
        "neither XDG_DATA_HOME nor HOME is set".into(),
    ))
}

/// Strictly validates a bank node ID:
/// - non-empty, `<= 64` bytes
/// - ASCII `[a-zA-Z0-9._-]`
/// - must not start with `.` or `-`
/// - must not be `.` or `..` or contain `/`, `\`, `#`, whitespace, or NUL.
pub fn validate_bank_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > MAX_BANK_ID_LEN {
        return Err(Error::InvalidArg(format!(
            "invalid bank id {id:?}: length must be 1..={MAX_BANK_ID_LEN}"
        )));
    }
    if id == "." || id == ".." || id.starts_with('.') || id.starts_with('-') {
        return Err(Error::InvalidArg(format!(
            "invalid bank id {id:?}: must not start with '.' or '-'"
        )));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(Error::InvalidArg(format!(
            "invalid bank id {id:?}: allowed characters are ASCII [a-zA-Z0-9._-]"
        )));
    }
    Ok(())
}

fn now_unix_s() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    if dir.exists() {
        let meta = fs::symlink_metadata(dir).map_err(|e| Error::Io {
            context: format!("stat dir {}", dir.display()),
            detail: e.to_string(),
        })?;
        if !meta.is_dir() {
            return Err(Error::NotRegularFile {
                path: dir.display().to_string(),
                kind: "expected directory".into(),
            });
        }
        return Ok(());
    }
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|e| Error::Io {
            context: format!("create private dir {}", dir.display()),
            detail: e.to_string(),
        })
}

fn check_regular_non_symlink(path: &Path, context: &str) -> Result<fs::Metadata> {
    let meta = fs::symlink_metadata(path).map_err(|e| Error::Io {
        context: format!("{context} {}", path.display()),
        detail: e.to_string(),
    })?;
    if meta.file_type().is_symlink() {
        return Err(Error::NotRegularFile {
            path: path.display().to_string(),
            kind: "symlink".into(),
        });
    }
    if !meta.file_type().is_file() {
        return Err(Error::NotRegularFile {
            path: path.display().to_string(),
            kind: "non_regular".into(),
        });
    }
    Ok(meta)
}

fn encode_f16_vec(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len().saturating_mul(2));
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn decode_f16_vec(bytes: &[u8], expected_dim: usize) -> Result<Vec<u16>> {
    let expected_bytes = expected_dim
        .checked_mul(2)
        .ok_or(Error::ArithmeticOverflow("f16 vec byte len"))?;
    if bytes.len() != expected_bytes {
        return Err(Error::CorruptFormat(format!(
            "routing vector byte length mismatch: expected {expected_bytes} ({expected_dim} x f16), got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_dim);
    for &[lo, hi] in bytes.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes([lo, hi]));
    }
    Ok(out)
}

fn cosine_f16_slices(a: &[u16], b: &[u16]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        let fa = f16_to_f32(xa) as f64;
        let fb = f16_to_f32(xb) as f64;
        if fa.is_finite() && fb.is_finite() {
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

fn compute_centroid_and_geometry(
    vecs: &[Vec<u16>],
    dim: usize,
) -> (Option<Vec<u16>>, Option<f64>, Option<f64>, Option<f64>) {
    if vecs.is_empty() || dim == 0 {
        return (None, None, None, None);
    }
    let mut acc = vec![0.0f64; dim];
    for v in vecs {
        if v.len() != dim {
            continue;
        }
        for (slot, &x) in acc.iter_mut().zip(v.iter()) {
            let fx = f16_to_f32(x) as f64;
            if fx.is_finite() {
                *slot += fx;
            }
        }
    }
    let norm_sq: f64 = acc.iter().map(|x| x * x).sum();
    let inv_norm = if norm_sq > 1e-18 && norm_sq.is_finite() {
        1.0 / norm_sq.sqrt()
    } else {
        return (None, None, None, None);
    };
    let centroid: Vec<u16> = acc
        .iter()
        .map(|&x| f32_to_f16((x * inv_norm) as f32))
        .collect();
    let mut cosines: Vec<f64> = vecs
        .iter()
        .map(|v| f64::from(cosine_f16_slices(v, &centroid)))
        .collect();
    if cosines.is_empty() {
        return (Some(centroid), None, None, None);
    }
    cosines.sort_by(|a, b| a.total_cmp(b));
    let n = cosines.len() as f64;
    let mu = cosines.iter().sum::<f64>() / n;
    let var = cosines.iter().map(|c| (c - mu) * (c - mu)).sum::<f64>() / n;
    let sigma = var.max(0.0).sqrt();
    let p10 = percentile_linear(&cosines, 0.10);
    (Some(centroid), Some(mu), Some(sigma), Some(p10))
}

fn percentile_linear(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

fn count_lines_in_bytes(bytes: &[u8]) -> u64 {
    if bytes.is_empty() {
        return 0;
    }
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count() as u64;
    if bytes.ends_with(b"\n") {
        newlines.max(1)
    } else {
        newlines.saturating_add(1)
    }
}

fn count_doc_tokens(text: &str) -> u64 {
    terms(text).count() as u64
}

fn is_valid_text(bytes: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(bytes).ok()?;
    if text.trim().is_empty() || text.chars().any(|c| c.is_control() && !c.is_whitespace()) {
        return None;
    }
    Some(text)
}

fn encode_globs(globs: &[String]) -> String {
    globs.join("\n")
}

fn decode_globs(raw: &str) -> Vec<String> {
    raw.split('\n')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let pat = pattern.as_bytes();
    let txt = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == b'?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            while pi < pat.len() && pat[pi] == b'*' {
                pi += 1;
            }
            star_pi = Some(pi);
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn matches_exclude_glob(rel_path: &str, file_name: &str, globs: &[String]) -> bool {
    for g in globs {
        if g.contains('/') {
            if glob_match(g, rel_path) {
                return true;
            }
        } else if glob_match(g, file_name) || glob_match(g, rel_path) {
            return true;
        }
    }
    false
}

/// Validates a glob string contains no control characters or NUL bytes.
fn validate_glob(glob: &str) -> Result<String> {
    let trimmed = glob.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return Err(Error::InvalidArg(format!("invalid exclude glob: {glob:?}")));
    }
    Ok(trimmed.to_owned())
}

fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Extracts string value for a named top-level JSON object key without external deps.
fn extract_json_string_field(line: &str, key: &str) -> Option<String> {
    let bytes = line.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    loop {
        i = skip_ws(bytes, i);
        if bytes.get(i) == Some(&b'}') || i >= bytes.len() {
            return None;
        }
        let (k, next_i) = parse_json_string(line, i)?;
        i = skip_ws(bytes, next_i);
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if k == key {
            if bytes.get(i) == Some(&b'"') {
                let (v, _) = parse_json_string(line, i)?;
                return Some(v);
            }
            return None;
        }
        i = skip_json_value(line, i)?;
        i = skip_ws(bytes, i);
        match bytes.get(i) {
            Some(b',') => i += 1,
            Some(b'}') => return None,
            _ => return None,
        }
    }
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_json_string(s: &str, start: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    let mut out = String::new();
    while i < bytes.len() {
        let ch = s.get(i..)?.chars().next()?;
        i += ch.len_utf8();
        if ch == '"' {
            return Some((out, i));
        }
        if ch == '\\' {
            let esc = s.get(i..)?.chars().next()?;
            i += esc.len_utf8();
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{08}'),
                'f' => out.push('\u{0c}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex = s.get(i..i + 4)?;
                    i += 4;
                    let code = u32::from_str_radix(hex, 16).ok()?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        if s.get(i..i + 2) == Some("\\u") {
                            let low_hex = s.get(i + 2..i + 6)?;
                            let low = u32::from_str_radix(low_hex, 16).ok()?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                i += 6;
                                let combined = 0x10000
                                    + ((code - 0xD800) << 10)
                                    + (low - 0xDC00);
                                if let Some(c) = char::from_u32(combined) {
                                    out.push(c);
                                }
                            }
                        }
                    } else if let Some(c) = char::from_u32(code) {
                        out.push(c);
                    }
                }
                _ => return None,
            }
        } else {
            out.push(ch);
        }
    }
    None
}

fn skip_json_value(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let i = skip_ws(bytes, start);
    match bytes.get(i)? {
        b'"' => {
            let (_, next) = parse_json_string(s, i)?;
            Some(next)
        }
        b'{' | b'[' => {
            let open = bytes[i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'"' => {
                        let (_, next) = parse_json_string(s, j)?;
                        j = next;
                    }
                    b if b == open => {
                        depth += 1;
                        j += 1;
                    }
                    b if b == close => {
                        depth -= 1;
                        j += 1;
                    }
                    _ => j += 1,
                }
            }
            if depth == 0 { Some(j) } else { None }
        }
        _ => {
            let mut j = i;
            while j < bytes.len() && !matches!(bytes[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            if j > i { Some(j) } else { None }
        }
    }
}

fn session_line_searchable_text(line: &str) -> String {
    let role = extract_json_string_field(line, "role");
    let content = extract_json_string_field(line, "content")
        .or_else(|| extract_json_string_field(line, "text"));
    match (role, content) {
        (Some(r), Some(c)) => format!("{r}: {c}"),
        (None, Some(c)) => c,
        _ => line.to_owned(),
    }
}

/// Formats a verified JSONL session turn byte slice strictly, failing closed if the slice
/// contains more than one non-empty JSONL record (prevents leaking adjacent/denied turns).
pub fn format_session_jsonl_turn_strict(slice: &[u8]) -> Result<String> {
    let text = std::str::from_utf8(slice)
        .map_err(|_| Error::CorruptFormat("session turn is not valid UTF-8".into()))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(Error::CorruptFormat("session turn is empty".into()));
    }
    if trimmed.contains(['\n', '\r']) {
        return Err(Error::CorruptFormat(
            "session turn slice contains multiple JSONL records".into(),
        ));
    }
    let role = extract_json_string_field(trimmed, "role");
    let content = extract_json_string_field(trimmed, "content")
        .or_else(|| extract_json_string_field(trimmed, "text"));
    Ok(match (role, content) {
        (Some(r), Some(c)) => format!("[{r}]\n{c}\n"),
        (None, Some(c)) => format!("{c}\n"),
        _ => format!("{trimmed}\n"),
    })
}

/// Formats a verified JSONL session turn byte slice cleanly for Band-1 mounting.
pub fn format_session_jsonl_turn(slice: &[u8]) -> String {
    format_session_jsonl_turn_strict(slice).unwrap_or_default()
}

fn looks_like_json_object(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('{') && t.ends_with('}') && !t.chars().any(|c| c.is_control() && !c.is_whitespace())
}

fn parse_jsonl_spans(data: &[u8]) -> Vec<(u64, u64, u64)> {
    let mut spans = Vec::new();
    let mut offset: u64 = 0;
    let mut line_no: u64 = 0;
    for raw_line in data.split(|&b| b == b'\n') {
        line_no = line_no.saturating_add(1);
        let raw_len = raw_line.len() as u64;
        let trimmed_len = if raw_line.ends_with(b"\r") {
            raw_len.saturating_sub(1)
        } else {
            raw_len
        };
        if trimmed_len > 0 {
            let byte_start = offset;
            let byte_end = offset.saturating_add(trimmed_len);
            spans.push((byte_start, byte_end, line_no));
        }
        offset = offset.saturating_add(raw_len).saturating_add(1);
    }
    spans
}

fn validate_session_log_path(path: &Path) -> Result<PathBuf> {
    let ext = path.extension().and_then(|s| s.to_str());
    if ext != Some("jsonl") {
        return Err(Error::InvalidArg(format!(
            "session log path must end with .jsonl: {}",
            path.display()
        )));
    }
    let abs = std::path::absolute(path).map_err(|e| Error::Io {
        context: format!("absolute path {}", path.display()),
        detail: e.to_string(),
    })?;
    let parent = abs
        .parent()
        .ok_or_else(|| Error::InvalidArg("session log needs a parent directory".into()))?;
    let file_name = abs
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Error::InvalidArg("session log filename must be valid UTF-8".into()))?;
    validate_bare_filename(file_name)?;
    ensure_private_dir(parent)?;
    let canon_parent = fs::canonicalize(parent).map_err(|e| Error::Io {
        context: format!("canonicalize session parent {}", parent.display()),
        detail: e.to_string(),
    })?;
    let full = canon_parent.join(file_name);
    if let Ok(meta) = fs::symlink_metadata(&full) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(Error::NotRegularFile {
                path: full.display().to_string(),
                kind: if meta.file_type().is_symlink() {
                    "symlink".into()
                } else {
                    "non_regular".into()
                },
            });
        }
    }
    Ok(full)
}

fn safe_pack_id_for_leaf(leaf_id: &str, used: &mut BTreeSet<String>) -> String {
    let base: String = leaf_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if used.insert(base.clone()) {
        return base;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}_{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

/// Computes a deterministic `PointerRecord` for a bank pointer row.
fn make_pointer_record(
    leaf_kind: BankKind,
    ptr: &BankPointer,
    key_a2: Vec<(u64, u16)>,
) -> Result<PointerRecord> {
    let expected_sha256 = hex_decode_32(&ptr.sha256_hex)?;
    let whole_file = leaf_kind == BankKind::Fs;
    let source = SourceRef::LocalFile {
        whole_file,
        root_id: ROOT_WORKSPACE.into(),
        rel_path: ptr.rel_path.clone(),
        byte_start: ptr.byte_start,
        byte_end: ptr.byte_end,
        expected_sha256,
    };
    let birth_role = match leaf_kind {
        BankKind::Fs => BirthRole::External,
        BankKind::Session | BankKind::Group => BirthRole::Internal,
    };
    let pointer_id = PointerId::derive(&source, birth_role);
    let mut jepa_512 = [0u16; JEPA_DIM];
    if ptr.vec_f16.len() == JEPA_DIM {
        jepa_512.copy_from_slice(&ptr.vec_f16);
    } else {
        for (dst, &src) in jepa_512.iter_mut().zip(ptr.vec_f16.iter()) {
            *dst = src;
        }
    }
    Ok(PointerRecord {
        pointer_id,
        source,
        birth_role,
        source_sha256: expected_sha256,
        stat_hint: None,
        created_at_ns: u64::try_from(ptr.updated_at.max(0))
            .unwrap_or(0)
            .saturating_mul(1_000_000_000),
        created_step: 0,
        last_access_step: 0,
        access_count: 0,
        peak_gaze_mass: 0.0,
        jepa_source_tag: JepaSourceTag::TextSketch512,
        projector_fp: DETERMINISTIC_PROJECTOR_FP,
        jepa_512,
        key_a2,
        state: PointerState::ColdDormant,
    })
}

fn corpus_digest_for_pointers(leaf_kind: BankKind, ptrs: &[BankPointer]) -> Result<[u8; 32]> {
    let mut sha = Sha256::new();
    for p in ptrs {
        let rec = make_pointer_record(leaf_kind, p, Vec::new())?;
        sha.update(&rec.pointer_id.0);
        sha.update(&rec.source_sha256);
    }
    Ok(sha.finalize())
}

impl Bank {
    /// Path to the opened `.bank` file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Routing vector dimension stored in this bank (`512` by default).
    pub fn routing_dim(&self) -> usize {
        self.routing_dim
    }

    /// Opens an existing `anamnesis.bank` file (read-write for sync/add/etc.).
    /// Fails closed if missing, symlink, non-regular, wrong magic, or unsupported version.
    pub fn open_existing(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let meta = check_regular_non_symlink(path, "open bank")?;
        if meta.len() == 0 {
            return Err(Error::CorruptFormat(format!(
                "empty bank file: {}",
                path.display()
            )));
        }
        let db = open_sqlite_raw(path, SQLITE_OPEN_READWRITE)?;
        let mut bank = Self {
            db,
            path: path.to_path_buf(),
            routing_dim: BANK_DEFAULT_DIM,
        };
        // Verify identity strictly BEFORE executing any write-mutating PRAGMA (e.g. journal_mode=WAL)!
        bank.exec_pragma_busy_timeout()?;
        let user_ver = bank.verify_identity()?;
        bank.set_pragmas(false)?;
        Self::tighten_sidefiles_0600(&bank.path);
        if user_ver == i64::from(BANK_USER_VERSION_V1) {
            bank.migrate_v1_to_v2()?;
            Self::tighten_sidefiles_0600(&bank.path);
        }
        bank.routing_dim = bank.load_routing_dim()?;
        Ok(bank)
    }

    /// Opens an existing `anamnesis.bank` file strictly read-only.
    /// Fails closed if missing, symlink, non-regular, wrong magic, or unsupported version.
    pub fn open_readonly(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let meta = check_regular_non_symlink(path, "open bank readonly")?;
        if meta.len() == 0 {
            return Err(Error::CorruptFormat(format!(
                "empty bank file: {}",
                path.display()
            )));
        }
        let db = open_sqlite_raw(path, SQLITE_OPEN_READONLY)?;
        let mut bank = Self {
            db,
            path: path.to_path_buf(),
            routing_dim: BANK_DEFAULT_DIM,
        };
        bank.exec_pragma_busy_timeout()?;
        let _user_ver = bank.verify_identity()?;
        bank.routing_dim = bank.load_routing_dim()?;
        Ok(bank)
    }

    fn tighten_sidefiles_0600(path: &Path) {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        for suffix in ["-wal", "-shm"] {
            let side = PathBuf::from(format!("{}{suffix}", path.display()));
            if let Ok(meta) = fs::symlink_metadata(&side) {
                if meta.file_type().is_file() {
                    let _ = fs::set_permissions(&side, fs::Permissions::from_mode(0o600));
                }
            }
        }
    }

    fn cleanup_failed_init(path: &Path, created_new: bool, was_empty_file: bool) {
        for suffix in ["-wal", "-shm"] {
            let side = PathBuf::from(format!("{}{suffix}", path.display()));
            let _ = fs::remove_file(&side);
        }
        if created_new {
            let _ = fs::remove_file(path);
        } else if was_empty_file {
            let _ = OpenOptions::new().write(true).truncate(true).open(path);
        }
    }

    /// Opens or creates an `anamnesis.bank` file with `0600` permissions (and `0700` parent dir
    /// when newly created). Fails closed on symlinks, corrupt files, wrong `application_id`,
    /// or unsupported `user_version`.
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_or_create_inner(path.as_ref(), false)
    }

    fn open_or_create_inner(path: &Path, fail_init_for_test: bool) -> Result<Self> {
        let mut created_new = false;
        let mut was_empty_file = false;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                ensure_private_dir(parent)?;
            }
        }
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(Error::NotRegularFile {
                        path: path.display().to_string(),
                        kind: "symlink".into(),
                    });
                }
                if !meta.file_type().is_file() {
                    return Err(Error::NotRegularFile {
                        path: path.display().to_string(),
                        kind: "non_regular".into(),
                    });
                }
                if meta.len() == 0 {
                    // Tighten existing 0-byte file strictly to 0600 BEFORE enabling WAL so
                    // SQLite creates -wal/-shm sidefiles with mode 0600 too.
                    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|e| {
                        Error::Io {
                            context: format!("chmod 0600 empty bank file {}", path.display()),
                            detail: e.to_string(),
                        }
                    })?;
                    was_empty_file = true;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Pre-create strictly with mode 0600 so SQLite never exposes user metadata.
                let f = OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .mode(0o600)
                    .open(path)
                    .map_err(|e| Error::Io {
                        context: format!("create bank file {}", path.display()),
                        detail: e.to_string(),
                    })?;
                let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
                created_new = true;
            }
            Err(e) => {
                return Err(Error::Io {
                    context: format!("stat bank file {}", path.display()),
                    detail: e.to_string(),
                });
            }
        }

        let needs_init = created_new || was_empty_file;
        let db = match open_sqlite_raw(path, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE) {
            Ok(db) => db,
            Err(e) => {
                if needs_init {
                    Self::cleanup_failed_init(path, created_new, was_empty_file);
                }
                return Err(e);
            }
        };
        let mut bank = Self {
            db,
            path: path.to_path_buf(),
            routing_dim: BANK_DEFAULT_DIM,
        };
        if let Err(e) = bank.exec_pragma_busy_timeout() {
            if needs_init {
                drop(bank);
                Self::cleanup_failed_init(path, created_new, was_empty_file);
            }
            return Err(e);
        }

        if !needs_init {
            // Fail closed BEFORE running any DDL/PRAGMA writes on an unrelated file!
            let user_ver = bank.verify_identity()?;
            bank.set_pragmas(false)?;
            Self::tighten_sidefiles_0600(&bank.path);
            if user_ver == i64::from(BANK_USER_VERSION_V1) {
                bank.migrate_v1_to_v2()?;
                Self::tighten_sidefiles_0600(&bank.path);
            }
            bank.routing_dim = bank.load_routing_dim()?;
            return Ok(bank);
        }

        let init_res = (|| -> Result<usize> {
            bank.set_pragmas(false)?;
            Self::tighten_sidefiles_0600(path);
            if fail_init_for_test {
                return Err(Error::Io {
                    context: "injected init failure".into(),
                    detail: "simulated schema init failure".into(),
                });
            }
            bank.init_schema()?;
            Self::tighten_sidefiles_0600(path);
            bank.load_routing_dim()
        })();
        match init_res {
            Ok(dim) => {
                bank.routing_dim = dim;
                Ok(bank)
            }
            Err(e) => {
                drop(bank);
                Self::cleanup_failed_init(path, created_new, was_empty_file);
                Err(e)
            }
        }
    }

    /// Reads the SQLite `PRAGMA journal_mode` value (used for verification & tests).
    pub fn journal_mode(&self) -> Result<String> {
        self.query_single_text("PRAGMA journal_mode;")
    }

    /// Lists column names of a table via `PRAGMA table_info(...)` (allowlisted table names).
    pub fn table_columns(&self, table: &str) -> Result<Vec<String>> {
        let sql = match table {
            "meta" => "PRAGMA table_info(meta);",
            "banks" => "PRAGMA table_info(banks);",
            "edges" => "PRAGMA table_info(edges);",
            "pointers" => "PRAGMA table_info(pointers);",
            "term_blobs" => "PRAGMA table_info(term_blobs);",
            "basins" => "PRAGMA table_info(basins);",
            "pointer_basins" => "PRAGMA table_info(pointer_basins);",
            "bridges" => "PRAGMA table_info(bridges);",
            other => {
                return Err(Error::InvalidArg(format!("unknown bank table: {other}")));
            }
        };
        let guard = self.prepare(sql)?;
        let mut cols = Vec::new();
        loop {
            match unsafe { sqlite3_step(guard.0) } {
                SQLITE_ROW => cols.push(read_col_string(guard.0, 1)?),
                SQLITE_DONE => break,
                rc => {
                    return Err(Error::Sqlite {
                        code: rc,
                        detail: self.last_err(),
                    });
                }
            }
        }
        Ok(cols)
    }

    fn exec_pragma_busy_timeout(&self) -> Result<()> {
        let rc = unsafe { sqlite3_busy_timeout(self.db, 5000) };
        self.check_rc(rc)
    }

    fn set_pragmas(&self, set_identity: bool) -> Result<()> {
        self.exec_pragma_busy_timeout()?;
        self.exec_sql("PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON;")?;
        if set_identity {
            let sql = format!(
                "PRAGMA application_id = {BANK_APP_ID}; PRAGMA user_version = {BANK_USER_VERSION};"
            );
            self.exec_sql(&sql)?;
        }
        Ok(())
    }

    fn verify_identity(&self) -> Result<i64> {
        let app_id = self.query_single_i64("PRAGMA application_id;")?;
        if app_id != i64::from(BANK_APP_ID) {
            return Err(Error::CorruptFormat(format!(
                "not an anamnesis.bank file (application_id=0x{app_id:08x}, expected 0x{BANK_APP_ID:08x})"
            )));
        }
        let user_ver = self.query_single_i64("PRAGMA user_version;")?;
        if user_ver != i64::from(BANK_USER_VERSION_V1)
            && user_ver != i64::from(BANK_USER_VERSION)
        {
            return Err(Error::CorruptFormat(format!(
                "unsupported anamnesis.bank user_version={user_ver} (supported: {BANK_USER_VERSION_V1}..={BANK_USER_VERSION})"
            )));
        }
        Ok(user_ver)
    }

    /// Returns the database's `PRAGMA user_version` (`1` or `2`).
    pub fn schema_version(&self) -> Result<i64> {
        self.query_single_i64("PRAGMA user_version;")
    }

    /// Atomically upgrades a `v1` `ANBK` bank to `v2` in place inside a single
    /// `BEGIN IMMEDIATE ... COMMIT` transaction, preserving all existing `meta`,
    /// `banks`, `edges`, `pointers`, and `term_blobs` rows. Any failure rolls back
    /// cleanly leaving `PRAGMA user_version = 1`.
    fn migrate_v1_to_v2(&self) -> Result<()> {
        self.with_immediate_tx(|| {
            self.exec_sql(BANK_V2_SCHEMA_SQL)?;
            let nodes = self.list_nodes()?;
            for n in nodes {
                if n.kind.is_leaf() && n.doc_count > 0 {
                    self.rebuild_bank_v2_basins_in_tx(&n.id)?;
                }
            }
            self.rebuild_all_bridges_in_tx()?;
            let id_sql = format!("PRAGMA user_version = {BANK_USER_VERSION};");
            self.exec_sql(&id_sql)?;
            let ver_s = BANK_USER_VERSION.to_string();
            let now = now_unix_s().to_string();
            self.set_meta("schema_version", &ver_s)?;
            self.set_meta("updated_at", &now)?;
            Ok(())
        })
    }

    fn init_schema(&self) -> Result<()> {
        self.with_immediate_tx(|| {
            self.exec_sql(
                "CREATE TABLE IF NOT EXISTS meta (\
                    key TEXT PRIMARY KEY,\
                    value TEXT NOT NULL\
                 );\
                 CREATE TABLE IF NOT EXISTS banks (\
                    id TEXT PRIMARY KEY,\
                    kind TEXT NOT NULL CHECK(kind IN ('fs','session','group')),\
                    root_path TEXT,\
                    exclude_globs TEXT NOT NULL DEFAULT '',\
                    centroid_f16 BLOB,\
                    mu_cos REAL,\
                    sigma_cos REAL,\
                    p10_cos REAL,\
                    doc_count INTEGER NOT NULL DEFAULT 0,\
                    created_at INTEGER NOT NULL,\
                    updated_at INTEGER NOT NULL\
                 );\
                 CREATE TABLE IF NOT EXISTS edges (\
                    parent_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,\
                    child_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,\
                    mode TEXT NOT NULL CHECK(mode IN ('include','exclude')),\
                    ord INTEGER NOT NULL DEFAULT 0,\
                    PRIMARY KEY (parent_id, child_id)\
                 );\
                 CREATE TABLE IF NOT EXISTS pointers (\
                    bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,\
                    rel_path TEXT NOT NULL,\
                    byte_start INTEGER NOT NULL DEFAULT 0,\
                    byte_end INTEGER NOT NULL,\
                    line_start INTEGER NOT NULL DEFAULT 1,\
                    line_end INTEGER NOT NULL DEFAULT 1,\
                    total_lines INTEGER NOT NULL DEFAULT 1,\
                    mtime_ns INTEGER NOT NULL,\
                    size_bytes INTEGER NOT NULL,\
                    sha256_hex TEXT NOT NULL,\
                    vec_f16 BLOB NOT NULL,\
                    doc_len_tokens INTEGER NOT NULL,\
                    updated_at INTEGER NOT NULL,\
                    PRIMARY KEY (bank_id, rel_path, byte_start, byte_end)\
                 );\
                 CREATE TABLE IF NOT EXISTS term_blobs (\
                    bank_id TEXT PRIMARY KEY REFERENCES banks(id) ON DELETE CASCADE,\
                    anmb_blob BLOB NOT NULL,\
                    doc_count INTEGER NOT NULL,\
                    updated_at INTEGER NOT NULL\
                 );",
            )?;
            self.exec_sql(BANK_V2_SCHEMA_SQL)?;
            let id_sql = format!(
                "PRAGMA application_id = {BANK_APP_ID}; PRAGMA user_version = {BANK_USER_VERSION};"
            );
            self.exec_sql(&id_sql)?;
            let now = now_unix_s().to_string();
            let fp_hex = hex_encode(&DETERMINISTIC_PROJECTOR_FP);
            let dim_s = BANK_DEFAULT_DIM.to_string();
            let ver_s = BANK_USER_VERSION.to_string();
            self.set_meta("schema_version", &ver_s)?;
            self.set_meta("routing_dim", &dim_s)?;
            self.set_meta("projector_fp", &fp_hex)?;
            self.set_meta("created_at", &now)?;
            self.set_meta("updated_at", &now)?;
            Ok(())
        })
    }

    fn delete_meta(&self, key: &str) -> Result<()> {
        let guard = self.prepare("DELETE FROM meta WHERE key = ?1;")?;
        bind_text(guard.0, 1, key)?;
        self.step_done(guard.0)
    }

    fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        let guard = self.prepare(
            "INSERT INTO meta (key, value) VALUES (?1, ?2) \
             ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
        )?;
        bind_text(guard.0, 1, key)?;
        bind_text(guard.0, 2, value)?;
        self.step_done(guard.0)
    }

    /// Returns the optional `single_file:<id>` filename scope for a bank leaf.
    pub fn single_file_scope(&self, id: &str) -> Result<Option<String>> {
        validate_bank_id(id)?;
        self.get_meta(&format!("single_file:{id}"))
    }

    fn get_meta(&self, key: &str) -> Result<Option<String>> {
        let guard = self.prepare("SELECT value FROM meta WHERE key = ?1;")?;
        bind_text(guard.0, 1, key)?;
        match unsafe { sqlite3_step(guard.0) } {
            SQLITE_ROW => Ok(Some(read_col_string(guard.0, 0)?)),
            SQLITE_DONE => Ok(None),
            rc => Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            }),
        }
    }

    fn touch_updated_at(&self) -> Result<()> {
        let now = now_unix_s().to_string();
        self.set_meta("updated_at", &now)
    }

    fn load_routing_dim(&self) -> Result<usize> {
        let Some(raw) = self.get_meta("routing_dim")? else {
            return Ok(BANK_DEFAULT_DIM);
        };
        let dim = raw
            .parse::<usize>()
            .map_err(|_| Error::CorruptFormat(format!("invalid routing_dim meta: {raw:?}")))?;
        if dim == 0 || dim > 4096 {
            return Err(Error::CorruptFormat(format!(
                "unsupported routing_dim: {dim}"
            )));
        }
        Ok(dim)
    }

    /// Registers or updates an `fs` leaf pointing at an existing canonicalized directory,
    /// explicitly replacing its `exclude_globs` list and clearing any stale single-file scope.
    pub fn add_fs_leaf(
        &self,
        id: &str,
        dir_path: impl AsRef<Path>,
        exclude_globs: &[String],
    ) -> Result<BankNode> {
        self.add_or_refresh_fs_leaf(id, dir_path, Some(exclude_globs))
    }

    /// Registers or refreshes an `fs` leaf directory.
    ///
    /// - `exclude_globs = Some(globs)`: replaces the leaf's stored `exclude_globs`.
    /// - `exclude_globs = None`: preserves existing `exclude_globs` on conflict (or defaults to
    ///   empty for a brand-new leaf).
    ///
    /// Always clears any stale `single_file:<id>` scope key atomically.
    pub fn add_or_refresh_fs_leaf(
        &self,
        id: &str,
        dir_path: impl AsRef<Path>,
        exclude_globs: Option<&[String]>,
    ) -> Result<BankNode> {
        self.upsert_fs_leaf_inner(id, dir_path.as_ref(), exclude_globs, None)
    }

    fn upsert_fs_leaf_inner(
        &self,
        id: &str,
        dir: &Path,
        exclude_globs: Option<&[String]>,
        single_file_scope: Option<&str>,
    ) -> Result<BankNode> {
        validate_bank_id(id)?;
        let canon = fs::canonicalize(dir).map_err(|e| Error::Io {
            context: format!("canonicalize fs leaf dir {}", dir.display()),
            detail: e.to_string(),
        })?;
        if !canon.is_dir() {
            return Err(Error::InvalidArg(format!(
                "fs leaf path is not a directory: {}",
                canon.display()
            )));
        }
        let canon_str = canon
            .to_str()
            .ok_or_else(|| Error::InvalidArg("fs leaf dir must be valid UTF-8".into()))?;
        let globs_opt = match exclude_globs {
            Some(list) => {
                let mut clean_globs = Vec::with_capacity(list.len());
                for g in list {
                    clean_globs.push(validate_glob(g)?);
                }
                Some(encode_globs(&clean_globs))
            }
            None => None,
        };
        let now = now_unix_s();

        self.with_immediate_tx(|| {
            let root_changed = if let Some(existing) = self.get_node_inner(id)? {
                if existing.kind != BankKind::Fs {
                    return Err(Error::InvalidArg(format!(
                        "bank node {id:?} already exists with kind {}",
                        existing.kind.as_str()
                    )));
                }
                existing.root_path.as_deref() != Some(canon.as_path())
            } else {
                false
            };
            if root_changed {
                let prefix = format!("{id}:");
                let ptr_prefix = format!("{id}|");
                if self.table_exists("bridges")? {
                    let del_br = self.prepare(
                        "DELETE FROM bridges WHERE substr(src_id, 1, length(?1)) = ?1 \
                         OR substr(dst_id, 1, length(?1)) = ?1 \
                         OR substr(src_id, 1, length(?2)) = ?2 \
                         OR substr(dst_id, 1, length(?2)) = ?2;",
                    )?;
                    bind_text(del_br.0, 1, &prefix)?;
                    bind_text(del_br.0, 2, &ptr_prefix)?;
                    self.step_done(del_br.0)?;
                }
                if self.table_exists("basins")? {
                    let del_b = self.prepare("DELETE FROM basins WHERE bank_id = ?1;")?;
                    bind_text(del_b.0, 1, id)?;
                    self.step_done(del_b.0)?;
                }
                let del_p = self.prepare("DELETE FROM pointers WHERE bank_id = ?1;")?;
                bind_text(del_p.0, 1, id)?;
                self.step_done(del_p.0)?;
                self.replace_term_blob(id, None, 0, now)?;
                self.update_node_geometry(id, None, None, None, None, 0, now)?;
            }
            match globs_opt {
                Some(ref globs_str) => {
                    let guard = self.prepare(
                        "INSERT INTO banks (id, kind, root_path, exclude_globs, doc_count, created_at, updated_at) \
                         VALUES (?1, 'fs', ?2, ?3, 0, ?4, ?4) \
                         ON CONFLICT(id) DO UPDATE SET \
                           root_path = excluded.root_path, \
                           exclude_globs = excluded.exclude_globs, \
                           updated_at = excluded.updated_at;",
                    )?;
                    bind_text(guard.0, 1, id)?;
                    bind_text(guard.0, 2, canon_str)?;
                    bind_text(guard.0, 3, globs_str)?;
                    self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 4, now) })?;
                    self.step_done(guard.0)?;
                }
                None => {
                    let guard = self.prepare(
                        "INSERT INTO banks (id, kind, root_path, exclude_globs, doc_count, created_at, updated_at) \
                         VALUES (?1, 'fs', ?2, '', 0, ?3, ?3) \
                         ON CONFLICT(id) DO UPDATE SET \
                           root_path = excluded.root_path, \
                           updated_at = excluded.updated_at;",
                    )?;
                    bind_text(guard.0, 1, id)?;
                    bind_text(guard.0, 2, canon_str)?;
                    self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 3, now) })?;
                    self.step_done(guard.0)?;
                }
            }
            let scope_key = format!("single_file:{id}");
            match single_file_scope {
                Some(fname) => self.set_meta(&scope_key, fname)?,
                None => self.delete_meta(&scope_key)?,
            }
            self.touch_updated_at()?;
            self.get_node_inner(id)?
                .ok_or_else(|| Error::NotFound(id.to_owned()))
        })
    }

    /// Registers or updates a `session` leaf pointing at a safe `.jsonl` file path.
    pub fn add_session_leaf(&self, id: &str, log_path: impl AsRef<Path>) -> Result<BankNode> {
        validate_bank_id(id)?;
        let full = validate_session_log_path(log_path.as_ref())?;
        let full_str = full
            .to_str()
            .ok_or_else(|| Error::InvalidArg("session log path must be valid UTF-8".into()))?;
        let now = now_unix_s();

        self.with_immediate_tx(|| {
            if let Some(existing) = self.get_node_inner(id)? {
                if existing.kind != BankKind::Session {
                    return Err(Error::InvalidArg(format!(
                        "bank node {id:?} already exists with kind {}",
                        existing.kind.as_str()
                    )));
                }
            }
            let guard = self.prepare(
                "INSERT INTO banks (id, kind, root_path, exclude_globs, doc_count, created_at, updated_at) \
                 VALUES (?1, 'session', ?2, '', 0, ?3, ?3) \
                 ON CONFLICT(id) DO UPDATE SET \
                   root_path = excluded.root_path, \
                   updated_at = excluded.updated_at;",
            )?;
            bind_text(guard.0, 1, id)?;
            bind_text(guard.0, 2, full_str)?;
            self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 3, now) })?;
            self.step_done(guard.0)?;
            self.touch_updated_at()?;
            self.get_node_inner(id)?
                .ok_or_else(|| Error::NotFound(id.to_owned()))
        })
    }

    /// Creates or replaces a `group` node and its directed `include`/`exclude` edges atomically.
    /// Rejects self-edges, missing children, leaf-as-parent conflicts, and any DAG cycle fail-closed.
    pub fn set_group(
        &self,
        id: &str,
        include_ids: &[&str],
        exclude_ids: &[&str],
    ) -> Result<BankNode> {
        validate_bank_id(id)?;
        let mut inc_clean = Vec::with_capacity(include_ids.len());
        let mut seen = BTreeSet::new();
        for &cid in include_ids {
            validate_bank_id(cid)?;
            if cid == id {
                return Err(Error::InvalidArg(format!(
                    "self-edge rejected: {id} -> {id}"
                )));
            }
            if seen.insert(cid) {
                inc_clean.push(cid);
            }
        }
        let mut exc_clean = Vec::with_capacity(exclude_ids.len());
        let mut exc_seen = BTreeSet::new();
        for &cid in exclude_ids {
            validate_bank_id(cid)?;
            if cid == id {
                return Err(Error::InvalidArg(format!(
                    "self-edge rejected: {id} -> {id}"
                )));
            }
            if seen.contains(cid) {
                return Err(Error::InvalidArg(format!(
                    "node {cid:?} cannot be both included and excluded by group {id:?}"
                )));
            }
            if exc_seen.insert(cid) {
                exc_clean.push(cid);
            }
        }
        let now = now_unix_s();

        self.with_immediate_tx(|| {
            if let Some(existing) = self.get_node_inner(id)? {
                if existing.kind != BankKind::Group {
                    return Err(Error::InvalidArg(format!(
                        "cannot convert {} node {id:?} into a group",
                        existing.kind.as_str()
                    )));
                }
            }
            for &cid in inc_clean.iter().chain(exc_clean.iter()) {
                if self.get_node_inner(cid)?.is_none() {
                    return Err(Error::NotFound(format!(
                        "child bank node {cid:?} does not exist"
                    )));
                }
            }

            // Build candidate adjacency list and verify acyclicity BEFORE mutating rows.
            let mut adj = self.load_adjacency_map()?;
            let mut candidate_children = Vec::with_capacity(inc_clean.len() + exc_clean.len());
            for (ord, &cid) in inc_clean.iter().enumerate() {
                candidate_children.push((ord as i64, cid.to_owned(), EdgeMode::Include));
            }
            for (ord, &cid) in exc_clean.iter().enumerate() {
                candidate_children.push(((inc_clean.len() + ord) as i64, cid.to_owned(), EdgeMode::Exclude));
            }
            adj.insert(id.to_owned(), candidate_children.clone());
            check_no_cycle_from(id, &adj)?;

            let up = self.prepare(
                "INSERT INTO banks (id, kind, root_path, exclude_globs, doc_count, created_at, updated_at) \
                 VALUES (?1, 'group', NULL, '', 0, ?2, ?2) \
                 ON CONFLICT(id) DO UPDATE SET \
                   root_path = NULL, \
                   updated_at = excluded.updated_at;",
            )?;
            bind_text(up.0, 1, id)?;
            self.check_rc(unsafe { sqlite3_bind_int64(up.0, 2, now) })?;
            self.step_done(up.0)?;

            let del = self.prepare("DELETE FROM edges WHERE parent_id = ?1;")?;
            bind_text(del.0, 1, id)?;
            self.step_done(del.0)?;

            for (ord, cid, mode) in candidate_children {
                let ins = self.prepare(
                    "INSERT INTO edges (parent_id, child_id, mode, ord) VALUES (?1, ?2, ?3, ?4);",
                )?;
                bind_text(ins.0, 1, id)?;
                bind_text(ins.0, 2, &cid)?;
                bind_text(ins.0, 3, mode.as_str())?;
                self.check_rc(unsafe { sqlite3_bind_int64(ins.0, 4, ord) })?;
                self.step_done(ins.0)?;
            }
            self.touch_updated_at()?;
            self.get_node_inner(id)?
                .ok_or_else(|| Error::NotFound(id.to_owned()))
        })?;
        self.rebuild_all_bridges()?;
        self.get_node_inner(id)?
            .ok_or_else(|| Error::NotFound(id.to_owned()))
    }

    /// Adds or updates a single directed edge on an existing `group` node,
    /// rejecting leaf parents, self-edges, and cycles fail-closed.
    pub fn add_edge(&self, parent_id: &str, child_id: &str, mode: EdgeMode, ord: i64) -> Result<()> {
        validate_bank_id(parent_id)?;
        validate_bank_id(child_id)?;
        if parent_id == child_id {
            return Err(Error::InvalidArg(format!(
                "self-edge rejected: {parent_id} -> {child_id}"
            )));
        }
        self.with_immediate_tx(|| {
            let parent = self
                .get_node_inner(parent_id)?
                .ok_or_else(|| Error::NotFound(format!("parent bank node {parent_id:?} not found")))?;
            if parent.kind != BankKind::Group {
                return Err(Error::InvalidArg(format!(
                    "only group nodes may have outgoing edges ({parent_id:?} is {})",
                    parent.kind.as_str()
                )));
            }
            if self.get_node_inner(child_id)?.is_none() {
                return Err(Error::NotFound(format!("child bank node {child_id:?} not found")));
            }
            let mut adj = self.load_adjacency_map()?;
            let entry = adj.entry(parent_id.to_owned()).or_default();
            entry.retain(|(_, c, _)| c != child_id);
            entry.push((ord, child_id.to_owned(), mode));
            entry.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            check_no_cycle_from(parent_id, &adj)?;

            let guard = self.prepare(
                "INSERT INTO edges (parent_id, child_id, mode, ord) VALUES (?1, ?2, ?3, ?4) \
                 ON CONFLICT(parent_id, child_id) DO UPDATE SET mode = excluded.mode, ord = excluded.ord;",
            )?;
            bind_text(guard.0, 1, parent_id)?;
            bind_text(guard.0, 2, child_id)?;
            bind_text(guard.0, 3, mode.as_str())?;
            self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 4, ord) })?;
            self.step_done(guard.0)?;
            self.touch_updated_at()
        })?;
        self.rebuild_all_bridges()?;
        Ok(())
    }

    /// Removes a node and cascades its edges/pointers/term_blobs (plus any single-file scope meta)
    /// and prunes any orphan v2 `bridges` referencing its basins/pointers.
    /// **NEVER deletes any user file on disk.**
    pub fn remove_node(&self, id: &str) -> Result<bool> {
        validate_bank_id(id)?;
        let changed = self.with_immediate_tx(|| {
            let prefix = format!("{id}:");
            let ptr_prefix = format!("{id}|");
            if self.table_exists("bridges")? {
                let del_br = self.prepare(
                    "DELETE FROM bridges WHERE substr(src_id, 1, length(?1)) = ?1 \
                     OR substr(dst_id, 1, length(?1)) = ?1 \
                     OR substr(src_id, 1, length(?2)) = ?2 \
                     OR substr(dst_id, 1, length(?2)) = ?2;",
                )?;
                bind_text(del_br.0, 1, &prefix)?;
                bind_text(del_br.0, 2, &ptr_prefix)?;
                self.step_done(del_br.0)?;
            }
            let guard = self.prepare("DELETE FROM banks WHERE id = ?1;")?;
            bind_text(guard.0, 1, id)?;
            self.step_done(guard.0)?;
            let changed = unsafe { sqlite3_changes(self.db) } > 0;
            self.delete_meta(&format!("single_file:{id}"))?;
            if changed {
                self.touch_updated_at()?;
            }
            Ok(changed)
        })?;
        if changed {
            self.rebuild_all_bridges()?;
        }
        Ok(changed)
    }

    pub fn get_node(&self, id: &str) -> Result<Option<BankNode>> {
        validate_bank_id(id)?;
        self.get_node_inner(id)
    }

    pub fn list_nodes(&self) -> Result<Vec<BankNode>> {
        let guard = self.prepare(
            "SELECT id, kind, root_path, exclude_globs, centroid_f16, mu_cos, sigma_cos, p10_cos, \
                    doc_count, created_at, updated_at \
             FROM banks ORDER BY id ASC;",
        )?;
        let mut out = Vec::new();
        loop {
            match unsafe { sqlite3_step(guard.0) } {
                SQLITE_ROW => out.push(self.read_bank_node_row(guard.0)?),
                SQLITE_DONE => break,
                rc => {
                    return Err(Error::Sqlite {
                        code: rc,
                        detail: self.last_err(),
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn list_edges(&self) -> Result<Vec<BankEdge>> {
        let guard = self.prepare(
            "SELECT parent_id, child_id, mode, ord FROM edges \
             ORDER BY parent_id ASC, ord ASC, child_id ASC;",
        )?;
        let mut out = Vec::new();
        loop {
            match unsafe { sqlite3_step(guard.0) } {
                SQLITE_ROW => {
                    let parent_id = read_col_string(guard.0, 0)?;
                    let child_id = read_col_string(guard.0, 1)?;
                    let mode = EdgeMode::parse(&read_col_string(guard.0, 2)?)?;
                    let ord = unsafe { sqlite3_column_int64(guard.0, 3) };
                    out.push(BankEdge {
                        parent_id,
                        child_id,
                        mode,
                        ord,
                    });
                }
                SQLITE_DONE => break,
                rc => {
                    return Err(Error::Sqlite {
                        code: rc,
                        detail: self.last_err(),
                    });
                }
            }
        }
        Ok(out)
    }

    /// Loads all pointer rows for a leaf in deterministic `(rel_path, byte_start, byte_end)` order.
    pub fn list_pointers(&self, bank_id: &str) -> Result<Vec<BankPointer>> {
        validate_bank_id(bank_id)?;
        let guard = self.prepare(
            "SELECT bank_id, rel_path, byte_start, byte_end, line_start, line_end, total_lines, \
                    mtime_ns, size_bytes, sha256_hex, vec_f16, doc_len_tokens, updated_at \
             FROM pointers WHERE bank_id = ?1 \
             ORDER BY rel_path ASC, byte_start ASC, byte_end ASC;",
        )?;
        bind_text(guard.0, 1, bank_id)?;
        let mut out = Vec::new();
        loop {
            match unsafe { sqlite3_step(guard.0) } {
                SQLITE_ROW => {
                    let raw_vec = read_col_blob(guard.0, 10)?;
                    let vec_f16 = decode_f16_vec(&raw_vec, self.routing_dim)?;
                    let rel_path = read_col_string(guard.0, 1)?;
                    validate_rel_path(&rel_path).map_err(|_| {
                        Error::CorruptFormat(format!(
                            "unsafe rel_path stored in bank pointers for {bank_id:?}: {rel_path:?}"
                        ))
                    })?;
                    out.push(BankPointer {
                        bank_id: read_col_string(guard.0, 0)?,
                        rel_path,
                        byte_start: u64::try_from(unsafe { sqlite3_column_int64(guard.0, 2) })
                            .map_err(|_| Error::CorruptFormat("negative byte_start".into()))?,
                        byte_end: u64::try_from(unsafe { sqlite3_column_int64(guard.0, 3) })
                            .map_err(|_| Error::CorruptFormat("negative byte_end".into()))?,
                        line_start: u64::try_from(unsafe { sqlite3_column_int64(guard.0, 4) })
                            .map_err(|_| Error::CorruptFormat("negative line_start".into()))?,
                        line_end: u64::try_from(unsafe { sqlite3_column_int64(guard.0, 5) })
                            .map_err(|_| Error::CorruptFormat("negative line_end".into()))?,
                        total_lines: u64::try_from(unsafe { sqlite3_column_int64(guard.0, 6) })
                            .map_err(|_| Error::CorruptFormat("negative total_lines".into()))?,
                        mtime_ns: unsafe { sqlite3_column_int64(guard.0, 7) },
                        size_bytes: u64::try_from(unsafe { sqlite3_column_int64(guard.0, 8) })
                            .map_err(|_| Error::CorruptFormat("negative size_bytes".into()))?,
                        sha256_hex: read_col_string(guard.0, 9)?,
                        vec_f16,
                        doc_len_tokens: u64::try_from(unsafe { sqlite3_column_int64(guard.0, 11) })
                            .map_err(|_| Error::CorruptFormat("negative doc_len_tokens".into()))?,
                        updated_at: unsafe { sqlite3_column_int64(guard.0, 12) },
                    });
                }
                SQLITE_DONE => break,
                rc => {
                    return Err(Error::Sqlite {
                        code: rc,
                        detail: self.last_err(),
                    });
                }
            }
        }
        Ok(out)
    }

    /// Loads the serialized `ANMB0001` BM25 sidecar blob for a leaf, if present.
    pub fn load_term_blob(&self, bank_id: &str) -> Result<Option<Vec<u8>>> {
        validate_bank_id(bank_id)?;
        let guard = self.prepare("SELECT anmb_blob FROM term_blobs WHERE bank_id = ?1;")?;
        bind_text(guard.0, 1, bank_id)?;
        match unsafe { sqlite3_step(guard.0) } {
            SQLITE_ROW => Ok(Some(read_col_blob(guard.0, 0)?)),
            SQLITE_DONE => Ok(None),
            rc => Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            }),
        }
    }

    /// Resolves a single node ID transitively into deduplicated leaves in deterministic
    /// `(ord, child_id)` order, applying local subtree `exclude` edges and enforcing
    /// fail-closed cycle detection even if the SQLite DB was corrupted externally.
    pub fn resolve_dag(&self, id: &str) -> Result<ResolvedBankView> {
        self.resolve_many(&[id])
    }

    /// Resolves one or more node IDs into deduplicated leaves.
    pub fn resolve_many(&self, ids: &[&str]) -> Result<ResolvedBankView> {
        for &id in ids {
            validate_bank_id(id)?;
        }
        let nodes_vec = self.list_nodes()?;
        let nodes: BTreeMap<String, BankNode> =
            nodes_vec.into_iter().map(|n| (n.id.clone(), n)).collect();
        let adj = self.load_adjacency_map()?;

        let mut leaf_order = Vec::new();
        let mut leaf_seen = BTreeSet::new();
        let mut excluded_all = BTreeSet::new();
        let mut edges_traversed = 0usize;

        for &id in ids {
            if !nodes.contains_key(id) {
                return Err(Error::NotFound(format!("bank node {id:?} not found")));
            }
            let mut stack = Vec::new();
            let (inc, exc) = resolve_node_recursive(id, &nodes, &adj, &mut stack, &mut edges_traversed)?;
            for lid in inc {
                if leaf_seen.insert(lid.clone()) {
                    leaf_order.push(lid);
                }
            }
            for eid in exc {
                excluded_all.insert(eid);
            }
        }

        // Remove any leaf that ended up re-included at the top level from excluded_leaves report.
        for lid in &leaf_order {
            excluded_all.remove(lid);
        }

        let leaves = leaf_order
            .into_iter()
            .filter_map(|lid| nodes.get(&lid).cloned())
            .collect();

        Ok(ResolvedBankView {
            requested: ids.iter().map(|s| (*s).to_owned()).collect(),
            leaves,
            edges_traversed,
            excluded_leaves: excluded_all.into_iter().collect(),
        })
    }

    /// Incrementally syncs a single leaf node (`fs` or `session`) and updates its
    /// `ANMB0001` BM25 term blob and empirical cosine geometry atomically.
    pub fn sync_bank(&self, id: &str) -> Result<SyncReport> {
        validate_bank_id(id)?;
        let node = self
            .get_node_inner(id)?
            .ok_or_else(|| Error::NotFound(format!("bank node {id:?} not found")))?;
        let report = match node.kind {
            BankKind::Fs => self.sync_fs_leaf(&node)?,
            BankKind::Session => self.sync_session_leaf(&node)?,
            BankKind::Group => {
                return Err(Error::InvalidArg(format!(
                    "cannot sync group node {id:?} directly; use sync_subtree"
                )));
            }
        };
        self.rebuild_all_bridges()?;
        Ok(report)
    }

    /// Syncs all resolved leaves reachable from `id` (or `id` itself if it is a leaf)
    /// and refreshes verified v2 lateral bridges across synced banks.
    pub fn sync_subtree(&self, id: &str) -> Result<Vec<SyncReport>> {
        let view = self.resolve_dag(id)?;
        let mut reports = Vec::with_capacity(view.leaves.len());
        for leaf in &view.leaves {
            reports.push(self.sync_bank(&leaf.id)?);
        }
        self.rebuild_all_bridges()?;
        Ok(reports)
    }

    /// Syncs every leaf node (`fs` and `session`) in the bank and refreshes verified v2 bridges.
    pub fn sync_all(&self) -> Result<Vec<SyncReport>> {
        let nodes = self.list_nodes()?;
        let mut reports = Vec::new();
        for node in &nodes {
            if node.kind.is_leaf() {
                reports.push(self.sync_bank(&node.id)?);
            }
        }
        self.rebuild_all_bridges()?;
        Ok(reports)
    }

    fn table_exists(&self, name: &str) -> Result<bool> {
        let guard =
            self.prepare("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1;")?;
        bind_text(guard.0, 1, name)?;
        match unsafe { sqlite3_step(guard.0) } {
            SQLITE_ROW => Ok(unsafe { sqlite3_column_int64(guard.0, 0) } > 0),
            rc => Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            }),
        }
    }

    /// Rebuilds a single leaf's `basins` and `pointer_basins` using online
    /// anisotropic-cone-calibrated `256-D W_PK` clustering with 2-item inbox staging.
    pub fn rebuild_bank_v2_basins(&self, bank_id: &str) -> Result<()> {
        validate_bank_id(bank_id)?;
        if self.schema_version()? < i64::from(BANK_USER_VERSION) {
            return Ok(());
        }
        self.with_immediate_tx(|| self.rebuild_bank_v2_basins_in_tx(bank_id))
    }

    fn rebuild_bank_v2_basins_in_tx(&self, bank_id: &str) -> Result<()> {
        validate_bank_id(bank_id)?;
        if !self.table_exists("basins")? || !self.table_exists("pointer_basins")? {
            return Ok(());
        }
        let ptrs = self.list_pointers(bank_id)?;
        let items: Vec<(String, [f32; crate::bank_v2::BANK_V2_WPK_DIM])> = ptrs
            .iter()
            .map(|p| {
                let pkey = format!("{}|{}|{}|{}", p.bank_id, p.rel_path, p.byte_start, p.byte_end);
                let f32s: Vec<f32> = p.vec_f16.iter().map(|&b| f16_to_f32(b)).collect();
                (pkey, crate::jepa_v5::to_wpk256_unit(&f32s))
            })
            .collect();
        let (basins, edges, _cone) = crate::bank_v2::build_basins_online(bank_id, &items);
        let del = self.prepare("DELETE FROM basins WHERE bank_id = ?1;")?;
        bind_text(del.0, 1, bank_id)?;
        self.step_done(del.0)?;
        for b in &basins {
            let ins = self.prepare(
                "INSERT INTO basins (basin_id, bank_id, centroid_f16, mu_cos, sigma_cos, \
                 p10_cos, cone_tau_init, doc_count, status) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
            )?;
            bind_text(ins.0, 1, &b.basin_id)?;
            bind_text(ins.0, 2, &b.bank_id)?;
            bind_blob(ins.0, 3, &crate::bank_v2::encode_u16_f16_bytes(&b.centroid_f16))?;
            self.check_rc(unsafe { sqlite3_bind_double(ins.0, 4, b.mu_cos) })?;
            self.check_rc(unsafe { sqlite3_bind_double(ins.0, 5, b.sigma_cos) })?;
            self.check_rc(unsafe { sqlite3_bind_double(ins.0, 6, b.p10_cos) })?;
            self.check_rc(unsafe { sqlite3_bind_double(ins.0, 7, b.cone_tau_init) })?;
            self.check_rc(unsafe { sqlite3_bind_int64(ins.0, 8, b.doc_count as i64) })?;
            bind_text(ins.0, 9, b.status.as_str())?;
            self.step_done(ins.0)?;
        }
        for e in &edges {
            let ins = self.prepare(
                "INSERT INTO pointer_basins (pointer_key, basin_id, delta_w_f16, cos_to_basin) \
                 VALUES (?1, ?2, ?3, ?4);",
            )?;
            bind_text(ins.0, 1, &e.pointer_key)?;
            bind_text(ins.0, 2, &e.basin_id)?;
            bind_blob(ins.0, 3, &crate::bank_v2::encode_u16_f16_bytes(&e.delta_w_f16))?;
            self.check_rc(unsafe { sqlite3_bind_double(ins.0, 4, e.cos_to_basin) })?;
            self.step_done(ins.0)?;
        }
        Ok(())
    }

    /// Computes all `(bank_a, bank_b)` leaf pairs separated by a DAG `exclude` edge.
    /// Verified bridges strictly NEVER cross any returned pair.
    pub fn excluded_bank_pairs(&self) -> Result<BTreeSet<(String, String)>> {
        let edges = self.list_edges()?;
        let mut pairs = BTreeSet::new();
        for e in &edges {
            if e.mode != EdgeMode::Exclude {
                continue;
            }
            // Collect all leaves reachable under excluded child.
            let excluded_leaves = self.resolve_dag(&e.child_id).map(|v| v.leaves).unwrap_or_default();
            // Collect all leaves reachable under parent via non-exclude edges.
            let parent_leaves = self.resolve_dag(&e.parent_id).map(|v| v.leaves).unwrap_or_default();
            for p in &parent_leaves {
                for x in &excluded_leaves {
                    if p.id != x.id {
                        pairs.insert((p.id.clone(), x.id.clone()));
                        pairs.insert((x.id.clone(), p.id.clone()));
                    }
                }
            }
        }
        Ok(pairs)
    }

    /// Rebuilds concept-verified lateral `bridges` across all active basins in the bank,
    /// using CSLS hubness centering + per-basin `KeyA2` top-IDF overlap with geometric
    /// `SubAnchor` MaxSim fallback. Strictly refuses to cross hard `exclude` privacy fences.
    pub fn rebuild_all_bridges(&self) -> Result<usize> {
        if self.schema_version()? < i64::from(BANK_USER_VERSION) {
            return Ok(0);
        }
        self.with_immediate_tx(|| self.rebuild_all_bridges_in_tx())
    }

    fn rebuild_all_bridges_in_tx(&self) -> Result<usize> {
        if !self.table_exists("basins")?
            || !self.table_exists("pointer_basins")?
            || !self.table_exists("bridges")?
        {
            return Ok(0);
        }
        let basins = self.list_basins_inner(None)?;
        let excluded_pairs = self.excluded_bank_pairs()?;
        let mut basin_keys: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        let mut basin_subs: BTreeMap<String, Vec<[f32; crate::bank_v2::BANK_V2_WPK_DIM]>> =
            BTreeMap::new();
        let mut bank_sidecars: BTreeMap<String, Option<Bm25Sidecar>> = BTreeMap::new();
        let mut bank_ptr_ord: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        let mut bank_ptrs: BTreeMap<String, BTreeMap<String, [f32; crate::bank_v2::BANK_V2_WPK_DIM]>> =
            BTreeMap::new();
        for b in &basins {
            if !bank_sidecars.contains_key(&b.bank_id) {
                let sc = self
                    .load_term_blob(&b.bank_id)?
                    .and_then(|blob| Bm25Sidecar::from_bytes(&blob).ok());
                bank_sidecars.insert(b.bank_id.clone(), sc);
            }
            if !bank_ptrs.contains_key(&b.bank_id) {
                let mut m = BTreeMap::new();
                let mut ords = BTreeMap::new();
                for (ord, p) in self.list_pointers(&b.bank_id)?.into_iter().enumerate() {
                    let pkey = format!("{}|{}|{}|{}", p.bank_id, p.rel_path, p.byte_start, p.byte_end);
                    let f32s: Vec<f32> = p.vec_f16.iter().map(|&x| f16_to_f32(x)).collect();
                    m.insert(pkey.clone(), crate::jepa_v5::to_wpk256_unit(&f32s));
                    ords.insert(pkey, ord);
                }
                bank_ptrs.insert(b.bank_id.clone(), m);
                bank_ptr_ord.insert(b.bank_id.clone(), ords);
            }
            let edges = self.list_pointer_basins_inner(Some(&b.basin_id))?;
            // M3: compute per-basin KeyA2 top-IDF hash sets strictly from this basin's member pointers.
            let mut doc_indices = Vec::with_capacity(edges.len());
            if let Some(ords) = bank_ptr_ord.get(&b.bank_id) {
                for e in &edges {
                    if let Some(&ord) = ords.get(&e.pointer_key) {
                        doc_indices.push(ord);
                    }
                }
            }
            let keys = bank_sidecars
                .get(&b.bank_id)
                .and_then(|opt| opt.as_ref())
                .map(|sc| {
                    sc.index()
                        .doc_top_idf_hashes(&doc_indices, crate::semantic::KEY_A2_MAX_TERMS)
                })
                .unwrap_or_default();
            basin_keys.insert(b.basin_id.clone(), keys);

            let mut subs = Vec::new();
            if let Some(pmap) = bank_ptrs.get(&b.bank_id) {
                for e in edges.iter().take(16) {
                    if let Some(v) = pmap.get(&e.pointer_key) {
                        subs.push(*v);
                    }
                }
            }
            if subs.is_empty() {
                subs.push(crate::bank_v2::decode_wpk256_f16(&b.centroid_f16));
            }
            basin_subs.insert(b.basin_id.clone(), subs);
        }
        let bridges =
            crate::bank_v2::build_verified_bridges(&basins, &basin_keys, &basin_subs, &excluded_pairs);
        let count = bridges.len();
        self.exec_sql("DELETE FROM bridges;")?;
        for br in &bridges {
            let ins = self.prepare(
                "INSERT INTO bridges (src_type, src_id, dst_id, weight_csls, gate, verified_score) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6);",
            )?;
            bind_text(ins.0, 1, br.src_type.as_str())?;
            bind_text(ins.0, 2, &br.src_id)?;
            bind_text(ins.0, 3, &br.dst_id)?;
            self.check_rc(unsafe { sqlite3_bind_double(ins.0, 4, br.weight_csls) })?;
            bind_text(ins.0, 5, br.gate.as_str())?;
            self.check_rc(unsafe { sqlite3_bind_double(ins.0, 6, br.verified_score) })?;
            self.step_done(ins.0)?;
        }
        Ok(count)
    }

    /// Lists `basins` rows (optionally filtered to one `bank_id`).
    pub fn list_basins(&self, bank_id: Option<&str>) -> Result<Vec<crate::bank_v2::BankBasin>> {
        if self.schema_version()? < i64::from(BANK_USER_VERSION) {
            return Ok(Vec::new());
        }
        self.list_basins_inner(bank_id)
    }

    fn list_basins_inner(&self, bank_id: Option<&str>) -> Result<Vec<crate::bank_v2::BankBasin>> {
        let guard = match bank_id {
            Some(id) => {
                validate_bank_id(id)?;
                let g = self.prepare(
                    "SELECT basin_id, bank_id, centroid_f16, mu_cos, sigma_cos, p10_cos, \
                     cone_tau_init, doc_count, status FROM basins WHERE bank_id = ?1 ORDER BY basin_id;",
                )?;
                bind_text(g.0, 1, id)?;
                g
            }
            None => self.prepare(
                "SELECT basin_id, bank_id, centroid_f16, mu_cos, sigma_cos, p10_cos, \
                 cone_tau_init, doc_count, status FROM basins ORDER BY basin_id;",
            )?,
        };
        let mut out = Vec::new();
        loop {
            match unsafe { sqlite3_step(guard.0) } {
                SQLITE_ROW => {
                    let basin_id = read_col_string(guard.0, 0)?;
                    let row_bank_id = read_col_string(guard.0, 1)?;
                    let blob = read_col_blob(guard.0, 2)?;
                    let centroid_f16 = crate::bank_v2::decode_u16_f16_bytes_strict(
                        &blob,
                        crate::bank_v2::BANK_V2_WPK_F16_BYTES,
                        "basins.centroid_f16",
                    )?;
                    let mu_cos = unsafe { sqlite3_column_double(guard.0, 3) };
                    let sigma_cos = unsafe { sqlite3_column_double(guard.0, 4) };
                    let p10_cos = unsafe { sqlite3_column_double(guard.0, 5) };
                    let cone_tau_init = unsafe { sqlite3_column_double(guard.0, 6) };
                    let raw_count = unsafe { sqlite3_column_int64(guard.0, 7) };
                    if !mu_cos.is_finite()
                        || !sigma_cos.is_finite()
                        || !p10_cos.is_finite()
                        || !cone_tau_init.is_finite()
                    {
                        return Err(Error::CorruptFormat(format!(
                            "non-finite statistic in basin {basin_id:?}"
                        )));
                    }
                    if sigma_cos < 0.0 {
                        return Err(Error::CorruptFormat(format!(
                            "negative sigma_cos ({sigma_cos}) in basin {basin_id:?}"
                        )));
                    }
                    if raw_count < 0 {
                        return Err(Error::CorruptFormat(format!(
                            "negative doc_count ({raw_count}) in basin {basin_id:?}"
                        )));
                    }
                    let status_s = read_col_string(guard.0, 8)?;
                    let status = crate::bank_v2::BasinStatus::parse(&status_s)
                        .ok_or_else(|| Error::CorruptFormat(format!("bad basin status {status_s}")))?;
                    out.push(crate::bank_v2::BankBasin {
                        basin_id,
                        bank_id: row_bank_id,
                        centroid_f16,
                        mu_cos,
                        sigma_cos,
                        p10_cos,
                        cone_tau_init,
                        doc_count: raw_count as u64,
                        status,
                    });
                }
                SQLITE_DONE => break,
                rc => {
                    return Err(Error::Sqlite {
                        code: rc,
                        detail: self.last_err(),
                    });
                }
            }
        }
        Ok(out)
    }

    /// Lists `pointer_basins` edges (optionally filtered to one `basin_id`).
    pub fn list_pointer_basins(
        &self,
        basin_id: Option<&str>,
    ) -> Result<Vec<crate::bank_v2::PointerBasinEdge>> {
        if self.schema_version()? < i64::from(BANK_USER_VERSION) {
            return Ok(Vec::new());
        }
        self.list_pointer_basins_inner(basin_id)
    }

    fn list_pointer_basins_inner(
        &self,
        basin_id: Option<&str>,
    ) -> Result<Vec<crate::bank_v2::PointerBasinEdge>> {
        let guard = match basin_id {
            Some(id) => {
                let g = self.prepare(
                    "SELECT pointer_key, basin_id, delta_w_f16, cos_to_basin \
                     FROM pointer_basins WHERE basin_id = ?1 ORDER BY pointer_key;",
                )?;
                bind_text(g.0, 1, id)?;
                g
            }
            None => self.prepare(
                "SELECT pointer_key, basin_id, delta_w_f16, cos_to_basin \
                 FROM pointer_basins ORDER BY basin_id, pointer_key;",
            )?,
        };
        let mut out = Vec::new();
        loop {
            match unsafe { sqlite3_step(guard.0) } {
                SQLITE_ROW => {
                    let pointer_key = read_col_string(guard.0, 0)?;
                    let row_basin_id = read_col_string(guard.0, 1)?;
                    let blob = read_col_blob(guard.0, 2)?;
                    let delta_w_f16 = crate::bank_v2::decode_u16_f16_bytes_strict(
                        &blob,
                        crate::bank_v2::BANK_V2_WPK_F16_BYTES,
                        "pointer_basins.delta_w_f16",
                    )?;
                    let cos_to_basin = unsafe { sqlite3_column_double(guard.0, 3) };
                    if !cos_to_basin.is_finite() {
                        return Err(Error::CorruptFormat(format!(
                            "non-finite cos_to_basin in pointer_basins ({pointer_key:?}, {row_basin_id:?})"
                        )));
                    }
                    out.push(crate::bank_v2::PointerBasinEdge {
                        pointer_key,
                        basin_id: row_basin_id,
                        delta_w_f16,
                        cos_to_basin,
                    });
                }
                SQLITE_DONE => break,
                rc => {
                    return Err(Error::Sqlite {
                        code: rc,
                        detail: self.last_err(),
                    });
                }
            }
        }
        Ok(out)
    }

    /// Lists `bridges` rows (optionally filtered to one `src_id`).
    pub fn list_bridges(&self, src_id: Option<&str>) -> Result<Vec<crate::bank_v2::BankBridge>> {
        if self.schema_version()? < i64::from(BANK_USER_VERSION) {
            return Ok(Vec::new());
        }
        let guard = match src_id {
            Some(id) => {
                let g = self.prepare(
                    "SELECT src_type, src_id, dst_id, weight_csls, gate, verified_score \
                     FROM bridges WHERE src_id = ?1 ORDER BY verified_score DESC, dst_id;",
                )?;
                bind_text(g.0, 1, id)?;
                g
            }
            None => self.prepare(
                "SELECT src_type, src_id, dst_id, weight_csls, gate, verified_score \
                 FROM bridges ORDER BY src_id, verified_score DESC, dst_id;",
            )?,
        };
        let mut out = Vec::new();
        loop {
            match unsafe { sqlite3_step(guard.0) } {
                SQLITE_ROW => {
                    let st_s = read_col_string(guard.0, 0)?;
                    let row_src_id = read_col_string(guard.0, 1)?;
                    let row_dst_id = read_col_string(guard.0, 2)?;
                    let weight_csls = unsafe { sqlite3_column_double(guard.0, 3) };
                    let g_s = read_col_string(guard.0, 4)?;
                    let verified_score = unsafe { sqlite3_column_double(guard.0, 5) };
                    if row_src_id == row_dst_id {
                        return Err(Error::CorruptFormat(format!(
                            "self-loop bridge rejected: {row_src_id:?}"
                        )));
                    }
                    if !weight_csls.is_finite() || !verified_score.is_finite() {
                        return Err(Error::CorruptFormat(format!(
                            "non-finite score in bridge {row_src_id:?} -> {row_dst_id:?}"
                        )));
                    }
                    let src_type = crate::bank_v2::BridgeSrcType::parse(&st_s)
                        .ok_or_else(|| Error::CorruptFormat(format!("bad bridge src_type {st_s}")))?;
                    let gate = crate::bank_v2::BridgeGate::parse(&g_s)
                        .ok_or_else(|| Error::CorruptFormat(format!("bad bridge gate {g_s}")))?;
                    out.push(crate::bank_v2::BankBridge {
                        src_type,
                        src_id: row_src_id,
                        dst_id: row_dst_id,
                        weight_csls,
                        gate,
                        verified_score,
                    });
                }
                SQLITE_DONE => break,
                rc => {
                    return Err(Error::Sqlite {
                        code: rc,
                        detail: self.last_err(),
                    });
                }
            }
        }
        Ok(out)
    }

    /// Returns compact v2 routing statistics (`basins`, `pointer_basins`, `bridges`).
    pub fn stats_v2(&self) -> Result<crate::bank_v2::BankV2Stats> {
        let schema_version = self.schema_version()?;
        if schema_version < i64::from(BANK_USER_VERSION) {
            return Ok(crate::bank_v2::BankV2Stats {
                schema_version,
                ..Default::default()
            });
        }
        let active_basins = self.query_single_i64(
            "SELECT COUNT(*) FROM basins WHERE status = 'active';",
        )? as usize;
        let inbox_basins = self.query_single_i64(
            "SELECT COUNT(*) FROM basins WHERE status = 'inbox';",
        )? as usize;
        let pointer_basin_edges =
            self.query_single_i64("SELECT COUNT(*) FROM pointer_basins;")? as usize;
        let basin_bridges = self.query_single_i64(
            "SELECT COUNT(*) FROM bridges WHERE src_type = 'basin';",
        )? as usize;
        let pointer_bridges = self.query_single_i64(
            "SELECT COUNT(*) FROM bridges WHERE src_type = 'pointer';",
        )? as usize;
        Ok(crate::bank_v2::BankV2Stats {
            schema_version,
            active_basins,
            inbox_basins,
            pointer_basin_edges,
            basin_bridges,
            pointer_bridges,
        })
    }

    /// Loads v2 basins, `pointer_basins`, and `bridges` into an in-RAM `BankRuntimeIndex`
    /// once at mount/refresh (`0` hot-path SQL during live completions).
    pub fn load_runtime_index(&self) -> Result<crate::bank_v2::BankRuntimeIndex> {
        let basins = self.list_basins(None)?;
        let ptr_edges = self.list_pointer_basins(None)?;
        let bridges = self.list_bridges(None)?;
        Ok(crate::bank_v2::BankRuntimeIndex::build(basins, ptr_edges, bridges))
    }

    /// Resolves `ids` using **wide-net 1-hop relational bank routing** by default
    /// (`B_1 ∪ verified_1hop_neighbors`, strictly respecting hard `exclude` privacy fences).
    /// Pass `strict = true` to disable breadth widening.
    pub fn resolve_wide_net(&self, ids: &[&str], strict: bool) -> Result<ResolvedBankView> {
        let base = self.resolve_many(ids)?;
        if strict || self.schema_version()? < i64::from(BANK_USER_VERSION) {
            return Ok(base);
        }
        let runtime = self.load_runtime_index()?;
        let seed: BTreeSet<String> = base.leaves.iter().map(|l| l.id.clone()).collect();
        let excluded: BTreeSet<String> = base.excluded_leaves.iter().cloned().collect();
        let global_excluded = self.excluded_bank_pairs()?;
        let widened = runtime.widen_one_hop(&seed, &excluded, false);
        if widened.len() == seed.len() {
            return Ok(base);
        }
        let mut leaves = base.leaves;
        let mut edges_traversed = base.edges_traversed;
        for extra_id in widened {
            if seed.contains(&extra_id) || excluded.contains(&extra_id) {
                continue;
            }
            // Defense-in-depth: never widen across any excluded bank pair even if bridges are stale.
            if seed
                .iter()
                .any(|s| global_excluded.contains(&(s.clone(), extra_id.clone())))
            {
                continue;
            }
            if let Some(node) = self.get_node_inner(&extra_id)? {
                if node.kind.is_leaf() {
                    leaves.push(node);
                    edges_traversed = edges_traversed.saturating_add(1);
                }
            }
        }
        Ok(ResolvedBankView {
            requested: base.requested,
            leaves,
            edges_traversed,
            excluded_leaves: base.excluded_leaves,
        })
    }

    /// Appends a single completed turn to a `session` leaf's `.jsonl` file (`0600`, `O_NOFOLLOW`),
    /// `fsync`s the file, and incrementally syncs its byte-span routing pointer into `anamnesis.bank`.
    /// Zero prose is stored inside `anamnesis.bank`.
    pub fn append_session_turn(
        &self,
        id: &str,
        role: &str,
        content: &str,
        ts_unix_s: i64,
    ) -> Result<()> {
        validate_bank_id(id)?;
        let node = self
            .get_node_inner(id)?
            .ok_or_else(|| Error::NotFound(format!("session bank node {id:?} not found")))?;
        if node.kind != BankKind::Session {
            return Err(Error::InvalidArg(format!(
                "bank node {id:?} is {}, expected session",
                node.kind.as_str()
            )));
        }
        let log_path = node
            .root_path
            .as_deref()
            .ok_or_else(|| Error::CorruptFormat(format!("session node {id:?} missing log path")))?;
        if let Some(parent) = log_path.parent() {
            ensure_private_dir(parent)?;
        }
        if let Ok(meta) = fs::symlink_metadata(log_path) {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(Error::NotRegularFile {
                    path: log_path.display().to_string(),
                    kind: "symlink_or_non_regular".into(),
                });
            }
        }
        let line = format!(
            "{{\"ts\":{ts_unix_s},\"role\":{},\"content\":{}}}\n",
            json_escape_string(role),
            json_escape_string(content)
        );
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .custom_flags(LINUX_O_NOFOLLOW)
            .open(log_path)
            .map_err(|e| Error::Io {
                context: format!("open session log {}", log_path.display()),
                detail: e.to_string(),
            })?;
        let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        f.write_all(line.as_bytes()).map_err(|e| Error::Io {
            context: format!("append session log {}", log_path.display()),
            detail: e.to_string(),
        })?;
        f.sync_data().map_err(|e| Error::Io {
            context: format!("sync session log {}", log_path.display()),
            detail: e.to_string(),
        })?;
        drop(f);
        self.sync_bank(id)?;
        Ok(())
    }

    fn sync_fs_leaf(&self, node: &BankNode) -> Result<SyncReport> {
        let root_path = node
            .root_path
            .as_deref()
            .ok_or_else(|| Error::CorruptFormat(format!("fs node {:?} missing root_path", node.id)))?;
        if !root_path.is_dir() {
            return Err(Error::SourceMissing {
                pointer_id: node.id.clone(),
                detail: format!("fs leaf root missing: {}", root_path.display()),
            });
        }
        let policy = RootPolicy::pack_scope(ROOT_WORKSPACE, root_path)?;
        let canon_root = policy
            .root_path(ROOT_WORKSPACE)
            .ok_or_else(|| Error::NotFound("pack scope root missing".into()))?
            .to_path_buf();

        let existing_rows = self.list_pointers(&node.id)?;
        let mut existing_by_rel: BTreeMap<String, BankPointer> = BTreeMap::new();
        let mut duplicate_rels: BTreeSet<String> = BTreeSet::new();
        for row in existing_rows {
            if existing_by_rel.insert(row.rel_path.clone(), row.clone()).is_some() {
                duplicate_rels.insert(row.rel_path);
            }
        }

        // Check if this leaf is scoped to a single ingested file (via meta key).
        let single_file_scope = self.get_meta(&format!("single_file:{}", node.id))?;

        // Walk directory without following symlinks.
        let mut rel_files = Vec::new();
        if let Some(ref only_name) = single_file_scope {
            let path = canon_root.join(only_name);
            if let Ok(meta) = fs::symlink_metadata(&path) {
                if !meta.file_type().is_symlink()
                    && meta.file_type().is_file()
                    && meta.len() <= BANK_MAX_FILE_CAP
                {
                    rel_files.push((only_name.clone(), meta));
                }
            }
        } else {
            let mut dirs = vec![canon_root.clone()];
            while let Some(dir) = dirs.pop() {
                let entries = match fs::read_dir(&dir) {
                    Ok(e) => e,
                    Err(_) if dir != canon_root => continue,
                    Err(e) => {
                        return Err(Error::Io {
                            context: format!("read_dir {}", dir.display()),
                            detail: e.to_string(),
                        });
                    }
                };
                let mut items = Vec::new();
                for entry in entries.flatten() {
                    items.push(entry);
                }
                items.sort_by_key(|e| e.file_name());
                for entry in items {
                    let os_name = entry.file_name();
                    let Some(name) = os_name.to_str() else { continue };
                    if name.starts_with('.')
                        || matches!(name, "target" | "node_modules" | "__pycache__")
                    {
                        continue;
                    }
                    let path = entry.path();
                    let Ok(meta) = fs::symlink_metadata(&path) else { continue };
                    // Strictly never follow symlinks.
                    if meta.file_type().is_symlink() {
                        continue;
                    }
                    let Ok(rel) = path.strip_prefix(&canon_root) else { continue };
                    let Some(rel_str) = rel.to_str() else { continue };
                    if matches_exclude_glob(rel_str, name, &node.exclude_globs) {
                        continue;
                    }
                    if meta.file_type().is_dir() {
                        dirs.push(path);
                    } else if meta.file_type().is_file() && meta.len() <= BANK_MAX_FILE_CAP {
                        rel_files.push((rel_str.to_owned(), meta));
                    }
                }
            }
        }
        rel_files.sort_by(|a, b| a.0.cmp(&b.0));

        let now = now_unix_s();
        let mut added = 0usize;
        let mut updated = 0usize;
        let mut unchanged = 0usize;
        let mut seen_rels = BTreeSet::new();
        let mut final_ptrs: Vec<BankPointer> = Vec::new();
        let mut new_texts: BTreeMap<String, String> = BTreeMap::new();
        let mut upserts: Vec<BankPointer> = Vec::new();

        for (rel_str, meta) in rel_files {
            let hint = StatHint::from_metadata(&meta)?;
            if let Some(prev) = existing_by_rel.get(&rel_str) {
                if prev.mtime_ns == hint.mtime_ns && prev.size_bytes == hint.size {
                    seen_rels.insert(rel_str);
                    unchanged += 1;
                    final_ptrs.push(prev.clone());
                    continue;
                }
            }
            // New or modified file: open strictly via O_NOFOLLOW Dir-FD.
            let (bytes, actual_hint) = match policy.read_all_under_root_bounded(
                ROOT_WORKSPACE,
                &rel_str,
                BANK_MAX_FILE_CAP,
            ) {
                Ok(v) => v,
                Err(Error::NotRegularFile { .. }) => continue,
                Err(Error::Io { detail, .. })
                    if detail.contains("Permission denied")
                        || detail.contains("Operation not permitted") =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            };
            let Some(text) = is_valid_text(&bytes) else {
                // If previously indexed file became binary/empty, drop it from seen_rels so it gets pruned.
                continue;
            };
            let sha_hex = hex_encode(&sha256_bytes(&bytes));
            let vec_f16 = text_to_jepa512_sketch(text).to_vec();
            let total_lines = count_lines_in_bytes(&bytes).max(1);
            let doc_len_tokens = count_doc_tokens(text);
            let ptr = BankPointer {
                bank_id: node.id.clone(),
                rel_path: rel_str.clone(),
                byte_start: 0,
                byte_end: bytes.len() as u64,
                line_start: 1,
                line_end: total_lines,
                total_lines,
                mtime_ns: actual_hint.mtime_ns,
                size_bytes: actual_hint.size,
                sha256_hex: sha_hex,
                vec_f16,
                doc_len_tokens,
                updated_at: now,
            };
            if existing_by_rel.contains_key(&rel_str) {
                updated += 1;
            } else {
                added += 1;
            }
            seen_rels.insert(rel_str.clone());
            new_texts.insert(rel_str, text.to_owned());
            upserts.push(ptr.clone());
            final_ptrs.push(ptr);
        }

        let deleted_keys: Vec<BankPointer> = existing_by_rel
            .into_iter()
            .filter(|(rel, _)| !seen_rels.contains(rel))
            .map(|(_, p)| p)
            .collect();
        let deleted = deleted_keys.len();

        let has_dup_rels = !duplicate_rels.is_empty();
        let has_blob = self.load_term_blob(&node.id)?.is_some();
        let need_rebuild = added > 0
            || updated > 0
            || deleted > 0
            || has_dup_rels
            || (final_ptrs.is_empty() && has_blob)
            || (!final_ptrs.is_empty() && !has_blob);

        final_ptrs.sort_by(|a, b| {
            a.rel_path
                .cmp(&b.rel_path)
                .then_with(|| a.byte_start.cmp(&b.byte_start))
                .then_with(|| a.byte_end.cmp(&b.byte_end))
        });

        let (centroid_f16, mu_cos, sigma_cos, p10_cos, anmb_blob) = if need_rebuild {
            let mut texts_ordered = Vec::with_capacity(final_ptrs.len());
            for ptr in &final_ptrs {
                if let Some(t) = new_texts.get(&ptr.rel_path) {
                    texts_ordered.push(t.clone());
                } else {
                    let (bytes, _) = policy.read_all_under_root_bounded(
                        ROOT_WORKSPACE,
                        &ptr.rel_path,
                        BANK_MAX_FILE_CAP,
                    )?;
                    texts_ordered.push(String::from_utf8_lossy(&bytes).into_owned());
                }
            }
            let blob = if final_ptrs.is_empty() {
                None
            } else {
                let digest = corpus_digest_for_pointers(BankKind::Fs, &final_ptrs)?;
                Some(Bm25Sidecar::from_corpus_texts(digest, texts_ordered).to_bytes())
            };
            let vecs: Vec<Vec<u16>> = final_ptrs.iter().map(|p| p.vec_f16.clone()).collect();
            let (c, mu, sigma, p10) = compute_centroid_and_geometry(&vecs, self.routing_dim);
            (c, mu, sigma, p10, blob)
        } else {
            (
                node.centroid_f16.clone(),
                node.mu_cos,
                node.sigma_cos,
                node.p10_cos,
                None,
            )
        };

        let doc_count = final_ptrs.len() as u64;
        if need_rebuild {
            self.with_immediate_tx(|| {
                for del in &deleted_keys {
                    self.delete_pointers_for_rel(&node.id, &del.rel_path)?;
                }
                for dup_rel in &duplicate_rels {
                    if let Some(keep) = final_ptrs.iter().find(|p| &p.rel_path == dup_rel) {
                        self.delete_pointers_for_rel(&node.id, dup_rel)?;
                        self.upsert_pointer_row(keep)?;
                    }
                }
                for ptr in &upserts {
                    // Delete any prior span(s) for the same rel_path (e.g. resized whole file)
                    // so FS leaves keep strictly one pointer row per file!
                    self.delete_pointers_for_rel(&node.id, &ptr.rel_path)?;
                    self.upsert_pointer_row(ptr)?;
                }
                self.update_node_geometry(
                    &node.id,
                    centroid_f16.as_deref(),
                    mu_cos,
                    sigma_cos,
                    p10_cos,
                    doc_count,
                    now,
                )?;
                self.replace_term_blob(&node.id, anmb_blob.as_deref(), doc_count, now)?;
                self.touch_updated_at()
            })?;
        }
        self.rebuild_bank_v2_basins(&node.id)?;

        Ok(SyncReport {
            bank_id: node.id.clone(),
            kind: BankKind::Fs,
            added,
            updated,
            unchanged,
            deleted,
            doc_count,
            mu_cos,
            sigma_cos,
            p10_cos,
        })
    }

    fn sync_session_leaf(&self, node: &BankNode) -> Result<SyncReport> {
        let log_path = node
            .root_path
            .as_deref()
            .ok_or_else(|| Error::CorruptFormat(format!("session node {:?} missing root_path", node.id)))?;
        let parent = log_path
            .parent()
            .ok_or_else(|| Error::InvalidArg("session log missing parent".into()))?;
        let file_name = log_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Error::InvalidArg("session log filename must be UTF-8".into()))?;
        validate_bare_filename(file_name)?;

        let existing_rows = self.list_pointers(&node.id)?;
        let now = now_unix_s();

        if !log_path.exists() {
            let deleted = existing_rows.len();
            let has_blob = self.load_term_blob(&node.id)?.is_some();
            self.with_immediate_tx(|| {
                let prefix = format!("{}:", node.id);
                let ptr_prefix = format!("{}|", node.id);
                let mut had_basins = false;
                if self.table_exists("basins")? {
                    let del_b = self.prepare("DELETE FROM basins WHERE bank_id = ?1;")?;
                    bind_text(del_b.0, 1, &node.id)?;
                    self.step_done(del_b.0)?;
                    had_basins = unsafe { sqlite3_changes(self.db) } > 0;
                }
                if self.table_exists("bridges")? {
                    let del_br = self.prepare(
                        "DELETE FROM bridges WHERE substr(src_id, 1, length(?1)) = ?1 \
                         OR substr(dst_id, 1, length(?1)) = ?1 \
                         OR substr(src_id, 1, length(?2)) = ?2 \
                         OR substr(dst_id, 1, length(?2)) = ?2;",
                    )?;
                    bind_text(del_br.0, 1, &prefix)?;
                    bind_text(del_br.0, 2, &ptr_prefix)?;
                    self.step_done(del_br.0)?;
                }
                if deleted > 0 || has_blob || had_basins || node.doc_count != 0 {
                    let del = self.prepare("DELETE FROM pointers WHERE bank_id = ?1;")?;
                    bind_text(del.0, 1, &node.id)?;
                    self.step_done(del.0)?;
                    self.update_node_geometry(&node.id, None, None, None, None, 0, now)?;
                    self.replace_term_blob(&node.id, None, 0, now)?;
                    self.touch_updated_at()?;
                }
                Ok(())
            })?;
            return Ok(SyncReport {
                bank_id: node.id.clone(),
                kind: BankKind::Session,
                added: 0,
                updated: 0,
                unchanged: 0,
                deleted,
                doc_count: 0,
                mu_cos: None,
                sigma_cos: None,
                p10_cos: None,
            });
        }

        let policy = RootPolicy::pack_scope(ROOT_WORKSPACE, parent)?;
        let (data, hint) = match policy.read_all_under_root_bounded(
            ROOT_WORKSPACE,
            file_name,
            BANK_MAX_SESSION_CAP,
        ) {
            Ok(v) => v,
            Err(Error::SourceMissing { .. }) => {
                return Ok(SyncReport {
                    bank_id: node.id.clone(),
                    kind: BankKind::Session,
                    added: 0,
                    updated: 0,
                    unchanged: 0,
                    deleted: 0,
                    doc_count: node.doc_count,
                    mu_cos: node.mu_cos,
                    sigma_cos: node.sigma_cos,
                    p10_cos: node.p10_cos,
                });
            }
            Err(e) => return Err(e),
        };

        let spans = parse_jsonl_spans(&data);
        let total_lines = count_lines_in_bytes(&data).max(1);
        let mut existing_by_span: BTreeMap<(u64, u64), BankPointer> = BTreeMap::new();
        for row in existing_rows {
            existing_by_span.insert((row.byte_start, row.byte_end), row);
        }

        let mut added = 0usize;
        let mut updated = 0usize;
        let mut unchanged = 0usize;
        let mut seen_spans = BTreeSet::new();
        let mut final_ptrs = Vec::new();
        let mut texts_ordered = Vec::new();
        let mut upserts = Vec::new();
        let mut total_lines_changed = false;

        for (byte_start, byte_end, line_no) in spans {
            let s_idx = usize::try_from(byte_start)
                .map_err(|_| Error::ArithmeticOverflow("session byte_start"))?;
            let e_idx = usize::try_from(byte_end)
                .map_err(|_| Error::ArithmeticOverflow("session byte_end"))?;
            let Some(slice) = data.get(s_idx..e_idx) else {
                continue;
            };
            let Ok(line_str) = std::str::from_utf8(slice) else {
                continue;
            };
            if !looks_like_json_object(line_str) {
                continue;
            }
            let span_len = byte_end.saturating_sub(byte_start);
            let searchable = session_line_searchable_text(line_str);
            // Always verify SHA-256 so equal-length in-place edits re-index cleanly (M11).
            let sha_hex = hex_encode(&sha256_bytes(slice));

            if let Some(prev) = existing_by_span.get(&(byte_start, byte_end)) {
                if prev.rel_path == file_name
                    && prev.line_start == line_no
                    && prev.size_bytes == span_len
                    && prev.sha256_hex == sha_hex
                    && hint.size >= prev.byte_end
                {
                    let mut kept = prev.clone();
                    if kept.total_lines != total_lines {
                        kept.total_lines = total_lines;
                        total_lines_changed = true;
                    }
                    seen_spans.insert((byte_start, byte_end));
                    unchanged += 1;
                    texts_ordered.push(searchable);
                    final_ptrs.push(kept);
                    continue;
                }
            }

            let vec_f16 = text_to_jepa512_sketch(&searchable).to_vec();
            let doc_len_tokens = count_doc_tokens(&searchable);
            let ptr = BankPointer {
                bank_id: node.id.clone(),
                rel_path: file_name.to_owned(),
                byte_start,
                byte_end,
                line_start: line_no,
                line_end: line_no,
                total_lines,
                mtime_ns: hint.mtime_ns,
                size_bytes: span_len,
                sha256_hex: sha_hex,
                vec_f16,
                doc_len_tokens,
                updated_at: now,
            };
            if existing_by_span.contains_key(&(byte_start, byte_end)) {
                updated += 1;
            } else {
                added += 1;
            }
            seen_spans.insert((byte_start, byte_end));
            texts_ordered.push(searchable);
            upserts.push(ptr.clone());
            final_ptrs.push(ptr);
        }

        let deleted_keys: Vec<BankPointer> = existing_by_span
            .into_iter()
            .filter(|(span, _)| !seen_spans.contains(span))
            .map(|(_, p)| p)
            .collect();
        let deleted = deleted_keys.len();

        let has_blob = self.load_term_blob(&node.id)?.is_some();
        let need_rebuild = added > 0
            || updated > 0
            || deleted > 0
            || (final_ptrs.is_empty() && has_blob)
            || (!final_ptrs.is_empty() && !has_blob);

        let (centroid_f16, mu_cos, sigma_cos, p10_cos, anmb_blob) = if need_rebuild {
            let blob = if final_ptrs.is_empty() {
                None
            } else {
                let digest = corpus_digest_for_pointers(BankKind::Session, &final_ptrs)?;
                Some(Bm25Sidecar::from_corpus_texts(digest, texts_ordered).to_bytes())
            };
            let vecs: Vec<Vec<u16>> = final_ptrs.iter().map(|p| p.vec_f16.clone()).collect();
            let (c, mu, sigma, p10) = compute_centroid_and_geometry(&vecs, self.routing_dim);
            (c, mu, sigma, p10, blob)
        } else {
            (
                node.centroid_f16.clone(),
                node.mu_cos,
                node.sigma_cos,
                node.p10_cos,
                None,
            )
        };

        let doc_count = final_ptrs.len() as u64;
        if need_rebuild || total_lines_changed {
            self.with_immediate_tx(|| {
                if total_lines_changed {
                    let upd = self.prepare(
                        "UPDATE pointers SET total_lines = ?1 WHERE bank_id = ?2;",
                    )?;
                    self.check_rc(unsafe {
                        sqlite3_bind_int64(upd.0, 1, total_lines as i64)
                    })?;
                    bind_text(upd.0, 2, &node.id)?;
                    self.step_done(upd.0)?;
                }
                if need_rebuild {
                    for del in &deleted_keys {
                        self.delete_pointer_row(del)?;
                    }
                    for ptr in &upserts {
                        self.upsert_pointer_row(ptr)?;
                    }
                    self.update_node_geometry(
                        &node.id,
                        centroid_f16.as_deref(),
                        mu_cos,
                        sigma_cos,
                        p10_cos,
                        doc_count,
                        now,
                    )?;
                    self.replace_term_blob(&node.id, anmb_blob.as_deref(), doc_count, now)?;
                }
                self.touch_updated_at()
            })?;
        }
        self.rebuild_bank_v2_basins(&node.id)?;

        Ok(SyncReport {
            bank_id: node.id.clone(),
            kind: BankKind::Session,
            added,
            updated,
            unchanged,
            deleted,
            doc_count,
            mu_cos,
            sigma_cos,
            p10_cos,
        })
    }

    /// Zero-training placement of a text snippet against all populated leaves (never mutates disk).
    pub fn place_content(&self, text: &str) -> Result<PlacementReport> {
        self.place_content_excluding(text, &[])
    }

    /// Zero-training placement excluding specific leaf IDs (e.g. a newly ingested leaf
    /// measuring affinity against all pre-existing leaves).
    pub fn place_content_excluding(
        &self,
        text: &str,
        exclude_ids: &[&str],
    ) -> Result<PlacementReport> {
        let excluded: BTreeSet<&str> = exclude_ids.iter().copied().collect();
        let query_vec = text_to_jepa512_sketch(text);
        let leaves: Vec<BankNode> = self
            .list_nodes()?
            .into_iter()
            .filter(|n| {
                n.kind.is_leaf()
                    && n.doc_count > 0
                    && n.centroid_f16.is_some()
                    && !excluded.contains(n.id.as_str())
            })
            .collect();

        if leaves.is_empty() {
            return Ok(PlacementReport {
                verdict: PlacementVerdict::NeedsNewNode,
                scores: Vec::new(),
                matching_nodes: Vec::new(),
                recommended_action: "no populated leaf nodes; create and sync a leaf node".into(),
            });
        }

        struct RawScore {
            node: BankNode,
            centroid_cos: f32,
            max_ptr_cos: f32,
            mu_cos: f64,
            sigma_cos: f64,
            p10_cos: f64,
            z_score: Option<f32>,
            bm25_overlap: f32,
        }

        let mut raws = Vec::with_capacity(leaves.len());
        for node in leaves {
            let Some(centroid) = node.centroid_f16.as_deref() else {
                continue;
            };
            let centroid_cos = cosine_f16_slices(&query_vec, centroid);
            let ptrs = self.list_pointers(&node.id)?;
            let mut max_ptr_cos = 0.0f32;
            for p in &ptrs {
                let c = cosine_f16_slices(&query_vec, &p.vec_f16);
                if c > max_ptr_cos {
                    max_ptr_cos = c;
                }
            }
            let bm25_overlap = match self.load_term_blob(&node.id)? {
                Some(blob) => Bm25Sidecar::from_bytes(&blob)
                    .map(|sc| sc.index().query_term_overlap(text))
                    .unwrap_or(0.0),
                None => 0.0,
            };
            let mu_cos = node.mu_cos.unwrap_or(0.0);
            let sigma_cos = node.sigma_cos.unwrap_or(0.0);
            let p10_cos = node.p10_cos.unwrap_or(0.0);
            let z_score = if node.doc_count >= 3 {
                let denom = sigma_cos.max(1e-4);
                let z = ((f64::from(centroid_cos) - mu_cos) / denom) as f32;
                z.is_finite().then_some(z)
            } else {
                None
            };
            raws.push(RawScore {
                node,
                centroid_cos,
                max_ptr_cos,
                mu_cos,
                sigma_cos,
                p10_cos,
                z_score,
                bm25_overlap,
            });
        }

        let leaf_count = raws.len();
        let mut all_max_ptrs: Vec<f32> = raws.iter().map(|r| r.max_ptr_cos).collect();
        let corpus_median_max = median_f32(&mut all_max_ptrs);

        let mut scores = Vec::with_capacity(leaf_count);
        for r in raws {
            let fit = if r.node.doc_count >= 3 {
                let z = r.z_score.unwrap_or(f32::NEG_INFINITY);
                let c = f64::from(r.centroid_cos);
                let mp = f64::from(r.max_ptr_cos);
                if c >= r.p10_cos && z >= -0.5 && c > 0.08 {
                    PlacementFit::Strong
                } else if (c >= r.p10_cos
                    || mp >= r.p10_cos
                    || (r.bm25_overlap >= 0.30 && c >= 0.5 * r.p10_cos))
                    && mp.max(c) >= 0.15
                {
                    PlacementFit::Moderate
                } else {
                    PlacementFit::OutOfDistribution
                }
            } else {
                // Newborn leaf fallback: never divide by degenerate sigma_cos.
                if leaf_count >= 2 {
                    if r.max_ptr_cos >= corpus_median_max.max(0.28) && r.max_ptr_cos >= 0.45 {
                        PlacementFit::Strong
                    } else if r.max_ptr_cos >= corpus_median_max.max(0.18) {
                        PlacementFit::Moderate
                    } else {
                        PlacementFit::OutOfDistribution
                    }
                } else if r.max_ptr_cos >= 0.45 {
                    PlacementFit::Strong
                } else if r.max_ptr_cos >= 0.25 {
                    PlacementFit::Moderate
                } else {
                    PlacementFit::OutOfDistribution
                }
            };
            let fits = fit != PlacementFit::OutOfDistribution;
            scores.push(LeafPlacementScore {
                bank_id: r.node.id,
                kind: r.node.kind,
                centroid_cos: r.centroid_cos,
                max_ptr_cos: r.max_ptr_cos,
                mu_cos: r.mu_cos,
                sigma_cos: r.sigma_cos,
                p10_cos: r.p10_cos,
                z_score: r.z_score,
                bm25_overlap: r.bm25_overlap,
                doc_count: r.node.doc_count,
                fit,
                fits,
            });
        }

        scores.sort_by(|a, b| {
            b.fits
                .cmp(&a.fits)
                .then_with(|| b.fit.cmp(&a.fit))
                .then_with(|| b.max_ptr_cos.total_cmp(&a.max_ptr_cos))
                .then_with(|| b.centroid_cos.total_cmp(&a.centroid_cos))
                .then_with(|| a.bank_id.cmp(&b.bank_id))
        });

        let matching_nodes: Vec<String> = scores
            .iter()
            .filter(|s| s.fits)
            .map(|s| s.bank_id.clone())
            .collect();

        let (verdict, recommended_action) = match matching_nodes.as_slice() {
            [] => (
                PlacementVerdict::NeedsNewNode,
                "out of distribution for all existing leaves; spawn a new leaf node".into(),
            ),
            [single] => (
                PlacementVerdict::FitsExisting,
                format!("attach to leaf {single}"),
            ),
            many => (
                PlacementVerdict::FitsExisting,
                format!(
                    "multi-node fit across [{}]; attach via a DAG group",
                    many.join(", ")
                ),
            ),
        };

        Ok(PlacementReport {
            verdict,
            scores,
            matching_nodes,
            recommended_action,
        })
    }

    /// Zero-training placement of a regular UTF-8 file (read safely without following symlinks).
    pub fn place_file(&self, path: impl AsRef<Path>) -> Result<PlacementReport> {
        let path = path.as_ref();
        let meta = check_regular_non_symlink(path, "place file")?;
        if meta.len() > BANK_MAX_FILE_CAP {
            return Err(Error::InvalidArg(format!(
                "file {} exceeds cap {} bytes",
                path.display(),
                BANK_MAX_FILE_CAP
            )));
        }
        let abs = std::path::absolute(path).map_err(|e| Error::Io {
            context: format!("absolute path {}", path.display()),
            detail: e.to_string(),
        })?;
        let parent = abs
            .parent()
            .ok_or_else(|| Error::InvalidArg("file needs parent directory".into()))?;
        let name = abs
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Error::InvalidArg("filename must be valid UTF-8".into()))?;
        let policy = RootPolicy::pack_scope(ROOT_WORKSPACE, parent)?;
        let (bytes, _) =
            policy.read_all_under_root_bounded(ROOT_WORKSPACE, name, BANK_MAX_FILE_CAP)?;
        let text = is_valid_text(&bytes).ok_or_else(|| {
            Error::InvalidArg(format!(
                "expected non-empty UTF-8 text file: {}",
                path.display()
            ))
        })?;
        self.place_content(text)
    }

    /// Exports deterministic, properly escaped TOML listing leaves first, then groups.
    pub fn export_toml(&self) -> Result<String> {
        let nodes = self.list_nodes()?;
        let edges = self.list_edges()?;
        let mut inc_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut exc_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for e in edges {
            match e.mode {
                EdgeMode::Include => inc_map.entry(e.parent_id).or_default().push(e.child_id),
                EdgeMode::Exclude => exc_map.entry(e.parent_id).or_default().push(e.child_id),
            }
        }

        let mut out = String::new();
        let leaves: Vec<&BankNode> = nodes.iter().filter(|n| n.kind.is_leaf()).collect();
        let groups: Vec<&BankNode> = nodes.iter().filter(|n| !n.kind.is_leaf()).collect();

        for (idx, n) in leaves.iter().chain(groups.iter()).enumerate() {
            if idx > 0 {
                out.push('\n');
            }
            out.push_str(&format!("[bank.{}]\n", n.id));
            out.push_str(&format!("kind = {}\n", toml_quote(n.kind.as_str())));
            match n.kind {
                BankKind::Fs => {
                    if let Some(p) = &n.root_path {
                        out.push_str(&format!("root = {}\n", toml_quote(&p.to_string_lossy())));
                    }
                    if !n.exclude_globs.is_empty() {
                        let items: Vec<String> =
                            n.exclude_globs.iter().map(|g| toml_quote(g)).collect();
                        out.push_str(&format!("exclude_globs = [{}]\n", items.join(", ")));
                    }
                }
                BankKind::Session => {
                    if let Some(p) = &n.root_path {
                        out.push_str(&format!("log = {}\n", toml_quote(&p.to_string_lossy())));
                    }
                }
                BankKind::Group => {
                    let inc: Vec<String> = inc_map
                        .get(&n.id)
                        .map(|v| v.iter().map(|s| toml_quote(s)).collect())
                        .unwrap_or_default();
                    let exc: Vec<String> = exc_map
                        .get(&n.id)
                        .map(|v| v.iter().map(|s| toml_quote(s)).collect())
                        .unwrap_or_default();
                    out.push_str(&format!("include = [{}]\n", inc.join(", ")));
                    if !exc.is_empty() {
                        out.push_str(&format!("exclude = [{}]\n", exc.join(", ")));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Formats a crisp ASCII DAG tree showing node kind, pointer counts, root/log paths,
    /// missing/stale indicators, `[exclude]` edges, and `(shared)` leaf annotations.
    pub fn format_tree(&self, root: Option<&str>) -> Result<String> {
        let nodes_vec = self.list_nodes()?;
        let nodes: BTreeMap<String, BankNode> =
            nodes_vec.into_iter().map(|n| (n.id.clone(), n)).collect();
        let adj = self.load_adjacency_map()?;

        // Count how many distinct parents include each node.
        let mut parent_counts: BTreeMap<String, usize> = BTreeMap::new();
        for children in adj.values() {
            for (_, cid, mode) in children {
                if *mode == EdgeMode::Include {
                    *parent_counts.entry(cid.clone()).or_default() += 1;
                }
            }
        }

        let roots: Vec<String> = if let Some(r) = root {
            validate_bank_id(r)?;
            if !nodes.contains_key(r) {
                return Err(Error::NotFound(format!("bank node {r:?} not found")));
            }
            vec![r.to_owned()]
        } else {
            let mut top: Vec<String> = nodes
                .keys()
                .filter(|id| parent_counts.get(*id).copied().unwrap_or(0) == 0)
                .cloned()
                .collect();
            if top.is_empty() {
                // Defensive: if a corrupted graph has no zero-in-degree roots, start from sorted keys.
                top = nodes.keys().cloned().collect();
            }
            top
        };

        let mut out = String::new();
        if roots.is_empty() {
            out.push_str("(empty bank)\n");
            return Ok(out);
        }

        let mut ctx = TreeCtx {
            nodes: &nodes,
            adj: &adj,
            parent_counts: &parent_counts,
            out: &mut out,
        };
        for (idx, r) in roots.iter().enumerate() {
            if idx > 0 {
                ctx.out.push('\n');
            }
            let mut stack = Vec::new();
            ctx.write_node(r, "", true, true, EdgeMode::Include, &mut stack)?;
        }
        Ok(out)
    }

    /// Loads a leaf node's `PointerIndex` and precomputed `Bm25Sidecar` into memory once
    /// (in deterministic `(rel_path, byte_start, byte_end)` order matching `sync_bank`),
    /// returning `(BankNode, mount_root_dir, PointerIndex, Option<Bm25Sidecar>)`.
    pub fn load_leaf_pack_parts(
        &self,
        leaf_id: &str,
    ) -> Result<(BankNode, PathBuf, PointerIndex, Option<Bm25Sidecar>)> {
        validate_bank_id(leaf_id)?;
        let node = self
            .get_node_inner(leaf_id)?
            .ok_or_else(|| Error::NotFound(format!("bank leaf {leaf_id:?} not found")))?;
        if !node.kind.is_leaf() {
            return Err(Error::InvalidArg(format!(
                "bank node {leaf_id:?} is a group, not a leaf"
            )));
        }
        let mount_root = match node.kind {
            BankKind::Fs => node
                .root_path
                .clone()
                .ok_or_else(|| Error::CorruptFormat(format!("fs leaf {leaf_id:?} missing root")))?,
            BankKind::Session => node
                .root_path
                .as_deref()
                .and_then(Path::parent)
                .map(Path::to_path_buf)
                .ok_or_else(|| {
                    Error::CorruptFormat(format!("session leaf {leaf_id:?} missing log parent"))
                })?,
            BankKind::Group => {
                return Err(Error::InvalidArg(format!("group {leaf_id:?} has no root")));
            }
        };

        let ptrs = self.list_pointers(leaf_id)?;
        let sidecar = match self.load_term_blob(leaf_id)? {
            Some(blob) => Some(Bm25Sidecar::from_bytes(&blob)?),
            None => None,
        };
        let doc_keys = sidecar
            .as_ref()
            .map(|sc| sc.index().all_doc_key_a2())
            .unwrap_or_default();

        let mut index = PointerIndex::new();
        for (i, ptr) in ptrs.iter().enumerate() {
            let key_a2 = doc_keys.get(i).cloned().unwrap_or_default();
            let rec = make_pointer_record(node.kind, ptr, key_a2)?;
            index.insert(rec)?;
        }
        Ok((node, mount_root, index, sidecar))
    }

    /// Generates a safe, collision-free `PackCatalog` identifier for a resolved bank leaf.
    pub fn safe_pack_id(leaf_id: &str, used: &mut BTreeSet<String>) -> String {
        safe_pack_id_for_leaf(leaf_id, used)
    }

    /// Registers and syncs a single regular UTF-8 file as an `fs` leaf scoped strictly to that
    /// filename (never pulling in unrelated sibling files). Read-only on the user filesystem.
    pub fn sync_single_file_leaf(
        &self,
        id: &str,
        file_path: impl AsRef<Path>,
    ) -> Result<SyncReport> {
        validate_bank_id(id)?;
        let path = file_path.as_ref();
        let meta = check_regular_non_symlink(path, "ingest file")?;
        if meta.len() > BANK_MAX_FILE_CAP {
            return Err(Error::InvalidArg(format!(
                "file {} exceeds cap {} bytes",
                path.display(),
                BANK_MAX_FILE_CAP
            )));
        }
        let abs = std::path::absolute(path).map_err(|e| Error::Io {
            context: format!("absolute path {}", path.display()),
            detail: e.to_string(),
        })?;
        let parent = abs
            .parent()
            .ok_or_else(|| Error::InvalidArg("file needs a parent directory".into()))?;
        let fname = abs
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Error::InvalidArg("filename must be valid UTF-8".into()))?;
        validate_bare_filename(fname)?;
        // Validate readable valid UTF-8 text before registering the node.
        let policy = RootPolicy::pack_scope(ROOT_WORKSPACE, parent)?;
        let (bytes, _) =
            policy.read_all_under_root_bounded(ROOT_WORKSPACE, fname, BANK_MAX_FILE_CAP)?;
        if is_valid_text(&bytes).is_none() {
            return Err(Error::InvalidArg(format!(
                "expected non-empty UTF-8 text file: {}",
                path.display()
            )));
        }
        // Refuse to silently convert an existing multi-file directory leaf into a single_file leaf (M12).
        if let Some(existing) = self.get_node(id)? {
            if existing.kind != BankKind::Fs {
                return Err(Error::InvalidArg(format!(
                    "bank node {id:?} already exists with kind {}",
                    existing.kind.as_str()
                )));
            }
            if self.get_meta(&format!("single_file:{id}"))?.is_none() {
                let existing_ptrs = self.list_pointers(id)?;
                if existing_ptrs.len() > 1
                    || existing_ptrs.iter().any(|p| p.rel_path != fname)
                {
                    return Err(Error::InvalidArg(format!(
                        "refusing to convert directory leaf {id:?} into single-file leaf for {fname:?}; use a separate --bank name"
                    )));
                }
            }
        }
        self.upsert_fs_leaf_inner(id, parent, Some(&[]), Some(fname))?;
        self.sync_bank(id)
    }

    /// Returns sorted group IDs that directly include any of the provided leaf IDs.
    pub fn list_parent_groups_for(&self, leaf_ids: &[String]) -> Result<Vec<String>> {
        let targets: BTreeSet<&str> = leaf_ids.iter().map(String::as_str).collect();
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let mut groups = BTreeSet::new();
        for e in self.list_edges()? {
            if e.mode == EdgeMode::Include && targets.contains(e.child_id.as_str()) {
                groups.insert(e.parent_id);
            }
        }
        Ok(groups.into_iter().collect())
    }

    /// Derives a sanitized, collision-free leaf ID from a filesystem directory or file path.
    /// Reuses an existing `fs` leaf ID if it already points at the exact same canonical directory
    /// (and, for single files, the exact same scoped filename).
    pub fn derive_leaf_id_for_path(
        &self,
        path: &Path,
        is_single_file: bool,
    ) -> Result<String> {
        let nodes = self.list_nodes()?;
        let abs = std::path::absolute(path).map_err(|e| Error::Io {
            context: format!("absolute path {}", path.display()),
            detail: e.to_string(),
        })?;
        let (target_dir, single_name) = if is_single_file {
            let parent = abs
                .parent()
                .ok_or_else(|| Error::InvalidArg("file needs parent directory".into()))?;
            let fname = abs
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| Error::InvalidArg("filename must be valid UTF-8".into()))?;
            (fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf()), Some(fname.to_owned()))
        } else {
            (fs::canonicalize(&abs).unwrap_or_else(|_| abs.clone()), None)
        };

        for n in &nodes {
            if n.kind == BankKind::Fs && n.root_path.as_deref() == Some(target_dir.as_path()) {
                let meta_name = self.get_meta(&format!("single_file:{}", n.id))?;
                if meta_name == single_name {
                    return Ok(n.id.clone());
                }
            }
        }

        let raw_stem = if is_single_file {
            abs.file_stem()
                .or_else(|| abs.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("ingested")
        } else {
            abs.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ingested")
        };
        let mut clean: String = raw_stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        while clean.starts_with('.') || clean.starts_with('-') {
            clean.remove(0);
        }
        if clean.is_empty() {
            clean = "ingested".into();
        }
        let max_base = MAX_BANK_ID_LEN.saturating_sub(8);
        if clean.len() > max_base {
            clean.truncate(max_base);
        }
        let existing: BTreeSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
        if !existing.contains(clean.as_str()) {
            return Ok(clean);
        }
        let mut suffix = 2usize;
        loop {
            let cand = format!("{clean}_{suffix}");
            if !existing.contains(cand.as_str()) {
                return Ok(cand);
            }
            suffix += 1;
        }
    }

    // ---- Internal SQLite helpers ----

    fn get_node_inner(&self, id: &str) -> Result<Option<BankNode>> {
        let guard = self.prepare(
            "SELECT id, kind, root_path, exclude_globs, centroid_f16, mu_cos, sigma_cos, p10_cos, \
                    doc_count, created_at, updated_at \
             FROM banks WHERE id = ?1;",
        )?;
        bind_text(guard.0, 1, id)?;
        match unsafe { sqlite3_step(guard.0) } {
            SQLITE_ROW => Ok(Some(self.read_bank_node_row(guard.0)?)),
            SQLITE_DONE => Ok(None),
            rc => Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            }),
        }
    }

    fn read_bank_node_row(&self, stmt: *mut Sqlite3Stmt) -> Result<BankNode> {
        let id = read_col_string(stmt, 0)?;
        let kind = BankKind::parse(&read_col_string(stmt, 1)?)?;
        let root_path = read_col_opt_string(stmt, 2)?.map(PathBuf::from);
        let exclude_globs = decode_globs(&read_col_string(stmt, 3)?);
        let centroid_f16 = if unsafe { sqlite3_column_type(stmt, 4) } == SQLITE_NULL {
            None
        } else {
            let blob = read_col_blob(stmt, 4)?;
            Some(decode_f16_vec(&blob, self.routing_dim)?)
        };
        let mu_cos = read_col_opt_f64(stmt, 5);
        let sigma_cos = read_col_opt_f64(stmt, 6);
        let p10_cos = read_col_opt_f64(stmt, 7);
        let doc_count = u64::try_from(unsafe { sqlite3_column_int64(stmt, 8) })
            .map_err(|_| Error::CorruptFormat("negative doc_count".into()))?;
        let created_at = unsafe { sqlite3_column_int64(stmt, 9) };
        let updated_at = unsafe { sqlite3_column_int64(stmt, 10) };
        Ok(BankNode {
            id,
            kind,
            root_path,
            exclude_globs,
            centroid_f16,
            mu_cos,
            sigma_cos,
            p10_cos,
            doc_count,
            created_at,
            updated_at,
        })
    }

    fn load_adjacency_map(&self) -> Result<AdjacencyMap> {
        let edges = self.list_edges()?;
        let mut adj: AdjacencyMap = BTreeMap::new();
        for e in edges {
            adj.entry(e.parent_id)
                .or_default()
                .push((e.ord, e.child_id, e.mode));
        }
        Ok(adj)
    }

    fn delete_pointers_for_rel(&self, bank_id: &str, rel_path: &str) -> Result<()> {
        let guard =
            self.prepare("DELETE FROM pointers WHERE bank_id = ?1 AND rel_path = ?2;")?;
        bind_text(guard.0, 1, bank_id)?;
        bind_text(guard.0, 2, rel_path)?;
        self.step_done(guard.0)
    }

    fn delete_pointer_row(&self, ptr: &BankPointer) -> Result<()> {
        let guard = self.prepare(
            "DELETE FROM pointers \
             WHERE bank_id = ?1 AND rel_path = ?2 AND byte_start = ?3 AND byte_end = ?4;",
        )?;
        bind_text(guard.0, 1, &ptr.bank_id)?;
        bind_text(guard.0, 2, &ptr.rel_path)?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 3, ptr.byte_start as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 4, ptr.byte_end as i64) })?;
        self.step_done(guard.0)
    }

    fn upsert_pointer_row(&self, ptr: &BankPointer) -> Result<()> {
        let guard = self.prepare(
            "INSERT INTO pointers (\
                bank_id, rel_path, byte_start, byte_end, line_start, line_end, total_lines, \
                mtime_ns, size_bytes, sha256_hex, vec_f16, doc_len_tokens, updated_at\
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13) \
             ON CONFLICT(bank_id, rel_path, byte_start, byte_end) DO UPDATE SET \
                line_start = excluded.line_start,\
                line_end = excluded.line_end,\
                total_lines = excluded.total_lines,\
                mtime_ns = excluded.mtime_ns,\
                size_bytes = excluded.size_bytes,\
                sha256_hex = excluded.sha256_hex,\
                vec_f16 = excluded.vec_f16,\
                doc_len_tokens = excluded.doc_len_tokens,\
                updated_at = excluded.updated_at;",
        )?;
        let vec_bytes = encode_f16_vec(&ptr.vec_f16);
        bind_text(guard.0, 1, &ptr.bank_id)?;
        bind_text(guard.0, 2, &ptr.rel_path)?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 3, ptr.byte_start as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 4, ptr.byte_end as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 5, ptr.line_start as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 6, ptr.line_end as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 7, ptr.total_lines as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 8, ptr.mtime_ns) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 9, ptr.size_bytes as i64) })?;
        bind_text(guard.0, 10, &ptr.sha256_hex)?;
        bind_blob(guard.0, 11, &vec_bytes)?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 12, ptr.doc_len_tokens as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 13, ptr.updated_at) })?;
        self.step_done(guard.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_node_geometry(
        &self,
        id: &str,
        centroid_f16: Option<&[u16]>,
        mu_cos: Option<f64>,
        sigma_cos: Option<f64>,
        p10_cos: Option<f64>,
        doc_count: u64,
        updated_at: i64,
    ) -> Result<()> {
        let guard = self.prepare(
            "UPDATE banks SET centroid_f16 = ?1, mu_cos = ?2, sigma_cos = ?3, p10_cos = ?4, \
                              doc_count = ?5, updated_at = ?6 WHERE id = ?7;",
        )?;
        match centroid_f16 {
            Some(v) => {
                let bytes = encode_f16_vec(v);
                bind_blob(guard.0, 1, &bytes)?;
            }
            None => self.check_rc(unsafe { sqlite3_bind_null(guard.0, 1) })?,
        }
        bind_opt_f64(guard.0, 2, mu_cos)?;
        bind_opt_f64(guard.0, 3, sigma_cos)?;
        bind_opt_f64(guard.0, 4, p10_cos)?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 5, doc_count as i64) })?;
        self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 6, updated_at) })?;
        bind_text(guard.0, 7, id)?;
        self.step_done(guard.0)
    }

    fn replace_term_blob(
        &self,
        id: &str,
        blob: Option<&[u8]>,
        doc_count: u64,
        updated_at: i64,
    ) -> Result<()> {
        match blob {
            None => {
                let guard = self.prepare("DELETE FROM term_blobs WHERE bank_id = ?1;")?;
                bind_text(guard.0, 1, id)?;
                self.step_done(guard.0)
            }
            Some(bytes) => {
                let guard = self.prepare(
                    "INSERT INTO term_blobs (bank_id, anmb_blob, doc_count, updated_at) \
                     VALUES (?1, ?2, ?3, ?4) \
                     ON CONFLICT(bank_id) DO UPDATE SET \
                       anmb_blob = excluded.anmb_blob,\
                       doc_count = excluded.doc_count,\
                       updated_at = excluded.updated_at;",
                )?;
                bind_text(guard.0, 1, id)?;
                bind_blob(guard.0, 2, bytes)?;
                self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 3, doc_count as i64) })?;
                self.check_rc(unsafe { sqlite3_bind_int64(guard.0, 4, updated_at) })?;
                self.step_done(guard.0)
            }
        }
    }

    fn with_immediate_tx<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.exec_sql("BEGIN IMMEDIATE;")?;
        match f() {
            Ok(v) => {
                if let Err(e) = self.exec_sql("COMMIT;") {
                    let _ = self.exec_sql("ROLLBACK;");
                    return Err(e);
                }
                Ok(v)
            }
            Err(e) => {
                let _ = self.exec_sql("ROLLBACK;");
                Err(e)
            }
        }
    }

    fn prepare(&self, sql: &str) -> Result<StmtGuard> {
        let csql = CString::new(sql.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in SQL statement".into()))?;
        let mut stmt: *mut Sqlite3Stmt = ptr::null_mut();
        let rc = unsafe { sqlite3_prepare_v2(self.db, csql.as_ptr(), -1, &mut stmt, ptr::null_mut()) };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            });
        }
        Ok(StmtGuard(stmt))
    }

    fn step_done(&self, stmt: *mut Sqlite3Stmt) -> Result<()> {
        let rc = unsafe { sqlite3_step(stmt) };
        if rc == SQLITE_DONE {
            Ok(())
        } else {
            Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            })
        }
    }

    fn exec_sql(&self, sql: &str) -> Result<()> {
        let csql = CString::new(sql.as_bytes())
            .map_err(|_| Error::InvalidArg("NUL in SQL exec".into()))?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        let rc = unsafe {
            sqlite3_exec(
                self.db,
                csql.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                &mut errmsg,
            )
        };
        if rc != SQLITE_OK {
            let detail = if errmsg.is_null() {
                self.last_err()
            } else {
                let s = unsafe { CStr::from_ptr(errmsg) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { sqlite3_free(errmsg as *mut c_void) };
                s
            };
            return Err(Error::Sqlite { code: rc, detail });
        }
        Ok(())
    }

    fn query_single_i64(&self, sql: &str) -> Result<i64> {
        let guard = self.prepare(sql)?;
        match unsafe { sqlite3_step(guard.0) } {
            SQLITE_ROW => Ok(unsafe { sqlite3_column_int64(guard.0, 0) }),
            rc => Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            }),
        }
    }

    fn query_single_text(&self, sql: &str) -> Result<String> {
        let guard = self.prepare(sql)?;
        match unsafe { sqlite3_step(guard.0) } {
            SQLITE_ROW => read_col_string(guard.0, 0),
            rc => Err(Error::Sqlite {
                code: rc,
                detail: self.last_err(),
            }),
        }
    }

    fn last_err(&self) -> String {
        if self.db.is_null() {
            return "null sqlite handle".into();
        }
        unsafe { CStr::from_ptr(sqlite3_errmsg(self.db)) }
            .to_string_lossy()
            .into_owned()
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

fn open_sqlite_raw(path: &Path, flags: c_int) -> Result<*mut Sqlite3> {
    let path_str = path
        .to_str()
        .ok_or_else(|| Error::InvalidArg("bank path must be valid UTF-8".into()))?;
    let cpath = CString::new(path_str.as_bytes())
        .map_err(|_| Error::InvalidArg("NUL in bank path".into()))?;
    let mut db: *mut Sqlite3 = ptr::null_mut();
    let rc = unsafe { sqlite3_open_v2(cpath.as_ptr(), &mut db, flags, ptr::null()) };
    if rc != SQLITE_OK || db.is_null() {
        let detail = if db.is_null() {
            "sqlite3_open_v2 failed".into()
        } else {
            let s = unsafe { CStr::from_ptr(sqlite3_errmsg(db)) }
                .to_string_lossy()
                .into_owned();
            unsafe {
                let _ = sqlite3_close_v2(db);
            }
            s
        };
        return Err(Error::Sqlite { code: rc, detail });
    }
    Ok(db)
}

fn bind_text(stmt: *mut Sqlite3Stmt, idx: c_int, s: &str) -> Result<()> {
    let len = c_int::try_from(s.len()).map_err(|_| Error::ArithmeticOverflow("sqlite text len"))?;
    let rc = unsafe { sqlite3_bind_text(stmt, idx, s.as_ptr() as *const c_char, len, SQLITE_TRANSIENT) };
    if rc == SQLITE_OK {
        Ok(())
    } else {
        Err(Error::Sqlite {
            code: rc,
            detail: "sqlite3_bind_text failed".into(),
        })
    }
}

fn bind_blob(stmt: *mut Sqlite3Stmt, idx: c_int, bytes: &[u8]) -> Result<()> {
    let len = c_int::try_from(bytes.len()).map_err(|_| Error::ArithmeticOverflow("sqlite blob len"))?;
    let ptr = if bytes.is_empty() {
        ptr::null()
    } else {
        bytes.as_ptr() as *const c_void
    };
    let rc = unsafe { sqlite3_bind_blob(stmt, idx, ptr, len, SQLITE_TRANSIENT) };
    if rc == SQLITE_OK {
        Ok(())
    } else {
        Err(Error::Sqlite {
            code: rc,
            detail: "sqlite3_bind_blob failed".into(),
        })
    }
}

fn bind_opt_f64(stmt: *mut Sqlite3Stmt, idx: c_int, val: Option<f64>) -> Result<()> {
    let rc = match val {
        Some(v) if v.is_finite() => unsafe { sqlite3_bind_double(stmt, idx, v) },
        _ => unsafe { sqlite3_bind_null(stmt, idx) },
    };
    if rc == SQLITE_OK {
        Ok(())
    } else {
        Err(Error::Sqlite {
            code: rc,
            detail: "sqlite3_bind_double/null failed".into(),
        })
    }
}

fn read_col_string(stmt: *mut Sqlite3Stmt, col: c_int) -> Result<String> {
    let ptr = unsafe { sqlite3_column_text(stmt, col) };
    let n = unsafe { sqlite3_column_bytes(stmt, col) };
    if ptr.is_null() || n <= 0 {
        return Ok(String::new());
    }
    let len = usize::try_from(n).map_err(|_| Error::ArithmeticOverflow("sqlite text col len"))?;
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    Ok(String::from_utf8_lossy(slice).into_owned())
}

fn read_col_opt_string(stmt: *mut Sqlite3Stmt, col: c_int) -> Result<Option<String>> {
    if unsafe { sqlite3_column_type(stmt, col) } == SQLITE_NULL {
        Ok(None)
    } else {
        Ok(Some(read_col_string(stmt, col)?))
    }
}

fn read_col_blob(stmt: *mut Sqlite3Stmt, col: c_int) -> Result<Vec<u8>> {
    let ptr = unsafe { sqlite3_column_blob(stmt, col) };
    let n = unsafe { sqlite3_column_bytes(stmt, col) };
    if ptr.is_null() || n <= 0 {
        return Ok(Vec::new());
    }
    let len = usize::try_from(n).map_err(|_| Error::ArithmeticOverflow("sqlite blob col len"))?;
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    Ok(slice.to_vec())
}

fn read_col_opt_f64(stmt: *mut Sqlite3Stmt, col: c_int) -> Option<f64> {
    if unsafe { sqlite3_column_type(stmt, col) } == SQLITE_NULL {
        None
    } else {
        let v = unsafe { sqlite3_column_double(stmt, col) };
        v.is_finite().then_some(v)
    }
}

fn check_no_cycle_from(start: &str, adj: &AdjacencyMap) -> Result<()> {
    fn dfs(
        node: &str,
        adj: &AdjacencyMap,
        stack: &mut Vec<String>,
        visited: &mut BTreeSet<String>,
    ) -> Result<()> {
        if let Some(pos) = stack.iter().position(|s| s == node) {
            let mut cycle: Vec<String> = stack[pos..].to_vec();
            cycle.push(node.to_owned());
            return Err(Error::InvalidArg(format!(
                "DAG cycle rejected: {}",
                cycle.join(" -> ")
            )));
        }
        if !visited.insert(node.to_owned()) {
            return Ok(());
        }
        stack.push(node.to_owned());
        if let Some(children) = adj.get(node) {
            for (_, child, _) in children {
                dfs(child, adj, stack, visited)?;
            }
        }
        stack.pop();
        Ok(())
    }
    let mut stack = Vec::new();
    let mut visited = BTreeSet::new();
    dfs(start, adj, &mut stack, &mut visited)
}

fn resolve_node_recursive(
    id: &str,
    nodes: &BTreeMap<String, BankNode>,
    adj: &AdjacencyMap,
    stack: &mut Vec<String>,
    edges_traversed: &mut usize,
) -> Result<(Vec<String>, BTreeSet<String>)> {
    if let Some(pos) = stack.iter().position(|s| s == id) {
        let mut cycle: Vec<String> = stack[pos..].to_vec();
        cycle.push(id.to_owned());
        return Err(Error::CorruptFormat(format!(
            "DAG cycle detected: {}",
            cycle.join(" -> ")
        )));
    }
    let node = nodes
        .get(id)
        .ok_or_else(|| Error::NotFound(format!("bank node {id:?} not found")))?;

    if node.kind.is_leaf() {
        if let Some(children) = adj.get(id) {
            if !children.is_empty() {
                return Err(Error::CorruptFormat(format!(
                    "leaf node {id:?} has outgoing edges"
                )));
            }
        }
        return Ok((vec![id.to_owned()], BTreeSet::new()));
    }

    stack.push(id.to_owned());
    let mut inc_order = Vec::new();
    let mut inc_seen = BTreeSet::new();
    let mut local_excluded = BTreeSet::new();

    if let Some(children) = adj.get(id) {
        let mut sorted = children.clone();
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // First collect all includes in deterministic (ord, child_id) order.
        for (_, cid, mode) in &sorted {
            if *mode == EdgeMode::Include {
                *edges_traversed = edges_traversed.saturating_add(1);
                let (child_inc, child_exc) =
                    resolve_node_recursive(cid, nodes, adj, stack, edges_traversed)?;
                for leaf in child_inc {
                    if inc_seen.insert(leaf.clone()) {
                        inc_order.push(leaf);
                    }
                }
                local_excluded.extend(child_exc);
            }
        }

        // Then apply excludes scoped locally to this group node.
        for (_, cid, mode) in &sorted {
            if *mode == EdgeMode::Exclude {
                *edges_traversed = edges_traversed.saturating_add(1);
                let (exc_leaves, _) =
                    resolve_node_recursive(cid, nodes, adj, stack, edges_traversed)?;
                let exc_set: BTreeSet<String> = exc_leaves.into_iter().collect();
                inc_order.retain(|leaf| !exc_set.contains(leaf));
                for leaf in &exc_set {
                    inc_seen.remove(leaf);
                    local_excluded.insert(leaf.clone());
                }
            }
        }
    }

    stack.pop();
    Ok((inc_order, local_excluded))
}

struct TreeCtx<'a> {
    nodes: &'a BTreeMap<String, BankNode>,
    adj: &'a AdjacencyMap,
    parent_counts: &'a BTreeMap<String, usize>,
    out: &'a mut String,
}

impl TreeCtx<'_> {
    fn write_node(
        &mut self,
        id: &str,
        prefix: &str,
        is_root: bool,
        is_last: bool,
        mode: EdgeMode,
        stack: &mut Vec<String>,
    ) -> Result<()> {
        let connector = if is_root {
            ""
        } else if is_last {
            "└── "
        } else {
            "├── "
        };
        let mode_tag = if mode == EdgeMode::Exclude {
            "[exclude] "
        } else {
            ""
        };
        if let Some(pos) = stack.iter().position(|s| s == id) {
            let mut cycle = stack[pos..].to_vec();
            cycle.push(id.to_owned());
            self.out.push_str(&format!(
                "{prefix}{connector}{mode_tag}{id} [CYCLE: {}]\n",
                cycle.join(" -> ")
            ));
            return Ok(());
        }
        let Some(node) = self.nodes.get(id) else {
            self.out
                .push_str(&format!("{prefix}{connector}{mode_tag}{id} [missing]\n"));
            return Ok(());
        };
        let shared = if mode == EdgeMode::Include
            && self.parent_counts.get(id).copied().unwrap_or(0) >= 2
        {
            " (shared)"
        } else {
            ""
        };
        let status = match node.kind {
            BankKind::Fs => {
                let exists = node.root_path.as_deref().is_some_and(Path::is_dir);
                let path = node
                    .root_path
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                let stale = if exists { "" } else { " [missing]" };
                format!(
                    "[fs, {} ptrs] {path}{stale}{shared}",
                    node.doc_count
                )
            }
            BankKind::Session => {
                let exists = node.root_path.as_deref().is_some_and(Path::is_file);
                let path = node
                    .root_path
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                let stale = if exists { "" } else { " [empty/missing]" };
                format!(
                    "[session, {} turns] {path}{stale}{shared}",
                    node.doc_count
                )
            }
            BankKind::Group => {
                let edge_n = self.adj.get(id).map_or(0, Vec::len);
                format!("[group, {edge_n} edges]{shared}")
            }
        };
        self.out
            .push_str(&format!("{prefix}{connector}{mode_tag}{id}  {status}\n"));

        if node.kind == BankKind::Group {
            if let Some(children) = self.adj.get(id) {
                let mut sorted = children.clone();
                sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                stack.push(id.to_owned());
                let next_prefix = if is_root {
                    String::new()
                } else if is_last {
                    format!("{prefix}    ")
                } else {
                    format!("{prefix}│   ")
                };
                for (i, (_, cid, cmode)) in sorted.iter().enumerate() {
                    let last = i + 1 == sorted.len();
                    self.write_node(cid, &next_prefix, false, last, *cmode, stack)?;
                }
                stack.pop();
            }
        }
        Ok(())
    }
}

/// Verified relocated file match: `(rel_path, verified_bytes, stat_hint)`.
pub type RelocatedFile = (String, Vec<u8>, StatHint);

/// Strictly read-only, `O_NOFOLLOW`-confined relocation check inside an approved FS leaf root.
///
/// When a recorded `rel_path` returns `ENOENT` (moved/renamed), walks strictly inside `root_path`
/// (honoring `exclude_globs` and default VCS/dotfile skips, capped at `max_entries` visited entries
/// **during directory enumeration** — never collecting unbounded directory entries into memory):
/// - Pre-filters by exact `expected_size` before reading/hashing any file.
/// - Verifies exact `expected_sha256` via confined FD (`O_NOFOLLOW` + regular file).
/// - Returns `Ok(Some((rel_path, bytes, stat_hint)))` ONLY on a **unique** exact match.
/// - Returns `Ok(None)` on 0 matches, >=2 ambiguous matches, or hitting `max_entries` before finishing
///   (fail closed — never guesses!).
pub fn find_relocated_file_in_scope(
    root_path: &Path,
    exclude_globs: &[String],
    expected_size: u64,
    expected_sha256: &[u8; 32],
    max_entries: usize,
) -> Result<Option<RelocatedFile>> {
    Ok(find_relocated_file_in_scope_counted(
        root_path,
        exclude_globs,
        expected_size,
        expected_sha256,
        max_entries,
    )?
    .0)
}

/// Same as `find_relocated_file_in_scope`, also returning the exact count of directory entries
/// enumerated (guaranteed `<= max_entries` when `max_entries` triggers, or `max_entries` max).
pub fn find_relocated_file_in_scope_counted(
    root_path: &Path,
    exclude_globs: &[String],
    expected_size: u64,
    expected_sha256: &[u8; 32],
    max_entries: usize,
) -> Result<(Option<RelocatedFile>, usize)> {
    if !root_path.is_dir() || max_entries == 0 || expected_size > BANK_MAX_FILE_CAP {
        return Ok((None, 0));
    }
    let policy = RootPolicy::pack_scope(ROOT_WORKSPACE, root_path)?;
    let canon_root = policy
        .root_path(ROOT_WORKSPACE)
        .ok_or_else(|| Error::NotFound("pack scope root missing".into()))?
        .to_path_buf();

    let mut visited = 0usize;
    let mut dirs = vec![canon_root.clone()];
    let mut unique_match: Option<(String, Vec<u8>, StatHint)> = None;

    while let Some(dir) = dirs.pop() {
        let mut rd = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        // Stream directly from read_dir and check the entry budget STRICTLY BEFORE
        // calling `rd.next()` so we never pull entry #(max_entries + 1).
        loop {
            if visited >= max_entries {
                // Budget reached before completing exhaustive check: discard any tentative
                // single match and fail closed (never claim uniqueness without full scan!).
                return Ok((None, visited));
            }
            let Some(entry_res) = rd.next() else { break };
            visited = visited.saturating_add(1);
            let Ok(entry) = entry_res else { continue };
            let os_name = entry.file_name();
            let Some(name) = os_name.to_str() else { continue };
            if name.starts_with('.') || matches!(name, "target" | "node_modules" | "__pycache__") {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else { continue };
            // Strictly never follow symlinks.
            if meta.file_type().is_symlink() {
                continue;
            }
            let Ok(rel) = path.strip_prefix(&canon_root) else { continue };
            let Some(rel_str) = rel.to_str() else { continue };
            if matches_exclude_glob(rel_str, name, exclude_globs) {
                continue;
            }
            if meta.file_type().is_dir() {
                dirs.push(path);
                continue;
            }
            if !meta.file_type().is_file() || meta.len() != expected_size {
                continue;
            }
            let (bytes, hint) = match policy.read_all_under_root_bounded(
                ROOT_WORKSPACE,
                rel_str,
                expected_size,
            ) {
                Ok(v) => v,
                Err(Error::NotRegularFile { .. } | Error::SourceMissing { .. }) => continue,
                Err(Error::InvalidArg(_)) => continue,
                Err(Error::Io { detail, .. })
                    if detail.contains("Permission denied")
                        || detail.contains("Operation not permitted") =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            };
            if sha256_bytes(&bytes) == *expected_sha256 {
                if unique_match.is_some() {
                    // Ambiguous duplicate content in scope: fail closed!
                    return Ok((None, visited));
                }
                unique_match = Some((rel_str.to_owned(), bytes, hint));
            }
        }
    }

    Ok((unique_match, visited))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_validation_strict() {
        for ok in ["core", "obsidian-notes", "repo_v2.1", "A1", "x"] {
            assert!(validate_bank_id(ok).is_ok(), "expected ok for {ok:?}");
        }
        for bad in [
            "",
            ".",
            "..",
            ".hidden",
            "-flag",
            "a/b",
            "a\\b",
            "a#b",
            "a b",
            "a\tb",
            "a\0b",
            "a; DROP TABLE banks;--",
            &"a".repeat(65),
        ] {
            assert!(validate_bank_id(bad).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn glob_matching_basics() {
        assert!(glob_match("*.log", "debug.log"));
        assert!(!glob_match("*.log", "debug.txt"));
        assert!(glob_match("draft_?.md", "draft_1.md"));
        assert!(glob_match("secret/*", "secret/key.txt"));
        assert!(matches_exclude_glob("sub/secret.log", "secret.log", &["*.log".into()]));
        assert!(matches_exclude_glob("private/notes.md", "notes.md", &["private/*".into()]));
        assert!(!matches_exclude_glob("public/notes.md", "notes.md", &["private/*".into()]));
    }

    #[test]
    fn jsonl_turn_parsing_and_formatting() {
        let line = r#"{"ts":100,"role":"user","content":"line1\nquote \"hi\" \\ end"}"#;
        let fmt = format_session_jsonl_turn(line.as_bytes());
        assert_eq!(fmt, "[user]\nline1\nquote \"hi\" \\ end\n");
        let s = session_line_searchable_text(line);
        assert!(s.contains("user: line1"));
        assert!(s.contains("quote \"hi\""));
    }

    #[test]
    fn percentile_and_median_no_nan() {
        let sorted = [0.2, 0.4, 0.6, 0.8, 1.0];
        let p10 = percentile_linear(&sorted, 0.10);
        assert!((p10 - 0.28).abs() < 1e-6);
        assert_eq!(median_f32(&mut [0.3, 0.1, 0.9]), 0.3);
        assert_eq!(median_f32(&mut [0.2, 0.4]), 0.3);
    }

    #[test]
    fn failed_first_init_cleans_up_and_allows_retry() {
        let base = std::env::temp_dir().join(format!(
            "anamnesis-bank-init-rollback-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. Brand-new path: failed init removes the file so retry succeeds cleanly.
        let fresh = base.join("fresh.bank");
        assert!(Bank::open_or_create_inner(&fresh, true).is_err());
        assert!(!fresh.exists(), "stranded fresh .bank file must be removed");
        assert!(!PathBuf::from(format!("{}-wal", fresh.display())).exists());
        assert!(!PathBuf::from(format!("{}-shm", fresh.display())).exists());
        let retry_fresh = Bank::open_or_create(&fresh).unwrap();
        assert_eq!(retry_fresh.journal_mode().unwrap().to_ascii_lowercase(), "wal");
        drop(retry_fresh);

        // 2. Pre-existing 0-byte 0644 file: failed init truncates back to 0 bytes so retry succeeds.
        let empty = base.join("empty.bank");
        fs::write(&empty, b"").unwrap();
        fs::set_permissions(&empty, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(Bank::open_or_create_inner(&empty, true).is_err());
        assert_eq!(fs::metadata(&empty).unwrap().len(), 0);
        assert!(!PathBuf::from(format!("{}-wal", empty.display())).exists());
        assert!(!PathBuf::from(format!("{}-shm", empty.display())).exists());
        let retry_empty = Bank::open_or_create(&empty).unwrap();
        assert_eq!(retry_empty.journal_mode().unwrap().to_ascii_lowercase(), "wal");
        assert_eq!(fs::metadata(&empty).unwrap().permissions().mode() & 0o777, 0o600);
        drop(retry_empty);

        let _ = fs::remove_dir_all(&base);
    }
}
