// SPDX-License-Identifier: MIT
//! Zero-dependency dynamic loader for bare-metal `fovea_kv_backend_v1_t` `.so` plugins.
//! Loads exclusively from local CLI flags or `config.toml` (never over HTTP).

use super::{config, ui, Result};
use fovea_kv::{
    sys, Config, FoveaKv, FOVEA_KV_BACKEND_ABI_V1, FOVEA_KV_CAP_CKVP_WARM,
    FOVEA_KV_CAP_EARLY_ABORT, FOVEA_KV_CAP_ELASTIC_LOOPS, FOVEA_KV_CAP_GAZE,
    FOVEA_KV_CAP_NOPE_DIMMER, FOVEA_KV_CAP_PAGE_TABLE, FOVEA_KV_CAP_RECURRENT_ISOLATED,
    FOVEA_KV_CAP_ROPE_BOKEH, FOVEA_KV_CAP_WSIG_TAP,
};
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    fs::{self, OpenOptions},
    mem::size_of,
    os::unix::{
        fs::{OpenOptionsExt, PermissionsExt},
        io::AsRawFd,
    },
    path::{Path, PathBuf},
    ptr,
    sync::Mutex,
};

pub const DEFAULT_BACKEND_SYMBOL: &str = "anamnesis_backend_open_v1";
pub const MIN_LOOPS: u32 = 1;
pub const MAX_LOOPS: u32 = 64;

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
compile_error!("backend_lib POSIX constants support Linux x86_64 and aarch64");

const O_NONBLOCK: c_int = 0o4000;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_NOFOLLOW: c_int = 0o400000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_NOFOLLOW: c_int = 0o100000;
const O_CLOEXEC: c_int = 0o2000000;
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const FOVEA_KV_CAP_CLAMPED_CLOCK: u64 = 1u64 << 9;
const FOVEA_KV_CAP_EARLY_LANDING: u64 = 1u64 << 10;
const KNOWN_CAPS_MASK: u64 = (1u64 << 11) - 1;

const CAP_NAMES: &[(u64, &str)] = &[
    (FOVEA_KV_CAP_PAGE_TABLE, "PAGE_TABLE"),
    (FOVEA_KV_CAP_ROPE_BOKEH, "ROPE_BOKEH"),
    (FOVEA_KV_CAP_NOPE_DIMMER, "NOPE_DIMMER"),
    (FOVEA_KV_CAP_GAZE, "GAZE"),
    (FOVEA_KV_CAP_WSIG_TAP, "WSIG_TAP"),
    (FOVEA_KV_CAP_EARLY_ABORT, "EARLY_ABORT"),
    (FOVEA_KV_CAP_ELASTIC_LOOPS, "ELASTIC_LOOPS"),
    (FOVEA_KV_CAP_RECURRENT_ISOLATED, "RECURRENT_ISOLATED"),
    (FOVEA_KV_CAP_CKVP_WARM, "CKVP_WARM"),
    (FOVEA_KV_CAP_CLAMPED_CLOCK, "CLAMPED_CLOCK"),
    (FOVEA_KV_CAP_EARLY_LANDING, "EARLY_LANDING"),
];

type OpenFn = unsafe extern "C" fn(
    *const c_char,
    *const sys::fovea_kv_config_t,
    *mut sys::fovea_kv_backend_v1_t,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *mut c_char;
}

static DL_LOCK: Mutex<()> = Mutex::new(());

/// Owns a `dlopen` handle and closes it on `Drop`.
/// Callers must always drop any `FoveaKv` created from this library BEFORE dropping this value.
pub struct LoadedBackendLib {
    handle: *mut c_void,
    pub path: PathBuf,
    #[allow(dead_code)]
    pub symbol: String,
}

impl LoadedBackendLib {
    /// Returns the raw `dlopen` handle for optional ABI probes (e.g. `Fovea Compass v2.4`).
    /// Callers MUST drop any derived sessions before `LoadedBackendLib` drops (`dlclose`).
    pub(super) fn raw_handle(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for LoadedBackendLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Owns a `FoveaKv` handle together with the `LoadedBackendLib` that backs it.
/// Field order invariant: `kv` MUST precede `_lib` so `FoveaKv::drop`
/// (`vtable.destroy`) always runs before `LoadedBackendLib::drop` (`dlclose`).
pub struct LoadedBackend {
    pub kv: FoveaKv,
    _lib: LoadedBackendLib,
    pub path: PathBuf,
}

impl LoadedBackend {
    /// Returns the raw `dlopen` handle for optional ABI probes while keeping `_lib` alive inside `self`.
    pub(super) fn raw_lib_handle(&self) -> *mut c_void {
        self._lib.raw_handle()
    }

    /// Deconstruct immediately inside `Engine::open`'s final `Ok(Self { ... })`
    /// literal with no fallible operations in between.
    pub fn into_parts(self) -> (FoveaKv, LoadedBackendLib, PathBuf) {
        (self.kv, self._lib, self.path)
    }
}

pub fn validate_symbol(sym: &str) -> Result<()> {
    let bytes = sym.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return Err(
            "invalid backend symbol: must be 1..=128 ASCII identifier characters".into(),
        );
    }
    let first = bytes[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return Err(format!(
            "invalid backend symbol {:?}: must start with ASCII letter or '_'",
            ui::safe(sym)
        )
        .into());
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
    {
        return Err(format!(
            "invalid backend symbol {:?}: must match ^[A-Za-z_][A-Za-z0-9_]{{0,127}}$",
            ui::safe(sym)
        )
        .into());
    }
    Ok(())
}

pub fn validate_lib_path_syntax(lib_path: &str) -> Result<()> {
    if lib_path.is_empty() {
        return Err("backend library path must not be empty".into());
    }
    if lib_path.chars().any(char::is_control) {
        return Err("control character in backend library path".into());
    }
    let _ = config::expand(lib_path)?;
    Ok(())
}

pub fn validate_loops(k: u32) -> Result<u32> {
    if !(MIN_LOOPS..=MAX_LOOPS).contains(&k) {
        return Err(format!("backend loops must be in {MIN_LOOPS}..={MAX_LOOPS} (got {k})").into());
    }
    Ok(k)
}

pub fn caps_labels(caps: u64) -> Vec<String> {
    let mut out = Vec::new();
    for &(bit, name) in CAP_NAMES {
        if caps & bit != 0 {
            out.push(name.to_owned());
        }
    }
    out
}

fn read_dlerror(fallback: &str) -> String {
    unsafe {
        let ptr = dlerror();
        if ptr.is_null() {
            fallback.to_owned()
        } else {
            ui::safe(&CStr::from_ptr(ptr).to_string_lossy())
        }
    }
}

fn read_err_buf(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = String::from_utf8_lossy(&buf[..end]);
    ui::safe(s.trim())
}

fn validate_and_open_file(lib_path: &str) -> Result<(PathBuf, fs::File)> {
    validate_lib_path_syntax(lib_path)?;
    let expanded = config::expand(lib_path)?;
    let canonical = fs::canonicalize(&expanded)
        .map_err(|e| format!("backend library {}: {e}", ui::safe(lib_path)))?;
    let canon_str = canonical
        .to_str()
        .ok_or("backend library path requires UTF-8")?;
    if canon_str.chars().any(char::is_control) {
        return Err("control character in resolved backend library path".into());
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        .open(&canonical)
        .map_err(|e| format!("backend library {}: {e}", ui::path(&canonical)))?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(format!(
            "backend library must be a regular file: {}",
            ui::path(&canonical)
        )
        .into());
    }
    if meta.permissions().mode() & 0o002 != 0 {
        return Err(format!(
            "refusing world-writable backend library (mode {:o}): {}",
            meta.permissions().mode() & 0o777,
            ui::path(&canonical)
        )
        .into());
    }
    Ok((canonical, file))
}

unsafe fn destroy_if_safe(vtable: &sys::fovea_kv_backend_v1_t, ctx: *mut c_void) {
    if !ctx.is_null() {
        if let Some(destroy) = vtable.destroy {
            destroy(ctx);
        }
    }
}

fn validate_vtable_after_header(
    vtable: &sys::fovea_kv_backend_v1_t,
    ctx: *mut c_void,
) -> Result<()> {
    if ctx.is_null() {
        return Err("backend open returned OK with null ctx".into());
    }
    if vtable.name.is_null() {
        return Err("backend vtable missing name".into());
    }
    let name = unsafe { CStr::from_ptr(vtable.name) };
    if name.to_bytes().is_empty() {
        return Err("backend vtable name is empty".into());
    }
    if name.to_str().is_err() {
        return Err("backend vtable name is not valid UTF-8".into());
    }
    let caps = vtable.capabilities;
    if caps & !KNOWN_CAPS_MASK != 0 {
        return Err(format!(
            "backend vtable advertises unknown capability bits: 0x{caps:x}"
        )
        .into());
    }
    if caps & FOVEA_KV_CAP_PAGE_TABLE == 0 {
        return Err("backend vtable must advertise FOVEA_KV_CAP_PAGE_TABLE".into());
    }
    let missing: &[(&str, bool)] = &[
        ("describe", vtable.describe.is_none()),
        ("tokenize", vtable.tokenize.is_none()),
        ("detokenize", vtable.detokenize.is_none()),
        ("encode", vtable.encode.is_none()),
        ("release_page", vtable.release_page.is_none()),
        ("page_bytes", vtable.page_bytes.is_none()),
        ("mount", vtable.mount.is_none()),
        ("unmount", vtable.unmount.is_none()),
        ("clear", vtable.clear.is_none()),
        ("reset", vtable.reset.is_none()),
        ("forward", vtable.forward.is_none()),
        ("sample", vtable.sample.is_none()),
    ];
    for &(field, is_missing) in missing {
        if is_missing {
            return Err(format!("backend vtable missing required callback '{field}'").into());
        }
    }
    if (caps & FOVEA_KV_CAP_GAZE != 0) != vtable.gaze.is_some() {
        return Err("backend vtable capability mismatch: FOVEA_KV_CAP_GAZE vs gaze callback".into());
    }
    if (caps & FOVEA_KV_CAP_WSIG_TAP != 0) != vtable.wsig.is_some() {
        return Err(
            "backend vtable capability mismatch: FOVEA_KV_CAP_WSIG_TAP vs wsig callback".into(),
        );
    }
    if (caps & FOVEA_KV_CAP_EARLY_ABORT != 0) && vtable.wsig.is_none() {
        return Err(
            "backend vtable capability mismatch: FOVEA_KV_CAP_EARLY_ABORT requires wsig callback"
                .into(),
        );
    }
    if (caps & FOVEA_KV_CAP_CKVP_WARM != 0) != vtable.save_ckvp.is_some()
        || vtable.save_ckvp.is_some() != vtable.load_ckvp.is_some()
    {
        return Err(
            "backend vtable capability mismatch: FOVEA_KV_CAP_CKVP_WARM requires save_ckvp and load_ckvp"
                .into(),
        );
    }
    Ok(())
}

/// Load a bare-metal backend `.so` plugin via `/proc/self/fd/<fd>`, invoke its open symbol,
/// validate the returned `fovea_kv_backend_v1_t` ABI strictly, and return a drop-order-safe
/// `LoadedBackend`.
pub fn open_backend(lib_path: &str, symbol: &str, cfg: &Config) -> Result<LoadedBackend> {
    validate_symbol(symbol)?;
    let (canonical, pinned_file) = validate_and_open_file(lib_path)?;
    // Open the exact fstat-validated FD so rename/symlink swaps cannot bypass checks.
    let proc_fd_path = format!("/proc/self/fd/{}", pinned_file.as_raw_fd());
    let c_path = CString::new(proc_fd_path)?;
    let c_sym = CString::new(symbol)?;
    let model_c = CString::new(cfg.model_path.as_str())
        .map_err(|_| "interior NUL byte in model path")?;
    let eplh_c = match &cfg.eplh_path {
        Some(p) if !p.is_empty() => {
            Some(CString::new(p.as_str()).map_err(|_| "interior NUL byte in eplh path")?)
        }
        _ => None,
    };

    let (lib, sym_ptr) = {
        let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = dlerror();
        }
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            let err = read_dlerror("dlopen returned null");
            return Err(format!("dlopen {} failed: {err}", ui::path(&canonical)).into());
        }
        unsafe {
            let _ = dlerror();
        }
        let sym_ptr = unsafe { dlsym(handle, c_sym.as_ptr()) };
        if sym_ptr.is_null() {
            let err = read_dlerror("symbol not found");
            // Close directly while holding DL_LOCK; do not drop LoadedBackendLib under the lock.
            unsafe {
                let _ = dlclose(handle);
            }
            return Err(format!(
                "dlsym {:?} in {} failed: {err}",
                ui::safe(symbol),
                ui::path(&canonical)
            )
            .into());
        }
        let lib = LoadedBackendLib {
            handle,
            path: canonical.clone(),
            symbol: symbol.to_owned(),
        };
        (lib, sym_ptr)
    };

    let open_fn: OpenFn = unsafe { std::mem::transmute(sym_ptr) };

    let mut raw_cfg = unsafe {
        let mut c = std::mem::zeroed::<sys::fovea_kv_config_t>();
        sys::fovea_kv_config_default(&mut c);
        c
    };
    raw_cfg.model_path = model_c.as_ptr();
    raw_cfg.eplh_path = eplh_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    raw_cfg.n_ctx = cfg.n_ctx;
    raw_cfg.band0_sink_cap = cfg.band0_sink_cap;
    raw_cfg.band1_pool_cap = cfg.band1_pool_cap;
    raw_cfg.band1_max_slots = cfg.band1_max_slots;
    raw_cfg.band2_ring_cap = cfg.band2_ring_cap;
    raw_cfg.n_ubatch = cfg.n_ubatch;
    raw_cfg.ngl = cfg.ngl;
    raw_cfg.threads = cfg.threads;
    raw_cfg.gaze_layer = cfg.gaze_layer;
    raw_cfg.wsig_layer = cfg.wsig_layer;
    raw_cfg.auto_evict_lru = cfg.auto_evict_lru;
    raw_cfg.enable_taps = cfg.enable_taps;

    let mut vtable = unsafe { std::mem::zeroed::<sys::fovea_kv_backend_v1_t>() };
    let expected_size = size_of::<sys::fovea_kv_backend_v1_t>();
    vtable.struct_size = expected_size;
    vtable.abi_version = FOVEA_KV_BACKEND_ABI_V1;
    let mut ctx: *mut c_void = ptr::null_mut();
    let mut err_buf = [0u8; 512];

    let rc = unsafe {
        open_fn(
            model_c.as_ptr(),
            &raw_cfg,
            &mut vtable,
            &mut ctx,
            err_buf.as_mut_ptr().cast(),
            err_buf.len(),
        )
    };
    if rc != 0 {
        let msg = read_err_buf(&err_buf);
        let detail = if msg.is_empty() {
            "no error message".to_owned()
        } else {
            msg
        };
        return Err(format!(
            "backend open {:?} in {} failed (status {rc}): {detail}",
            ui::safe(symbol),
            ui::path(&canonical)
        )
        .into());
    }

    // Never jump through vtable.destroy if struct_size or abi_version did not match.
    if vtable.struct_size != expected_size {
        return Err(format!(
            "backend vtable struct_size mismatch: got {}, expected {expected_size}",
            vtable.struct_size
        )
        .into());
    }
    if vtable.abi_version != FOVEA_KV_BACKEND_ABI_V1 {
        return Err(format!(
            "backend vtable abi_version mismatch: got {}, expected {FOVEA_KV_BACKEND_ABI_V1}",
            vtable.abi_version
        )
        .into());
    }

    if let Err(err) = validate_vtable_after_header(&vtable, ctx) {
        unsafe {
            destroy_if_safe(&vtable, ctx);
        }
        return Err(err);
    }

    let kv = match unsafe { FoveaKv::with_backend(cfg, &vtable, ctx) } {
        Ok(kv) => kv,
        Err(err) => {
            unsafe {
                destroy_if_safe(&vtable, ctx);
            }
            return Err(format!("fovea_kv_create_with_backend failed: {err}").into());
        }
    };

    Ok(LoadedBackend {
        kv,
        _lib: lib,
        path: canonical,
    })
}

/// Format a compact backend line for `anamnesis models` when `backend_lib` is configured.
pub fn format_configured_line(
    lib_path: &str,
    symbol: Option<&str>,
    loops: Option<u32>,
) -> String {
    let mut line = format!("backend_lib: {}", ui::path(Path::new(lib_path)));
    if let Some(sym) = symbol {
        line.push_str(&format!("  symbol={}", ui::safe(sym)));
    }
    if let Some(k) = loops {
        line.push_str(&format!("  loops={k}"));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_and_loops_validation() {
        assert!(validate_symbol(DEFAULT_BACKEND_SYMBOL).is_ok());
        assert!(validate_symbol("_a0").is_ok());
        assert!(validate_symbol(&"a".repeat(128)).is_ok());
        for bad in [
            "",
            "1abc",
            "bad;sym",
            "bad-sym",
            "bad.sym",
            "bad sym",
            "sym\n",
            "héllo",
            &"a".repeat(129),
        ] {
            assert!(validate_symbol(bad).is_err(), "{bad:?}");
        }
        assert!(validate_loops(1).is_ok());
        assert!(validate_loops(64).is_ok());
        assert!(validate_loops(0).is_err());
        assert!(validate_loops(65).is_err());
    }

    #[test]
    fn caps_labels_formats_flags() {
        let caps = FOVEA_KV_CAP_PAGE_TABLE
            | FOVEA_KV_CAP_NOPE_DIMMER
            | FOVEA_KV_CAP_ELASTIC_LOOPS
            | FOVEA_KV_CAP_CLAMPED_CLOCK
            | FOVEA_KV_CAP_EARLY_LANDING;
        assert_eq!(
            caps_labels(caps),
            vec![
                "PAGE_TABLE",
                "NOPE_DIMMER",
                "ELASTIC_LOOPS",
                "CLAMPED_CLOCK",
                "EARLY_LANDING",
            ]
        );
        assert_eq!(KNOWN_CAPS_MASK & FOVEA_KV_CAP_CLAMPED_CLOCK, FOVEA_KV_CAP_CLAMPED_CLOCK);
        assert_eq!(KNOWN_CAPS_MASK & FOVEA_KV_CAP_EARLY_LANDING, FOVEA_KV_CAP_EARLY_LANDING);
        assert!(caps_labels(0).is_empty());
    }
}
