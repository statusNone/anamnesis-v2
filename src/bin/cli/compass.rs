// SPDX-License-Identifier: MIT
//! Optional dynamic loader for `fovea-kv v2.4.0` `Fovea Compass` ABI hooks
//! (`include/fovea_kv_compass.h`). Gracefully degrades to a no-op when a backend
//! does not export Compass symbols.

#![allow(dead_code)]

use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr;

pub const FOVEA_KV_COMPASS_ABI_VERSION: u32 = 0x0002_0400;
pub const FOVEA_KV_COMPASS_TOP_K: usize = 8;
pub const FOVEA_KV_LM_EMPTY: u8 = 0;
pub const FOVEA_KV_LM_ACTION: u8 = 1;
pub const FOVEA_KV_LM_MOUNTED: u8 = 2;
pub const FOVEA_KV_LM_TOPIC: u8 = 3;
pub const FOVEA_KV_LM_DISTRACTOR: u8 = 4;

pub const FOVEA_KV_COMPASS_OK: c_int = 0;
pub const FOVEA_KV_COMPASS_ERR_ARG: c_int = -1;
pub const FOVEA_KV_COMPASS_ERR_STATE: c_int = -4;
pub const FOVEA_KV_COMPASS_ERR_UNSUPPORTED: c_int = -5;

unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// Exact 120-byte `fovea_kv_compass_hit_t` layout from `fovea_kv_compass.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CompassHit {
    pub seq: u64,
    pub top_ids: [u32; FOVEA_KV_COMPASS_TOP_K],
    pub top_scores: [f32; FOVEA_KV_COMPASS_TOP_K],
    pub top_kinds: [u8; FOVEA_KV_COMPASS_TOP_K],
    pub action_id: u32,
    pub action_score: f32,
    pub mounted_id: u32,
    pub mounted_score: f32,
    pub topic_id: u32,
    pub topic_score: f32,
    pub topic_second_score: f32,
    pub n_active: u32,
    pub status: u32,
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<CompassHit>() == 120);

type AbiVersionFn = unsafe extern "C" fn() -> u32;
type CreateFn = unsafe extern "C" fn(i32, i32, i32, i32) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type LoadWpkFn = unsafe extern "C" fn(*mut c_void, *const u16, *const f32) -> i32;
type UploadLandmarksFn =
    unsafe extern "C" fn(*mut c_void, i32, *const u16, *const u32, *const u8) -> i32;
type UploadHubBiasFn = unsafe extern "C" fn(*mut c_void, i32, *const f32, f32) -> i32;
type EvalHostFn =
    unsafe extern "C" fn(*mut c_void, *const f32, i32, i32, *mut CompassHit) -> i32;
type SetEmaFn = unsafe extern "C" fn(*mut c_void, f32) -> i32;

/// Optional Compass v2.4 function table resolved via `dlsym`.
#[derive(Clone, Copy)]
pub struct CompassSymbols {
    abi_version: AbiVersionFn,
    create: CreateFn,
    destroy: DestroyFn,
    load_wpk: Option<LoadWpkFn>,
    upload_landmarks: UploadLandmarksFn,
    upload_hub_bias: UploadHubBiasFn,
    eval_host: Option<EvalHostFn>,
    set_ema: Option<SetEmaFn>,
}

unsafe fn lookup(handle: *mut c_void, name: &str) -> *mut c_void {
    let Ok(c) = CString::new(name) else {
        return ptr::null_mut();
    };
    dlsym(handle, c.as_ptr())
}

impl CompassSymbols {
    /// Probes an already-loaded backend `.so` handle for `fovea_kv_compass_*` v2.4 symbols.
    /// Returns `None` cleanly if Compass is not exported (graceful no-op).
    pub fn probe(dl_handle: *mut c_void) -> Option<Self> {
        if dl_handle.is_null() {
            return None;
        }
        unsafe { Self::probe_raw(dl_handle) }
    }

    /// Probes the linked process symbol table (`RTLD_DEFAULT`) for native `libfovea_kv.so`
    /// `fovea_kv_compass_*` v2.4 symbols.
    pub fn probe_native() -> Option<Self> {
        // glibc `RTLD_DEFAULT` is `(void *)0`.
        unsafe { Self::probe_raw(ptr::null_mut()) }
    }

    unsafe fn probe_raw(dl_handle: *mut c_void) -> Option<Self> {
        let p_ver = lookup(dl_handle, "fovea_kv_compass_abi_version");
        let p_create = lookup(dl_handle, "fovea_kv_compass_create");
        let p_destroy = lookup(dl_handle, "fovea_kv_compass_destroy");
        let p_load_wpk = lookup(dl_handle, "fovea_kv_compass_load_wpk_f16");
        let p_upload = lookup(dl_handle, "fovea_kv_compass_upload_landmarks_f16");
        let p_bias = lookup(dl_handle, "fovea_kv_compass_upload_hub_bias_f32");
        if p_ver.is_null()
            || p_create.is_null()
            || p_destroy.is_null()
            || p_upload.is_null()
            || p_bias.is_null()
        {
            return None;
        }
        let abi_version: AbiVersionFn = std::mem::transmute(p_ver);
        if abi_version() != FOVEA_KV_COMPASS_ABI_VERSION {
            return None;
        }
        let p_eval = lookup(dl_handle, "fovea_kv_compass_eval_host");
        let p_ema = lookup(dl_handle, "fovea_kv_compass_set_ema");
        Some(Self {
            abi_version,
            create: std::mem::transmute::<*mut c_void, CreateFn>(p_create),
            destroy: std::mem::transmute::<*mut c_void, DestroyFn>(p_destroy),
            load_wpk: (!p_load_wpk.is_null())
                .then(|| std::mem::transmute::<*mut c_void, LoadWpkFn>(p_load_wpk)),
            upload_landmarks: std::mem::transmute::<*mut c_void, UploadLandmarksFn>(p_upload),
            upload_hub_bias: std::mem::transmute::<*mut c_void, UploadHubBiasFn>(p_bias),
            eval_host: (!p_eval.is_null())
                .then(|| std::mem::transmute::<*mut c_void, EvalHostFn>(p_eval)),
            set_ema: (!p_ema.is_null())
                .then(|| std::mem::transmute::<*mut c_void, SetEmaFn>(p_ema)),
        })
    }
}

/// Owned `fovea_kv_compass_t` session; MUST be dropped before `LoadedBackendLib` (`dlclose`).
pub struct CompassSession {
    syms: CompassSymbols,
    ctx: *mut c_void,
    pub hidden_dim: i32,
    pub proj_dim: i32,
    pub max_landmarks: i32,
    pub wpk_loaded: bool,
    pub uploaded_slots: usize,
    pub uploaded_hub_bias_len: usize,
}

impl Drop for CompassSession {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                (self.syms.destroy)(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

impl CompassSession {
    fn from_symbols(
        syms: CompassSymbols,
        hidden_dim: i32,
        proj_dim: i32,
        max_landmarks: i32,
    ) -> Option<Self> {
        if hidden_dim <= 0 || proj_dim <= 0 || max_landmarks <= 0 {
            return None;
        }
        let ctx = unsafe { (syms.create)(hidden_dim, proj_dim, max_landmarks, 8) };
        if ctx.is_null() {
            return None;
        }
        Some(Self {
            syms,
            ctx,
            hidden_dim,
            proj_dim,
            max_landmarks,
            wpk_loaded: false,
            uploaded_slots: 0,
            uploaded_hub_bias_len: 0,
        })
    }

    pub fn try_create(
        dl_handle: *mut c_void,
        hidden_dim: i32,
        proj_dim: i32,
        max_landmarks: i32,
    ) -> Option<Self> {
        let syms = CompassSymbols::probe(dl_handle)?;
        Self::from_symbols(syms, hidden_dim, proj_dim, max_landmarks)
    }

    pub fn try_create_native(
        hidden_dim: i32,
        proj_dim: i32,
        max_landmarks: i32,
    ) -> Option<Self> {
        let syms = CompassSymbols::probe_native()?;
        Self::from_symbols(syms, hidden_dim, proj_dim, max_landmarks)
    }

    pub fn abi_version(&self) -> u32 {
        unsafe { (self.syms.abi_version)() }
    }

    /// Loads row-major `[proj_dim x hidden_dim]` FP16 `W_PK` projection matrix and
    /// optional `[proj_dim]` FP32 centering bias `-(W_pk @ mu)`.
    /// REQUIRED by real `libfovea_kv.so v2.4.0` before calling `eval_host`.
    pub fn load_wpk_f16(
        &mut self,
        wpk_f16_rowmajor: &[u16],
        bias_f32_opt: Option<&[f32]>,
    ) -> std::result::Result<(), c_int> {
        let Some(load_fn) = self.syms.load_wpk else {
            return Err(FOVEA_KV_COMPASS_ERR_UNSUPPORTED);
        };
        let proj = self.proj_dim as usize;
        let hidden = self.hidden_dim as usize;
        let expected = proj.checked_mul(hidden).ok_or(FOVEA_KV_COMPASS_ERR_ARG)?;
        if wpk_f16_rowmajor.len() != expected {
            return Err(FOVEA_KV_COMPASS_ERR_ARG);
        }
        let bias_ptr = match bias_f32_opt {
            Some(b) => {
                if b.len() != proj {
                    return Err(FOVEA_KV_COMPASS_ERR_ARG);
                }
                b.as_ptr()
            }
            None => ptr::null(),
        };
        let rc = unsafe { load_fn(self.ctx, wpk_f16_rowmajor.as_ptr(), bias_ptr) };
        if rc == FOVEA_KV_COMPASS_OK {
            self.wpk_loaded = true;
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Loads the `[proj_dim x hidden_dim]` FP16 identity matrix (zero bias) for evaluating
    /// already-projected `256-D W_PK` vectors on Compass v2.4.
    pub fn load_identity_wpk_f16(&mut self) -> std::result::Result<(), c_int> {
        let proj = self.proj_dim as usize;
        let hidden = self.hidden_dim as usize;
        let total = proj.checked_mul(hidden).ok_or(FOVEA_KV_COMPASS_ERR_ARG)?;
        let one_f16 = anamnesis_v2::f32_to_f16(1.0);
        let mut wpk = vec![0u16; total];
        for i in 0..proj.min(hidden) {
            wpk[i * hidden + i] = one_f16;
        }
        self.load_wpk_f16(&wpk, None)
    }

    /// Uploads active basin centroids (FP16, `proj_dim-D`) strictly tagged as `FOVEA_KV_LM_TOPIC`
    /// together with the `4 KiB`-capped FP32 CSLS `hub_bias`.
    pub fn upload_topic_basins(
        &mut self,
        centroids_f16: &[u16],
        ids: &[u32],
        hub_bias_f32: &[f32],
        lambda_hub: f32,
    ) -> std::result::Result<(), c_int> {
        let count = ids.len();
        let proj = self.proj_dim as usize;
        if count == 0 || count > self.max_landmarks as usize || centroids_f16.len() != count * proj {
            return Err(FOVEA_KV_COMPASS_ERR_ARG);
        }
        let kinds = vec![FOVEA_KV_LM_TOPIC; count];
        let rc = unsafe {
            (self.syms.upload_landmarks)(
                self.ctx,
                count as i32,
                centroids_f16.as_ptr(),
                ids.as_ptr(),
                kinds.as_ptr(),
            )
        };
        if rc != FOVEA_KV_COMPASS_OK {
            return Err(rc);
        }
        let capped_bias = anamnesis_v2::compass_hub_bias_4kib(hub_bias_f32);
        let bias_count = capped_bias.len().min(count);
        let rc2 = unsafe {
            (self.syms.upload_hub_bias)(
                self.ctx,
                bias_count as i32,
                capped_bias.as_ptr(),
                lambda_hub,
            )
        };
        if rc2 != FOVEA_KV_COMPASS_OK {
            return Err(rc2);
        }
        self.uploaded_slots = count;
        self.uploaded_hub_bias_len = bias_count;
        Ok(())
    }

    pub fn set_ema(&mut self, alpha: f32) -> std::result::Result<(), c_int> {
        let Some(f) = self.syms.set_ema else {
            return Ok(());
        };
        let rc = unsafe { f(self.ctx, alpha) };
        if rc == FOVEA_KV_COMPASS_OK {
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Reads back lightweight multi-read state hit packet on CPU host buffers with strict
    /// `hidden_dim` slice bounds checking and `wpk_loaded` enforcement.
    pub fn eval_host_checked(
        &mut self,
        hidden_f32: &[f32],
        pool_mode: i32,
    ) -> std::result::Result<CompassHit, c_int> {
        let Some(eval_fn) = self.syms.eval_host else {
            return Err(FOVEA_KV_COMPASS_ERR_UNSUPPORTED);
        };
        if !self.wpk_loaded {
            return Err(FOVEA_KV_COMPASS_ERR_STATE);
        }
        if hidden_f32.len() < self.hidden_dim as usize {
            return Err(FOVEA_KV_COMPASS_ERR_ARG);
        }
        let mut hit = CompassHit::default();
        let rc = unsafe { eval_fn(self.ctx, hidden_f32.as_ptr(), 1, pool_mode, &mut hit) };
        if rc == FOVEA_KV_COMPASS_OK {
            Ok(hit)
        } else {
            Err(rc)
        }
    }

    /// Convenience wrapper returning `Option<CompassHit>` for best-effort runtime telemetry.
    pub fn eval_host(&mut self, hidden_f32: &[f32], pool_mode: i32) -> Option<CompassHit> {
        self.eval_host_checked(hidden_f32, pool_mode).ok()
    }
}
