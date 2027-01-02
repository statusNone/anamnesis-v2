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
        unsafe {
            let p_ver = lookup(dl_handle, "fovea_kv_compass_abi_version");
            let p_create = lookup(dl_handle, "fovea_kv_compass_create");
            let p_destroy = lookup(dl_handle, "fovea_kv_compass_destroy");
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
                upload_landmarks: std::mem::transmute::<*mut c_void, UploadLandmarksFn>(p_upload),
                upload_hub_bias: std::mem::transmute::<*mut c_void, UploadHubBiasFn>(p_bias),
                eval_host: (!p_eval.is_null())
                    .then(|| std::mem::transmute::<*mut c_void, EvalHostFn>(p_eval)),
                set_ema: (!p_ema.is_null())
                    .then(|| std::mem::transmute::<*mut c_void, SetEmaFn>(p_ema)),
            })
        }
    }
}

/// Owned `fovea_kv_compass_t` session; MUST be dropped before `LoadedBackendLib` (`dlclose`).
pub struct CompassSession {
    syms: CompassSymbols,
    ctx: *mut c_void,
    pub proj_dim: i32,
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
    pub fn try_create(
        dl_handle: *mut c_void,
        hidden_dim: i32,
        proj_dim: i32,
        max_landmarks: i32,
    ) -> Option<Self> {
        let syms = CompassSymbols::probe(dl_handle)?;
        let ctx = unsafe { (syms.create)(hidden_dim, proj_dim, max_landmarks, 8) };
        if ctx.is_null() {
            return None;
        }
        Some(Self {
            syms,
            ctx,
            proj_dim,
            uploaded_slots: 0,
            uploaded_hub_bias_len: 0,
        })
    }

    pub fn abi_version(&self) -> u32 {
        unsafe { (self.syms.abi_version)() }
    }

    /// Uploads active basin centroids (FP16, `256-D`) strictly tagged as `FOVEA_KV_LM_TOPIC`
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
        if count == 0 || centroids_f16.len() != count * proj {
            return Err(-1);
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
        if rc != 0 {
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
        if rc2 != 0 {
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
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Reads back lightweight multi-read state hit packet on CPU host buffers when supported.
    pub fn eval_host(&mut self, hidden_f32: &[f32], pool_mode: i32) -> Option<CompassHit> {
        let eval_fn = self.syms.eval_host?;
        let mut hit = CompassHit::default();
        let rc = unsafe { eval_fn(self.ctx, hidden_f32.as_ptr(), 1, pool_mode, &mut hit) };
        (rc == 0).then_some(hit)
    }
}
