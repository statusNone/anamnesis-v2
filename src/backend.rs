// SPDX-License-Identifier: MIT
//! Model driver operations used by the pointer engine. Each engine owns one backend.
use fovea_kv::{
    ArchInfo, FoveaKv, FoveaKvError, GenConfig, GenResult, ModelInfo, PageMeta, PageMode, PoolStats,
};

/// Both C adapters and the stock driver use the same RAII handle.
pub type LlamaFoveaBackend = FoveaKv;
pub type CBackendAdapter = FoveaKv;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BackendCapabilities {
    pub page_table: bool,
    pub rope_bokeh: bool,
    pub nope_dimmer: bool,
    pub gaze: bool,
    pub wsig_tap: bool,
    pub early_abort: bool,
    pub elastic_loops: bool,
    pub recurrent_isolated: bool,
    pub ckvp_warm: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OpticalFocus {
    Sharp,
    RopeBokeh(u32),
    NopeDimmer(f32),
}

fn unsupported(operation: &str) -> FoveaKvError {
    FoveaKvError {
        status: fovea_kv::Status::InvalidArg,
        message: format!("backend does not support {operation}"),
    }
}

pub trait FoveaBackend {
    fn capabilities(&self) -> BackendCapabilities;
    fn configure_layers(&mut self, gaze: i32, wsig: i32) -> Result<(), FoveaKvError> {
        let info = self.model_info()?;
        if (gaze == -1 || gaze == info.resolved_gaze_layer as i32)
            && (wsig == -1 || wsig == info.resolved_wsig_layer as i32)
        {
            return Ok(());
        }
        Err(unsupported("profile readout layers"))
    }
    fn focus(&mut self, id: &str, focus: OpticalFocus) -> Result<(), FoveaKvError> {
        match focus {
            OpticalFocus::Sharp => self.pool_set_state(id, PageMode::Sharp, 0).map(|_| ()),
            OpticalFocus::RopeBokeh(_) if !self.capabilities().rope_bokeh => {
                Err(unsupported("RoPE BOKEH"))
            }
            OpticalFocus::RopeBokeh(delta) if !(1..=2048).contains(&delta) => Err(FoveaKvError {
                status: fovea_kv::Status::InvalidArg,
                message: "BOKEH delta must be in 1..=2048".into(),
            }),
            OpticalFocus::RopeBokeh(delta) => self
                .pool_set_state(id, PageMode::Bokeh, delta as i32)
                .map(|_| ()),
            OpticalFocus::NopeDimmer(beta) if !beta.is_finite() || beta < 0.0 => {
                Err(FoveaKvError {
                    status: fovea_kv::Status::InvalidArg,
                    message: "beta must be finite and nonnegative".into(),
                })
            }
            OpticalFocus::NopeDimmer(_) if !self.capabilities().nope_dimmer => {
                Err(unsupported("NoPE dimmer"))
            }
            OpticalFocus::NopeDimmer(beta) => self.pool_set_beta(id, beta),
        }
    }
    fn arch_info(&self) -> Result<ArchInfo, FoveaKvError>;
    fn model_info(&self) -> Result<ModelInfo, FoveaKvError>;
    fn set_sinks_text(&mut self, _text: &str) -> Result<u32, FoveaKvError> {
        Err(unsupported("set_sinks_text"))
    }
    fn pool_encode_page(&mut self, page_id: &str, text: &str) -> Result<PageMeta, FoveaKvError>;
    fn pool_get_wsig(&self, _page_id: &str) -> Result<Vec<f32>, FoveaKvError> {
        Err(unsupported("pool_get_wsig"))
    }
    fn pool_get_page_meta(&self, page_id: &str) -> Result<PageMeta, FoveaKvError>;
    fn pool_set_state(
        &mut self,
        page_id: &str,
        mode: PageMode,
        rope_delta: i32,
    ) -> Result<PageMeta, FoveaKvError>;
    fn pool_set_beta(&mut self, id: &str, beta: f32) -> Result<(), FoveaKvError>;
    fn pool_save_ckvp(&self, _page_id: &str, _path: &str) -> Result<(), FoveaKvError> {
        Err(unsupported("pool_save_ckvp"))
    }
    fn pool_load_ckvp(&mut self, _page_id: &str, _path: &str) -> Result<PageMeta, FoveaKvError> {
        Err(unsupported("pool_load_ckvp"))
    }
    fn pool_evict(&mut self, page_id: &str) -> Result<(), FoveaKvError>;
    fn pool_clear(&mut self) -> Result<(), FoveaKvError>;
    fn pool_stats(&self) -> Result<PoolStats, FoveaKvError>;
    fn pool_page_bytes(&self, _id: &str) -> Result<usize, FoveaKvError> {
        Err(unsupported("pool_page_bytes"))
    }
    fn forward_tokens(&mut self, _ids: &[i32], _k: u32) -> Result<(), FoveaKvError> {
        Err(unsupported("forward_tokens"))
    }
    fn stream_begin(&mut self, _prompt: &str) -> Result<u32, FoveaKvError> {
        Err(unsupported("stream_begin"))
    }
    fn stream_append(&mut self, _text: &str) -> Result<(u32, u32), FoveaKvError> {
        Err(unsupported("stream_append"))
    }
    fn stream_generate(&mut self, _cfg: &GenConfig) -> Result<GenResult, FoveaKvError> {
        Err(unsupported("stream_generate"))
    }
    fn stream_reset(&mut self) -> Result<(), FoveaKvError> {
        Err(unsupported("stream_reset"))
    }
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>, FoveaKvError>;
    fn detokenize(&self, _ids: &[i32]) -> Result<String, FoveaKvError> {
        Err(unsupported("detokenize"))
    }
    fn page_gaze(&self, _id: &str, _layer: u32) -> Result<f32, FoveaKvError> {
        Err(unsupported("page_gaze"))
    }
    /// Isolated query signature. Implementations must preserve mounts and any active stream.
    fn query_wsig(&mut self, ids: &[i32]) -> Result<Vec<f32>, FoveaKvError> {
        self.read_wsig(ids, self.model_info()?.resolved_wsig_layer, false, 1)
    }
    fn read_wsig(
        &mut self,
        _ids: &[i32],
        _layer: u32,
        _early_abort: bool,
        _k: u32,
    ) -> Result<Vec<f32>, FoveaKvError> {
        Err(unsupported("read_wsig"))
    }
}

impl FoveaBackend for FoveaKv {
    fn configure_layers(&mut self, gaze: i32, wsig: i32) -> Result<(), FoveaKvError> {
        let info = self.model_info()?;
        if (gaze == -1 || gaze == info.resolved_gaze_layer as i32)
            && (wsig == -1 || wsig == info.resolved_wsig_layer as i32)
        {
            return Ok(());
        }
        self.set_backend_layers(gaze, wsig)
    }
    fn capabilities(&self) -> BackendCapabilities {
        let caps = self.backend_caps();
        BackendCapabilities {
            page_table: caps & fovea_kv::FOVEA_KV_CAP_PAGE_TABLE != 0,
            rope_bokeh: caps & fovea_kv::FOVEA_KV_CAP_ROPE_BOKEH != 0,
            nope_dimmer: caps & fovea_kv::FOVEA_KV_CAP_NOPE_DIMMER != 0,
            gaze: caps & fovea_kv::FOVEA_KV_CAP_GAZE != 0,
            wsig_tap: caps & fovea_kv::FOVEA_KV_CAP_WSIG_TAP != 0,
            early_abort: caps & fovea_kv::FOVEA_KV_CAP_EARLY_ABORT != 0,
            elastic_loops: caps & fovea_kv::FOVEA_KV_CAP_ELASTIC_LOOPS != 0,
            recurrent_isolated: caps & fovea_kv::FOVEA_KV_CAP_RECURRENT_ISOLATED != 0,
            ckvp_warm: caps & fovea_kv::FOVEA_KV_CAP_CKVP_WARM != 0,
        }
    }
    fn arch_info(&self) -> Result<ArchInfo, FoveaKvError> {
        FoveaKv::arch_info(self)
    }
    fn model_info(&self) -> Result<ModelInfo, FoveaKvError> {
        FoveaKv::model_info(self)
    }
    fn set_sinks_text(&mut self, text: &str) -> Result<u32, FoveaKvError> {
        FoveaKv::set_sinks_text(self, text)
    }
    fn pool_encode_page(&mut self, page_id: &str, text: &str) -> Result<PageMeta, FoveaKvError> {
        FoveaKv::pool_encode_page(self, page_id, text)
    }
    fn pool_get_wsig(&self, page_id: &str) -> Result<Vec<f32>, FoveaKvError> {
        FoveaKv::pool_get_wsig(self, page_id)
    }
    fn pool_get_page_meta(&self, page_id: &str) -> Result<PageMeta, FoveaKvError> {
        FoveaKv::pool_get_page_meta(self, page_id)
    }
    fn pool_set_state(
        &mut self,
        page_id: &str,
        mode: PageMode,
        rope_delta: i32,
    ) -> Result<PageMeta, FoveaKvError> {
        FoveaKv::pool_set_state(self, page_id, mode, rope_delta)
    }
    fn pool_set_beta(&mut self, id: &str, beta: f32) -> Result<(), FoveaKvError> {
        FoveaKv::pool_set_beta(self, id, beta).map_err(Into::into)
    }
    fn pool_save_ckvp(&self, page_id: &str, path: &str) -> Result<(), FoveaKvError> {
        FoveaKv::pool_save_ckvp(self, page_id, path)
    }
    fn pool_load_ckvp(&mut self, page_id: &str, path: &str) -> Result<PageMeta, FoveaKvError> {
        FoveaKv::pool_load_ckvp(self, page_id, path)
    }
    fn pool_evict(&mut self, page_id: &str) -> Result<(), FoveaKvError> {
        FoveaKv::pool_evict(self, page_id)
    }
    fn pool_clear(&mut self) -> Result<(), FoveaKvError> {
        FoveaKv::pool_clear(self)
    }
    fn pool_stats(&self) -> Result<PoolStats, FoveaKvError> {
        FoveaKv::pool_stats(self)
    }
    fn pool_page_bytes(&self, id: &str) -> Result<usize, FoveaKvError> {
        FoveaKv::pool_page_bytes(self, id).map_err(Into::into)
    }
    fn forward_tokens(&mut self, ids: &[i32], k: u32) -> Result<(), FoveaKvError> {
        FoveaKv::forward_tokens(self, ids, k).map_err(Into::into)
    }
    fn stream_begin(&mut self, prompt: &str) -> Result<u32, FoveaKvError> {
        FoveaKv::stream_begin(self, prompt)
    }
    fn stream_append(&mut self, text: &str) -> Result<(u32, u32), FoveaKvError> {
        FoveaKv::stream_append(self, text)
    }
    fn stream_generate(&mut self, cfg: &GenConfig) -> Result<GenResult, FoveaKvError> {
        FoveaKv::stream_generate(self, cfg)
    }
    fn stream_reset(&mut self) -> Result<(), FoveaKvError> {
        FoveaKv::stream_reset(self)
    }
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>, FoveaKvError> {
        FoveaKv::tokenize(self, text, add_special)
    }
    fn detokenize(&self, ids: &[i32]) -> Result<String, FoveaKvError> {
        FoveaKv::detokenize(self, ids)
    }
    fn page_gaze(&self, id: &str, layer: u32) -> Result<f32, FoveaKvError> {
        FoveaKv::page_gaze(self, id, layer).map_err(Into::into)
    }
    fn query_wsig(&mut self, ids: &[i32]) -> Result<Vec<f32>, FoveaKvError> {
        FoveaKv::query_wsig(self, ids)
    }
    fn read_wsig(
        &mut self,
        ids: &[i32],
        layer: u32,
        early_abort: bool,
        k: u32,
    ) -> Result<Vec<f32>, FoveaKvError> {
        FoveaKv::read_wsig(self, ids, layer, early_abort, k).map_err(Into::into)
    }
}
