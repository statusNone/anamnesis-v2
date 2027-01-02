use super::{
    backend_lib,
    catalog::{DirectPagingHopPlan, GateReport, Library, Mounts},
    json::JsonValue as J,
    loom::{
        compute_step_logprob, ChoiceLogprobs, CompletionRequest, FocusMode, HoldbackBuffer,
        MemoryGate, RecallMode, StepLogprob,
    },
    scratch,
    tap::Tap,
    Options, Result,
};
use anamnesis_v2::{
    compute_line_span, format_framed_viewport_with_lines, run_direct_paging,
    snap_span_to_utf8_boundaries, ClosenessTier, DirectPagingCandidate, DirectPagingConfig,
    DirectPagingOutcome, LineSpan, PackPointerId, TabCursor, ViewportConfig, ViewportHeaderStyle,
    ViewportTabSet,
};
use fovea_kv::{
    ArchKind, Config, FoveaKv, GenConfig, PageMode, StopReason, FOVEA_KV_CAP_ELASTIC_LOOPS,
    FOVEA_KV_CAP_NOPE_DIMMER,
};

/// Minimal shared position-0 sink conditioned identically in Band-1 and Band-2
/// on sink-sensitive spines so `prefix_len = 0` never turns `[` into a rogue sink.
const NEUTRAL_RAW_SINK: &str = "\n";

/// Calm Band-0 refusal contract appended only in direct-paging mode so models emit the
/// strict `UNKNOWN` sentinel when a mounted excerpt lacks the answer (`#368` / `#369`).
pub(super) const DIRECT_PAGING_REFUSAL_HINT: &str =
    "\nIf the mounted excerpt does not contain the answer, reply strictly UNKNOWN.";

pub(super) fn direct_paging_system(system: &str) -> String {
    if system.contains(DIRECT_PAGING_REFUSAL_HINT.trim()) {
        system.to_owned()
    } else {
        format!("{system}{DIRECT_PAGING_REFUSAL_HINT}")
    }
}

/// Returns Band-0 sink text for raw Loom `/v1/completions` direct paging with a
/// clean trailing newline boundary before Band-1/Band-2 (`A2-L1`).
pub(super) fn raw_direct_paging_sink(sink_sensitive: bool) -> String {
    if sink_sensitive {
        format!("{}\n", direct_paging_system(NEUTRAL_RAW_SINK))
    } else {
        format!("{}\n", DIRECT_PAGING_REFUSAL_HINT.trim_start())
    }
}

fn is_sink_sensitive(
    nope_flag: bool,
    is_nope: bool,
    is_hybrid: bool,
    arch_kind: ArchKind,
    swa_window: u32,
    backend_caps: u64,
) -> bool {
    nope_flag
        || is_nope
        || is_hybrid
        || swa_window > 0
        || !matches!(arch_kind, ArchKind::PureGqa)
        || (backend_caps & FOVEA_KV_CAP_NOPE_DIMMER != 0)
}

fn should_flush_pending(has_pending: bool, stopped_by_seq: bool) -> bool {
    has_pending && !stopped_by_seq
}
use std::{
    collections::BTreeMap,
    path::Path,
    time::{Duration, Instant},
};
#[path = "profile.rs"]
pub(super) mod profile;
pub type Messages = Vec<(String, String)>;
/// Optional per-request sampling and stop overrides for `/v1/chat/completions` (B2).
#[derive(Debug, Clone, Copy, Default)]
pub struct TurnParams<'a> {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop: &'a [String],
}
/// Keeps `kv` before `_lib` on both stock and plugin paths so drop order is
/// structurally unbreakable across `Engine::open` (including early `?` returns).
enum BackendSlot {
    Stock(FoveaKv),
    Plugin(backend_lib::LoadedBackend),
}

impl BackendSlot {
    fn kv(&self) -> &FoveaKv {
        match self {
            Self::Stock(kv) => kv,
            Self::Plugin(b) => &b.kv,
        }
    }
    fn kv_mut(&mut self) -> &mut FoveaKv {
        match self {
            Self::Stock(kv) => kv,
            Self::Plugin(b) => &mut b.kv,
        }
    }
    fn plugin_path(&self) -> Option<&Path> {
        match self {
            Self::Stock(_) => None,
            Self::Plugin(b) => Some(&b.path),
        }
    }
    fn raw_lib_handle(&self) -> Option<*mut std::ffi::c_void> {
        match self {
            Self::Stock(_) => None,
            Self::Plugin(b) => Some(b.raw_lib_handle()),
        }
    }
    /// Deconstruct immediately inside `Engine::open`'s final `Ok(Self { ... })`
    /// literal with no fallible operations in between.
    fn into_parts(self) -> (FoveaKv, Option<backend_lib::LoadedBackendLib>) {
        match self {
            Self::Stock(kv) => (kv, None),
            Self::Plugin(b) => {
                let (kv, lib, _) = b.into_parts();
                (kv, Some(lib))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DirectPagingHopSummary {
    pub hop: usize,
    pub total_hops: usize,
    pub session_id: String,
    pub page: String,
    pub z_score: f32,
    pub tier: &'static str,
    pub header: String,
    pub is_swap: bool,
    pub refused: bool,
    pub op_us: f64,
    pub tokens_saved: u32,
    pub line_span: Option<LineSpan>,
}

#[derive(Debug, Clone)]
pub struct DirectPagingSummary {
    pub enabled: bool,
    pub abstained: bool,
    pub answered: bool,
    pub max_hops: usize,
    pub header_style: &'static str,
    pub min_z: f32,
    pub winning_hop: Option<usize>,
    pub hops: Vec<DirectPagingHopSummary>,
}

impl DirectPagingSummary {
    pub fn to_json(&self) -> J {
        let hops = self
            .hops
            .iter()
            .map(|h| {
                J::obj(vec![
                    ("hop".into(), J::uint(h.hop as u64)),
                    ("total_hops".into(), J::uint(h.total_hops as u64)),
                    ("session_id".into(), J::str(&h.session_id)),
                    ("page".into(), J::str(&h.page)),
                    ("z_score".into(), J::num(f64::from(h.z_score))),
                    ("tier".into(), J::str(h.tier)),
                    ("header".into(), J::str(&h.header)),
                    ("is_swap".into(), J::Bool(h.is_swap)),
                    ("refused".into(), J::Bool(h.refused)),
                    ("op_us".into(), J::num(h.op_us)),
                    ("tokens_saved".into(), J::uint(u64::from(h.tokens_saved))),
                    (
                        "line_label".into(),
                        h.line_span
                            .map(|s| J::str(s.format_label()))
                            .unwrap_or(J::Null),
                    ),
                ])
            })
            .collect();
        J::obj(vec![
            ("enabled".into(), J::Bool(self.enabled)),
            ("abstained".into(), J::Bool(self.abstained)),
            ("answered".into(), J::Bool(self.answered)),
            ("max_hops".into(), J::uint(self.max_hops as u64)),
            ("header_style".into(), J::str(self.header_style)),
            ("min_z".into(), J::num(f64::from(self.min_z))),
            (
                "winning_hop".into(),
                self.winning_hop
                    .map(|idx| J::uint(idx as u64))
                    .unwrap_or(J::Null),
            ),
            ("hops_used".into(), J::uint(self.hops.len() as u64)),
            ("hops".into(), J::arr(hops)),
        ])
    }
}

pub struct Engine {
    pub turns: u64,
    pub saved: u64,
    pub last_pages: Vec<String>,
    pub last_paging: Option<DirectPagingSummary>,
    pub tabs: ViewportTabSet,
    pub(super) tab_pointers: BTreeMap<String, PackPointerId>,
    pub sources: Vec<(std::path::PathBuf, bool)>,
    /// Runtime bank mounts added via `ctl ingest --bank` so `ctl model` replays them (M13).
    pub runtime_bank_mounts: Vec<(std::path::PathBuf, String)>,
    pub kv: FoveaKv,
    // Field order invariant: `kv` and `compass` MUST precede `_backend_lib` so
    // `FoveaKv::drop` and `CompassSession::drop` always run before `LoadedBackendLib::drop` (`dlclose`).
    pub compass: Option<super::compass::CompassSession>,
    _backend_lib: Option<backend_lib::LoadedBackendLib>,
    pub jepa_v5: Option<std::sync::Arc<anamnesis_v2::JepaV5Projector>>,
    pub rosetta_passport: Option<std::sync::Arc<anamnesis_v2::RosettaPassport>>,
    pub telemetry: Option<anamnesis_v2::StateTelemetryLog>,
    pub lib: Library,
    pub opts: Options,
    pub tap: Option<Tap>,
    assistant_prefix: &'static str,
    last_sink_text: Option<String>,
    delta: i32,
    nope: bool,
}
pub struct Answer {
    pub text: String,
    pub mount: Mounts,
    pub paging: Option<DirectPagingSummary>,
    pub prompt: u64,
    pub tokens: u64,
    pub speed: f64,
    pub finish: &'static str,
}

pub struct RawChoice {
    pub index: usize,
    pub text: String,
    pub finish: &'static str,
    pub logprobs: Option<ChoiceLogprobs>,
}

pub struct RawCompletion {
    pub choices: Vec<RawChoice>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub mount: Mounts,
    pub paging: Option<DirectPagingSummary>,
    pub report: GateReport,
}

type RawHopMeta = (u32, u64, RawChoice, Vec<(String, Vec<StepLogprob>)>, String);

fn adjust_tab_span_for_len(
    cursor: &TabCursor,
    bytes: &[u8],
    did_refresh: bool,
) -> (usize, usize, usize, Option<LineSpan>) {
    let total = bytes.len();
    let max_window = ViewportConfig::default()
        .target_bytes
        .max(cursor.window_bytes)
        .max(1);
    let (raw_start, raw_end, mut win) = if did_refresh && total != cursor.doc_len {
        let covered_full = cursor.byte_start == 0 && cursor.byte_end >= cursor.doc_len;
        let at_eof = cursor.byte_end >= cursor.doc_len;
        if total == 0 {
            (0, 0, cursor.window_bytes.max(1))
        } else if total > cursor.doc_len && covered_full {
            let end = total.min(ViewportConfig::default().target_bytes.max(1));
            (0, end, end.max(1))
        } else if total > cursor.doc_len && at_eof {
            let start = cursor.byte_start.min(total.saturating_sub(1));
            let end = total.min(start.saturating_add(max_window));
            (start, end, cursor.window_bytes.max(end.saturating_sub(start)).max(1))
        } else if total < cursor.doc_len {
            let end = cursor.byte_end.min(total);
            let start = if cursor.byte_start >= end {
                end.saturating_sub(cursor.window_bytes.max(1))
            } else {
                cursor.byte_start
            };
            (start, end, cursor.window_bytes.max(1))
        } else {
            (cursor.byte_start, cursor.byte_end, cursor.window_bytes.max(1))
        }
    } else {
        (cursor.byte_start, cursor.byte_end, cursor.window_bytes.max(1))
    };
    let (mut s, mut e) = snap_span_to_utf8_boundaries(bytes, raw_start, raw_end);
    if (s >= e || e > total) && total > 0 {
        let clamped_end = total.min(max_window);
        (s, e) = snap_span_to_utf8_boundaries(bytes, 0, clamped_end);
        if s >= e {
            s = 0;
            e = total;
        }
    }
    if did_refresh && total > cursor.doc_len && cursor.byte_start == 0 && cursor.byte_end >= cursor.doc_len {
        win = e.saturating_sub(s).max(1);
    }
    let line_span = compute_line_span(bytes, s, e);
    (s, e, win, line_span)
}

impl Engine {
    pub fn backend_lib_display(&self) -> Option<&str> {
        self._backend_lib
            .as_ref()
            .and_then(|l| l.path.to_str())
            .or(self.opts.backend_lib.as_deref())
    }

    pub fn refresh_compass_landmarks(&mut self) {
        let Some(rt) = self.lib.bank_runtimes.values().next() else {
            return;
        };
        if rt.active_centroids.is_empty() {
            return;
        }
        let max_lm = rt.active_centroids.len().clamp(16, 65536) as i32;
        if self.compass.as_ref().is_none_or(|c| c.max_landmarks < max_lm) {
            let proj_dim = anamnesis_v2::BANK_V2_WPK_DIM as i32;
            let mut next = match self._backend_lib.as_ref() {
                Some(bl) => {
                    super::compass::CompassSession::try_create(bl.raw_handle(), proj_dim, proj_dim, max_lm)
                }
                None => super::compass::CompassSession::try_create_native(proj_dim, proj_dim, max_lm),
            };
            if let Some(comp) = next.as_mut() {
                let _ = comp.load_identity_wpk_f16();
            }
            self.compass = next;
        }
        let Some(comp) = self.compass.as_mut() else {
            return;
        };
        if !comp.wpk_loaded {
            let _ = comp.load_identity_wpk_f16();
        }
        let mut flat_f16 =
            Vec::with_capacity(rt.active_centroids.len() * anamnesis_v2::BANK_V2_WPK_DIM);
        let mut ids = Vec::with_capacity(rt.active_centroids.len());
        for (i, c) in rt.active_centroids.iter().enumerate() {
            flat_f16.extend(c.iter().map(|&v| anamnesis_v2::f32_to_f16(v)));
            ids.push(i as u32);
        }
        let _ = comp.upload_topic_basins(&flat_f16, &ids, &rt.hub_bias, 1.0);
    }

    pub(super) fn record_state_telemetry(&mut self, mount: &Mounts) {
        let telem_snapshot = self.lib.last_read_telemetry.clone();
        // Run live Compass v2.4 eval_host when attached and loaded so EMA/topic readouts are real.
        let compass_hit = match (self.compass.as_mut(), telem_snapshot.as_ref()) {
            (Some(comp), Some(t)) if comp.wpk_loaded && comp.uploaded_slots > 0 => {
                comp.eval_host(&t.query_wpk256, 0)
            }
            _ => None,
        };
        let Some(log) = self.telemetry.as_ref() else {
            return;
        };
        let mounted = !mount.skipped && !mount.pages.is_empty();
        let (
            bank_label,
            basin_id,
            wpk_norm,
            csls_score,
            z_score,
            mut ema_cos,
            identifier_coverage,
            void_score,
        ) = if let Some(t) = telem_snapshot {
            let bank = if t.bank.is_empty() {
                mount
                    .pages
                    .first()
                    .and_then(|p| p.split(':').next())
                    .unwrap_or("none")
                    .to_owned()
            } else {
                t.bank
            };
            (
                bank,
                t.basin_id,
                t.wpk_norm,
                t.csls_score,
                t.z_score,
                t.ema_cos,
                t.identifier_coverage,
                t.void_score.or(Some(mount.void)),
            )
        } else {
            let bank = mount
                .pages
                .first()
                .and_then(|p| p.split(':').next())
                .unwrap_or("none")
                .to_owned();
            (bank, None, 0.0, 0.0, -mount.void, 0.0, None, Some(mount.void))
        };
        let mut resolved_basin = basin_id;
        if let Some(hit) = compass_hit {
            if hit.topic_score.is_finite() && hit.topic_score > -1e8 {
                ema_cos = hit.topic_score;
            }
            if resolved_basin.is_none() && hit.topic_id != u32::MAX {
                resolved_basin = self
                    .lib
                    .bank_runtimes
                    .values()
                    .find_map(|r| {
                        r.basins
                            .iter()
                            .filter(|b| b.status == anamnesis_v2::BasinStatus::Active)
                            .nth(hit.topic_id as usize)
                            .map(|b| b.basin_id.clone())
                    });
            }
        }
        let rec = anamnesis_v2::StateReadRecord {
            ts_ms: anamnesis_v2::StateReadRecord::now_ms(),
            bank: bank_label,
            basin_id: resolved_basin,
            wpk_norm,
            csls_score,
            z_score,
            ema_cos,
            gaze_score: 0.0,
            energy_dustbin: 0.0,
            mounted,
            outcome: if mount.skipped {
                "skipped".into()
            } else if mounted {
                "mounted".into()
            } else {
                "unmounted".into()
            },
        };
        let _ = log.append_truthful(&rec, identifier_coverage, void_score);
    }
    pub fn open(opts: Options) -> Result<Self> {
        let using_backend_lib = opts.backend_lib.is_some();
        if !using_backend_lib {
            if opts.backend_symbol.is_some() {
                return Err(
                    "--backend-symbol requires --backend-lib or backend_lib in config.toml".into(),
                );
            }
            if opts.loops.is_some() {
                return Err(
                    "--loops / backend_loops requires a backend advertising FOVEA_KV_CAP_ELASTIC_LOOPS; stock llama.cpp lacks it"
                        .into(),
                );
            }
        } else if opts.temp > 1e-6 {
            return Err(
                "callback backends currently support greedy sampling only (pass --temp 0)".into(),
            );
        }
        if let Some(k) = opts.loops {
            backend_lib::validate_loops(k)?;
        }
        let template = if using_backend_lib {
            super::tap::metadata_string(&opts.model, "tokenizer.chat_template")
                .ok()
                .flatten()
        } else {
            super::tap::metadata_string(&opts.model, "tokenizer.chat_template")?
        };
        let assistant_prefix =
            assistant_prefix_from_template(template.as_deref().unwrap_or_default());
        let mut cfg = Config::new(&opts.model);
        cfg.ngl = if option_env!("ANAMNESIS_BACKEND") == Some("cuda")
            && !matches!(
                std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
                Ok("" | "NoDevFiles" | "-1")
            ) {
            -1
        } else {
            0
        };
        cfg.n_ctx = opts.ctx;
        cfg.band2_ring_cap = opts.ctx;
        cfg.band0_sink_cap = opts.ctx;
        cfg.threads = opts.threads;
        cfg.band1_max_slots = if opts.loom { 16 } else { 3 };
        let explicit_profile = std::env::var_os("FOVEA_KV_PROFILE").is_some_and(|s| !s.is_empty());
        let n_layer_hint = if !using_backend_lib && !explicit_profile {
            super::tap::metadata_string(&opts.model, "general.architecture")
                .ok()
                .flatten()
                .and_then(|arch| {
                    let key = format!("{arch}.block_count");
                    super::tap::metadata_u32(&opts.model, &key).ok().flatten()
                })
        } else {
            None
        };
        let delta = if using_backend_lib {
            0
        } else {
            profile::apply_with_options(
                &mut cfg,
                &opts.profiles_dir,
                opts.wsig_layer.is_some() || opts.wsig_layer_pinned,
                n_layer_hint,
            )?
        };
        cfg.wsig_layer = profile::resolve_wsig_layer(
            cfg.wsig_layer,
            opts.wsig_layer,
            opts.wsig_layer_pinned,
            using_backend_lib,
            explicit_profile,
            n_layer_hint,
        )?;
        let mut slot = if let Some(lib_path) = opts.backend_lib.as_deref() {
            let sym = opts
                .backend_symbol
                .as_deref()
                .unwrap_or(backend_lib::DEFAULT_BACKEND_SYMBOL);
            BackendSlot::Plugin(backend_lib::open_backend(lib_path, sym, &cfg)?)
        } else {
            BackendSlot::Stock(FoveaKv::open(&cfg)?)
        };
        if using_backend_lib && (cfg.gaze_layer >= 0 || cfg.wsig_layer >= 0) {
            slot.kv_mut()
                .set_backend_layers(cfg.gaze_layer, cfg.wsig_layer)?;
        }
        let backend_name = slot.kv().backend_name();
        let backend_caps = slot.kv().backend_caps();
        if let Some(k) = opts.loops {
            if backend_caps & FOVEA_KV_CAP_ELASTIC_LOOPS == 0 {
                return Err(format!(
                    "--loops {k} requires FOVEA_KV_CAP_ELASTIC_LOOPS; backend {backend_name:?} does not advertise it"
                )
                .into());
            }
            slot.kv_mut().set_backend_loops(k)?;
        }
        let nope = opts.nope || slot.kv().arch_info()?.is_nope;
        if nope && backend_caps & FOVEA_KV_CAP_NOPE_DIMMER == 0 {
            return Err(format!(
                "NoPE -beta dimming requires a dimmer-capable backend such as dory2; backend {backend_name:?} lacks FOVEA_KV_CAP_NOPE_DIMMER"
            )
            .into());
        }
        let fds = anamnesis_v2::count_open_nvidia_fds();
        if cfg.ngl == 0 && (fds != 0 || slot.kv().model_info()?.open_nvidia_fds != 0) {
            return Err("CPU mode found open NVIDIA descriptors".into());
        }
        if let Some(lib_path) = slot.plugin_path() {
            eprintln!(
                "[model] {} backend={} backend_lib={} wsig=L{} open_nvidia_fds={fds}",
                super::ui::safe(&opts.model),
                super::ui::safe(&backend_name),
                super::ui::path(lib_path),
                slot.kv().model_info()?.resolved_wsig_layer
            );
        } else {
            eprintln!(
                "[model] {} wsig=L{} open_nvidia_fds={fds}",
                super::ui::safe(&opts.model),
                slot.kv().model_info()?.resolved_wsig_layer
            );
        }
        let initial_sink = sink(&opts.system, opts.python);
        slot.kv_mut().set_sinks_text(&initial_sink)?;
        let mut lib = Library {
            hybrid_lexical: opts.hybrid_lexical,
            bank_strict: opts.bank_strict,
            ..Default::default()
        };
        for dir in &opts.index {
            lib.index(slot.kv_mut(), Path::new(dir))?;
        }
        for pack in &opts.packs {
            lib.pack(Path::new(pack))?;
        }
        lib.bank_selectors(&opts.banks, opts.bank_file.as_deref())?;
        // If no explicit --bank-file / [bank].file was set, derive active bank_file from
        // the first `--bank <file.bank[#node]>` selector so live `ctl ingest` unifies cleanly.
        let mut opts = opts;
        if opts.bank_file.is_none() {
            for sel in &opts.banks {
                let s = sel.trim();
                if s.ends_with(".bank") || s.contains(".bank#") {
                    let f = match s.split_once(".bank#") {
                        Some((prefix, _)) => format!("{prefix}.bank"),
                        None => s.to_owned(),
                    };
                    if let Ok(expanded) = super::config::expand(&f) {
                        opts.bank_file = Some(expanded);
                        break;
                    }
                }
            }
        }
        let tap = opts
            .tap
            .as_ref()
            .map(|p| {
                let fallback = using_backend_lib.then_some(backend_name.as_str());
                Tap::new(p, &opts.model, slot.kv().model_info()?, fallback)
            })
            .transpose()?;
        // Rosetta / JEPA v5 is opt-in by default for single-model runtime (`--rosetta` or
        // `[retrieval].rosetta = true`). When opted out (default), stay cleanly on native
        // multi-window `SubAnchor + CSLS` (`rosetta=off, jepa=off`). When opted in, strictly
        // enforce the fail-closed held-out verification gate (matching fingerprint, layer,
        // `src_dim`, and `verified == true`) unless overridden via `--force-rosetta`/`--force-jepa`.
        // Keep `slot` intact across every fallible step so `kv` always drops before `dlclose`.
        let models_cache = anamnesis_v2::default_models_dir().ok();
        let model_info_opt = slot.kv().model_info().ok();
        let active_wsig_layer = model_info_opt.as_ref().map(|m| m.resolved_wsig_layer);
        let active_n_embd = model_info_opt.as_ref().map(|m| m.n_embd as usize).filter(|&d| d > 0);
        let rosetta_requested = opts.rosetta || opts.force_rosetta;
        let mut rosetta_disable_reason: Option<String> = None;
        let rosetta_passport = if opts.no_rosetta {
            rosetta_disable_reason = Some("--no-rosetta".into());
            None
        } else if !rosetta_requested {
            // Single-model default: never auto-enable Rosetta without explicit opt-in.
            // Log a crisp 1-line notice if a verified cached passport is available.
            if let Some((_p, cached)) = models_cache.as_deref().and_then(|dir| {
                let hash = anamnesis_v2::model_fingerprint_hex(Path::new(&opts.model)).ok()?;
                anamnesis_v2::discover_passport_any(dir, &hash).ok().flatten()
            }) {
                let layer_ok = active_wsig_layer
                    .is_none_or(|active| passport_matches_layer(cached.source_spine(), active));
                let dim_ok = !matches!(cached, anamnesis_v2::RosettaPassport::V2(_))
                    || active_n_embd.is_none_or(|d| cached.src_dim() == d);
                if cached.is_verified() && layer_ok && dim_ok {
                    eprintln!(
                        "[rosetta] off by default (native multi-window SubAnchor + CSLS); verified cached passport available via --rosetta"
                    );
                }
            }
            None
        } else {
            let loaded = models_cache.as_deref().and_then(|dir| {
                let hash = anamnesis_v2::model_fingerprint_hex(Path::new(&opts.model)).ok()?;
                match anamnesis_v2::discover_passport_any(dir, &hash) {
                    Ok(opt) => opt,
                    Err(e) => {
                        rosetta_disable_reason = Some(format!("corrupt passport ({e})"));
                        None
                    }
                }
            });
            match loaded {
                None => {
                    if rosetta_disable_reason.is_none() {
                        rosetta_disable_reason =
                            Some("no cached passport (run `anamnesis setup --rosetta`)".into());
                    }
                    None
                }
                Some((path, passport)) => {
                    if let Some(active) = active_wsig_layer {
                        if !passport_matches_layer(passport.source_spine(), active) {
                            eprintln!(
                                "[rosetta] warning: skipping passport {} (spine {} disagrees with active L{active}); re-run `anamnesis setup --rosetta`",
                                super::ui::path(&path),
                                super::ui::safe(passport.source_spine())
                            );
                            rosetta_disable_reason = Some(format!(
                                "spine {} disagrees with active L{active}",
                                passport.source_spine()
                            ));
                            None
                        } else if matches!(passport, anamnesis_v2::RosettaPassport::V2(_))
                            && active_n_embd.is_some_and(|d| passport.src_dim() != d)
                        {
                            let d = active_n_embd.unwrap_or(0);
                            eprintln!(
                                "[rosetta] warning: skipping passport {} (src_dim={} disagrees with model n_embd={d}); re-run `anamnesis setup --rosetta`",
                                super::ui::path(&path),
                                passport.src_dim()
                            );
                            rosetta_disable_reason = Some(format!(
                                "src_dim={} disagrees with model n_embd={d}",
                                passport.src_dim()
                            ));
                            None
                        } else if !passport.is_verified() && !opts.force_rosetta {
                            let detail = match passport.receipt() {
                                Some(r) => format!(
                                    "failed held-out gate (top1={:.3}, margin={:.3}, rank={}, span={:.3})",
                                    r.val_top1, r.val_margin, r.effective_rank, r.val_span_energy
                                ),
                                None => format!(
                                    "legacy {} lacks held-out verification receipt",
                                    passport.format_label()
                                ),
                            };
                            rosetta_disable_reason = Some(detail);
                            None
                        } else {
                            if !passport.is_verified() && opts.force_rosetta {
                                eprintln!(
                                    "[rosetta] notice: --force-rosetta enabled unverified {} passport {}",
                                    passport.format_label(),
                                    super::ui::path(&path)
                                );
                            }
                            Some(std::sync::Arc::new(passport))
                        }
                    } else if !passport.is_verified() && !opts.force_rosetta {
                        rosetta_disable_reason = Some(format!(
                            "{} passport is unverified",
                            passport.format_label()
                        ));
                        None
                    } else {
                        Some(std::sync::Arc::new(passport))
                    }
                }
            }
        };
        let jepa_v5 = if opts.no_jepa {
            None
        } else if rosetta_passport.is_some() || opts.force_jepa {
            if rosetta_passport.is_none() && opts.force_jepa {
                eprintln!(
                    "[rosetta] notice: --force-jepa enabled unaligned JEPA v5 without a verified Rosetta passport"
                );
            }
            let (_path, model) =
                anamnesis_v2::discover_jepa_v5_or_bundled(models_cache.as_deref(), true)?;
            Some(std::sync::Arc::new(model))
        } else if rosetta_requested {
            let reason = rosetta_disable_reason
                .as_deref()
                .unwrap_or("unverified passport");
            eprintln!(
                "[rosetta] auto-disabled ({reason}); disabling unaligned JEPA v5 -> native multi-window SubAnchor + CSLS"
            );
            None
        } else {
            None
        };
        lib.jepa_v5 = jepa_v5.clone();
        lib.rosetta_passport = rosetta_passport.clone();
        // Attach Fovea Compass v2.4 on both `--backend-lib` plugins and native `libfovea_kv.so`,
        // immediately loading identity 256x256 FP16 W_PK so real `libfovea_kv.so` accepts `eval_host`.
        let max_lm = lib
            .bank_runtimes
            .values()
            .map(|r| r.active_centroids.len())
            .max()
            .unwrap_or(0)
            .clamp(16, 65536) as i32;
        let proj_dim = anamnesis_v2::BANK_V2_WPK_DIM as i32;
        let mut compass = match slot.raw_lib_handle() {
            Some(handle) => {
                super::compass::CompassSession::try_create(handle, proj_dim, proj_dim, max_lm)
            }
            None => super::compass::CompassSession::try_create_native(proj_dim, proj_dim, max_lm),
        };
        if let Some(comp) = compass.as_mut() {
            if let Err(rc) = comp.load_identity_wpk_f16() {
                eprintln!("[compass] load_wpk_f16 failed (rc={rc}); disabling Compass");
                compass = None;
            }
        }
        if let (Some(comp), Some(rt)) = (compass.as_mut(), lib.bank_runtimes.values().next()) {
            if !rt.active_centroids.is_empty() {
                let mut flat_f16 = Vec::with_capacity(
                    rt.active_centroids.len() * anamnesis_v2::BANK_V2_WPK_DIM,
                );
                let mut ids = Vec::with_capacity(rt.active_centroids.len());
                for (i, c) in rt.active_centroids.iter().enumerate() {
                    flat_f16.extend(c.iter().map(|&v| anamnesis_v2::f32_to_f16(v)));
                    ids.push(i as u32);
                }
                let _ = comp.upload_topic_basins(&flat_f16, &ids, &rt.hub_bias, 1.0);
            }
        }
        let telemetry = if opts.log_states {
            opts.telemetry_path
                .clone()
                .or_else(|| anamnesis_v2::default_state_telemetry_path().ok())
                .map(anamnesis_v2::StateTelemetryLog::new)
        } else {
            None
        };
        // Deconstruct `slot` strictly as the final step before `Ok(Self { ... })`
        // with zero fallible operations in between.
        let (kv, _backend_lib) = slot.into_parts();
        Ok(Self {
            turns: 0,
            saved: 0,
            last_pages: Vec::new(),
            last_paging: None,
            tabs: ViewportTabSet::default(),
            tab_pointers: BTreeMap::new(),
            sources: Vec::new(),
            runtime_bank_mounts: Vec::new(),
            assistant_prefix,
            last_sink_text: Some(initial_sink),
            kv,
            compass,
            _backend_lib,
            jepa_v5,
            rosetta_passport,
            telemetry,
            lib,
            opts,
            tap,
            delta,
            nope,
        })
    }
    pub fn clear_pool(&mut self) -> Result<()> {
        self.lib.mounted_pages.clear();
        self.kv.pool_clear()?;
        Ok(())
    }
    pub fn turn(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Answer> {
        self.turn_with_params(messages, tools, budget, TurnParams::default(), emit)
    }
    pub fn turn_with_params(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        params: TurnParams<'_>,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Answer> {
        // M18: Clear stale telemetry snapshot before every request.
        self.lib.last_read_telemetry = None;
        let answer = self.generate(messages, tools, budget, None, params, emit);
        let reset = self.kv.stream_reset();
        let (answer, _) = match answer {
            Ok(v) => v,
            Err(err) => {
                self.last_pages.clear();
                self.last_paging = None;
                return Err(err);
            }
        };
        reset?;
        self.turns += 1;
        self.saved += u64::from(answer.mount.saved);
        self.last_pages = answer.mount.pages.clone();
        self.last_paging = answer.paging.clone();
        self.record_state_telemetry(&answer.mount);
        Ok(answer)
    }
    pub fn turn_gated_with_params(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        gate: &MemoryGate,
        params: TurnParams<'_>,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<(Answer, GateReport)> {
        // M18: Clear stale telemetry snapshot before every request.
        self.lib.last_read_telemetry = None;
        let res = self.generate(messages, tools, budget, Some(gate), params, emit);
        let reset = self.kv.stream_reset();
        let clear = self.clear_pool();
        let (answer, report) = match res {
            Ok(v) => v,
            Err(err) => {
                self.last_pages.clear();
                self.last_paging = None;
                return Err(err);
            }
        };
        reset?;
        clear?;
        let report = report.ok_or("missing gate report for gated turn")?;
        self.turns += 1;
        self.saved += u64::from(answer.mount.saved);
        self.last_pages = answer.mount.pages.clone();
        self.last_paging = answer.paging.clone();
        self.record_state_telemetry(&answer.mount);
        Ok((answer, report))
    }
    pub fn complete_raw(
        &mut self,
        req: &CompletionRequest,
        gate: &MemoryGate,
        mut emit: impl FnMut(usize, &str, &[StepLogprob], Option<&'static str>) -> Result<()>,
    ) -> Result<RawCompletion> {
        // M18: Clear stale telemetry snapshot before every request.
        self.lib.last_read_telemetry = None;
        let res = self.complete_raw_inner(req, gate, &mut emit);
        let reset = self.kv.stream_reset();
        let clear = self.clear_pool();
        let out = match res {
            Ok(v) => v,
            Err(err) => {
                self.last_pages.clear();
                self.last_paging = None;
                return Err(err);
            }
        };
        reset?;
        clear?;
        self.turns += 1;
        self.saved += u64::from(out.mount.saved);
        self.last_pages = out.mount.pages.clone();
        self.last_paging = out.paging.clone();
        self.record_state_telemetry(&out.mount);
        Ok(out)
    }
    fn complete_raw_inner(
        &mut self,
        req: &CompletionRequest,
        gate: &MemoryGate,
        emit: &mut impl FnMut(usize, &str, &[StepLogprob], Option<&'static str>) -> Result<()>,
    ) -> Result<RawCompletion> {
        self.kv.stream_reset()?;
        self.clear_pool()?;
        let arch = self.kv.arch_info()?;
        let swa_window = self.kv.swa_info().unwrap_or(0);
        let sink_sensitive = is_sink_sensitive(
            self.nope,
            arch.is_nope,
            arch.is_hybrid,
            arch.kind(),
            swa_window,
            self.kv.backend_caps(),
        );
        if self.opts.direct_paging && req.n == 1 && req.max_tokens > 0 {
            if let Some(plan) = self.lib.plan_direct_paging(
                &mut self.kv,
                &req.prompt,
                &self.opts.direct_paging_cfg,
                Some(gate),
            )? {
                return self.complete_raw_direct_paged(req, plan, sink_sensitive, emit);
            }
        }
        let may_mount = gate.recall != RecallMode::Off
            && (gate.recall == RecallMode::Auto
                || gate.mounts.iter().any(|m| m.focus != FocusMode::Off));
        // Keep raw completions 100% unwrapped when no Band-1 pages will be mounted
        // or on pure-GQA RoPE spines. On sink-sensitive spines (NoPE/dimmer/hybrid/SWA),
        // share a minimal neutral sink between Band-1 encoding and Band-2 so
        // prefix_len=0 never promotes `[` to a colliding position-0 attention sink.
        let mut sink_len = if sink_sensitive && may_mount {
            let txt = NEUTRAL_RAW_SINK.to_owned();
            self.last_sink_text = Some(txt.clone());
            self.kv.set_sinks_text(&txt)?
        } else {
            self.last_sink_text = Some(String::new());
            self.kv.set_sinks_text("")?
        };
        let gated = self
            .lib
            .mount_gated(&mut self.kv, &req.prompt, self.delta, self.nope, gate)?;
        if sink_len > 0 && gated.mount.skipped {
            self.last_sink_text = Some(String::new());
            sink_len = self.kv.set_sinks_text("")?;
        }
        let prompt_tokens =
            u64::from(sink_len) + self.kv.tokenize(&req.prompt, false)?.len() as u64;
        let mut choices = Vec::with_capacity(req.n);
        let mut total_gen_tokens = 0u64;
        for choice_idx in 0..req.n {
            let (choice, tokens, _) = self.decode_raw_choice(req, choice_idx, emit)?;
            total_gen_tokens += tokens;
            choices.push(choice);
        }
        Ok(RawCompletion {
            choices,
            prompt_tokens,
            completion_tokens: total_gen_tokens,
            mount: gated.mount,
            paging: None,
            report: gated.report,
        })
    }
    fn decode_raw_choice(
        &mut self,
        req: &CompletionRequest,
        choice_idx: usize,
        emit: &mut impl FnMut(usize, &str, &[StepLogprob], Option<&'static str>) -> Result<()>,
    ) -> Result<(RawChoice, u64, String)> {
        let base_offset = if req.echo { req.prompt.len() } else { 0 };
        let mut text = if req.echo {
            req.prompt.clone()
        } else {
            String::new()
        };
        if req.echo && req.stream {
            emit(choice_idx, &req.prompt, &[], None)?;
        }
        let mut choice_lp = req.logprobs.map(|top_k| ChoiceLogprobs {
            steps: Vec::new(),
            top_k,
        });
        let mut tokens = 0u64;
        let mut finish: &'static str = "length";
        let mut generated = String::new();
        if req.max_tokens > 0 {
            // Reuse the exact same resolved Band-1 mount state across all sibling continuations.
            self.kv.stream_begin(&req.prompt)?;
            let mut pending = Vec::new();
            let mut pending_lps: Vec<StepLogprob> = Vec::new();
            let mut holdback = HoldbackBuffer::default();
            let seed_base = 1337u64.wrapping_add((choice_idx as u64).wrapping_mul(1_000_003));
            let mut stopped_by_seq = false;
            while tokens < u64::from(req.max_tokens) {
                if super::http::is_stopping() {
                    return Err("server stopping".into());
                }
                let logits = if req.logprobs.is_some() || self.tap.is_some() {
                    self.kv.get_logits()?
                } else {
                    Vec::new()
                };
                let cfg = GenConfig {
                    max_tokens: 1,
                    temperature: req.temperature,
                    top_p: req.top_p,
                    seed: seed_base.wrapping_add(tokens),
                    capture_gaze: false,
                    capture_wsig: self.tap.is_some(),
                    capture_eplh: false,
                    ..Default::default()
                };
                let g = self.kv.stream_generate(&cfg)?;
                for &id in &g.token_ids {
                    let step_lp = if let Some(top_k) = req.logprobs {
                        let lp = compute_step_logprob(
                            &logits,
                            id,
                            top_k,
                            base_offset + generated.len() + holdback.held.len(),
                            |tid| Ok(self.kv.detokenize(&[tid])?),
                        )?;
                        Some(lp)
                    } else {
                        None
                    };
                    tokens += 1;
                    if let Some(tap) = &mut self.tap {
                        tap.token(id, &g, &logits, req.temperature)?;
                    }
                    pending.push(id);
                    if let Some(lp) = step_lp {
                        pending_lps.push(lp);
                    }
                    let s = self.kv.detokenize(&pending)?;
                    if !s.ends_with('\u{fffd}') {
                        pending.clear();
                        let steps = std::mem::take(&mut pending_lps);
                        holdback.push(&s, steps);
                        let (emitted, committed_steps, matched_stop) =
                            holdback.take_safe(&req.stop);
                        if !emitted.is_empty() || !committed_steps.is_empty() {
                            generated.push_str(&emitted);
                            text.push_str(&emitted);
                            if req.stream {
                                emit(choice_idx, &emitted, &committed_steps, None)?;
                            }
                            if let Some(clp) = &mut choice_lp {
                                clp.steps.extend(committed_steps);
                            }
                        }
                        if matched_stop {
                            finish = "stop";
                            stopped_by_seq = true;
                            break;
                        }
                    }
                }
                if stopped_by_seq {
                    break;
                }
                if g.stop_reason != StopReason::MaxTokens || g.token_ids.is_empty() {
                    if g.stop_reason == StopReason::Eog {
                        finish = "stop";
                    } else if g.stop_reason == StopReason::StopSeq {
                        finish = "stop";
                        stopped_by_seq = true;
                    }
                    break;
                }
            }
            if should_flush_pending(!pending.is_empty(), stopped_by_seq) {
                let s = self.kv.detokenize(&pending)?;
                let steps = std::mem::take(&mut pending_lps);
                holdback.push(&s, steps);
            }
            if !holdback.is_empty() {
                let (emitted, committed_steps, matched_stop) = holdback.flush_all(&req.stop);
                if matched_stop {
                    finish = "stop";
                }
                if !emitted.is_empty() || !committed_steps.is_empty() {
                    generated.push_str(&emitted);
                    text.push_str(&emitted);
                    if req.stream {
                        emit(choice_idx, &emitted, &committed_steps, None)?;
                    }
                    if let Some(clp) = &mut choice_lp {
                        clp.steps.extend(committed_steps);
                    }
                }
            }
            self.kv.stream_reset()?;
        }
        if req.stream {
            emit(choice_idx, "", &[], Some(finish))?;
        }
        Ok((
            RawChoice {
                index: choice_idx,
                text,
                finish,
                logprobs: choice_lp,
            },
            tokens,
            generated,
        ))
    }
    fn complete_raw_direct_paged(
        &mut self,
        req: &CompletionRequest,
        plan: super::catalog::DirectPagingPlan,
        sink_sensitive: bool,
        emit: &mut impl FnMut(usize, &str, &[StepLogprob], Option<&'static str>) -> Result<()>,
    ) -> Result<RawCompletion> {
        let cfg = self.opts.direct_paging_cfg;
        let report = plan
            .report
            .ok_or("missing gate report for direct-paged completion")?;
        if plan.hops.is_empty() {
            // 0-mount silence guard: keep raw completion unwrapped and run 1 closed-book pass.
            self.last_sink_text = Some(String::new());
            let sink_len = self.kv.set_sinks_text("")?;
            let prompt_tokens =
                u64::from(sink_len) + self.kv.tokenize(&req.prompt, false)?.len() as u64;
            let (choice, tokens, _) = self.decode_raw_choice(req, 0, emit)?;
            return Ok(RawCompletion {
                choices: vec![choice],
                prompt_tokens,
                completion_tokens: tokens,
                mount: Mounts {
                    void: plan.void_score,
                    refreshed: plan.refreshed,
                    skipped: true,
                    ..Default::default()
                },
                paging: Some(DirectPagingSummary {
                    enabled: true,
                    abstained: true,
                    answered: false,
                    max_hops: cfg.max_hops,
                    header_style: cfg.header_style.as_str(),
                    min_z: cfg.min_z,
                    winning_hop: None,
                    hops: Vec::new(),
                }),
                report,
            });
        }
        let sink_text = raw_direct_paging_sink(sink_sensitive);
        self.last_sink_text = Some(sink_text.clone());
        let sink_len = self.kv.set_sinks_text(&sink_text)?;
        let hop_prompt_tokens =
            u64::from(sink_len) + self.kv.tokenize(&req.prompt, false)?.len() as u64;
        let mut hop_meta: Vec<RawHopMeta> = Vec::new();
        let res = execute_direct_paging_hops(
            &plan.hops,
            &cfg,
            |hop_plan, _hop_idx, _is_swap, framed| {
                if super::http::is_stopping() {
                    return Err("server stopping".into());
                }
                self.kv.stream_reset()?;
                let swap_start = Instant::now();
                self.clear_pool()?;
                let meta = self.kv.pool_encode_page(&hop_plan.page_id, framed)?;
                self.lib.mounted_pages.insert(
                    hop_plan.page_id.clone(),
                    (anamnesis_v2::sha256_bytes(framed.as_bytes()), meta.n_tokens),
                );
                self.kv
                    .pool_set_state(&hop_plan.page_id, PageMode::Sharp, 0)?;
                let op_us = swap_start.elapsed().as_secs_f64() * 1_000_000.0;
                let mut buffered: Vec<(String, Vec<StepLogprob>)> = Vec::new();
                let mut collect =
                    |_idx: usize, piece: &str, lps: &[StepLogprob], finish: Option<&'static str>| {
                        if super::http::is_stopping() {
                            return Err("server stopping".into());
                        }
                        if finish.is_none() && (!piece.is_empty() || !lps.is_empty()) {
                            buffered.push((piece.to_owned(), lps.to_vec()));
                        }
                        Ok(())
                    };
                let (choice, tokens, generated) =
                    self.decode_raw_choice(req, 0, &mut collect)?;
                let page_label = format!("{}:{}@SHARP", hop_plan.id.pack_id, hop_plan.rel_path);
                hop_meta.push((meta.n_tokens, tokens, choice, buffered, page_label));
                Ok((generated, op_us))
            },
        );
        let (outcome, hop_plans) = match res {
            Ok(v) => v,
            Err(err) => {
                let _ = self.clear_pool();
                self.last_pages.clear();
                self.last_paging = None;
                return Err(err);
            }
        };
        if !outcome.answered {
            let _ = self.clear_pool();
        }
        let chosen_idx = outcome
            .winning_hop
            .unwrap_or_else(|| outcome.hops.len().saturating_sub(1));
        let total_gen_tokens: u64 = hop_meta.iter().map(|m| m.1).sum();
        let total_prompt_tokens = hop_prompt_tokens.saturating_mul(outcome.hops.len() as u64);
        let total_op_us: f64 = outcome.hops.iter().map(|h| h.op_us).sum();
        let hops_summary = outcome
            .hops
            .iter()
            .zip(hop_meta.iter())
            .map(|(h, (saved, _, _, _, label))| DirectPagingHopSummary {
                hop: h.hop_one_based,
                total_hops: h.total_hops,
                session_id: h.session_id.clone(),
                page: label.clone(),
                z_score: h.z_score,
                tier: h.tier.as_str(),
                header: h.header.clone(),
                is_swap: h.is_swap,
                refused: h.refused,
                op_us: h.op_us,
                tokens_saved: *saved,
                line_span: h.line_span,
            })
            .collect();
        let (win_saved, _, win_choice, win_buffered, win_label) = hop_meta.swap_remove(chosen_idx);
        if req.stream {
            for (piece, lps) in &win_buffered {
                emit(0, piece, lps, None)?;
            }
            emit(0, "", &[], Some(win_choice.finish))?;
        }
        let win_plan = &hop_plans[outcome.hops[chosen_idx].source_index];
        // A2-H1: /v1/completions is always stateless Loom-gated; never mutate global tabs.
        let summary = DirectPagingSummary {
            enabled: true,
            abstained: outcome.abstained,
            answered: outcome.answered,
            max_hops: cfg.max_hops,
            header_style: cfg.header_style.as_str(),
            min_z: cfg.min_z,
            winning_hop: outcome.winning_hop,
            hops: hops_summary,
        };
        let mount = Mounts {
            pages: if outcome.answered {
                vec![win_label]
            } else {
                Vec::new()
            },
            ids: if outcome.answered {
                vec![win_plan.page_id.clone()]
            } else {
                Vec::new()
            },
            saved: if outcome.answered { win_saved } else { 0 },
            refreshed: plan.refreshed,
            us: total_op_us.round().max(0.0) as u128,
            void: plan.void_score,
            skipped: false,
            ..Default::default()
        };
        Ok(RawCompletion {
            choices: vec![win_choice],
            prompt_tokens: total_prompt_tokens,
            completion_tokens: total_gen_tokens,
            mount,
            paging: Some(summary),
            report,
        })
    }
    fn generate(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        gate: Option<&MemoryGate>,
        params: TurnParams<'_>,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<(Answer, Option<GateReport>)> {
        let q = messages
            .iter()
            .rev()
            .find(|(r, _)| r == "user")
            .ok_or("a user message is required")?;
        let mut system = self.opts.system.clone();
        let mut prompt = String::new();
        for (role, text) in messages {
            match role.as_str() {
                "system" => {
                    system.push('\n');
                    system.push_str(text);
                }
                "user" | "tool" | "assistant" => {
                    let content = if role == "assistant" {
                        scratch::strip_think(text)
                    } else {
                        text.clone()
                    };
                    prompt.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                _ => return Err("unknown message role".into()),
            }
        }
        let local_python = self.opts.python && tools.is_none();
        if let Some(tools) = tools {
            system.push_str("\nAvailable functions:\n<tools>\n");
            system.push_str(&tools.to_json_string());
            system.push_str("\n</tools>\nReturn each function call in this format:\n<tool_call>\n{\"name\":\"function_name\",\"arguments\":{}}\n</tool_call>");
        }
        prompt.push_str(self.assistant_prefix);
        if self.opts.direct_paging {
            if let Some(plan) =
                self.lib
                    .plan_direct_paging(&mut self.kv, &q.1, &self.opts.direct_paging_cfg, gate)?
            {
                return self.generate_direct_paged(
                    plan,
                    &system,
                    &prompt,
                    budget,
                    local_python,
                    params,
                    &mut emit,
                );
            }
        }
        // A1-B1: When an active tab bookmark matches the pinned pointer (from /up, /down,
        // /tab, /back, or /mount), serve that exact verified viewport slice instead of
        // re-anchoring via self.lib.mount(..., hint = None) and overwriting Band-1.
        let desired_sink = sink(&system, local_python);
        if gate.is_none() {
            if let Some(pin_id) = self.lib.pin.clone() {
                if let Some(active) = self.tabs.active().cloned() {
                    // Re-sync stale cached tab pointer if /find refreshed the file earlier.
                    let synced = match self.tab_pointers.get(&active.session_id).cloned() {
                        Some(cached) if self.lib.catalog.pack(&cached.pack_id).and_then(|p| p.index().get(&cached.pointer_id)).is_some() => {
                            (Some(cached), false)
                        }
                        cached => match self.lib.resolve_mount_entry(&active.session_id) {
                            Ok((_, current)) => {
                                let changed = cached.as_ref() != Some(&current);
                                self.tab_pointers.insert(active.session_id.clone(), current.clone());
                                (Some(current), changed)
                            }
                            Err(_) => (cached, false),
                        },
                    };
                    if synced.0.as_ref() == Some(&pin_id) {
                        let mount_start = Instant::now();
                        let mut refreshed_pages = Vec::new();
                        let (framed, page_id, label, updated, effective_pin) =
                            match self.prepare_verified_tab_slice(&active.session_id, synced.1) {
                                Ok(v) => v,
                                Err(err)
                                    if matches!(
                                        err.downcast_ref::<anamnesis_v2::Error>(),
                                        Some(anamnesis_v2::Error::PointerStale { .. })
                                    ) =>
                                {
                                    let refreshed =
                                        match self.lib.refresh_stale_pointer(&mut self.kv, &pin_id) {
                                            Ok(Some(r)) => r,
                                            Ok(None) => {
                                                let _ = self.clear_pool();
                                                return Err(err);
                                            }
                                            Err(re) => {
                                                let _ = self.clear_pool();
                                                return Err(re);
                                            }
                                        };
                                    let super::catalog::RefreshedPointer(new_id, rel, _, _) =
                                        refreshed;
                                    refreshed_pages.push(format!("{}:{rel}", new_id.pack_id));
                                    self.tab_pointers
                                        .insert(active.session_id.clone(), new_id.clone());
                                    self.lib.pin = Some(new_id);
                                    match self.prepare_verified_tab_slice(&active.session_id, true) {
                                        Ok(v) => v,
                                        Err(e2) => {
                                            let _ = self.clear_pool();
                                            return Err(e2);
                                        }
                                    }
                                }
                                Err(err) => {
                                    let _ = self.clear_pool();
                                    return Err(err);
                                }
                            };
                        self.kv.stream_reset()?;
                        let sink_len = if self.last_sink_text.as_deref()
                            == Some(desired_sink.as_str())
                        {
                            self.kv.tokenize(&desired_sink, false)?.len() as u32
                        } else {
                            self.clear_pool()?;
                            let n = self.kv.set_sinks_text(&desired_sink)?;
                            self.last_sink_text = Some(desired_sink.clone());
                            n
                        };
                        let to_evict: Vec<String> = self
                            .lib
                            .mounted_pages
                            .keys()
                            .filter(|pid| *pid != &page_id)
                            .cloned()
                            .collect();
                        for old_pid in to_evict {
                            let _ = self.kv.pool_evict(&old_pid);
                            self.lib.mounted_pages.remove(&old_pid);
                        }
                        let digest = anamnesis_v2::sha256_bytes(framed.as_bytes());
                        let (n_tokens, reused) = if let Some(&(_, cached_tokens)) = self
                            .lib
                            .mounted_pages
                            .get(&page_id)
                            .filter(|(h, _)| *h == digest)
                        {
                            if self.kv.pool_get_page_meta(&page_id).is_ok() {
                                (cached_tokens, 1usize)
                            } else {
                                let meta = self.kv.pool_encode_page(&page_id, &framed)?;
                                self.lib
                                    .mounted_pages
                                    .insert(page_id.clone(), (digest, meta.n_tokens));
                                (meta.n_tokens, 0usize)
                            }
                        } else {
                            let _ = self.kv.pool_evict(&page_id);
                            let meta = self.kv.pool_encode_page(&page_id, &framed)?;
                            self.lib
                                .mounted_pages
                                .insert(page_id.clone(), (digest, meta.n_tokens));
                            (meta.n_tokens, 0usize)
                        };
                        self.kv.pool_set_state(&page_id, PageMode::Sharp, 0)?;
                        let mount_us = mount_start.elapsed().as_micros();
                        let _ = self.tabs.update_active_document(
                            updated.doc_len,
                            updated.byte_start,
                            updated.byte_end,
                            updated.window_bytes,
                            updated.line_span,
                        );
                        let mount = Mounts {
                            pages: vec![format!("{}:{label}@SHARP", effective_pin.pack_id)],
                            ids: vec![page_id],
                            saved: n_tokens,
                            reused,
                            refreshed: refreshed_pages,
                            us: mount_us,
                            void: 0.0,
                            skipped: false,
                        };
                        let (final_text, prompt_tokens, tokens, elapsed, finish) = self.decode_loop(
                            &prompt,
                            budget,
                            local_python,
                            sink_len,
                            params,
                            &mut emit,
                        )?;
                        return Ok((
                            Answer {
                                text: final_text,
                                mount,
                                paging: None,
                                prompt: prompt_tokens,
                                tokens,
                                speed: tokens as f64 / elapsed.as_secs_f64().max(f64::EPSILON),
                                finish,
                            },
                            None,
                        ));
                    }
                }
            }
        }
        self.kv.stream_reset()?;
        let sink_len = if gate.is_none()
            && self.last_sink_text.as_deref() == Some(desired_sink.as_str())
        {
            self.kv.tokenize(&desired_sink, false)?.len() as u32
        } else {
            self.clear_pool()?;
            let n = self.kv.set_sinks_text(&desired_sink)?;
            self.last_sink_text = Some(desired_sink);
            n
        };
        let (mount, gate_report) = match gate {
            Some(g) => {
                let gated = self.lib.mount_gated(&mut self.kv, &q.1, self.delta, self.nope, g)?;
                (gated.mount, Some(gated.report))
            }
            None => (
                self.lib.mount(&mut self.kv, &q.1, self.delta, self.nope)?,
                None,
            ),
        };
        let (final_text, prompt_tokens, tokens, elapsed, finish) =
            self.decode_loop(&prompt, budget, local_python, sink_len, params, &mut emit)?;
        Ok((
            Answer {
                text: final_text,
                mount,
                paging: None,
                prompt: prompt_tokens,
                tokens,
                speed: tokens as f64 / elapsed.as_secs_f64().max(f64::EPSILON),
                finish,
            },
            gate_report,
        ))
    }
    fn decode_loop(
        &mut self,
        prompt: &str,
        budget: u32,
        local_python: bool,
        sink_len: u32,
        params: TurnParams<'_>,
        emit: &mut impl FnMut(&str) -> Result<()>,
    ) -> Result<(String, u64, u64, Duration, &'static str)> {
        let eff_temp = params.temperature.unwrap_or(self.opts.temp);
        let eff_top_p = params.top_p.unwrap_or(self.opts.top_p);
        let mut prompt_tokens =
            u64::from(sink_len) + self.kv.tokenize(prompt, false)?.len() as u64;
        self.kv.stream_begin(prompt)?;
        let mut tokens = 0;
        let mut elapsed = Duration::ZERO;
        let mut rounds = 0;
        let mut finish = "length";
        let mut close_filter = LeadingCloseThinkFilter::new();
        let final_text = loop {
            let mut text = String::new();
            let mut pending = Vec::new();
            let mut holdback = HoldbackBuffer::default();
            let mut stopped_by_seq = false;
            while tokens < u64::from(budget) {
                let logits = if self.tap.is_some() {
                    self.kv.get_logits()?
                } else {
                    Vec::new()
                };
                let cfg = GenConfig {
                    max_tokens: 1,
                    temperature: eff_temp,
                    top_p: eff_top_p,
                    seed: 1337 + tokens,
                    capture_gaze: false,
                    capture_wsig: self.tap.is_some(),
                    capture_eplh: false,
                    ..Default::default()
                };
                let t = Instant::now();
                let g = self.kv.stream_generate(&cfg)?;
                elapsed += t.elapsed();
                for &id in &g.token_ids {
                    tokens += 1;
                    if let Some(tap) = &mut self.tap {
                        tap.token(id, &g, &logits, eff_temp)?;
                    }
                    pending.push(id);
                    let s = self.kv.detokenize(&pending)?;
                    if !s.ends_with('\u{fffd}') {
                        let out_s = if rounds == 0 {
                            close_filter.push(&s)
                        } else {
                            s.clone()
                        };
                        pending.clear();
                        if !out_s.is_empty() {
                            holdback.push(&out_s, Vec::new());
                            let (emitted, _, matched_stop) = holdback.take_safe(params.stop);
                            if !emitted.is_empty() {
                                emit(&emitted)?;
                                text.push_str(&emitted);
                            }
                            if matched_stop {
                                finish = "stop";
                                stopped_by_seq = true;
                                break;
                            }
                        }
                    }
                }
                if stopped_by_seq {
                    break;
                }
                if g.stop_reason != StopReason::MaxTokens || g.token_ids.is_empty() {
                    if g.stop_reason == StopReason::Eog {
                        finish = "stop";
                    } else if g.stop_reason == StopReason::StopSeq {
                        finish = "stop";
                        stopped_by_seq = true;
                    }
                    break;
                }
            }
            if should_flush_pending(!pending.is_empty(), stopped_by_seq) {
                let s = self.kv.detokenize(&pending)?;
                let out_s = if rounds == 0 {
                    close_filter.push(&s)
                } else {
                    s
                };
                if !out_s.is_empty() {
                    holdback.push(&out_s, Vec::new());
                }
            }
            if rounds == 0 && !stopped_by_seq {
                let tail = close_filter.finish();
                if !tail.is_empty() {
                    holdback.push(&tail, Vec::new());
                }
            }
            if !holdback.is_empty() {
                let (emitted, _, matched_stop) = holdback.flush_all(params.stop);
                if matched_stop {
                    finish = "stop";
                    stopped_by_seq = true;
                }
                if !emitted.is_empty() {
                    emit(&emitted)?;
                    text.push_str(&emitted);
                }
            }
            if stopped_by_seq || !local_python {
                break text;
            }
            let calls = scratch::pending_calls(&text, u64::from(budget).saturating_sub(tokens))?;
            if calls.is_empty() {
                break text;
            }
            if rounds + calls.len() > 4 {
                return Err("python tool round limit exceeded".into());
            }
            let mut response = String::from("<|im_end|>\n<|im_start|>user\n");
            for (name, args) in calls {
                if name != "run_python" {
                    return Err(format!("unsupported offline tool: {name}").into());
                }
                let code = args
                    .get("code")
                    .and_then(J::as_str)
                    .ok_or("run_python needs code")?;
                let output = scratch::python(code).unwrap_or_else(|e| format!("tool error: {e}"));
                response.push_str("<tool_response>");
                response.push_str(&output.replace('<', "&lt;").replace('\0', "�"));
                response.push_str("</tool_response>\n");
                rounds += 1;
            }
            response.push_str("<|im_end|>\n");
            response.push_str(self.assistant_prefix);
            prompt_tokens += u64::from(self.kv.stream_append(&response)?.0);
            finish = "length";
        };
        Ok((final_text, prompt_tokens, tokens, elapsed, finish))
    }
    #[allow(clippy::too_many_arguments)]
    fn generate_direct_paged(
        &mut self,
        plan: super::catalog::DirectPagingPlan,
        system: &str,
        prompt: &str,
        budget: u32,
        local_python: bool,
        params: TurnParams<'_>,
        emit: &mut impl FnMut(&str) -> Result<()>,
    ) -> Result<(Answer, Option<GateReport>)> {
        let cfg = self.opts.direct_paging_cfg;
        let base_sink_text = sink(system, local_python);
        if plan.hops.is_empty() {
            // Natural z > min_z silence guard abstained with 0 mounts: run one clean closed-book pass.
            self.kv.stream_reset()?;
            self.clear_pool()?;
            self.last_sink_text = Some(base_sink_text.clone());
            let sink_len = self.kv.set_sinks_text(&base_sink_text)?;
            let (final_text, prompt_tokens, tokens, elapsed, finish) =
                self.decode_loop(prompt, budget, local_python, sink_len, params, emit)?;
            let summary = DirectPagingSummary {
                enabled: true,
                abstained: true,
                answered: false,
                max_hops: cfg.max_hops,
                header_style: cfg.header_style.as_str(),
                min_z: cfg.min_z,
                winning_hop: None,
                hops: Vec::new(),
            };
            return Ok((
                Answer {
                    text: final_text,
                    mount: Mounts {
                        void: plan.void_score,
                        refreshed: plan.refreshed,
                        skipped: true,
                        ..Default::default()
                    },
                    paging: Some(summary),
                    prompt: prompt_tokens,
                    tokens,
                    speed: tokens as f64 / elapsed.as_secs_f64().max(f64::EPSILON),
                    finish,
                },
                plan.report,
            ));
        }
        // Condition Band-0 ONCE with the calm refusal contract BEFORE the timed per-hop loop.
        // Callback backends reject set_sinks_text while Band-1 is populated or logits are live (A3-B1).
        self.kv.stream_reset()?;
        self.clear_pool()?;
        let paged_sink_text = sink(&direct_paging_system(system), local_python);
        self.last_sink_text = Some(paged_sink_text.clone());
        let sink_len = self.kv.set_sinks_text(&paged_sink_text)?;
        let mut hop_meta: Vec<(u32, u64, u64, Duration, &'static str, String)> = Vec::new();
        let res = execute_direct_paging_hops(
            &plan.hops,
            &cfg,
            |hop_plan, _hop_idx, _is_swap, framed| {
                if super::http::is_stopping() {
                    return Err("server stopping".into());
                }
                self.kv.stream_reset()?;
                let swap_start = Instant::now();
                self.clear_pool()?;
                // Mount calm lowercase framed viewport directly without wrapper header.
                let meta = self.kv.pool_encode_page(&hop_plan.page_id, framed)?;
                self.lib.mounted_pages.insert(
                    hop_plan.page_id.clone(),
                    (anamnesis_v2::sha256_bytes(framed.as_bytes()), meta.n_tokens),
                );
                self.kv
                    .pool_set_state(&hop_plan.page_id, PageMode::Sharp, 0)?;
                let op_us = swap_start.elapsed().as_secs_f64() * 1_000_000.0;
                let mut cancel_check = |_: &str| {
                    if super::http::is_stopping() {
                        Err("server stopping".into())
                    } else {
                        Ok(())
                    }
                };
                let (text, prompt_tokens, tokens, elapsed, finish) = self.decode_loop(
                    prompt,
                    budget,
                    local_python,
                    sink_len,
                    params,
                    &mut cancel_check,
                )?;
                let page_label = format!("{}:{}@SHARP", hop_plan.id.pack_id, hop_plan.rel_path);
                hop_meta.push((meta.n_tokens, prompt_tokens, tokens, elapsed, finish, page_label));
                Ok((text, op_us))
            },
        );
        let (outcome, hop_plans) = match res {
            Ok(v) => v,
            Err(err) => {
                let _ = self.clear_pool();
                self.last_pages.clear();
                self.last_paging = None;
                return Err(err);
            }
        };
        if !outcome.answered {
            let _ = self.clear_pool();
        }
        if !outcome.answer.is_empty() {
            emit(&outcome.answer)?;
        }
        let chosen_idx = outcome
            .winning_hop
            .unwrap_or_else(|| outcome.hops.len().saturating_sub(1));
        let (win_saved, _, _, _, win_finish, win_label) = &hop_meta[chosen_idx];
        let win_plan = &hop_plans[outcome.hops[chosen_idx].source_index];
        // A2-H1: stateless Loom-gated chat requests must not mutate global ViewportTabSet.
        if should_record_direct_paging_tab(outcome.answered, plan.report.is_some()) {
            self.record_tab_from_hop(win_plan);
        }
        let total_op_us: f64 = outcome.hops.iter().map(|h| h.op_us).sum();
        let total_prompt_tokens: u64 = hop_meta.iter().map(|m| m.1).sum();
        let total_completion_tokens: u64 = hop_meta.iter().map(|m| m.2).sum();
        let total_elapsed: Duration = hop_meta.iter().map(|m| m.3).sum();
        let hops_summary = outcome
            .hops
            .iter()
            .zip(hop_meta.iter())
            .map(|(h, (saved, _, _, _, _, label))| DirectPagingHopSummary {
                hop: h.hop_one_based,
                total_hops: h.total_hops,
                session_id: h.session_id.clone(),
                page: label.clone(),
                z_score: h.z_score,
                tier: h.tier.as_str(),
                header: h.header.clone(),
                is_swap: h.is_swap,
                refused: h.refused,
                op_us: h.op_us,
                tokens_saved: *saved,
                line_span: h.line_span,
            })
            .collect();
        let summary = DirectPagingSummary {
            enabled: true,
            abstained: outcome.abstained,
            answered: outcome.answered,
            max_hops: cfg.max_hops,
            header_style: cfg.header_style.as_str(),
            min_z: cfg.min_z,
            winning_hop: outcome.winning_hop,
            hops: hops_summary,
        };
        let mount = Mounts {
            pages: if outcome.answered {
                vec![win_label.clone()]
            } else {
                Vec::new()
            },
            ids: if outcome.answered {
                vec![win_plan.page_id.clone()]
            } else {
                Vec::new()
            },
            saved: if outcome.answered { *win_saved } else { 0 },
            refreshed: plan.refreshed,
            us: total_op_us.round().max(0.0) as u128,
            void: plan.void_score,
            skipped: false,
            ..Default::default()
        };
        Ok((
            Answer {
                text: outcome.answer,
                mount,
                paging: Some(summary),
                prompt: total_prompt_tokens,
                tokens: total_completion_tokens,
                speed: total_completion_tokens as f64 / total_elapsed.as_secs_f64().max(f64::EPSILON),
                finish: win_finish,
            },
            plan.report,
        ))
    }

    pub fn record_tab_from_hop(&mut self, plan: &DirectPagingHopPlan) {
        let cursor = TabCursor {
            session_id: plan.session_id.clone(),
            byte_start: plan.byte_start,
            byte_end: plan.byte_end,
            doc_len: plan.doc_len,
            window_bytes: plan.byte_end.saturating_sub(plan.byte_start).max(1),
            line_span: plan.line_span,
            date: plan.date.clone(),
            label: Some(plan.rel_path.clone()),
            last_z_score: Some(plan.z_score),
        };
        self.tabs.open_or_focus(cursor);
        self.tab_pointers
            .insert(plan.session_id.clone(), plan.id.clone());
        self.prune_tab_pointers();
    }

    pub fn record_pinned_tab(&mut self) -> Result<Option<TabCursor>> {
        let Some(mut pin_id) = self.lib.pin.clone() else {
            return Ok(None);
        };
        let target_page = format!("{}_{}", pin_id.pack_id, pin_id.pointer_id.to_hex());
        let mut wanted = std::collections::BTreeSet::new();
        wanted.insert(target_page);
        self.lib.evict_unwanted_pages(&mut self.kv, &wanted);
        let bytes = match self.lib.read_verified_tab_bytes(&pin_id) {
            Ok(b) => b,
            Err(err)
                if matches!(
                    err.downcast_ref::<anamnesis_v2::Error>(),
                    Some(anamnesis_v2::Error::PointerStale { .. })
                ) =>
            {
                let Some(super::catalog::RefreshedPointer(new_id, _, _, _)) =
                    self.lib.refresh_stale_pointer(&mut self.kv, &pin_id)?
                else {
                    return Err(err);
                };
                self.lib.pin = Some(new_id.clone());
                pin_id = new_id;
                let refreshed_page =
                    format!("{}_{}", pin_id.pack_id, pin_id.pointer_id.to_hex());
                wanted.clear();
                wanted.insert(refreshed_page);
                self.lib.evict_unwanted_pages(&mut self.kv, &wanted);
                self.lib.read_verified_tab_bytes(&pin_id)?
            }
            Err(err) => return Err(err),
        };
        let Some((session_id, date, rel_path)) = self.lib.session_id_and_date(&pin_id) else {
            return Ok(None);
        };
        if let Some(existing) = self
            .tabs
            .active()
            .filter(|t| t.session_id == session_id)
            .cloned()
        {
            self.tab_pointers.insert(session_id.clone(), pin_id);
            let updated = if existing.doc_len != bytes.len() {
                let (s, e, win, line_span) =
                    adjust_tab_span_for_len(&existing, &bytes, true);
                self.tabs
                    .update_active_document(bytes.len(), s, e, win, line_span)
                    .cloned()
                    .unwrap_or(existing)
            } else {
                existing
            };
            return Ok(Some(updated));
        }
        let vp = self.lib.materialize_viewport_bank(
            &self.lib.catalog,
            &pin_id,
            "",
            Some(0),
            ViewportConfig::default(),
        )?;
        let is_local = self
            .lib
            .catalog
            .pack(&pin_id.pack_id)
            .and_then(|p| p.index().get(&pin_id.pointer_id))
            .is_some_and(|r| matches!(r.source, anamnesis_v2::SourceRef::LocalFile { .. }));
        let (byte_start, byte_end, doc_len) = if is_local {
            (
                vp.state.center_start as usize,
                vp.state.center_end as usize,
                vp.state.file_len as usize,
            )
        } else {
            (0, bytes.len(), bytes.len())
        };
        let line_span = compute_line_span(&bytes, byte_start, byte_end);
        self.tab_pointers.insert(session_id.clone(), pin_id);
        if let Some(existing) = self.tabs.switch_tab(&session_id).cloned() {
            let updated = if existing.doc_len != bytes.len() {
                let (s, e, win, ls) = adjust_tab_span_for_len(&existing, &bytes, true);
                self.tabs
                    .update_active_document(bytes.len(), s, e, win, ls)
                    .cloned()
                    .unwrap_or(existing)
            } else {
                existing
            };
            return Ok(Some(updated));
        }
        let cursor = TabCursor {
            session_id,
            byte_start,
            byte_end,
            doc_len,
            window_bytes: byte_end.saturating_sub(byte_start).max(1),
            line_span,
            date,
            label: Some(rel_path),
            last_z_score: None,
        };
        let saved = self.tabs.open_or_focus(cursor).clone();
        self.prune_tab_pointers();
        Ok(Some(saved))
    }

    fn resolve_tab_pointer(&mut self, session_id: &str) -> Result<(PackPointerId, bool)> {
        let cached = self.tab_pointers.get(session_id).cloned();
        let live_in_catalog = cached.as_ref().is_some_and(|id| {
            self.lib
                .catalog
                .pack(&id.pack_id)
                .and_then(|p| p.index().get(&id.pointer_id))
                .is_some()
        });
        if live_in_catalog {
            if let Some(id) = cached {
                return Ok((id, false));
            }
        }
        let (_, current) = self.lib.resolve_mount_entry(session_id)?;
        let changed = cached.as_ref() != Some(&current);
        self.tab_pointers
            .insert(session_id.to_owned(), current.clone());
        Ok((current, changed))
    }

    /// Reads, SHA-256 verifies (`A1-H1`), UTF-8 snaps, and frames a bookmarked tab slice
    /// without mutating Band-1 KV or tab state.
    fn prepare_verified_tab_slice(
        &mut self,
        session_id: &str,
        did_refresh: bool,
    ) -> Result<(String, String, String, TabCursor, PackPointerId)> {
        let cursor = self
            .tabs
            .tabs()
            .into_iter()
            .find(|t| t.session_id == session_id)
            .cloned()
            .ok_or_else(|| format!("unknown tab {session_id:?}"))?;
        let (mut ptr_id, ptr_changed) = self.resolve_tab_pointer(session_id)?;
        let mut effective_did_refresh = did_refresh || ptr_changed;
        let bytes = match self.lib.read_verified_tab_bytes(&ptr_id) {
            Ok(b) => b,
            Err(err)
                if matches!(
                    err.downcast_ref::<anamnesis_v2::Error>(),
                    Some(anamnesis_v2::Error::NotFound(_))
                ) =>
            {
                let (_, current) = self.lib.resolve_mount_entry(session_id)?;
                if current == ptr_id {
                    return Err(err);
                }
                self.tab_pointers
                    .insert(session_id.to_owned(), current.clone());
                ptr_id = current;
                effective_did_refresh = true;
                self.lib.read_verified_tab_bytes(&ptr_id)?
            }
            Err(err) => return Err(err),
        };
        let (s, e, window_bytes, line_span) =
            adjust_tab_span_for_len(&cursor, &bytes, effective_did_refresh);
        if s >= e || e > bytes.len() {
            return Err("tab viewport span is empty or out of bounds".into());
        }
        let slice = std::str::from_utf8(&bytes[s..e])
            .map_err(|_| "tab viewport span is not valid UTF-8")?;
        let (z, tier, style) = match cursor
            .last_z_score
            .and_then(|z| ClosenessTier::from_z(z, self.opts.direct_paging_cfg.min_z).map(|t| (z, t)))
        {
            Some((z, t)) => (z, t, self.opts.direct_paging_cfg.header_style),
            None => (0.0, ClosenessTier::Tentative, ViewportHeaderStyle::Plain),
        };
        let framed = format_framed_viewport_with_lines(
            1,
            1,
            cursor.date.as_deref(),
            line_span,
            z,
            tier,
            style,
            slice,
        );
        let page_id = format!("{}_{}", ptr_id.pack_id, ptr_id.pointer_id.to_hex());
        let label = cursor
            .label
            .clone()
            .unwrap_or_else(|| cursor.session_id.clone());
        let updated = TabCursor {
            byte_start: s,
            byte_end: e,
            doc_len: bytes.len(),
            window_bytes,
            line_span,
            ..cursor
        };
        Ok((framed, page_id, label, updated, ptr_id))
    }

    pub fn mount_tab_cursor(&mut self, session_id: &str) -> Result<TabCursor> {
        let (framed, page_id, label, updated, ptr_id) =
            match self.prepare_verified_tab_slice(session_id, false) {
                Ok(v) => v,
                Err(err)
                    if matches!(
                        err.downcast_ref::<anamnesis_v2::Error>(),
                        Some(anamnesis_v2::Error::PointerStale { .. })
                    ) =>
                {
                    let Some(old_id) = self.tab_pointers.get(session_id).cloned() else {
                        return Err(err);
                    };
                    let Some(super::catalog::RefreshedPointer(new_id, _, _, _)) =
                        self.lib.refresh_stale_pointer(&mut self.kv, &old_id)?
                    else {
                        return Err(err);
                    };
                    self.tab_pointers
                        .insert(session_id.to_owned(), new_id.clone());
                    self.lib.pin = Some(new_id);
                    self.prepare_verified_tab_slice(session_id, true)?
                }
                Err(err) => return Err(err),
            };
        self.kv.stream_reset()?;
        self.clear_pool()?;
        let meta = self.kv.pool_encode_page(&page_id, &framed)?;
        self.lib.mounted_pages.insert(
            page_id.clone(),
            (anamnesis_v2::sha256_bytes(framed.as_bytes()), meta.n_tokens),
        );
        self.kv.pool_set_state(&page_id, PageMode::Sharp, 0)?;
        self.last_pages = vec![format!("{}:{label}@SHARP", ptr_id.pack_id)];
        self.last_paging = None;
        self.lib.pin = Some(ptr_id);
        let saved = self
            .tabs
            .update_active_document(
                updated.doc_len,
                updated.byte_start,
                updated.byte_end,
                updated.window_bytes,
                updated.line_span,
            )
            .cloned()
            .unwrap_or(updated);
        Ok(saved)
    }

    pub fn pan_active_tab(
        &mut self,
        dir: isize,
        step_bytes: Option<usize>,
    ) -> Result<Option<TabCursor>> {
        if step_bytes == Some(0) {
            return Err("step must be > 0".into());
        }
        let saved_tabs = self.tabs.clone();
        let Some(prev) = self.tabs.active().cloned() else {
            return Ok(None);
        };
        if dir > 0 && prev.byte_end >= prev.doc_len {
            // `R3-L1`: check for file growth past cached EOF before returning None so
            // `/down` extends forward monotonically without dropping or reordering lines.
            match self.mount_tab_cursor(&prev.session_id) {
                Ok(refreshed) => {
                    if refreshed.byte_end > prev.byte_end || refreshed.doc_len > prev.doc_len {
                        let next_byte_start = refreshed.byte_start.max(prev.byte_start);
                        let next_byte_end = refreshed.byte_end.max(next_byte_start);
                        if next_byte_start != refreshed.byte_start
                            || next_byte_end != refreshed.byte_end
                        {
                            let _ = self.tabs.update_active_document(
                                refreshed.doc_len,
                                next_byte_start,
                                next_byte_end,
                                refreshed.window_bytes,
                                refreshed.line_span,
                            );
                            let updated = self.mount_tab_cursor(&prev.session_id)?;
                            return Ok(Some(updated));
                        }
                        return Ok(Some(refreshed));
                    }
                    return Ok(None);
                }
                Err(err) => {
                    self.tabs = saved_tabs;
                    return Err(err);
                }
            }
        }
        let moved = if dir < 0 {
            self.tabs.pan_up(step_bytes).cloned()
        } else {
            self.tabs.pan_down(step_bytes).cloned()
        };
        let Some(next) = moved else {
            return Ok(None);
        };
        match self.mount_tab_cursor(&next.session_id) {
            Ok(updated) => {
                // `R3-L1`: guarantee monotonic forward byte/line ordering on `/down` even if
                // a concurrent EOF append triggered a refresh mid-pan.
                if dir > 0 && updated.byte_start < prev.byte_start {
                    let s = prev.byte_start.min(updated.doc_len.saturating_sub(1));
                    let e = updated.byte_end.max(s).min(updated.doc_len);
                    let _ = self.tabs.update_active_document(
                        updated.doc_len,
                        s,
                        e,
                        updated.window_bytes.max(e.saturating_sub(s)).max(1),
                        None,
                    );
                    let repaired = self.mount_tab_cursor(&next.session_id)?;
                    return Ok(Some(repaired));
                }
                Ok(Some(updated))
            }
            Err(err) => {
                self.tabs = saved_tabs;
                Err(err)
            }
        }
    }

    pub fn focus_tab_by_selector(&mut self, selector: &str) -> Result<TabCursor> {
        let target = resolve_tab_selector(&self.tabs.tabs(), selector)?;
        let saved_tabs = self.tabs.clone();
        let _ = self
            .tabs
            .switch_tab(&target)
            .ok_or_else(|| format!("unknown tab {target:?}"))?;
        match self.mount_tab_cursor(&target) {
            Ok(cursor) => Ok(cursor),
            Err(err) => {
                self.tabs = saved_tabs;
                Err(err)
            }
        }
    }

    pub fn back_to_previous_tab(&mut self) -> Result<Option<TabCursor>> {
        let saved_tabs = self.tabs.clone();
        let Some(target) = self.tabs.back_tab().map(|t| t.session_id.clone()) else {
            return Ok(None);
        };
        match self.mount_tab_cursor(&target) {
            Ok(cursor) => Ok(Some(cursor)),
            Err(err) => {
                self.tabs = saved_tabs;
                Err(err)
            }
        }
    }

    pub fn clear_tabs(&mut self) {
        self.tabs.clear();
        self.tab_pointers.clear();
    }

    fn prune_tab_pointers(&mut self) {
        let live: std::collections::BTreeSet<String> = self
            .tabs
            .tabs()
            .into_iter()
            .map(|t| t.session_id.clone())
            .collect();
        self.tab_pointers.retain(|k, _| live.contains(k));
    }

    pub fn tabs_json(&self) -> J {
        let active_id = self.tabs.active().map(|t| t.session_id.as_str());
        let rows = self
            .tabs
            .tabs()
            .into_iter()
            .map(|t| tab_cursor_to_json(t, active_id == Some(t.session_id.as_str())))
            .collect();
        J::arr(rows)
    }
}

/// Resolves `/tab <selector>` in strict precedence order (`A1-M2`):
/// 1. 1-based numeric index (`1..=open.len()`)
/// 2. Exact `session_id`
/// 3. Exact `label`
/// 4. Delimited suffix (`:{sel}` or `/{sel}`)
pub(super) fn resolve_tab_selector(open: &[&TabCursor], selector: &str) -> Result<String> {
    let sel = selector.trim();
    if sel.is_empty() {
        return Err("usage: /tab <index|session>".into());
    }
    if let Ok(idx) = sel.parse::<usize>() {
        if idx == 0 || idx > open.len() {
            return Err(format!("tab index {idx} out of range (1..={})", open.len()).into());
        }
        return Ok(open[idx - 1].session_id.clone());
    }
    if let Some(exact) = open.iter().find(|t| t.session_id == sel) {
        return Ok(exact.session_id.clone());
    }
    let exact_labels: Vec<&TabCursor> = open
        .iter()
        .copied()
        .filter(|t| t.label.as_deref() == Some(sel))
        .collect();
    if !exact_labels.is_empty() {
        return match exact_labels.as_slice() {
            [one] => Ok(one.session_id.clone()),
            _ => Err(format!("ambiguous tab {sel:?}").into()),
        };
    }
    let colon_suffix = format!(":{sel}");
    let slash_suffix = format!("/{sel}");
    let suffix_matches: Vec<&TabCursor> = open
        .iter()
        .copied()
        .filter(|t| t.session_id.ends_with(&colon_suffix) || t.session_id.ends_with(&slash_suffix))
        .collect();
    match suffix_matches.as_slice() {
        [one] => Ok(one.session_id.clone()),
        [] => Err(format!("unknown tab {sel:?}").into()),
        _ => Err(format!("ambiguous tab {sel:?}").into()),
    }
}

pub(super) fn tab_cursor_to_json(t: &TabCursor, is_active: bool) -> J {
    J::obj(vec![
        ("session_id".into(), J::str(&t.session_id)),
        (
            "label".into(),
            t.label.as_deref().map(J::str).unwrap_or(J::Null),
        ),
        ("active".into(), J::Bool(is_active)),
        ("byte_start".into(), J::uint(t.byte_start as u64)),
        ("byte_end".into(), J::uint(t.byte_end as u64)),
        ("doc_len".into(), J::uint(t.doc_len as u64)),
        ("window_bytes".into(), J::uint(t.window_bytes as u64)),
        (
            "start_line".into(),
            t.line_span
                .map(|s| J::uint(s.start_line as u64))
                .unwrap_or(J::Null),
        ),
        (
            "end_line".into(),
            t.line_span
                .map(|s| J::uint(s.end_line as u64))
                .unwrap_or(J::Null),
        ),
        (
            "total_lines".into(),
            t.line_span
                .map(|s| J::uint(s.total_lines as u64))
                .unwrap_or(J::Null),
        ),
        (
            "line_label".into(),
            t.line_span
                .map(|s| J::str(s.format_label()))
                .unwrap_or(J::Null),
        ),
        (
            "date".into(),
            t.date.as_deref().map(J::str).unwrap_or(J::Null),
        ),
        (
            "last_z_score".into(),
            t.last_z_score
                .map(|z| J::num(f64::from(z)))
                .unwrap_or(J::Null),
        ),
    ])
}

fn should_record_direct_paging_tab(answered: bool, has_gate_report: bool) -> bool {
    answered && !has_gate_report
}

fn execute_direct_paging_hops<'a, F>(
    hop_plans: &'a [DirectPagingHopPlan],
    cfg: &DirectPagingConfig,
    mut run_hop: F,
) -> Result<(DirectPagingOutcome, &'a [DirectPagingHopPlan])>
where
    F: FnMut(&DirectPagingHopPlan, usize, bool, &str) -> Result<(String, f64)>,
{
    let candidates: Vec<DirectPagingCandidate> = hop_plans
        .iter()
        .map(|h| DirectPagingCandidate {
            session_id: h.session_id.clone(),
            excerpt: h.excerpt.clone(),
            score: h.score,
            z_score: Some(h.z_score),
            date: h.date.clone(),
            line_span: h.line_span,
        })
        .collect();
    let outcome = run_direct_paging(&candidates, None, cfg, |hop_idx, is_swap, framed, sel| {
        run_hop(&hop_plans[sel.source_index], hop_idx, is_swap, framed)
    })?;
    Ok((outcome, hop_plans))
}
const PLAIN: &str = "<|im_start|>assistant\n";

/// Strips a stray leading `</think>` closing tag (plus any immediate blank newlines)
/// emitted at the start of a response without touching subsequent text or code blocks.
struct LeadingCloseThinkFilter {
    state: u8, // 0 = matching "</think>", 1 = skipping leading whitespace after "</think>", 2 = passthrough
    buf: String,
}

impl LeadingCloseThinkFilter {
    const TAG: &'static str = "</think>";

    fn new() -> Self {
        Self {
            state: 0,
            buf: String::new(),
        }
    }

    fn push(&mut self, chunk: &str) -> String {
        if self.state == 2 || chunk.is_empty() {
            return chunk.to_owned();
        }
        let mut out = String::new();
        for ch in chunk.chars() {
            match self.state {
                0 => {
                    self.buf.push(ch);
                    if self.buf == Self::TAG {
                        self.buf.clear();
                        self.state = 1;
                    } else if !Self::TAG.starts_with(self.buf.as_str()) {
                        out.push_str(&self.buf);
                        self.buf.clear();
                        self.state = 2;
                    }
                }
                1 => {
                    if !matches!(ch, '\n' | '\r' | ' ' | '\t') {
                        self.state = 2;
                        out.push(ch);
                    }
                }
                _ => out.push(ch),
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        self.state = 2;
        std::mem::take(&mut self.buf)
    }
}

// Recognize literal generation suffixes in the supported ChatML templates.
// History serialization can contain the same think markers and is irrelevant here.
fn assistant_prefix_from_template(template: &str) -> &'static str {
    let mut generating = false;
    let mut in_thinking_branch = false;
    for block in template.split("{%").skip(1) {
        let Some((statement, output)) = block.split_once("%}") else {
            continue;
        };
        let statement = statement.trim_matches('-').trim();
        match statement {
            "if add_generation_prompt" => {
                generating = true;
            }
            _ if !generating => continue,
            "if enable_thinking" | "if enable_thinking is defined and enable_thinking is true" => {
                in_thinking_branch = true;
                continue;
            }
            "else" if in_thinking_branch => {}
            "if enable_thinking is defined and enable_thinking is false"
            | "if not enable_thinking" => {}
            _ => break,
        }
        for expression in output.split("{{").skip(1) {
            let Some((literal, _)) = expression.split_once("}}") else {
                continue;
            };
            let literal = literal.trim_matches('-').trim();
            let Some(quote @ ('\'' | '"')) = literal.chars().next() else {
                continue;
            };
            let Some(value) = literal
                .strip_prefix(quote)
                .and_then(|s| s.strip_suffix(quote))
            else {
                continue;
            };
            match value
                .strip_prefix(r"<|im_start|>assistant\n")
                .unwrap_or(value)
            {
                r"<think></think>" => return "<|im_start|>assistant\n<think></think>",
                r"<think>\n\n</think>" => return "<|im_start|>assistant\n<think>\n\n</think>",
                r"<think>\n\n</think>\n" | r"<think>\n\n</think>\n\n" => {
                    return "<|im_start|>assistant\n<think>\n\n</think>\n"
                }
                _ => {}
            }
        }
    }
    PLAIN
}

fn sink(system: &str, python: bool) -> String {
    format!(
        "<|im_start|>system\n{system}{}<|im_end|>\n",
        if python { scratch::HINT } else { "" }
    )
}

// The C ABI exposes calibration even though the v2.3.2 Rust wrapper only exposes profile loading.
fn calibrate(cfg: &mut Config) -> Result<(i32, String)> {
    use std::ffi::{c_char, CString};
    unsafe extern "C" {
        fn fovea_kv_calibrate(
            path: *const c_char,
            threads: i32,
            report: *mut c_char,
            capacity: usize,
        ) -> i32;
    }
    let path = CString::new(cfg.model_path.as_str())?;
    let mut report = vec![0u8; 1 << 20];
    // The owned path and report storage outlive the synchronous call.
    let status = unsafe {
        fovea_kv_calibrate(
            path.as_ptr(),
            cfg.threads,
            report.as_mut_ptr().cast(),
            report.len(),
        )
    };
    let end = report
        .iter()
        .position(|b| *b == 0)
        .ok_or("unterminated calibration report")?;
    let report = std::str::from_utf8(&report[..end])?;
    if status != 0 {
        return Err(format!("GGUF calibration failed ({status}): {report}").into());
    }
    let fields = super::json::parse_json(report)?;
    let value = |k: &str| -> Result<i32> {
        Ok(fields
            .get(k)
            .and_then(J::as_u64)
            .ok_or_else(|| format!("invalid calibration field {k}"))?
            .try_into()?)
    };
    cfg.wsig_layer = value("peak_wsig_layer")?;
    cfg.gaze_layer = value("peak_gaze_layer")?;
    Ok((value("bokeh_delta")?, report.to_owned()))
}

pub(super) fn parse_spine_layer(source_spine: &str) -> Option<u32> {
    let (_, tail) = source_spine.rsplit_once(":L")?;
    tail.parse::<u32>().ok()
}

pub(super) fn passport_matches_layer(source_spine: &str, active_wsig_layer: u32) -> bool {
    parse_spine_layer(source_spine) == Some(active_wsig_layer)
}

#[cfg(test)]
mod tests {
    use super::{
        assistant_prefix_from_template, is_sink_sensitive, should_flush_pending, ArchKind, PLAIN,
    };
    use fovea_kv::FOVEA_KV_CAP_NOPE_DIMMER;

    #[test]
    fn sink_sensitivity_and_eog_flush() {
        assert!(!is_sink_sensitive(
            false,
            false,
            false,
            ArchKind::PureGqa,
            0,
            0
        ));
        assert!(is_sink_sensitive(
            true,
            false,
            false,
            ArchKind::PureGqa,
            0,
            0
        ));
        assert!(is_sink_sensitive(
            false,
            true,
            false,
            ArchKind::PureGqa,
            0,
            0
        ));
        assert!(is_sink_sensitive(
            false,
            false,
            true,
            ArchKind::PureGqa,
            0,
            0
        ));
        assert!(is_sink_sensitive(
            false,
            false,
            false,
            ArchKind::PureGqa,
            256,
            0
        ));
        assert!(is_sink_sensitive(
            false,
            false,
            false,
            ArchKind::HybridRecurrentRope,
            0,
            0
        ));
        assert!(is_sink_sensitive(
            false,
            false,
            false,
            ArchKind::SwaGlobal,
            0,
            0
        ));
        assert!(is_sink_sensitive(
            false,
            false,
            false,
            ArchKind::PureGqa,
            0,
            FOVEA_KV_CAP_NOPE_DIMMER
        ));
        assert!(should_flush_pending(true, false));
        assert!(!should_flush_pending(true, true));
        assert!(!should_flush_pending(false, false));
    }

    #[test]
    fn qwen35_4b_hybrid_defaults_to_thinking_off() {
        let template = r#"{%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
            {%- if enable_thinking is defined and enable_thinking is true %}
                {{- '<think>\n' }}
            {%- else %}
                {{- '<think>\n\n</think>\n\n' }}
            {%- endif %}
        {%- endif %}"#;
        assert_eq!(
            assistant_prefix_from_template(template),
            "<|im_start|>assistant\n<think>\n\n</think>\n"
        );
    }

    #[test]
    fn disabled_thinking_generation_prefixes() {
        let qwen_instruct = r#"{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"#;
        let qwen_hybrid = r#"{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}"#;
        let dory = r#"{%- if add_generation_prompt %}
    {%- if enable_thinking %}
        {{- '<|im_start|>assistant\n<think>\n' }}
    {%- else %}
        {{- '<|im_start|>assistant\n<think></think>' }}
    {%- endif %}
{%- endif %}"#;
        assert_eq!(
            assistant_prefix_from_template(
                r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n\n</think>' }}{% endif %}"
            ),
            "<|im_start|>assistant\n<think>\n\n</think>"
        );
        assert_eq!(assistant_prefix_from_template(""), PLAIN);
        assert_eq!(assistant_prefix_from_template(qwen_instruct), PLAIN);
        assert_eq!(
            assistant_prefix_from_template(qwen_hybrid),
            "<|im_start|>assistant\n<think>\n\n</think>\n"
        );
        assert_eq!(
            assistant_prefix_from_template(dory),
            "<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            assistant_prefix_from_template(
                &dory.replace("<think></think>", r"<think>\n\n</think>")
            ),
            "<|im_start|>assistant\n<think>\n\n</think>"
        );
    }

    #[test]
    fn direct_paging_hops_helper_swaps_and_abstain() {
        use super::{
            direct_paging_system, execute_direct_paging_hops, raw_direct_paging_sink,
            tab_cursor_to_json, DirectPagingHopPlan, DirectPagingHopSummary, DirectPagingSummary,
            DIRECT_PAGING_REFUSAL_HINT,
        };
        use anamnesis_v2::{
            DirectPagingConfig, LineSpan, PackPointerId, PointerId, TabCursor, ViewportHeaderStyle,
        };

        // A2-L1: raw /v1/completions direct-paging Band-0 sink terminates on a newline boundary
        assert!(raw_direct_paging_sink(false).ends_with("UNKNOWN.\n"));
        assert!(raw_direct_paging_sink(true).ends_with("UNKNOWN.\n"));
        assert!(raw_direct_paging_sink(true).starts_with("\n\n"));

        let make_plan = |session: &str, rel: &str, excerpt: &str, z: f32| DirectPagingHopPlan {
            id: PackPointerId {
                pack_id: "pack1".into(),
                pointer_id: PointerId([1; 16]),
            },
            session_id: session.into(),
            page_id: format!("pack1_{session}"),
            rel_path: rel.into(),
            excerpt: excerpt.into(),
            score: z,
            z_score: z,
            date: Some("2026-04-12".into()),
            byte_start: 0,
            byte_end: excerpt.len(),
            doc_len: excerpt.len(),
            line_span: Some(LineSpan {
                start_line: 10,
                end_line: 12,
                total_lines: 40,
            }),
        };

        // B1: Band-0 refusal contract appended idempotently
        let sys = direct_paging_system("Answer from the current record when available.");
        assert!(sys.contains(DIRECT_PAGING_REFUSAL_HINT.trim()));
        assert_eq!(direct_paging_system(&sys), sys);

        let cfg = DirectPagingConfig::default();
        let plans = vec![
            make_plan("pack1:s1.txt", "s1.txt", "decoy", 2.6),
            make_plan("pack1:s2.txt", "s2.txt", "real secret 991", 1.8),
        ];
        let mut seen = Vec::new();
        let (outcome, _) = execute_direct_paging_hops(&plans, &cfg, |p, idx, is_swap, framed| {
            // M4: mounted payload uses calm lowercase header with ZERO [ANAMNESIS_PAGE wrapper
            assert!(!framed.contains("[ANAMNESIS_PAGE"));
            seen.push((p.session_id.clone(), idx, is_swap, framed.to_string()));
            if idx == 0 {
                Ok(("UNKNOWN.".into(), 2.1))
            } else {
                Ok(("991".into(), 1.4))
            }
        })
        .unwrap();
        assert!(outcome.answered && !outcome.abstained);
        assert_eq!(outcome.winning_hop, Some(1));
        assert_eq!(seen.len(), 2);
        assert!(!seen[0].2);
        assert!(seen[1].2);
        assert!(seen[0]
            .3
            .starts_with("[excerpt 1/2 | 2026-04-12 | lines 10-12 of 40 | match: strong (+2.6σ)]\n"));
        assert!(seen[1]
            .3
            .starts_with("[excerpt 2/2 | 2026-04-12 | lines 10-12 of 40 | match: moderate (+1.8σ)]\n"));

        // H1: Exhausted refusal reports answered=false, abstained=false
        let (refused_out, _) = execute_direct_paging_hops(&plans, &cfg, |_, _, _, _| {
            Ok(("UNKNOWN".into(), 1.0))
        })
        .unwrap();
        assert!(!refused_out.answered && !refused_out.abstained);
        assert_eq!(refused_out.hops.len(), 2);

        // Silence guard abstains with 0 calls
        let low = vec![make_plan("pack1:low.txt", "low.txt", "noise", 0.0)];
        let mut calls = 0usize;
        let (abs_out, _) = execute_direct_paging_hops(&low, &cfg, |_, _, _, _| {
            calls += 1;
            Ok(("nope".into(), 0.0))
        })
        .unwrap();
        assert_eq!(calls, 0);
        assert!(abs_out.abstained && !abs_out.answered);

        // JSON summary serialization check
        let summary = DirectPagingSummary {
            enabled: true,
            abstained: false,
            answered: true,
            max_hops: cfg.max_hops,
            header_style: ViewportHeaderStyle::CalmCloseness.as_str(),
            min_z: cfg.min_z,
            winning_hop: outcome.winning_hop,
            hops: outcome
                .hops
                .iter()
                .map(|h| DirectPagingHopSummary {
                    hop: h.hop_one_based,
                    total_hops: h.total_hops,
                    session_id: h.session_id.clone(),
                    page: "pack1:s1.txt@SHARP".into(),
                    z_score: h.z_score,
                    tier: h.tier.as_str(),
                    header: h.header.clone(),
                    is_swap: h.is_swap,
                    refused: h.refused,
                    op_us: h.op_us,
                    tokens_saved: 42,
                    line_span: h.line_span,
                })
                .collect(),
        };
        let encoded = summary.to_json().to_json_string();
        assert!(encoded.contains("\"enabled\":true"));
        assert!(encoded.contains("\"winning_hop\":1"));
        assert!(encoded.contains("\"hops_used\":2"));
        assert!(encoded.contains("\"header_style\":\"calm_closeness\""));
        assert!(encoded.contains("\"line_label\":\"lines 10-12 of 40\""));

        // RFC 8259 JSON escaping check for tab summary
        let tab_json = tab_cursor_to_json(
            &TabCursor {
                session_id: "pack1:a\"b\\c\nd.txt".into(),
                byte_start: 10,
                byte_end: 50,
                doc_len: 100,
                window_bytes: 40,
                line_span: Some(LineSpan {
                    start_line: 2,
                    end_line: 5,
                    total_lines: 12,
                }),
                date: Some("2026-12-30".into()),
                label: Some("a\"b\\c\nd.txt".into()),
                last_z_score: Some(2.8),
            },
            true,
        )
        .to_json_string();
        assert!(super::super::json::parse_json(&tab_json).is_ok());
        assert!(tab_json.contains("\"active\":true"));
        assert!(tab_json.contains("\"line_label\":\"lines 2-5 of 12\""));
    }

    #[test]
    fn resolve_tab_selector_prefers_exact_label_over_suffix() {
        use super::resolve_tab_selector;
        use anamnesis_v2::TabCursor;

        let make = |sid: &str, label: &str| TabCursor {
            session_id: sid.into(),
            byte_start: 0,
            byte_end: 10,
            doc_len: 10,
            window_bytes: 10,
            line_span: None,
            date: None,
            label: Some(label.into()),
            last_z_score: None,
        };
        let t1 = make("pack1:notes.md", "notes.md");
        let t2 = make("pack1:old_notes.md", "old_notes.md");
        let t3 = make("pack2:dir/guide.md", "dir/guide.md");
        let open = vec![&t1, &t2, &t3];
        // Exact index
        assert_eq!(resolve_tab_selector(&open, "2").unwrap(), "pack1:old_notes.md");
        // Exact session_id
        assert_eq!(resolve_tab_selector(&open, "pack1:notes.md").unwrap(), "pack1:notes.md");
        // Exact label beats suffix match against old_notes.md (A1-M2)
        assert_eq!(resolve_tab_selector(&open, "notes.md").unwrap(), "pack1:notes.md");
        // Delimited suffix match works
        assert_eq!(resolve_tab_selector(&open, "guide.md").unwrap(), "pack2:dir/guide.md");
        // Undelimited partial suffix does not match
        assert!(resolve_tab_selector(&open, "tes.md").is_err());
    }

    #[test]
    fn loom_gated_direct_paging_never_records_global_tab() {
        use super::should_record_direct_paging_tab;
        // A2-H1: only ungated answered direct-paging turns update global ViewportTabSet.
        assert!(should_record_direct_paging_tab(true, false));
        assert!(!should_record_direct_paging_tab(true, true));
        assert!(!should_record_direct_paging_tab(false, false));
        assert!(!should_record_direct_paging_tab(false, true));
    }

    #[test]
    fn adjust_tab_span_handles_utf8_eof_growth_monotonically() {
        use super::adjust_tab_span_for_len;
        use anamnesis_v2::TabCursor;

        let base = "alpha line\nbeta line with café and 日本語\n";
        let appended = "alpha line\nbeta line with café and 日本語\ngamma appended row — 🚀✨\ndelta final line\n";
        let cursor = TabCursor {
            session_id: "utf8-log".into(),
            byte_start: 11,
            byte_end: base.len(),
            doc_len: base.len(),
            window_bytes: 40,
            line_span: None,
            date: None,
            label: Some("utf8.log".into()),
            last_z_score: None,
        };
        let (s, e, win, span) = adjust_tab_span_for_len(&cursor, appended.as_bytes(), true);
        assert!(s >= cursor.byte_start, "start retreated: {s} < {}", cursor.byte_start);
        assert!(e > cursor.byte_end, "end did not advance after EOF append: {e} <= {}", cursor.byte_end);
        assert!(appended.is_char_boundary(s) && appended.is_char_boundary(e), "split UTF-8 codepoint!");
        assert!(win >= e.saturating_sub(s));
        assert!(span.is_some());
    }

    #[test]
    fn passport_layer_parity_rejects_mismatched_and_untagged_spines() {
        assert_eq!(super::parse_spine_layer("model:abc123:L12"), Some(12));
        assert_eq!(super::parse_spine_layer("model:abc123:L9"), Some(9));
        assert_eq!(super::parse_spine_layer("model:abc123"), None);
        assert_eq!(super::parse_spine_layer("model:abc123:Lbad"), None);

        assert!(super::passport_matches_layer("model:abc123:L12", 12));
        assert!(!super::passport_matches_layer("model:abc123:L23", 12));
        assert!(!super::passport_matches_layer("model:abc123:L18", 9));
        assert!(!super::passport_matches_layer("model:abc123", 12));
    }

    #[test]
    fn leading_close_think_filter_strips_prefix_only() {
        use super::LeadingCloseThinkFilter;
        // Single-token leading </think>\n\n
        let mut f1 = LeadingCloseThinkFilter::new();
        assert_eq!(f1.push("</think>\n\nThe tracking code is T15005."), "The tracking code is T15005.");
        assert_eq!(f1.finish(), "");

        // Split across multiple streamed tokens
        let mut f2 = LeadingCloseThinkFilter::new();
        let mut acc = String::new();
        for tok in ["</", "think", ">", "\n", "\n", "Answer", ": ", "ok"] {
            acc.push_str(&f2.push(tok));
        }
        acc.push_str(&f2.finish());
        assert_eq!(acc, "Answer: ok");

        // Normal answer untouched
        let mut f3 = LeadingCloseThinkFilter::new();
        assert_eq!(f3.push("The code is T61761."), "The code is T61761.");
        assert_eq!(f3.finish(), "");

        // Mid-text </think> (e.g. code snippet) untouched
        let mut f4 = LeadingCloseThinkFilter::new();
        assert_eq!(f4.push("Tag literal: </think>"), "Tag literal: </think>");
        assert_eq!(f4.finish(), "");

        // Partial prefix ending at EOF is flushed cleanly
        let mut f5 = LeadingCloseThinkFilter::new();
        assert_eq!(f5.push("</th"), "");
        assert_eq!(f5.finish(), "</th");
    }
}
