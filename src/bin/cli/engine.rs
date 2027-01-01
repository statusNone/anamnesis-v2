use super::{
    backend_lib,
    catalog::{GateReport, Library, Mounts},
    json::JsonValue as J,
    loom::{
        compute_step_logprob, ChoiceLogprobs, CompletionRequest, FocusMode, HoldbackBuffer,
        MemoryGate, RecallMode, StepLogprob,
    },
    scratch,
    tap::Tap,
    Options, Result,
};
use fovea_kv::{
    ArchKind, Config, FoveaKv, GenConfig, StopReason, FOVEA_KV_CAP_ELASTIC_LOOPS,
    FOVEA_KV_CAP_NOPE_DIMMER,
};

/// Minimal shared position-0 sink conditioned identically in Band-1 and Band-2
/// on sink-sensitive spines so `prefix_len = 0` never turns `[` into a rogue sink.
const NEUTRAL_RAW_SINK: &str = "\n";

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
    path::Path,
    time::{Duration, Instant},
};
#[path = "profile.rs"]
mod profile;
pub type Messages = Vec<(String, String)>;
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

pub struct Engine {
    pub turns: u64,
    pub saved: u64,
    pub last_pages: Vec<String>,
    pub sources: Vec<(std::path::PathBuf, bool)>,
    pub kv: FoveaKv,
    // Field order invariant: `kv` MUST precede `_backend_lib` so `FoveaKv::drop`
    // (`vtable.destroy`) always runs before `LoadedBackendLib::drop` (`dlclose`).
    _backend_lib: Option<backend_lib::LoadedBackendLib>,
    pub lib: Library,
    pub opts: Options,
    pub tap: Option<Tap>,
    assistant_prefix: &'static str,
    delta: i32,
    nope: bool,
}
pub struct Answer {
    pub text: String,
    pub mount: Mounts,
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
    pub report: GateReport,
}

impl Engine {
    pub fn backend_lib_display(&self) -> Option<&str> {
        self._backend_lib
            .as_ref()
            .and_then(|l| l.path.to_str())
            .or(self.opts.backend_lib.as_deref())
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
                Ok("" | "NoDevFiles")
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
        let delta = if using_backend_lib {
            0
        } else {
            profile::apply(&mut cfg, &opts.profiles_dir)?
        };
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
                "[model] {} backend={} backend_lib={} open_nvidia_fds={fds}",
                super::ui::safe(&opts.model),
                super::ui::safe(&backend_name),
                super::ui::path(lib_path)
            );
        } else {
            eprintln!(
                "[model] {} open_nvidia_fds={fds}",
                super::ui::safe(&opts.model)
            );
        }
        slot.kv_mut().set_sinks_text(&sink(&opts.system, opts.python))?;
        let mut lib = Library::default();
        for dir in &opts.index {
            lib.index(slot.kv_mut(), Path::new(dir))?;
        }
        for pack in &opts.packs {
            lib.pack(Path::new(pack))?;
        }
        let tap = opts
            .tap
            .as_ref()
            .map(|p| {
                let fallback = using_backend_lib.then_some(backend_name.as_str());
                Tap::new(p, &opts.model, slot.kv().model_info()?, fallback)
            })
            .transpose()?;
        let (kv, _backend_lib) = slot.into_parts();
        Ok(Self {
            turns: 0,
            saved: 0,
            last_pages: Vec::new(),
            sources: Vec::new(),
            assistant_prefix,
            kv,
            _backend_lib,
            lib,
            opts,
            tap,
            delta,
            nope,
        })
    }
    pub fn turn(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Answer> {
        let answer = self.generate(messages, tools, budget, None, emit);
        let reset = self.kv.stream_reset();
        let (answer, _) = answer?;
        reset?;
        self.turns += 1;
        self.saved += u64::from(answer.mount.saved);
        self.last_pages = answer.mount.pages.clone();
        Ok(answer)
    }
    pub fn turn_gated(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        gate: &MemoryGate,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<(Answer, GateReport)> {
        let res = self.generate(messages, tools, budget, Some(gate), emit);
        let reset = self.kv.stream_reset();
        let clear = self.kv.pool_clear();
        let (answer, report) = res?;
        reset?;
        clear?;
        let report = report.ok_or("missing gate report for gated turn")?;
        self.turns += 1;
        self.saved += u64::from(answer.mount.saved);
        self.last_pages = answer.mount.pages.clone();
        Ok((answer, report))
    }
    pub fn complete_raw(
        &mut self,
        req: &CompletionRequest,
        gate: &MemoryGate,
        mut emit: impl FnMut(usize, &str, &[StepLogprob], Option<&'static str>) -> Result<()>,
    ) -> Result<RawCompletion> {
        let res = self.complete_raw_inner(req, gate, &mut emit);
        let reset = self.kv.stream_reset();
        let clear = self.kv.pool_clear();
        let out = res?;
        reset?;
        clear?;
        self.turns += 1;
        self.saved += u64::from(out.mount.saved);
        self.last_pages = out.mount.pages.clone();
        Ok(out)
    }
    fn complete_raw_inner(
        &mut self,
        req: &CompletionRequest,
        gate: &MemoryGate,
        emit: &mut impl FnMut(usize, &str, &[StepLogprob], Option<&'static str>) -> Result<()>,
    ) -> Result<RawCompletion> {
        self.kv.stream_reset()?;
        self.kv.pool_clear()?;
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
        let may_mount = gate.recall != RecallMode::Off
            && (gate.recall == RecallMode::Auto
                || gate.mounts.iter().any(|m| m.focus != FocusMode::Off));
        // Keep raw completions 100% unwrapped when no Band-1 pages will be mounted
        // or on pure-GQA RoPE spines. On sink-sensitive spines (NoPE/dimmer/hybrid/SWA),
        // share a minimal neutral sink between Band-1 encoding and Band-2 so
        // prefix_len=0 never promotes `[` to a colliding position-0 attention sink.
        let mut sink_len = if sink_sensitive && may_mount {
            self.kv.set_sinks_text(NEUTRAL_RAW_SINK)?
        } else {
            self.kv.set_sinks_text("")?
        };
        let gated = self
            .lib
            .mount_gated(&mut self.kv, &req.prompt, self.delta, self.nope, gate)?;
        if sink_len > 0 && gated.mount.skipped {
            sink_len = self.kv.set_sinks_text("")?;
        }
        let prompt_tokens =
            u64::from(sink_len) + self.kv.tokenize(&req.prompt, false)?.len() as u64;
        let mut choices = Vec::with_capacity(req.n);
        let mut total_gen_tokens = 0u64;
        let base_offset = if req.echo { req.prompt.len() } else { 0 };
        for choice_idx in 0..req.n {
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
            if req.max_tokens > 0 {
                // Reuse the exact same resolved Band-1 mount state across all sibling continuations.
                self.kv.stream_begin(&req.prompt)?;
                let mut pending = Vec::new();
                let mut pending_lps: Vec<StepLogprob> = Vec::new();
                let mut holdback = HoldbackBuffer::default();
                let mut generated = String::new();
                let seed_base = 1337u64.wrapping_add((choice_idx as u64).wrapping_mul(1_000_003));
                let mut stopped_by_seq = false;
                while tokens < u64::from(req.max_tokens) {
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
            total_gen_tokens += tokens;
            choices.push(RawChoice {
                index: choice_idx,
                text,
                finish,
                logprobs: choice_lp,
            });
        }
        Ok(RawCompletion {
            choices,
            prompt_tokens,
            completion_tokens: total_gen_tokens,
            mount: gated.mount,
            report: gated.report,
        })
    }
    fn generate(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        gate: Option<&MemoryGate>,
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
        self.kv.stream_reset()?;
        self.kv.pool_clear()?;
        let sink_len = self.kv.set_sinks_text(&sink(&system, local_python))?;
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
        prompt.push_str(self.assistant_prefix);
        let mut prompt_tokens =
            u64::from(sink_len) + self.kv.tokenize(&prompt, false)?.len() as u64;
        self.kv.stream_begin(&prompt)?;
        let mut tokens = 0;
        let mut elapsed = Duration::ZERO;
        let mut rounds = 0;
        let mut finish = "length";
        let final_text = loop {
            let mut text = String::new();
            let mut pending = Vec::new();
            while tokens < u64::from(budget) {
                let logits = if self.tap.is_some() {
                    self.kv.get_logits()?
                } else {
                    Vec::new()
                };
                let cfg = GenConfig {
                    max_tokens: 1,
                    temperature: self.opts.temp,
                    top_p: self.opts.top_p,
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
                        tap.token(id, &g, &logits, self.opts.temp)?;
                    }
                    pending.push(id);
                    let s = self.kv.detokenize(&pending)?;
                    if !s.ends_with('\u{fffd}') {
                        emit(&s)?;
                        text.push_str(&s);
                        pending.clear();
                    }
                }
                if g.stop_reason != StopReason::MaxTokens || g.token_ids.is_empty() {
                    if g.stop_reason == StopReason::Eog || g.stop_reason == StopReason::StopSeq {
                        finish = "stop";
                    }
                    break;
                }
            }
            if !pending.is_empty() {
                let s = self.kv.detokenize(&pending)?;
                emit(&s)?;
                text.push_str(&s);
            }
            if !local_python {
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
        Ok((
            Answer {
                text: final_text,
                mount,
                prompt: prompt_tokens,
                tokens,
                speed: tokens as f64 / elapsed.as_secs_f64().max(f64::EPSILON),
                finish,
            },
            gate_report,
        ))
    }
}
const PLAIN: &str = "<|im_start|>assistant\n";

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
}
