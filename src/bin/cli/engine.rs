use super::{
    catalog::{Library, Mounts},
    json::JsonValue as J,
    scratch,
    tap::Tap,
    Options, Result,
};
use fovea_kv::{Config, FoveaKv, GenConfig, StopReason, FOVEA_KV_CAP_NOPE_DIMMER};
use std::{
    path::Path,
    time::{Duration, Instant},
};
#[path = "profile.rs"]
mod profile;
pub type Messages = Vec<(String, String)>;
pub struct Engine {
    pub turns: u64,
    pub saved: u64,
    pub last_pages: Vec<String>,
    pub sources: Vec<(std::path::PathBuf, bool)>,
    pub kv: FoveaKv,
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

impl Engine {
    pub fn open(opts: Options) -> Result<Self> {
        let template = super::tap::metadata_string(&opts.model, "tokenizer.chat_template")?;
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
        cfg.band1_max_slots = 3;
        let delta = profile::apply(&mut cfg, &opts.profiles_dir)?;
        let mut kv = FoveaKv::open(&cfg)?;
        let nope = opts.nope || kv.arch_info()?.is_nope;
        if nope && kv.backend_caps() & FOVEA_KV_CAP_NOPE_DIMMER == 0 {
            return Err("NoPE -beta dimming requires a dimmer-capable backend such as dory2; the loaded GGUF backend lacks FOVEA_KV_CAP_NOPE_DIMMER".into());
        }
        let fds = anamnesis_v2::count_open_nvidia_fds();
        if cfg.ngl == 0 && (fds != 0 || kv.model_info()?.open_nvidia_fds != 0) {
            return Err("CPU mode found open NVIDIA descriptors".into());
        }
        eprintln!(
            "[model] {} open_nvidia_fds={fds}",
            super::ui::safe(&opts.model)
        );
        kv.set_sinks_text(&sink(&opts.system, opts.python))?;
        let mut lib = Library::default();
        for dir in &opts.index {
            lib.index(&mut kv, Path::new(dir))?;
        }
        for pack in &opts.packs {
            lib.pack(Path::new(pack))?;
        }
        let tap = opts
            .tap
            .as_ref()
            .map(|p| Tap::new(p, &opts.model, kv.model_info()?))
            .transpose()?;
        Ok(Self {
            turns: 0,
            saved: 0,
            last_pages: Vec::new(),
            sources: Vec::new(),
            assistant_prefix,
            kv,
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
        let answer = self.generate(messages, tools, budget, emit);
        let reset = self.kv.stream_reset();
        let answer = answer?;
        reset?;
        self.turns += 1;
        self.saved += u64::from(answer.mount.saved);
        self.last_pages = answer.mount.pages.clone();
        Ok(answer)
    }
    fn generate(
        &mut self,
        messages: &[(String, String)],
        tools: Option<&J>,
        budget: u32,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Answer> {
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
        let mount = self.lib.mount(&mut self.kv, &q.1, self.delta, self.nope)?;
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
        Ok(Answer {
            text: final_text,
            mount,
            prompt: prompt_tokens,
            tokens,
            speed: tokens as f64 / elapsed.as_secs_f64().max(f64::EPSILON),
            finish,
        })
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
    use super::{assistant_prefix_from_template, PLAIN};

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
