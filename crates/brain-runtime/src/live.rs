//! Always-on Live Multimodal Agent, backends (`GeminiLiveBackend`,
//! `OpenAIRealtimeBackend`, `QwenOmniBackend`, `FakeLiveBackend`), and
//! AX-first target `Resolver`.
//!
//! Port of `freefall/live/{base,fake,gemini,openai,qwen,resolve,agent}.py`.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use freefall_brain_audio::utterance::is_stop;
use freefall_brain_common::capture::FrameRing;
use freefall_brain_common::clock::SessionClock;
use freefall_brain_common::config::{FreefallConfig, split_spec};
use freefall_brain_common::types::{Frame, ToolSpec};
use freefall_brain_providers::{
    CoordinateSpace, Decider, DecisionInput, DecisionQuestion, Frame as ProviderFrame,
    Message as ProviderMessage, PlanRequest, PlannerProvider, ProviderError,
};
use freefall_lines::commands::{GRID, POINTER, Parsed, grid_to_frame, parse_line};
use freefall_lines::draw;
use futures_util::{SinkExt, StreamExt};
use image::GenericImageView;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{Mutex as AsyncMutex, mpsc};
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use url::Url;

/// Maximum lines accepted in one `act` tool call.
pub const ACT_LINE_LIMIT: usize = 12;
/// Agent output PCM16 mono sample rate.
pub const OUT_RATE: u32 = 24_000;
/// Pixel tolerance around previously resolved refs for raw coordinates in `act`.
pub const RAW_TOLERANCE_PX: i64 = 16;
pub const BARGED_IN: &str = "stopped: the user started talking over you";
pub const HEARD_STOP: &str = "refused: the user said stop; nothing runs until they ask again";
pub const QUEUED_AFTER_DENY: &str = "skipped: an earlier action was denied, so this one did not run";

/// Live session system prompt.
pub fn live_prompt(windows: bool) -> String {
    let machine = if windows { "Windows PC" } else { "Mac" };
    let modifier = if windows { "ctrl" } else { "cmd" };
    format!(
        "You are Freefall, a voice and screen assistant on the user's {machine}. You hear the user live and see their screen as a video (about one frame per second; the newest frame is the current screen).\n\
\n\
Act with tools as soon as the request is clear, even mid-sentence; harmless steps need no permission. Keep spoken replies to a few words and never read out coordinates.\n\
\n\
Tools:\n\
- act(lines): run Freefall command lines in order, one per item:\n\
    click @\"target\"    double @\"target\"    move @\"target\"    scroll @\"target\" 0 5\n\
    type \"text\"        press enter         press {modifier}+a       wait 300\n\
  @\"target\" is a short description of a visible element (\"search field\", \"Search button\", \"second result\"); Freefall locates it. A ref from find (@t1) also works. Never write pixel coordinates.\n\
  To fill a field: click @\"the field\", then type \"text\", then press enter if it should submit.\n\
- find(target): check whether an element exists and where; returns a ref like t1.\n\
- check(question): yes/no question about the current screen, answered by a fast verifier. Use it to confirm an outcome instead of guessing.\n\
- say(text): show a short message on screen (for things the user must read).\n\
- draw(lines): draw on the user's screen to show where, never acting, one line per item:\n\
    circle @\"target\" 30    step 1 @\"target\" \"Type here\"    label @\"target\" \"This one\"    arrow 40 40 @\"target\"\n\
    answer \"a written answer with details\"    clear\n\
  @\"target\" becomes the target's centre. Drawings fade after a few seconds; Esc clears them.\n\
- task(op, text): op \"delegate\" hands long or multi-app jobs to the planner (it works while you keep talking; you get a note when it ends), \"add\" notes a task for later, \"status\" lists tasks, \"stop\" stops the delegated job.\n\
\n\
If a tool fails, fix it or tell the user in a few words. If the user corrects you, follow the correction. Spelled letters (\"J E V\") mean that exact word."
    )
}

/// Tool definitions advertised to live multimodal backends.
pub fn live_tools() -> Vec<ToolSpec> {
    fn spec(name: &str, description: &str, params: Value) -> ToolSpec {
        ToolSpec {
            name: name.to_string(),
            description: description.to_string(),
            parameters: params.as_object().cloned().unwrap_or_default(),
        }
    }
    vec![
        spec(
            "act",
            "Run Freefall command lines in order (click @\"target\", type \"text\", press KEY, scroll, wait). Use @\"description\" or a find ref instead of coordinates.",
            json!({
                "type": "object",
                "properties": {
                    "lines": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": format!("One command per item, at most {ACT_LINE_LIMIT} per call.")
                    }
                },
                "required": ["lines"]
            }),
        ),
        spec(
            "find",
            "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.",
            json!({
                "type": "object",
                "properties": { "target": { "type": "string" } },
                "required": ["target"]
            }),
        ),
        spec(
            "check",
            "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.",
            json!({
                "type": "object",
                "properties": { "question": { "type": "string" } },
                "required": ["question"]
            }),
        ),
        spec(
            "say",
            "Show a short message to the user on screen.",
            json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            }),
        ),
        spec(
            "draw",
            "Draw on the user's screen to show where (circle, arrow, step badge, label, answer card, clear). Never acts. Use @\"description\" for a place.",
            json!({
                "type": "object",
                "properties": {
                    "lines": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "One draw line per item."
                    }
                },
                "required": ["lines"]
            }),
        ),
        spec(
            "task",
            "Task list and delegation. op: delegate (planner runs a long job in the background), add, status, stop.",
            json!({
                "type": "object",
                "properties": {
                    "op": { "type": "string", "enum": ["delegate", "add", "status", "stop"] },
                    "text": { "type": "string" }
                },
                "required": ["op"]
            }),
        ),
    ]
}

// ------------------------------------------------------------------ Usage & Events

/// Token counts by modality, summed over a live session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub in_text: u64,
    pub in_audio: u64,
    pub in_image: u64,
    pub out_text: u64,
    pub out_audio: u64,
}

impl Usage {
    pub fn add(&mut self, other: &Usage) {
        self.in_text += other.in_text;
        self.in_audio += other.in_audio;
        self.in_image += other.in_image;
        self.out_text += other.out_text;
        self.out_audio += other.out_audio;
    }

    pub fn total(&self) -> u64 {
        self.in_text + self.in_audio + self.in_image + self.out_text + self.out_audio
    }

    pub fn cost(&self, model: &str) -> f64 {
        let (it, ia, ii, ot, oa) = match model {
            "gemini-live-1" | "gemini-4-live" => (0.75, 3.00, 1.00, 4.50, 12.00),
            "gemini-live-duplex-1" => (1.50, 0.0, 0.0, 7.50, 0.0),
            "gpt-realtime-2.1" => (4.00, 32.00, 5.00, 24.00, 64.00),
            "gpt-realtime-2.1-mini" => (0.60, 10.00, 0.80, 2.40, 20.00),
            "qwen3.8-omni-flash-realtime" => (0.23, 0.93, 0.23, 0.70, 1.87),
            _ => return 0.0,
        };
        (self.in_text as f64 * it
            + self.in_audio as f64 * ia
            + self.in_image as f64 * ii
            + self.out_text as f64 * ot
            + self.out_audio as f64 * oa)
            / 1e6
    }
}

pub fn per_minute_cost(model: &str) -> f64 {
    if model == "gemini-live-duplex-1" {
        0.105
    } else {
        0.0
    }
}

/// Kind of event emitted by a [`LiveBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveEventKind {
    TranscriptIn,
    TranscriptOut,
    AudioOut,
    ToolCall,
    ToolCancel,
    Interrupted,
    Activity,
    TurnComplete,
    Usage,
    Error,
    Closed,
}

/// One event emitted from a realtime multimodal backend.
#[derive(Debug, Clone)]
pub struct LiveEvent {
    pub kind: LiveEventKind,
    pub text: String,
    pub is_final: bool,
    pub call_id: String,
    pub name: String,
    pub args: Value,
    pub audio: Vec<u8>,
    pub active: bool,
    pub usage: Option<Usage>,
}

impl LiveEvent {
    pub fn simple(kind: LiveEventKind) -> Self {
        Self {
            kind,
            text: String::new(),
            is_final: false,
            call_id: String::new(),
            name: String::new(),
            args: Value::Object(Map::new()),
            audio: Vec::new(),
            active: false,
            usage: None,
        }
    }
}

/// Linear resample of mono PCM16LE bytes.
pub fn resample_pcm16(pcm: &[u8], src: u32, dst: u32) -> Vec<u8> {
    if src == dst || pcm.len() < 2 || src == 0 || dst == 0 {
        return pcm.to_vec();
    }
    let samples: Vec<i16> = pcm
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let n = samples.len();
    let m = ((n as f64 * dst as f64 / src as f64) as usize).max(1);
    let ratio = src as f64 / dst as f64;
    let mut out = Vec::with_capacity(m * 2);
    for i in 0..m {
        let x = i as f64 * ratio;
        let j = x as usize;
        let frac = x - j as f64;
        let s0 = samples[j.min(n - 1)] as f64;
        let s1 = samples[(j + 1).min(n - 1)] as f64;
        let val = (s0 + (s1 - s0) * frac).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

/// Cheap RMS energy check on PCM16LE audio.
pub fn voiced(pcm: &[u8], threshold: f64) -> bool {
    let slice = &pcm[..pcm.len().min(4800)];
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for chunk in slice.chunks_exact(2).step_by(4) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        sum += s * s;
        count += 1;
    }
    if count == 0 {
        return false;
    }
    (sum / count as f64).sqrt() / 32768.0 > threshold
}

/// Compute `(changed_fraction, bounding_box)` between two frames.
pub fn diff_box(
    prev: Option<&image::DynamicImage>,
    cur: &image::DynamicImage,
    threshold: u8,
) -> (f64, Option<(u32, u32, u32, u32)>) {
    let (cw, ch) = cur.dimensions();
    if let Some(p) = prev {
        if p.dimensions() != (cw, ch) {
            return (1.0, Some((0, 0, cw, ch)));
        }
    } else {
        return (1.0, Some((0, 0, cw, ch)));
    }
    let p = prev.unwrap();
    let w = 160u32;
    let h = ((ch as f64 * w as f64 / cw.max(1) as f64).round() as u32).max(1);
    let a = p.grayscale().resize_exact(w, h, FilterType::Nearest).to_luma8();
    let b = cur.grayscale().resize_exact(w, h, FilterType::Nearest).to_luma8();

    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            let diff = a.get_pixel(x, y).0[0].abs_diff(b.get_pixel(x, y).0[0]);
            if diff > threshold {
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if !any {
        return (0.0, None);
    }
    let sx = cw as f64 / w as f64;
    let sy = ch as f64 / h as f64;
    let full = (
        (min_x as f64 * sx) as u32,
        (min_y as f64 * sy) as u32,
        ((max_x as f64 * sx) as u32 + 1).min(cw),
        ((max_y as f64 * sy) as u32 + 1).min(ch),
    );
    let frac = ((max_x - min_x) as f64 * (max_y - min_y) as f64) / (w as f64 * h as f64);
    (frac, Some(full))
}

fn trailing_group(text: &str) -> Option<&str> {
    if !text.ends_with(')') {
        return None;
    }
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    let mut quoted = false;
    for i in (0..bytes.len()).rev() {
        let c = bytes[i];
        if c == b'"' {
            let mut bs = 0usize;
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'\\' {
                bs += 1;
                j -= 1;
            }
            if bs % 2 == 0 {
                quoted = !quoted;
            }
        } else if quoted {
            continue;
        } else if c == b')' {
            depth += 1;
        } else if c == b'(' {
            depth -= 1;
            if depth == 0 {
                return Some(&text[i + 1..text.len() - 1]);
            }
        }
    }
    None
}

/// True when an `act` or `draw` result indicates denial by the safety gate or user.
pub fn act_denied(status: &str) -> bool {
    let t = status.trim();
    if t.starts_with("denied") {
        return true;
    }
    trailing_group(t).is_some_and(|g| g.starts_with("denied"))
}

/// True when an `act` result indicates that the line did not execute.
pub fn act_failed(status: &str) -> bool {
    let t = status.trim();
    if t.is_empty() || t == "no result" {
        return true;
    }
    let fail_prefixes = ["denied", "error", "skipped", "busy", "refused"];
    let Some(outcome) = trailing_group(t) else {
        return !t.ends_with("(ok)");
    };
    if outcome.starts_with("ok") {
        return false;
    }
    if let Some(rest) = outcome.strip_prefix("pointer ") {
        let kind = rest.split_whitespace().next().unwrap_or("").trim_end_matches(',');
        return !matches!(kind, "done" | "pressed");
    }
    if fail_prefixes.iter().any(|p| outcome.starts_with(p)) {
        return true;
    }
    !t.ends_with("(ok)")
}

// ------------------------------------------------------------------ LiveBackend trait

/// Realtime multimodal backend trait.
#[async_trait]
pub trait LiveBackend: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    fn max_fps(&self) -> f64 {
        1.0
    }
    fn burst_fps(&self) -> f64 {
        self.max_fps()
    }
    fn audio_rate(&self) -> u32 {
        24_000
    }
    fn prefers_crops(&self) -> bool {
        false
    }
    fn full_duplex(&self) -> bool {
        false
    }

    async fn connect(&self, system: &str, tools: &[ToolSpec]) -> Result<(), ProviderError>;
    async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError>;
    async fn send_frame(&self, frame: &Frame, note: &str) -> Result<bool, ProviderError>;
    async fn send_text(&self, text: &str) -> Result<(), ProviderError>;
    async fn send_tool_result(
        &self,
        call_id: &str,
        name: &str,
        result: &Value,
    ) -> Result<(), ProviderError>;
    async fn next_event(&self) -> Option<LiveEvent>;
    async fn close(&self) -> Result<(), ProviderError>;
}

// ------------------------------------------------------------------ FakeLiveBackend

/// Scripted offline live backend for deterministic tests and benches.
pub struct FakeLiveBackend {
    name: String,
    model: String,
    silence_s: f64,
    think_s: f64,
    script: Vec<Vec<(String, Value)>>,
    tx: mpsc::UnboundedSender<LiveEvent>,
    rx: AsyncMutex<mpsc::UnboundedReceiver<LiveEvent>>,
    state: Mutex<FakeLiveState>,
}

#[derive(Default)]
struct FakeLiveState {
    speaking: bool,
    quiet_s: f64,
    utterance: usize,
    calls: u64,
    pub frames_sent: usize,
    pub results: Vec<(String, Value)>,
    pub system: String,
    pub tools: Vec<String>,
}

impl FakeLiveBackend {
    pub fn fixture_script() -> Vec<Vec<(String, Value)>> {
        vec![
            vec![(
                "act".to_string(),
                json!({ "lines": ["click @\"search field\"", "type \"Jev\"", "press enter"] }),
            )],
            vec![
                (
                    "act".to_string(),
                    json!({ "lines": ["click @\"second result\""] }),
                ),
                (
                    "check".to_string(),
                    json!({ "question": "Is the second result opened?" }),
                ),
            ],
        ]
    }

    pub fn new(
        model: impl Into<String>,
        script: Option<Vec<Vec<(String, Value)>>>,
        silence_ms: u64,
        think_s: f64,
    ) -> Self {
        let model = model.into();
        let model = if model.is_empty() {
            "fixture".to_string()
        } else {
            model
        };
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            name: format!("fake:{model}"),
            model,
            silence_s: silence_ms as f64 / 1000.0,
            think_s,
            script: script.unwrap_or_else(Self::fixture_script),
            tx,
            rx: AsyncMutex::new(rx),
            state: Mutex::new(FakeLiveState::default()),
        }
    }

    pub fn push_event(&self, ev: LiveEvent) {
        let _ = self.tx.send(ev);
    }

    pub fn frames_sent(&self) -> usize {
        self.state.lock().unwrap().frames_sent
    }

    pub fn tool_results(&self) -> Vec<(String, Value)> {
        self.state.lock().unwrap().results.clone()
    }
}

#[async_trait]
impl LiveBackend for FakeLiveBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn burst_fps(&self) -> f64 {
        2.5
    }

    async fn connect(&self, system: &str, tools: &[ToolSpec]) -> Result<(), ProviderError> {
        let mut st = self.state.lock().unwrap();
        st.system = system.to_string();
        st.tools = tools.iter().map(|t| t.name.clone()).collect();
        Ok(())
    }

    async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        let dur = pcm.len() as f64 / 2.0 / rate.max(1) as f64;
        let is_voiced = voiced(pcm, 0.01);
        let trigger: Option<(usize, Vec<(String, Value)>)> = {
            let mut st = self.state.lock().unwrap();
            if is_voiced {
                if !st.speaking {
                    st.speaking = true;
                    let mut ev = LiveEvent::simple(LiveEventKind::Activity);
                    ev.active = true;
                    let _ = self.tx.send(ev);
                }
                st.quiet_s = 0.0;
                None
            } else if st.speaking {
                st.quiet_s += dur;
                if st.quiet_s >= self.silence_s {
                    st.speaking = false;
                    let utt = st.utterance;
                    st.utterance += 1;
                    let mut end_ev = LiveEvent::simple(LiveEventKind::Activity);
                    end_ev.active = false;
                    let _ = self.tx.send(end_ev);
                    let mut tx_ev = LiveEvent::simple(LiveEventKind::TranscriptIn);
                    tx_ev.text = format!("(utterance {})", utt + 1);
                    tx_ev.is_final = true;
                    let _ = self.tx.send(tx_ev);
                    let calls = self.script.get(utt).cloned().unwrap_or_default();
                    Some((utt, calls))
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some((_utt, calls)) = trigger {
            if self.think_s > 0.0 {
                tokio::time::sleep(Duration::from_secs_f64(self.think_s)).await;
            }
            for (name, args) in calls {
                let cid = {
                    let mut st = self.state.lock().unwrap();
                    st.calls += 1;
                    format!("call_{}", st.calls)
                };
                let mut ev = LiveEvent::simple(LiveEventKind::ToolCall);
                ev.call_id = cid;
                ev.name = name;
                ev.args = args;
                let _ = self.tx.send(ev);
            }
            let _ = self.tx.send(LiveEvent::simple(LiveEventKind::TurnComplete));
        }
        Ok(())
    }

    async fn send_frame(&self, _frame: &Frame, _note: &str) -> Result<bool, ProviderError> {
        self.state.lock().unwrap().frames_sent += 1;
        Ok(true)
    }

    async fn send_text(&self, _text: &str) -> Result<(), ProviderError> {
        let mut ev = LiveEvent::simple(LiveEventKind::TranscriptOut);
        ev.text = "ok".to_string();
        let _ = self.tx.send(ev);
        let _ = self.tx.send(LiveEvent::simple(LiveEventKind::TurnComplete));
        Ok(())
    }

    async fn send_tool_result(
        &self,
        _call_id: &str,
        name: &str,
        result: &Value,
    ) -> Result<(), ProviderError> {
        self.state
            .lock()
            .unwrap()
            .results
            .push((name.to_string(), result.clone()));
        let mut ev = LiveEvent::simple(LiveEventKind::Usage);
        ev.usage = Some(Usage::default());
        let _ = self.tx.send(ev);
        Ok(())
    }

    async fn next_event(&self) -> Option<LiveEvent> {
        self.rx.lock().await.recv().await
    }

    async fn close(&self) -> Result<(), ProviderError> {
        let _ = self.tx.send(LiveEvent::simple(LiveEventKind::Closed));
        Ok(())
    }
}

// ------------------------------------------------------------------ WebSocket Live Backends

/// Gemini Live API backend (`gemini-live:*`).
pub struct GeminiLiveBackend {
    name: String,
    model: String,
    api_key: String,
    base_url: String,
    silence_ms: Option<u64>,
    media_resolution: Option<String>,
    tx_out: AsyncMutex<Option<mpsc::UnboundedSender<String>>>,
    rx_ev: AsyncMutex<Option<mpsc::UnboundedReceiver<LiveEvent>>>,
    frames_sent: AtomicU64,
}

impl GeminiLiveBackend {
    pub const DEFAULT_BASE_URL: &'static str =
        "https://generativelanguage.googleapis.com/v1beta";

    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: Option<String>,
        silence_ms: Option<u64>,
    ) -> Result<Self, ProviderError> {
        let key = api_key
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| ProviderError::config("no Gemini API key (set GEMINI_API_KEY)"))?;
        let raw_model = model.into();
        let model = raw_model
            .strip_prefix("models/")
            .unwrap_or(&raw_model)
            .to_string();
        let model = if model.is_empty() {
            "gemini-live-1".to_string()
        } else {
            model
        };
        Ok(Self {
            name: format!("gemini-live:{model}"),
            model,
            api_key: key,
            base_url: base_url
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| Self::DEFAULT_BASE_URL.to_string()),
            silence_ms,
            media_resolution: Some("MEDIA_RESOLUTION_LOW".to_string()),
            tx_out: AsyncMutex::new(None),
            rx_ev: AsyncMutex::new(None),
            frames_sent: AtomicU64::new(0),
        })
    }

    pub fn ws_url(&self) -> String {
        let ws_base = self
            .base_url
            .trim_end_matches('/')
            .replacen("https://", "wss://", 1)
            .replacen("http://", "ws://", 1);
        let root = ws_base
            .strip_suffix("/v1beta")
            .unwrap_or(&ws_base);
        format!(
            "{root}/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={}",
            self.api_key
        )
    }

    pub fn usage_from(meta: &Value) -> Usage {
        let mut u = Usage::default();
        if let Some(arr) = meta.get("promptTokensDetails").and_then(|v| v.as_array()) {
            for d in arr {
                let n = d.get("tokenCount").and_then(|v| v.as_u64()).unwrap_or(0);
                match d.get("modality").and_then(|v| v.as_str()) {
                    Some("AUDIO") => u.in_audio += n,
                    Some("IMAGE" | "VIDEO") => u.in_image += n,
                    _ => u.in_text += n,
                }
            }
        } else {
            u.in_text += meta.get("promptTokenCount").and_then(|v| v.as_u64()).unwrap_or(0);
        }
        if let Some(arr) = meta.get("responseTokensDetails").and_then(|v| v.as_array()) {
            for d in arr {
                let n = d.get("tokenCount").and_then(|v| v.as_u64()).unwrap_or(0);
                if d.get("modality").and_then(|v| v.as_str()) == Some("AUDIO") {
                    u.out_audio += n;
                } else {
                    u.out_text += n;
                }
            }
        } else {
            u.out_text += meta
                .get("responseTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
        }
        u.out_text += meta
            .get("thoughtsTokenCount")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        u
    }

    async fn send_json(&self, payload: &Value) -> Result<(), ProviderError> {
        let guard = self.tx_out.lock().await;
        let tx = guard
            .as_ref()
            .ok_or_else(|| ProviderError::network("Gemini Live session is not connected"))?;
        let text = serde_json::to_string(payload).map_err(|e| ProviderError::new(e.to_string()))?;
        tx.send(text)
            .map_err(|_| ProviderError::network("Gemini Live send channel closed"))
    }
}

#[async_trait]
impl LiveBackend for GeminiLiveBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn audio_rate(&self) -> u32 {
        16_000
    }

    async fn connect(&self, system: &str, tools: &[ToolSpec]) -> Result<(), ProviderError> {
        let url = self.ws_url();
        let (ws, _) = tokio_tungstenite::connect_async(&url)
            .await
            .map_err(|e| ProviderError::network(format!("Gemini Live connect failed: {e}")))?;
        let (mut write, mut read) = ws.split();
        let (tx_out, mut rx_out) = mpsc::unbounded_channel::<String>();
        let (tx_ev, rx_ev) = mpsc::unbounded_channel::<LiveEvent>();

        let decls: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();
        let mut setup = json!({
            "model": format!("models/{}", self.model),
            "generationConfig": { "responseModalities": ["AUDIO"] },
            "systemInstruction": { "parts": [{ "text": system }] },
            "tools": [{ "functionDeclarations": decls }],
            "inputAudioTranscription": {},
        });
        if let Some(res) = &self.media_resolution {
            setup["generationConfig"]["mediaResolution"] = json!(res);
        }
        if let Some(ms) = self.silence_ms {
            setup["realtimeInputConfig"] = json!({
                "automaticActivityDetection": { "silenceDurationMs": ms }
            });
        }
        let setup_msg = serde_json::to_string(&json!({ "setup": setup }))
            .map_err(|e| ProviderError::new(e.to_string()))?;
        write
            .send(WsMessage::Text(setup_msg.into()))
            .await
            .map_err(|e| ProviderError::network(e.to_string()))?;

        tokio::spawn(async move {
            while let Some(txt) = rx_out.recv().await {
                if write.send(WsMessage::Text(txt.into())).await.is_err() {
                    break;
                }
            }
            let _ = write.close().await;
        });

        tokio::spawn(async move {
            while let Some(msg) = read.next().await {
                let raw = match msg {
                    Ok(WsMessage::Text(t)) => t.to_string(),
                    Ok(WsMessage::Binary(b)) => String::from_utf8_lossy(&b).to_string(),
                    Ok(WsMessage::Close(_)) => break,
                    Err(e) => {
                        let mut ev = LiveEvent::simple(LiveEventKind::Error);
                        ev.text = e.to_string();
                        let _ = tx_ev.send(ev);
                        break;
                    }
                    _ => continue,
                };
                let Ok(v) = serde_json::from_str::<Value>(&raw) else {
                    continue;
                };
                if let Some(call) = v.get("toolCall").and_then(|c| c.get("functionCalls")).and_then(|a| a.as_array()) {
                    for fc in call {
                        let mut ev = LiveEvent::simple(LiveEventKind::ToolCall);
                        ev.call_id = fc.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        ev.name = fc.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        ev.args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                        let _ = tx_ev.send(ev);
                    }
                }
                if let Some(sc) = v.get("serverContent") {
                    if let Some(tx) = sc.get("inputTranscription")
                        && let Some(text) = tx.get("text").and_then(|x| x.as_str())
                        && !text.is_empty()
                    {
                        let mut ev = LiveEvent::simple(LiveEventKind::TranscriptIn);
                        ev.text = text.to_string();
                        ev.is_final = tx.get("finished").and_then(|x| x.as_bool()).unwrap_or(false);
                        let _ = tx_ev.send(ev);
                    }
                    let interrupted = sc.get("interrupted").and_then(|x| x.as_bool()).unwrap_or(false);
                    if interrupted {
                        let _ = tx_ev.send(LiveEvent::simple(LiveEventKind::Interrupted));
                    }
                    if let Some(parts) = sc.get("modelTurn").and_then(|m| m.get("parts")).and_then(|p| p.as_array()) {
                        for part in parts {
                            if part.get("thought").and_then(|x| x.as_bool()).unwrap_or(false) {
                                continue;
                            }
                            if let Some(data) = part.get("inlineData").and_then(|i| i.get("data")).and_then(|d| d.as_str())
                                && let Ok(bytes) = BASE64.decode(data)
                            {
                                let mut ev = LiveEvent::simple(LiveEventKind::AudioOut);
                                ev.audio = bytes;
                                let _ = tx_ev.send(ev);
                            }
                            if !interrupted
                                && let Some(text) = part.get("text").and_then(|x| x.as_str())
                                && !text.is_empty()
                            {
                                let mut ev = LiveEvent::simple(LiveEventKind::TranscriptOut);
                                ev.text = text.to_string();
                                let _ = tx_ev.send(ev);
                            }
                        }
                    }
                    if sc.get("turnComplete").and_then(|x| x.as_bool()).unwrap_or(false) {
                        let _ = tx_ev.send(LiveEvent::simple(LiveEventKind::TurnComplete));
                    }
                }
                if let Some(meta) = v.get("usageMetadata") {
                    let mut ev = LiveEvent::simple(LiveEventKind::Usage);
                    ev.usage = Some(Self::usage_from(meta));
                    let _ = tx_ev.send(ev);
                }
            }
            let _ = tx_ev.send(LiveEvent::simple(LiveEventKind::Closed));
        });

        *self.tx_out.lock().await = Some(tx_out);
        *self.rx_ev.lock().await = Some(rx_ev);
        Ok(())
    }

    async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        let chunk = resample_pcm16(pcm, rate, self.audio_rate());
        self.send_json(&json!({
            "realtimeInput": {
                "mediaChunks": [{
                    "mimeType": format!("audio/pcm;rate={}", self.audio_rate()),
                    "data": BASE64.encode(chunk),
                }]
            }
        }))
        .await
    }

    async fn send_frame(&self, frame: &Frame, _note: &str) -> Result<bool, ProviderError> {
        self.send_json(&json!({
            "realtimeInput": {
                "mediaChunks": [{
                    "mimeType": "image/jpeg",
                    "data": frame.b64(),
                }]
            }
        }))
        .await?;
        self.frames_sent.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    async fn send_text(&self, text: &str) -> Result<(), ProviderError> {
        self.send_json(&json!({
            "clientContent": {
                "turns": [{ "role": "user", "parts": [{ "text": text }] }],
                "turnComplete": true,
            }
        }))
        .await
    }

    async fn send_tool_result(
        &self,
        call_id: &str,
        name: &str,
        result: &Value,
    ) -> Result<(), ProviderError> {
        self.send_json(&json!({
            "toolResponse": {
                "functionResponses": [{
                    "id": call_id,
                    "name": name,
                    "response": result,
                }]
            }
        }))
        .await
    }

    async fn next_event(&self) -> Option<LiveEvent> {
        let mut guard = self.rx_ev.lock().await;
        match guard.as_mut() {
            Some(rx) => rx.recv().await,
            None => None,
        }
    }

    async fn close(&self) -> Result<(), ProviderError> {
        *self.tx_out.lock().await = None;
        Ok(())
    }
}

/// OpenAI Realtime API backend (`openai-realtime:*`).
pub struct OpenAIRealtimeBackend {
    name: String,
    model: String,
    api_key: String,
    base_url: String,
    silence_ms: u64,
    speak: bool,
    tx_out: AsyncMutex<Option<mpsc::UnboundedSender<String>>>,
    rx_ev: AsyncMutex<Option<mpsc::UnboundedReceiver<LiveEvent>>>,
    images: AsyncMutex<Vec<String>>,
    seq: AtomicU64,
}

impl OpenAIRealtimeBackend {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: Option<String>,
        silence_ms: u64,
        speak: bool,
    ) -> Result<Self, ProviderError> {
        let key = api_key
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| ProviderError::config("no openai API key"))?;
        let model = model.into();
        let model = if model.is_empty() {
            "gpt-realtime-2.1".to_string()
        } else {
            model
        };
        Ok(Self {
            name: format!("openai-realtime:{model}"),
            model,
            api_key: key,
            base_url: base_url
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| "https://api.openai.com/v1".to_string())
                .trim_end_matches('/')
                .to_string(),
            silence_ms,
            speak,
            tx_out: AsyncMutex::new(None),
            rx_ev: AsyncMutex::new(None),
            images: AsyncMutex::new(Vec::new()),
            seq: AtomicU64::new(0),
        })
    }

    pub fn ws_url(&self) -> String {
        let base = self
            .base_url
            .replacen("https://", "wss://", 1)
            .replacen("http://", "ws://", 1);
        format!("{base}/realtime?model={}", self.model)
    }

    pub fn usage_from(u: &Value) -> Usage {
        let i = u.get("input_token_details");
        let o = u.get("output_token_details");
        let mut out = Usage {
            in_text: i.and_then(|v| v.get("text_tokens")).and_then(|v| v.as_u64()).unwrap_or(0),
            in_audio: i.and_then(|v| v.get("audio_tokens")).and_then(|v| v.as_u64()).unwrap_or(0),
            in_image: i.and_then(|v| v.get("image_tokens")).and_then(|v| v.as_u64()).unwrap_or(0),
            out_text: o.and_then(|v| v.get("text_tokens")).and_then(|v| v.as_u64()).unwrap_or(0),
            out_audio: o.and_then(|v| v.get("audio_tokens")).and_then(|v| v.as_u64()).unwrap_or(0),
        };
        if i.is_none() {
            out.in_text = u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        }
        if o.is_none() {
            out.out_text = u.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        }
        out
    }

    async fn send_json(&self, payload: &Value) -> Result<(), ProviderError> {
        let guard = self.tx_out.lock().await;
        let tx = guard
            .as_ref()
            .ok_or_else(|| ProviderError::network("Realtime WebSocket is not connected"))?;
        let text = serde_json::to_string(payload).map_err(|e| ProviderError::new(e.to_string()))?;
        tx.send(text)
            .map_err(|_| ProviderError::network("Realtime send channel closed"))
    }
}

#[async_trait]
impl LiveBackend for OpenAIRealtimeBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn max_fps(&self) -> f64 {
        0.5
    }

    fn burst_fps(&self) -> f64 {
        2.5
    }

    fn prefers_crops(&self) -> bool {
        true
    }

    async fn connect(&self, system: &str, tools: &[ToolSpec]) -> Result<(), ProviderError> {
        let url = self.ws_url();
        let mut req = url
            .into_client_request()
            .map_err(|e| ProviderError::config(e.to_string()))?;
        req.headers_mut().insert(
            "Authorization",
            format!("Bearer {}", self.api_key)
                .parse()
                .map_err(|_| ProviderError::config("invalid api key header"))?,
        );
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .map_err(|e| ProviderError::network(format!("OpenAI Realtime connect failed: {e}")))?;
        let (mut write, mut read) = ws.split();
        let (tx_out, mut rx_out) = mpsc::unbounded_channel::<String>();
        let (tx_ev, rx_ev) = mpsc::unbounded_channel::<LiveEvent>();

        let tool_defs: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();
        let update = json!({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": system,
                "output_modalities": if self.speak { vec!["audio"] } else { vec!["text"] },
                "audio": {
                    "input": {
                        "format": { "type": "audio/pcm", "rate": 24000 },
                        "turn_detection": {
                            "type": "server_vad",
                            "silence_duration_ms": self.silence_ms,
                            "create_response": true,
                            "interrupt_response": true,
                        },
                        "transcription": { "model": "gpt-4o-mini-transcribe" },
                    }
                },
                "tools": tool_defs,
                "tool_choice": "auto",
            }
        });
        write
            .send(WsMessage::Text(
                serde_json::to_string(&update).unwrap().into(),
            ))
            .await
            .map_err(|e| ProviderError::network(e.to_string()))?;

        tokio::spawn(async move {
            while let Some(txt) = rx_out.recv().await {
                if write.send(WsMessage::Text(txt.into())).await.is_err() {
                    break;
                }
            }
            let _ = write.close().await;
        });

        tokio::spawn(async move {
            while let Some(msg) = read.next().await {
                let raw = match msg {
                    Ok(WsMessage::Text(t)) => t.to_string(),
                    Ok(WsMessage::Close(_)) => break,
                    Err(e) => {
                        let mut ev = LiveEvent::simple(LiveEventKind::Error);
                        ev.text = e.to_string();
                        let _ = tx_ev.send(ev);
                        break;
                    }
                    _ => continue,
                };
                let Ok(v) = serde_json::from_str::<Value>(&raw) else {
                    continue;
                };
                match v.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                    "response.output_text.delta" | "response.output_audio_transcript.delta" => {
                        let mut ev = LiveEvent::simple(LiveEventKind::TranscriptOut);
                        ev.text = v.get("delta").and_then(|d| d.as_str()).unwrap_or("").to_string();
                        let _ = tx_ev.send(ev);
                    }
                    "response.output_audio.delta" => {
                        if let Some(d) = v.get("delta").and_then(|x| x.as_str())
                            && let Ok(bytes) = BASE64.decode(d)
                        {
                            let mut ev = LiveEvent::simple(LiveEventKind::AudioOut);
                            ev.audio = bytes;
                            let _ = tx_ev.send(ev);
                        }
                    }
                    "conversation.item.input_audio_transcription.delta" => {
                        let mut ev = LiveEvent::simple(LiveEventKind::TranscriptIn);
                        ev.text = v.get("delta").and_then(|d| d.as_str()).unwrap_or("").to_string();
                        let _ = tx_ev.send(ev);
                    }
                    "conversation.item.input_audio_transcription.completed" => {
                        let mut ev = LiveEvent::simple(LiveEventKind::TranscriptIn);
                        ev.text = v.get("transcript").and_then(|d| d.as_str()).unwrap_or("").to_string();
                        ev.is_final = true;
                        let _ = tx_ev.send(ev);
                    }
                    "input_audio_buffer.speech_started" => {
                        let mut ev = LiveEvent::simple(LiveEventKind::Activity);
                        ev.active = true;
                        let _ = tx_ev.send(ev);
                    }
                    "input_audio_buffer.speech_stopped" => {
                        let mut ev = LiveEvent::simple(LiveEventKind::Activity);
                        ev.active = false;
                        let _ = tx_ev.send(ev);
                    }
                    "response.output_item.done" => {
                        if let Some(item) = v.get("item")
                            && item.get("type").and_then(|t| t.as_str()) == Some("function_call")
                            && item.get("status").and_then(|s| s.as_str()) == Some("completed")
                        {
                            let raw_args = item.get("arguments").and_then(|a| a.as_str()).unwrap_or("{}");
                            let args = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({ "_raw": raw_args }));
                            let mut ev = LiveEvent::simple(LiveEventKind::ToolCall);
                            ev.call_id = item.get("call_id").and_then(|c| c.as_str()).unwrap_or("").to_string();
                            ev.name = item.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                            ev.args = args;
                            let _ = tx_ev.send(ev);
                        }
                    }
                    "response.done" => {
                        if let Some(resp) = v.get("response") {
                            if resp.get("status").and_then(|s| s.as_str()) == Some("cancelled") {
                                let _ = tx_ev.send(LiveEvent::simple(LiveEventKind::Interrupted));
                            }
                            if let Some(u) = resp.get("usage") {
                                let mut ev = LiveEvent::simple(LiveEventKind::Usage);
                                ev.usage = Some(Self::usage_from(u));
                                let _ = tx_ev.send(ev);
                            }
                        }
                        let _ = tx_ev.send(LiveEvent::simple(LiveEventKind::TurnComplete));
                    }
                    "error" => {
                        let mut ev = LiveEvent::simple(LiveEventKind::Error);
                        ev.text = v
                            .get("error")
                            .and_then(|e| e.get("message").or_else(|| e.get("code")))
                            .and_then(|m| m.as_str())
                            .unwrap_or("error")
                            .to_string();
                        let _ = tx_ev.send(ev);
                    }
                    _ => {}
                }
            }
            let _ = tx_ev.send(LiveEvent::simple(LiveEventKind::Closed));
        });

        *self.tx_out.lock().await = Some(tx_out);
        *self.rx_ev.lock().await = Some(rx_ev);
        Ok(())
    }

    async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        let chunk = resample_pcm16(pcm, rate, 24_000);
        self.send_json(&json!({
            "type": "input_audio_buffer.append",
            "audio": BASE64.encode(chunk),
        }))
        .await
    }

    async fn send_frame(&self, frame: &Frame, note: &str) -> Result<bool, ProviderError> {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let item_id = format!("img_{seq:06}");
        let mut content = vec![json!({ "type": "input_image", "image_url": frame.data_url() })];
        if !note.is_empty() {
            content.insert(0, json!({ "type": "input_text", "text": note }));
        }
        self.send_json(&json!({
            "type": "conversation.item.create",
            "item": { "id": item_id, "type": "message", "role": "user", "content": content }
        }))
        .await?;
        let mut imgs = self.images.lock().await;
        while imgs.len() >= 2 {
            let old = imgs.remove(0);
            let _ = self
                .send_json(&json!({ "type": "conversation.item.delete", "item_id": old }))
                .await;
        }
        imgs.push(item_id);
        Ok(true)
    }

    async fn send_text(&self, text: &str) -> Result<(), ProviderError> {
        self.send_json(&json!({
            "type": "conversation.item.create",
            "item": { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": text }] }
        }))
        .await?;
        self.send_json(&json!({ "type": "response.create" })).await
    }

    async fn send_tool_result(
        &self,
        call_id: &str,
        _name: &str,
        result: &Value,
    ) -> Result<(), ProviderError> {
        self.send_json(&json!({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": serde_json::to_string(result).unwrap_or_else(|_| "{}".into()),
            }
        }))
        .await?;
        self.send_json(&json!({ "type": "response.create" })).await
    }

    async fn next_event(&self) -> Option<LiveEvent> {
        let mut guard = self.rx_ev.lock().await;
        match guard.as_mut() {
            Some(rx) => rx.recv().await,
            None => None,
        }
    }

    async fn close(&self) -> Result<(), ProviderError> {
        *self.tx_out.lock().await = None;
        Ok(())
    }
}

/// Qwen Omni realtime backend (`qwen:*`, DashScope OpenAI-shaped realtime WS).
pub struct QwenOmniBackend {
    name: String,
    inner: OpenAIRealtimeBackend,
}

impl QwenOmniBackend {
    pub const DEFAULT_BASE_URL: &'static str = "https://dashscope-intl.aliyuncs.com/api-ws/v1";

    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: Option<String>,
        silence_ms: u64,
        speak: bool,
    ) -> Result<Self, ProviderError> {
        let model = model.into();
        let model = if model.is_empty() {
            "qwen3.8-omni-flash-realtime".to_string()
        } else {
            model
        };
        let inner = OpenAIRealtimeBackend::new(
            model.clone(),
            api_key,
            Some(
                base_url
                    .filter(|u| !u.is_empty())
                    .unwrap_or_else(|| Self::DEFAULT_BASE_URL.to_string()),
            ),
            silence_ms,
            speak,
        )?;
        Ok(Self {
            name: format!("qwen-realtime:{model}"),
            inner,
        })
    }
}

#[async_trait]
impl LiveBackend for QwenOmniBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn model(&self) -> &str {
        self.inner.model()
    }

    fn max_fps(&self) -> f64 {
        1.0
    }

    fn audio_rate(&self) -> u32 {
        16_000
    }

    fn prefers_crops(&self) -> bool {
        false
    }

    async fn connect(&self, system: &str, tools: &[ToolSpec]) -> Result<(), ProviderError> {
        self.inner.connect(system, tools).await
    }

    async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        let chunk = resample_pcm16(pcm, rate, 16_000);
        self.inner
            .send_json(&json!({
                "type": "input_audio_buffer.append",
                "audio": BASE64.encode(chunk),
            }))
            .await
    }

    async fn send_frame(&self, frame: &Frame, _note: &str) -> Result<bool, ProviderError> {
        self.inner
            .send_json(&json!({
                "type": "input_image_buffer.append",
                "image": frame.b64(),
            }))
            .await?;
        Ok(true)
    }

    async fn send_text(&self, text: &str) -> Result<(), ProviderError> {
        self.inner.send_text(text).await
    }

    async fn send_tool_result(
        &self,
        call_id: &str,
        name: &str,
        result: &Value,
    ) -> Result<(), ProviderError> {
        self.inner.send_tool_result(call_id, name, result).await
    }

    async fn next_event(&self) -> Option<LiveEvent> {
        self.inner.next_event().await
    }

    async fn close(&self) -> Result<(), ProviderError> {
        self.inner.close().await
    }
}

/// Instantiate a [`LiveBackend`] from a spec string (e.g. `"fake:fixture"`, `"gemini-live:gemini-live-1"`).
pub fn create_live_backend(
    spec: &str,
    cfg: &FreefallConfig,
    speak: bool,
) -> Result<Arc<dyn LiveBackend>, ProviderError> {
    let (vendor, model) = split_spec(spec);
    match vendor.as_str() {
        "fake" => Ok(Arc::new(FakeLiveBackend::new(
            model,
            None,
            cfg.live_silence_ms,
            0.0,
        ))),
        "gemini" | "gemini-live" => Ok(Arc::new(GeminiLiveBackend::new(
            model,
            cfg.api_key("gemini"),
            cfg.base_url("gemini").ok().filter(|u| !u.is_empty()),
            Some(cfg.live_silence_ms),
        )?)),
        "openai" | "openai-realtime" => Ok(Arc::new(OpenAIRealtimeBackend::new(
            model,
            cfg.api_key("openai"),
            cfg.base_url("openai").ok().filter(|u| !u.is_empty()),
            cfg.live_silence_ms,
            speak,
        )?)),
        "qwen" | "qwen-omni" | "dashscope" => Ok(Arc::new(QwenOmniBackend::new(
            model,
            cfg.api_key("dashscope"),
            cfg.base_url("dashscope").ok().filter(|u| !u.is_empty()),
            cfg.live_silence_ms,
            speak,
        )?)),
        other => Err(ProviderError::config(format!(
            "unknown live provider '{other}'; use gemini-live, openai-realtime, qwen, or fake"
        ))),
    }
}

// ------------------------------------------------------------------ AX-first Resolver

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Found {
    pub x: i64,
    pub y: i64,
    pub label: String,
    pub via: String,
    pub ms: f64,
    pub score: f64,
    pub role: String,
}

impl Found {
    pub fn as_value(&self) -> Value {
        json!({
            "x": self.x,
            "y": self.y,
            "label": self.label,
            "via": self.via,
            "ms": (self.ms * 10.0).round() / 10.0,
        })
    }
}

const TEXT_ROLES: &[&str] = &["AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "field", "combobox"];
const BUTTON_ROLES: &[&str] = &[
    "AXButton",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXCheckBox",
    "AXRadioButton",
    "AXTab",
    "AXMenuItem",
    "button",
    "link",
];
const INTERACTIVE_EXTRA: &[&str] = &[
    "AXCell",
    "AXRow",
    "AXMenuBarItem",
    "AXDisclosureTriangle",
    "AXImage",
    "AXStaticText",
];

fn is_interactive(role: &str) -> bool {
    TEXT_ROLES.contains(&role) || BUTTON_ROLES.contains(&role) || INTERACTIVE_EXTRA.contains(&role)
}

fn role_words(word: &str) -> Option<&'static [&'static str]> {
    match word {
        "field" | "box" | "input" | "textbox" | "searchbox" | "bar" => Some(TEXT_ROLES),
        "button" => Some(BUTTON_ROLES),
        "link" => Some(&["AXLink", "link"]),
        "checkbox" => Some(&["AXCheckBox"]),
        "tab" => Some(&["AXTab", "AXRadioButton"]),
        "menu" => Some(&["AXMenuItem", "AXMenuButton", "AXPopUpButton", "AXMenuBarItem"]),
        _ => None,
    }
}

fn ordinal_of(word: &str) -> Option<i32> {
    match word {
        "first" | "1st" => Some(1),
        "second" | "2nd" => Some(2),
        "third" | "3rd" => Some(3),
        "fourth" | "4th" => Some(4),
        "fifth" | "5th" => Some(5),
        "sixth" | "6th" => Some(6),
        "seventh" => Some(7),
        "eighth" => Some(8),
        "ninth" => Some(9),
        "tenth" => Some(10),
        "last" => Some(-1),
        _ => None,
    }
}

const STOP_WORDS: &[&str] = &[
    "the", "a", "an", "on", "in", "of", "to", "at", "for", "please", "that", "this", "it", "one",
    "item", "element", "named", "called", "labeled", "with", "list", "page", "screen", "window",
    "click", "open", "press", "tap",
];

/// Tokenize text into lowercase alphanumeric words with simple plural stripping.
pub fn words(text: &str) -> Vec<String> {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"[a-z0-9]+").unwrap());
    let low = text.to_lowercase();
    re.find_iter(&low)
        .map(|m| {
            let w = m.as_str();
            if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
                w[..w.len() - 1].to_string()
            } else {
                w.to_string()
            }
        })
        .collect()
}

pub fn candidate_text(c: &Value) -> String {
    ["title", "label", "placeholder", "id", "value"]
        .iter()
        .filter_map(|k| c.get(*k).and_then(|v| v.as_str()))
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn describe_candidate(c: &Value) -> String {
    let role = c.get("role").and_then(|v| v.as_str()).unwrap_or("");
    let name = ["title", "label", "placeholder", "id"]
        .iter()
        .filter_map(|k| c.get(*k).and_then(|v| v.as_str()))
        .find(|s| !s.is_empty())
        .unwrap_or("");
    format!("{role} '{name}'").trim().to_string()
}

pub fn score_candidate(target_words: &[String], roles: Option<&HashSet<&str>>, c: &Value) -> f64 {
    let cw: HashSet<String> = words(&candidate_text(c)).into_iter().collect();
    let mut s = if target_words.is_empty() {
        if roles.is_some() { 0.6 } else { 0.0 }
    } else {
        let hit = target_words
            .iter()
            .filter(|w| {
                cw.contains(w.as_str())
                    || cw
                        .iter()
                        .any(|x| x.len() > 2 && (x.starts_with(w.as_str()) || w.starts_with(x.as_str())))
            })
            .count();
        hit as f64 / target_words.len() as f64
    };
    let role = c.get("role").and_then(|v| v.as_str()).unwrap_or("");
    if let Some(rs) = roles {
        if rs.contains(role) {
            s += 0.3;
        } else {
            s *= 0.5;
        }
    }
    if role == "AXStaticText" {
        s *= 0.8;
    } else if !is_interactive(role) {
        s *= 0.6;
    }
    let w = c.get("w").and_then(|v| v.as_i64()).unwrap_or(1);
    let h = c.get("h").and_then(|v| v.as_i64()).unwrap_or(1);
    if w <= 0 || h <= 0 {
        s = 0.0;
    }
    s.min(1.0)
}

/// Fuzzy AX matcher with role words, stop words, ordinals, and top-layer priority.
pub fn match_ax(target: &str, candidates: &[Value], threshold: f64) -> Option<(Value, f64)> {
    let toks = words(target);
    let ordinal = toks.iter().find_map(|t| ordinal_of(t));
    let mut roles: Option<HashSet<&str>> = None;
    for t in &toks {
        if let Some(rs) = role_words(t) {
            let set = roles.get_or_insert_with(HashSet::new);
            for r in rs {
                set.insert(*r);
            }
        }
    }
    let content: Vec<String> = toks
        .into_iter()
        .filter(|t| {
            !STOP_WORDS.contains(&t.as_str())
                && ordinal_of(t).is_none()
                && role_words(t).is_none()
        })
        .collect();

    let scored: Vec<(f64, &Value)> = candidates
        .iter()
        .map(|c| (score_candidate(&content, roles.as_ref(), c), c))
        .filter(|(s, _)| *s > 0.0)
        .collect();

    let best = scored.iter().map(|(s, _)| *s).fold(0.0f64, f64::max);
    if best < threshold {
        return None;
    }

    if let Some(ord) = ordinal {
        let group: Vec<(f64, &Value)> = scored
            .into_iter()
            .filter(|(s, _)| *s >= best - 0.15)
            .collect();
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for (_, c) in &group {
            let r = c.get("role").and_then(|v| v.as_str()).unwrap_or("");
            *counts.entry(r).or_insert(0) += 1;
        }
        let best_role = counts
            .into_iter()
            .max_by_key(|(r, cnt)| (*cnt, is_interactive(r) && *r != "AXStaticText"))
            .map(|(r, _)| r)
            .unwrap_or("");
        let mut items: Vec<&Value> = group
            .into_iter()
            .filter(|(_, c)| c.get("role").and_then(|v| v.as_str()).unwrap_or("") == best_role)
            .map(|(_, c)| c)
            .collect();
        items.sort_by_key(|c| {
            let y = c.get("y").and_then(|v| v.as_i64()).unwrap_or(0);
            let x = c.get("x").and_then(|v| v.as_i64()).unwrap_or(0);
            ((y as f64 / 8.0).round() as i64, x)
        });
        if items.is_empty() {
            return None;
        }
        let idx = if ord == -1 {
            items.len() - 1
        } else {
            (ord - 1) as usize
        };
        return items.get(idx).map(|c| ((*c).clone(), best));
    }

    let (s, c) = scored.into_iter().max_by(|(s1, c1), (s2, c2)| {
        let l1 = c1.get("layer").and_then(|v| v.as_str()).is_some_and(|l| !l.is_empty());
        let l2 = c2.get("layer").and_then(|v| v.as_str()).is_some_and(|l| !l.is_empty());
        let y1 = c1.get("y").and_then(|v| v.as_i64()).unwrap_or(0);
        let y2 = c2.get("y").and_then(|v| v.as_i64()).unwrap_or(0);
        s1.total_cmp(s2)
            .then_with(|| l1.cmp(&l2))
            .then_with(|| y2.cmp(&y1))
    })?;
    Some((c.clone(), s))
}

/// Async source of live AX elements for [`Resolver`].
#[async_trait]
pub trait AxQuerySource: Send + Sync {
    async fn query_ax(&self) -> Option<Vec<Value>>;
}

/// AX-first target resolver: AX fuzzy match -> Decider choice -> Vision grounder.
pub struct Resolver {
    pub ax_source: Option<Arc<dyn AxQuerySource>>,
    pub chooser: Option<Arc<dyn Decider>>,
    pub grounder: Option<Arc<dyn PlannerProvider>>,
    pub ring: FrameRing,
    pub max_choices: usize,
    pub stats: Mutex<ResolverStats>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResolverStats {
    pub ax: usize,
    pub ax_choice: usize,
    pub grounder: usize,
    pub miss: usize,
}

impl Resolver {
    pub fn new(
        ax_source: Option<Arc<dyn AxQuerySource>>,
        chooser: Option<Arc<dyn Decider>>,
        grounder: Option<Arc<dyn PlannerProvider>>,
        ring: FrameRing,
    ) -> Self {
        Self {
            ax_source,
            chooser,
            grounder,
            ring,
            max_choices: 40,
            stats: Mutex::new(ResolverStats::default()),
        }
    }

    fn found_from_ax(c: &Value, via: &str, t0: Instant, score: f64) -> Found {
        let x = c.get("x").and_then(|v| v.as_i64()).unwrap_or(0);
        let y = c.get("y").and_then(|v| v.as_i64()).unwrap_or(0);
        let w = c.get("w").and_then(|v| v.as_i64()).unwrap_or(0);
        let h = c.get("h").and_then(|v| v.as_i64()).unwrap_or(0);
        Found {
            x: x + w / 2,
            y: y + h / 2,
            label: describe_candidate(c),
            via: via.to_string(),
            ms: t0.elapsed().as_secs_f64() * 1000.0,
            score,
            role: c.get("role").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        }
    }

    pub async fn find(&self, target: &str, wait_s: f64) -> Option<Found> {
        let t0 = Instant::now();
        let deadline = t0 + Duration::from_secs_f64(wait_s.max(0.0));
        let mut last_cands: Option<Vec<Value>> = None;

        if let Some(ax) = &self.ax_source {
            loop {
                let seq = self.ring.seq();
                let Some(cands) = ax.query_ax().await else {
                    break;
                };
                if let Some((c, s)) = match_ax(target, &cands, 0.5) {
                    self.stats.lock().unwrap().ax += 1;
                    return Some(Self::found_from_ax(&c, "ax", t0, s));
                }
                last_cands = Some(cands);
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let delay = (deadline - now).min(Duration::from_millis(250));
                let _ = self
                    .ring
                    .wait_for(|f| f.seq > seq && f.changed, delay)
                    .await;
            }
        }

        // Tier 2: Decider choice over AX candidates
        if let (Some(cands), Some(chooser)) = (&last_cands, &self.chooser)
            && let Some(c) = self.choose_ax(target, cands, chooser).await
        {
            self.stats.lock().unwrap().ax_choice += 1;
            return Some(Self::found_from_ax(&c, "ax+choice", t0, 0.8));
        }

        // Tier 3: Vision grounder
        if let (Some(grounder), Some(frame)) = (&self.grounder, self.ring.newest())
            && let Some((x, y)) = self.ground_with_provider(target, &frame, grounder).await
        {
            self.stats.lock().unwrap().grounder += 1;
            return Some(Found {
                x,
                y,
                label: target.to_string(),
                via: format!("grounder:{}", grounder.name()),
                ms: t0.elapsed().as_secs_f64() * 1000.0,
                score: 0.7,
                role: String::new(),
            });
        }

        self.stats.lock().unwrap().miss += 1;
        None
    }

    async fn choose_ax(
        &self,
        target: &str,
        cands: &[Value],
        chooser: &Arc<dyn Decider>,
    ) -> Option<Value> {
        let mut usable: Vec<&Value> = cands
            .iter()
            .filter(|c| {
                c.get("w").and_then(|v| v.as_i64()).unwrap_or(0) > 0
                    && c.get("h").and_then(|v| v.as_i64()).unwrap_or(0) > 0
            })
            .take(self.max_choices)
            .collect();
        if usable.is_empty() {
            return None;
        }
        usable.sort_by_key(|c| {
            let y = c.get("y").and_then(|v| v.as_i64()).unwrap_or(0);
            let x = c.get("x").and_then(|v| v.as_i64()).unwrap_or(0);
            ((y as f64 / 8.0).round() as i64, x)
        });
        let mut options: Vec<String> = usable
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{}. {}", i + 1, describe_candidate(c)))
            .collect();
        options.push("none of these".to_string());

        let q = DecisionQuestion::choice(
            "target",
            format!(
                "Elements of the app on screen, in reading order. Which one does the user mean by: {target:?}?"
            ),
            options.clone(),
        );
        let answers = tokio::time::timeout(
            Duration::from_secs(6),
            chooser.decide(&[q], &DecisionInput::text(target)),
        )
        .await
        .ok()?
        .ok()?;
        let a = answers.first()?;
        let choice = a.choice.as_deref()?;
        if choice == "none of these" {
            return None;
        }
        let idx = options.iter().position(|o| o == choice)?;
        usable.get(idx).map(|c| (*c).clone())
    }

    async fn ground_with_provider(
        &self,
        target: &str,
        frame: &Frame,
        provider: &Arc<dyn PlannerProvider>,
    ) -> Option<(i64, i64)> {
        let grid = provider.coordinate_space() == CoordinateSpace::Norm1000;
        let units = if grid {
            format!("on a 0-{GRID} grid (0 0 top-left, {GRID} {GRID} bottom-right)")
        } else {
            format!("in screenshot pixels (the screenshot is {}x{})", frame.width, frame.height)
        };
        let prompt = format!(
            "Click the center of: {target}.\nReply with exactly one line `click X Y` {units}, or `say \"not found\"` if it is not visible."
        );
        let req = PlanRequest::new(vec![
            ProviderMessage::system("You are a GUI grounding model. Output one command line only."),
            ProviderMessage::user(prompt),
        ])
        .with_images(vec![ProviderFrame::new(frame.jpeg.clone(), frame.width, frame.height)])
        .with_max_tokens(200);
        let mut stream = tokio::time::timeout(Duration::from_secs(15), provider.stream(req))
            .await
            .ok()?
            .ok()?;
        let mut text = String::new();
        while let Some(Ok(chunk)) = stream.next().await {
            text.push_str(&chunk.text);
        }
        for line in text.lines() {
            let parsed = if grid {
                match parse_line(line, Some(GRID + 1), Some(GRID + 1), 0, None, false) {
                    Some(Parsed::Command(c)) => Some(grid_to_frame(c, frame.width as i64, frame.height as i64)),
                    other => other,
                }
            } else {
                parse_line(line, Some(frame.width as i64), Some(frame.height as i64), 0, None, false)
            };
            if let Some(Parsed::Command(c)) = parsed
                && POINTER.contains(&c.verb.as_str())
                && c.args.contains_key("x")
            {
                return Some((c.int("x"), c.int("y")));
            }
        }
        None
    }
}

// ------------------------------------------------------------------ LiveAgent

/// Host bridge connecting [`LiveAgent`] to a [`crate::server::BrainSession`] (or mock in tests).
#[async_trait]
pub trait LiveSessionBridge: Send + Sync {
    fn clock(&self) -> &SessionClock;
    fn ring(&self) -> &FrameRing;
    fn is_frame_held(&self, frame: &Frame) -> bool;
    async fn emit_event(&self, kind: &str, data: Value);
    async fn emit_audio_out(&self, pcm: Vec<u8>);
    async fn live_act(&self, lines: Vec<String>) -> Vec<String>;
    async fn delegate_task(&self, text: &str) -> Result<Value, String>;
    async fn add_task(&self, text: &str) -> Value;
    async fn list_tasks(&self) -> Vec<Value>;
    async fn stop_all(&self);
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveMetrics {
    pub started_t: f64,
    pub frames_sent: usize,
    pub frames_skipped: usize,
    pub crops_sent: usize,
    pub audio_s: f64,
    pub usage: Usage,
    pub decisions: usize,
    pub interrupts: usize,
    pub errors: Vec<String>,
}

/// Always-on multimodal live agent routing tools (`act`, `find`, `check`, `say`, `draw`, `task`).
pub struct LiveAgent {
    pub session: Arc<dyn LiveSessionBridge>,
    pub backend: Arc<dyn LiveBackend>,
    pub resolver: Arc<Resolver>,
    pub decider: Option<Arc<dyn Decider>>,
    pub speak: bool,
    pub crop_below: f64,
    pub metrics: Mutex<LiveMetrics>,
    refs: AsyncMutex<HashMap<String, Found>>,
    act_lock: AsyncMutex<()>,
    denials: AtomicU64,
    last_act_t: Mutex<Option<f64>>,
    heard_stop: Mutex<bool>,
    answered: AsyncMutex<HashMap<String, Value>>,
}

impl LiveAgent {
    pub fn new(
        session: Arc<dyn LiveSessionBridge>,
        backend: Arc<dyn LiveBackend>,
        resolver: Arc<Resolver>,
        decider: Option<Arc<dyn Decider>>,
        speak: bool,
    ) -> Self {
        Self {
            session,
            backend,
            resolver,
            decider,
            speak,
            crop_below: 0.3,
            metrics: Mutex::new(LiveMetrics::default()),
            refs: AsyncMutex::new(HashMap::new()),
            act_lock: AsyncMutex::new(()),
            denials: AtomicU64::new(0),
            last_act_t: Mutex::new(None),
            heard_stop: Mutex::new(false),
            answered: AsyncMutex::new(HashMap::new()),
        }
    }

    pub async fn connect(&self, windows: bool) -> Result<(), ProviderError> {
        self.backend.connect(&live_prompt(windows), &live_tools()).await?;
        self.metrics.lock().unwrap().started_t = self.session.clock().now();
        Ok(())
    }

    /// Forward one mic PCM16 chunk (24 kHz) to the live backend.
    pub async fn feed_audio(&self, pcm: &[u8]) -> Result<(), ProviderError> {
        self.metrics.lock().unwrap().audio_s += pcm.len() as f64 / 2.0 / 24_000.0;
        self.backend.send_audio(pcm, 24_000).await
    }

    /// Send a frame to the backend if it is not held (`frame_held` guard) and has changed.
    pub async fn maybe_send_frame(
        &self,
        frame: &Frame,
        prev: &mut Option<image::DynamicImage>,
    ) -> Result<bool, ProviderError> {
        if self.session.is_frame_held(frame) {
            self.metrics.lock().unwrap().frames_skipped += 1;
            return Ok(false);
        }
        let img = match image::load_from_memory(&frame.jpeg) {
            Ok(im) => im,
            Err(_) => {
                // In unit tests with tiny dummy JPEG headers, send directly
                let ok = self.backend.send_frame(frame, "").await?;
                if ok {
                    self.metrics.lock().unwrap().frames_sent += 1;
                }
                return Ok(ok);
            }
        };
        let (frac, bbox) = diff_box(prev.as_ref(), &img, 24);
        let Some((x0, y0, x1, y1)) = bbox else {
            self.metrics.lock().unwrap().frames_skipped += 1;
            return Ok(false);
        };
        let (to_send, note) = if self.backend.prefers_crops() && prev.is_some() && frac < self.crop_below {
            let pad = 24u32;
            let cx0 = x0.saturating_sub(pad);
            let cy0 = y0.saturating_sub(pad);
            let cx1 = (x1 + pad).min(img.width());
            let cy1 = (y1 + pad).min(img.height());
            let cropped = img.crop_imm(cx0, cy0, cx1 - cx0, cy1 - cy0);
            let mut buf = Cursor::new(Vec::new());
            let _ = JpegEncoder::new_with_quality(&mut buf, 75).encode_image(&cropped.to_rgb8());
            let mut cf = Frame::new(buf.into_inner(), cx1 - cx0, cy1 - cy0, frame.t);
            cf.seq = frame.seq;
            cf.meta
                .insert("crop".into(), json!([cx0, cy0, cx1 - cx0, cy1 - cy0]));
            let note = format!(
                "Screen update: only the region x={cx0} y={cy0} w={} h={} of the {}x{} screen changed; this image is that region.",
                cx1 - cx0,
                cy1 - cy0,
                img.width(),
                img.height()
            );
            self.metrics.lock().unwrap().crops_sent += 1;
            (cf, note)
        } else {
            (frame.clone(), String::new())
        };

        let ok = self.backend.send_frame(&to_send, &note).await?;
        if ok {
            self.metrics.lock().unwrap().frames_sent += 1;
            *prev = Some(img);
        }
        Ok(ok)
    }

    /// Process one [`LiveEvent`] received from the backend.
    pub async fn handle_event(&self, ev: LiveEvent) {
        match ev.kind {
            LiveEventKind::ToolCall => {
                if !ev.call_id.is_empty() {
                    let existing = self.answered.lock().await.get(&ev.call_id).cloned();
                    if let Some(prev) = existing {
                        let _ = self.backend.send_tool_result(&ev.call_id, &ev.name, &prev).await;
                        return;
                    }
                }
                if *self.heard_stop.lock().unwrap() {
                    let res = json!({ "ok": false, "error": HEARD_STOP });
                    let _ = self.backend.send_tool_result(&ev.call_id, &ev.name, &res).await;
                    return;
                }
                let res = self.dispatch_tool(&ev.name, &ev.args).await;
                if !ev.call_id.is_empty() {
                    let mut ans = self.answered.lock().await;
                    if ans.len() >= 64
                        && let Some(first_key) = ans.keys().next().cloned()
                    {
                        ans.remove(&first_key);
                    }
                    ans.insert(ev.call_id.clone(), res.clone());
                }
                let _ = self.backend.send_tool_result(&ev.call_id, &ev.name, &res).await;
            }
            LiveEventKind::TranscriptIn => {
                self.session
                    .emit_event(
                        "live.transcript",
                        json!({ "role": "user", "text": ev.text, "final": ev.is_final }),
                    )
                    .await;
                if ev.is_final && self.backend.full_duplex() && is_stop(&ev.text) {
                    *self.heard_stop.lock().unwrap() = true;
                    self.session
                        .emit_event(
                            "live.activity",
                            json!({ "who": "agent", "active": false, "interrupted": true }),
                        )
                        .await;
                    self.session.stop_all().await;
                }
            }
            LiveEventKind::TranscriptOut => {
                if !*self.heard_stop.lock().unwrap() {
                    self.session
                        .emit_event(
                            "live.transcript",
                            json!({ "role": "agent", "text": ev.text, "final": false }),
                        )
                        .await;
                }
            }
            LiveEventKind::AudioOut => {
                if self.speak && !*self.heard_stop.lock().unwrap() {
                    self.session.emit_audio_out(ev.audio).await;
                }
            }
            LiveEventKind::Activity => {
                if ev.active && self.backend.full_duplex() {
                    *self.heard_stop.lock().unwrap() = false;
                }
                self.session
                    .emit_event(
                        "live.activity",
                        json!({ "who": "user", "active": ev.active }),
                    )
                    .await;
            }
            LiveEventKind::Interrupted => {
                self.metrics.lock().unwrap().interrupts += 1;
                self.session
                    .emit_event(
                        "live.activity",
                        json!({ "who": "agent", "active": false, "interrupted": true }),
                    )
                    .await;
            }
            LiveEventKind::Usage => {
                if let Some(u) = ev.usage {
                    self.metrics.lock().unwrap().usage.add(&u);
                }
            }
            LiveEventKind::Error => {
                self.metrics.lock().unwrap().errors.push(ev.text);
            }
            LiveEventKind::TurnComplete | LiveEventKind::ToolCancel | LiveEventKind::Closed => {}
        }
    }

    pub async fn dispatch_tool(&self, name: &str, args: &Value) -> Value {
        match name {
            "act" => {
                let lines = Self::extract_lines(args.get("lines"));
                self.tool_act(lines).await
            }
            "find" => {
                let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("");
                self.tool_find(target).await
            }
            "check" => {
                let q = args.get("question").and_then(|v| v.as_str()).unwrap_or("");
                self.tool_check(q).await
            }
            "say" => {
                let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
                self.tool_say(text).await
            }
            "draw" => {
                let lines = Self::extract_lines(args.get("lines"));
                self.tool_draw(lines).await
            }
            "task" => {
                let op = args.get("op").and_then(|v| v.as_str()).unwrap_or("status");
                let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
                self.tool_task(op, text).await
            }
            other => json!({ "ok": false, "error": format!("unknown tool {other}") }),
        }
    }

    fn extract_lines(v: Option<&Value>) -> Vec<String> {
        match v {
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect(),
            Some(Value::String(s)) => s
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect(),
            _ => Vec::new(),
        }
    }

    async fn add_ref(&self, found: Found) -> String {
        let mut refs = self.refs.lock().await;
        let key = format!("t{}", refs.len() + 1);
        refs.insert(key.clone(), found);
        key
    }

    pub async fn tool_find(&self, target: &str) -> Value {
        let Some(f) = self.resolver.find(target, 0.6).await else {
            return json!({ "ok": true, "found": false, "target": target });
        };
        self.session
            .emit_event(
                "ink.draw",
                json!({
                    "shape": "circle",
                    "params": { "x": f.x - 14, "y": f.y - 14, "w": 28, "h": 28 },
                    "color": "#4285ff",
                    "ttl_ms": 900
                }),
            )
            .await;
        let label = f.label.clone();
        let via = f.via.clone();
        let ref_id = self.add_ref(f).await;
        json!({ "ok": true, "found": true, "ref": ref_id, "label": label, "via": via })
    }

    async fn resolve_line(&self, line: &str) -> Result<String, String> {
        static REF_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        let ref_re = REF_RE.get_or_init(|| {
            Regex::new(r#"@(?:"([^"]+)"|'([^']+)'|(t\d+)\b)"#).unwrap()
        });

        let mut resolved = line.to_string();
        while let Some(caps) = ref_re.captures(&resolved) {
            let full = caps.get(0).unwrap();
            let desc = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str());
            let found = if let Some(d) = desc {
                let Some(f) = self.resolver.find(d, 1.5).await else {
                    return Err(format!("could not find {d:?} on screen"));
                };
                self.add_ref(f.clone()).await;
                f
            } else {
                let ref_id = caps.get(3).map(|m| m.as_str()).unwrap_or("");
                let refs = self.refs.lock().await;
                match refs.get(ref_id) {
                    Some(f) => f.clone(),
                    None => return Err(format!("unknown ref {ref_id}")),
                }
            };
            resolved.replace_range(full.start()..full.end(), &format!("{} {}", found.x, found.y));
        }

        let frame = self.session.ring().newest();
        let (w, h) = frame
            .as_ref()
            .map(|f| (Some(f.width as i64), Some(f.height as i64)))
            .unwrap_or((None, None));
        let parsed = parse_line(&resolved, w, h, 0, None, false);
        let cmd = match parsed {
            Some(Parsed::Command(c)) => c,
            Some(Parsed::Rejected(r)) => return Err(format!("bad line {line:?}: {}", r.reason)),
            None => return Err(format!("not a command: {line:?}")),
        };

        // Proximity check: pointer commands must land within RAW_TOLERANCE_PX of a resolved ref
        if POINTER.contains(&cmd.verb.as_str()) {
            let pts: Vec<(i64, i64)> = if cmd.verb == "drag" {
                vec![
                    (cmd.int("x1"), cmd.int("y1")),
                    (cmd.int("x2"), cmd.int("y2")),
                ]
            } else {
                vec![(cmd.int("x"), cmd.int("y"))]
            };
            let refs = self.refs.lock().await;
            for (x, y) in pts {
                let near = refs.values().any(|f| {
                    (f.x - x).abs() <= RAW_TOLERANCE_PX && (f.y - y).abs() <= RAW_TOLERANCE_PX
                });
                if !near {
                    return Err(format!(
                        "{line:?}: use @\"description\" or a find ref, not raw coordinates"
                    ));
                }
            }
        }
        Ok(resolved)
    }

    pub async fn tool_act(&self, lines: Vec<String>) -> Value {
        if lines.is_empty() {
            return json!({ "ok": false, "error": "no lines" });
        }
        if lines.len() > ACT_LINE_LIMIT {
            return json!({
                "ok": false,
                "done": [],
                "error": format!("act accepts at most {ACT_LINE_LIMIT} lines. No lines ran.")
            });
        }
        let denials_before = self.denials.load(Ordering::SeqCst);
        let _guard = self.act_lock.lock().await;
        if self.denials.load(Ordering::SeqCst) != denials_before {
            return json!({ "ok": false, "done": [], "error": QUEUED_AFTER_DENY });
        }
        let mut done = Vec::new();
        for line in lines {
            let resolved = match self.resolve_line(line.trim()).await {
                Ok(r) => r,
                Err(e) => return json!({ "ok": false, "done": done, "error": e }),
            };
            let out = self.session.live_act(vec![resolved]).await;
            let status = out.last().cloned().unwrap_or_else(|| "no result".to_string());
            done.push(status.clone());
            *self.last_act_t.lock().unwrap() = Some(self.session.clock().now());
            if act_failed(&status) {
                if act_denied(&status) {
                    self.denials.fetch_add(1, Ordering::SeqCst);
                }
                return json!({ "ok": false, "done": done, "error": status });
            }
        }
        json!({ "ok": true, "done": done })
    }

    pub async fn tool_draw(&self, lines: Vec<String>) -> Value {
        if lines.is_empty() {
            return json!({ "ok": false, "error": "no lines" });
        }
        let frame = self.session.ring().newest();
        let (w, h) = frame
            .as_ref()
            .map(|f| (Some(f.width as i64), Some(f.height as i64)))
            .unwrap_or((None, None));

        static REF_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        let ref_re = REF_RE.get_or_init(|| {
            Regex::new(r#"@(?:"([^"]+)"|'([^']+)'|(t\d+)\b)"#).unwrap()
        });

        let mut ready = Vec::new();
        for raw in lines.into_iter().take(ACT_LINE_LIMIT) {
            let mut line = raw.trim().to_string();
            while let Some(caps) = ref_re.captures(&line) {
                let full = caps.get(0).unwrap();
                let desc = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str());
                let found = if let Some(d) = desc {
                    let Some(f) = self.resolver.find(d, 1.5).await else {
                        return json!({ "ok": false, "error": format!("could not find {d:?} on screen") });
                    };
                    self.add_ref(f.clone()).await;
                    f
                } else {
                    let ref_id = caps.get(3).map(|m| m.as_str()).unwrap_or("");
                    let refs = self.refs.lock().await;
                    match refs.get(ref_id) {
                        Some(f) => f.clone(),
                        None => return json!({ "ok": false, "error": format!("could not find {ref_id:?} on screen") }),
                    }
                };
                line.replace_range(full.start()..full.end(), &format!("{} {}", found.x, found.y));
            }
            match parse_line(&line, w, h, 0, None, false) {
                Some(Parsed::Command(c)) if draw::is_any_draw_verb(&c.verb) => {
                    ready.push(c.raw);
                }
                Some(Parsed::Rejected(r)) => {
                    return json!({ "ok": false, "error": format!("{line:?}: {}", r.reason) });
                }
                _ => {
                    return json!({ "ok": false, "error": format!("{line:?}: not a draw line") });
                }
            }
        }

        let denials_before = self.denials.load(Ordering::SeqCst);
        let _guard = self.act_lock.lock().await;
        if self.denials.load(Ordering::SeqCst) != denials_before {
            return json!({ "ok": false, "done": [], "error": QUEUED_AFTER_DENY });
        }
        let out = self.session.live_act(ready).await;
        if out.iter().any(|o| act_denied(o)) {
            self.denials.fetch_add(1, Ordering::SeqCst);
        }
        let failed = out.iter().any(|o| {
            o.starts_with("busy") || o.contains("denied") || o.contains("error") || o.contains("not drawn")
        });
        json!({ "ok": !failed, "done": out })
    }

    pub async fn tool_check(&self, question: &str) -> Value {
        let last_act = *self.last_act_t.lock().unwrap();
        if let Some(at) = last_act {
            let _ = self
                .session
                .ring()
                .wait_for(|f| f.t > at + 0.15, Duration::from_millis(1200))
                .await;
        }
        let Some(frame) = self.session.ring().newest() else {
            return json!({ "ok": false, "error": "no screen frame" });
        };
        let Some(decider) = &self.decider else {
            return json!({ "ok": false, "error": "no decider configured" });
        };
        let q = DecisionQuestion::predicate(
            "check",
            if question.is_empty() {
                "Is the task done?"
            } else {
                question
            },
        );
        let input = DecisionInput::text(question)
            .with_images(vec![ProviderFrame::new(frame.jpeg, frame.width, frame.height)]);
        match tokio::time::timeout(Duration::from_secs(8), decider.decide(&[q], &input)).await {
            Ok(Ok(answers)) => {
                self.metrics.lock().unwrap().decisions += 1;
                let Some(p) = answers.first().and_then(|a| a.probability) else {
                    return json!({ "ok": false, "error": "no answer" });
                };
                json!({
                    "ok": true,
                    "answer": if p >= 0.5 { "yes" } else { "no" },
                    "probability": (p * 100.0).round() / 100.0,
                })
            }
            Ok(Err(e)) => json!({ "ok": false, "error": e.to_string() }),
            Err(_) => json!({ "ok": false, "error": "check timed out" }),
        }
    }

    pub async fn tool_say(&self, text: &str) -> Value {
        let truncated: String = text.chars().take(300).collect();
        self.session
            .emit_event("say", json!({ "text": truncated }))
            .await;
        json!({ "ok": true })
    }

    pub async fn tool_task(&self, op: &str, text: &str) -> Value {
        match op {
            "delegate" => {
                if text.trim().is_empty() {
                    return json!({ "ok": false, "error": "delegate needs text" });
                }
                match self.session.delegate_task(text).await {
                    Ok(v) => json!({
                        "ok": true,
                        "task_id": v.get("task_id"),
                        "state": v.get("state"),
                        "note": "the planner is working; you will get a note when it ends"
                    }),
                    Err(e) => json!({ "ok": false, "error": e }),
                }
            }
            "add" => {
                let v = self.session.add_task(text).await;
                json!({ "ok": true, "task_id": v.get("task_id") })
            }
            "stop" => {
                self.session.stop_all().await;
                json!({ "ok": true })
            }
            _ => {
                let tasks = self.session.list_tasks().await;
                json!({ "ok": true, "tasks": tasks })
            }
        }
    }

    pub fn summary(&self) -> Value {
        let m = self.metrics.lock().unwrap().clone();
        let mins = ((self.session.clock().now() - m.started_t) / 60.0).max(1e-6);
        let cost = m.usage.cost(self.backend.model()) + mins * per_minute_cost(self.backend.model());
        let rstats = self.resolver.stats.lock().unwrap().clone();
        json!({
            "provider": self.backend.name(),
            "frames_sent": m.frames_sent,
            "frames_per_min": (m.frames_sent as f64 / mins * 10.0).round() / 10.0,
            "crops_sent": m.crops_sent,
            "audio_s": (m.audio_s * 10.0).round() / 10.0,
            "usage": m.usage,
            "cost_usd": (cost * 100_000.0).round() / 100_000.0,
            "resolver": rstats,
            "decisions": m.decisions,
            "interrupts": m.interrupts,
            "errors": m.errors,
        })
    }
}

/// Validate a live backend URL host helper.
pub fn live_url_is_tls(url: &str) -> bool {
    Url::parse(url)
        .map(|u| matches!(u.scheme(), "wss" | "https"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockAx(Vec<Value>);
    #[async_trait]
    impl AxQuerySource for MockAx {
        async fn query_ax(&self) -> Option<Vec<Value>> {
            Some(self.0.clone())
        }
    }

    struct MockBridge {
        clock: SessionClock,
        ring: FrameRing,
        held: Mutex<bool>,
        acted: Mutex<Vec<String>>,
        events: Mutex<Vec<(String, Value)>>,
    }

    impl MockBridge {
        fn new() -> Self {
            let ring = FrameRing::new(4);
            ring.push(Frame::new(vec![0xff, 0xd8, 0xff, 0xd9], 1280, 720, 0.1), Some(1));
            Self {
                clock: SessionClock::new(),
                ring,
                held: Mutex::new(false),
                acted: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl LiveSessionBridge for MockBridge {
        fn clock(&self) -> &SessionClock {
            &self.clock
        }
        fn ring(&self) -> &FrameRing {
            &self.ring
        }
        fn is_frame_held(&self, _frame: &Frame) -> bool {
            *self.held.lock().unwrap()
        }
        async fn emit_event(&self, kind: &str, data: Value) {
            self.events.lock().unwrap().push((kind.to_string(), data));
        }
        async fn emit_audio_out(&self, _pcm: Vec<u8>) {}
        async fn live_act(&self, lines: Vec<String>) -> Vec<String> {
            let mut out = Vec::new();
            for l in lines {
                self.acted.lock().unwrap().push(l.clone());
                out.push(format!("{l} (ok)"));
            }
            out
        }
        async fn delegate_task(&self, text: &str) -> Result<Value, String> {
            Ok(json!({ "task_id": 42, "state": "running", "title": text }))
        }
        async fn add_task(&self, text: &str) -> Value {
            json!({ "task_id": 43, "title": text })
        }
        async fn list_tasks(&self) -> Vec<Value> {
            vec![]
        }
        async fn stop_all(&self) {}
    }

    #[test]
    fn match_ax_handles_ordinals_and_roles() {
        let cands = vec![
            json!({ "role": "AXTextField", "placeholder": "Search", "x": 100, "y": 50, "w": 200, "h": 30 }),
            json!({ "role": "AXRow", "title": "Result A", "x": 100, "y": 120, "w": 300, "h": 40 }),
            json!({ "role": "AXRow", "title": "Result B", "x": 100, "y": 180, "w": 300, "h": 40 }),
        ];
        let (f1, _) = match_ax("search field", &cands, 0.5).unwrap();
        assert_eq!(f1["role"], "AXTextField");

        let (f2, _) = match_ax("second result", &cands, 0.5).unwrap();
        assert_eq!(f2["title"], "Result B");
    }

    #[tokio::test]
    async fn live_agent_resolves_targets_and_rejects_ungrounded_coords() {
        let bridge = Arc::new(MockBridge::new());
        let ax = Arc::new(MockAx(vec![
            json!({ "role": "AXTextField", "placeholder": "Search", "x": 100, "y": 50, "w": 200, "h": 30 }),
        ]));
        let resolver = Arc::new(Resolver::new(Some(ax), None, None, bridge.ring().clone()));
        let backend = Arc::new(FakeLiveBackend::new("fixture", None, 300, 0.0));
        let agent = LiveAgent::new(bridge.clone(), backend.clone(), resolver, None, false);
        agent.connect(false).await.unwrap();

        // Raw coordinates without a prior find/ref are rejected
        let bad = agent.tool_act(vec!["click 500 500".into()]).await;
        assert_eq!(bad["ok"], false);
        assert!(bad["error"].as_str().unwrap().contains("not raw coordinates"));

        // Grounded @"search field" resolves to center (200, 65) and executes
        let ok = agent
            .tool_act(vec!["click @\"search field\"".into(), "type \"Jev\"".into()])
            .await;
        assert_eq!(ok["ok"], true);
        assert_eq!(
            *bridge.acted.lock().unwrap(),
            vec!["click 200 65", "type \"Jev\""]
        );

        // Held frame is never sent to backend
        *bridge.held.lock().unwrap() = true;
        let mut prev = None;
        let sent = agent
            .maybe_send_frame(&bridge.ring().newest().unwrap(), &mut prev)
            .await
            .unwrap();
        assert!(!sent);
        assert_eq!(backend.frames_sent(), 0);
    }

    #[test]
    fn act_denied_and_failed_helpers() {
        assert!(act_denied("denied: dangerous shell text"));
        assert!(act_denied("click 10 20 (denied: risk 1.00 (not confirmed))"));
        assert!(!act_denied("type \"denied\" (ok)"));
        assert!(!act_failed("type \"busy\" (ok)"));
        assert!(act_failed("busy: another action is running"));
        assert!(act_failed("click 1 2 (error: stale_target)"));
    }
}
