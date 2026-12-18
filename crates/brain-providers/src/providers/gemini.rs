//! Google Gemini `streamGenerateContent` (SSE) and Gemini Computer Use providers.
//!
//! Ported from `freefall/providers/gemini.py` and `freefall/providers/gemini_computer_use.py`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use futures_util::StreamExt;
use regex::Regex;
use serde_json::{Map, Value, json};

use crate::http::{redact_provider_text, sse_json_stream};
use crate::providers::{PlanStream, PlannerProvider};
use crate::types::{
    CoordinateSpace, Frame, MAX_TYPE_CHARS, MAX_WAIT_MS, Message, PlanChunk, PlanRequest,
    ProviderConfig, ProviderError, StreamTiming, ToolSpec, quote_command_arg,
};

pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
pub const COMPUTER_USE_DEFAULT_MODEL: &str = "gemini-4-neon";
pub const COMPUTER_USE_DEFAULT_ENV: &str = "ENVIRONMENT_DESKTOP";
pub const GRID_SIZE: u32 = 1000;
pub const DEFAULT_SCROLL_MAGNITUDE: f64 = 300.0;
pub const THINKING_HEADROOM: u32 = 2048;
pub const MAX_OUTPUT_CAP: u32 = 32768;

/// Lowest-latency thinking configuration for a Gemini control-loop model.
pub fn default_thinking(model: &str) -> Option<Map<String, Value>> {
    static VER_RE: OnceLock<Regex> = OnceLock::new();
    let re = VER_RE.get_or_init(|| Regex::new(r"gemini-(\d+)(?:\.(\d+))?").unwrap());
    let (major, minor) = match re.captures(model) {
        Some(caps) => {
            let maj = caps
                .get(1)
                .and_then(|m| m.as_str().parse::<u32>().ok())
                .unwrap_or(2);
            let min = caps
                .get(2)
                .and_then(|m| m.as_str().parse::<u32>().ok())
                .unwrap_or(0);
            (maj, min)
        }
        None => (2, 0),
    };
    let mut map = Map::new();
    if major >= 4 {
        if ["live", "image", "tts", "embedding", "decision"]
            .iter()
            .any(|tag| model.contains(tag))
        {
            return None;
        }
        map.insert("thinkingLevel".to_string(), Value::String("low".to_string()));
        return Some(map);
    }
    if !model.contains("flash") {
        return None;
    }
    if major < 3 {
        map.insert("thinkingBudget".to_string(), Value::from(0));
        return Some(map);
    }
    if major == 3 && minor >= 8 {
        map.insert("thinkingLevel".to_string(), Value::String("low".to_string()));
        return Some(map);
    }
    map.insert(
        "thinkingLevel".to_string(),
        Value::String("minimal".to_string()),
    );
    Some(map)
}

/// Compute `maxOutputTokens` adding `THINKING_HEADROOM` when the model may emit thinking tokens.
pub fn output_budget(max_tokens: u32, thinking: Option<&Map<String, Value>>) -> u32 {
    if let Some(t) = thinking {
        let budget_zero = t.get("thinkingBudget").and_then(Value::as_u64) == Some(0);
        let level_minimal = t.get("thinkingLevel").and_then(Value::as_str) == Some("minimal");
        if budget_zero || level_minimal {
            return max_tokens;
        }
    }
    max_tokens.max(max_tokens.saturating_add(THINKING_HEADROOM).min(MAX_OUTPUT_CAP))
}

/// Build the Gemini `streamGenerateContent` JSON request payload.
pub fn build_gemini_payload(
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
    thinking: Option<&Map<String, Value>>,
) -> Value {
    let system: String = messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    let mut contents: Vec<Value> = messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| {
            let role = if m.role == "assistant" { "model" } else { "user" };
            json!({ "role": role, "parts": [{ "text": m.content }] })
        })
        .collect();

    if !images.is_empty() {
        let needs_user = contents
            .last()
            .and_then(|v| v.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user {
            contents.push(json!({ "role": "user", "parts": [] }));
        }
        let mut parts: Vec<Value> = images
            .iter()
            .map(|f| {
                json!({
                    "inline_data": {
                        "mime_type": f.mime,
                        "data": f.b64(),
                    }
                })
            })
            .collect();
        if let Some(last) = contents.last_mut()
            && let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut)
        {
            parts.append(arr);
            *arr = parts;
        }
    }

    let mut gen_cfg = Map::new();
    gen_cfg.insert(
        "maxOutputTokens".to_string(),
        Value::from(output_budget(max_tokens, thinking)),
    );
    gen_cfg.insert("temperature".to_string(), json!(0.2));
    if let Some(t) = thinking {
        gen_cfg.insert("thinkingConfig".to_string(), Value::Object(t.clone()));
    }

    let mut payload = json!({
        "contents": contents,
        "generationConfig": Value::Object(gen_cfg),
    });
    if !system.is_empty()
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert(
            "systemInstruction".to_string(),
            json!({ "parts": [{ "text": system }] }),
        );
    }
    payload
}

fn drop_thinking_for_retry(payload: &mut Value, err: &ProviderError) -> bool {
    if !err.is_http_400() {
        return false;
    }
    payload
        .get_mut("generationConfig")
        .and_then(Value::as_object_mut)
        .and_then(|g| g.remove("thinkingConfig"))
        .is_some()
}

pub struct GeminiProvider {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    thinking: Arc<Mutex<Option<Map<String, Value>>>>,
    timing: Arc<Mutex<StreamTiming>>,
}

impl GeminiProvider {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let raw = model.into();
        let clean = raw.strip_prefix("models/").unwrap_or(&raw).to_string();
        let thinking = default_thinking(&clean);
        let base = base_url.into().trim_end_matches('/').to_string();
        Self {
            name: format!("gemini:{clean}"),
            model: clean,
            api_key,
            base_url: if base.is_empty() {
                DEFAULT_BASE_URL.to_string()
            } else {
                base
            },
            thinking: Arc::new(Mutex::new(thinking)),
            timing: Arc::new(Mutex::new(StreamTiming::new())),
        }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        Self::new(model, config.api_key("gemini"), config.base_url("gemini"))
    }
}

#[async_trait]
impl PlannerProvider for GeminiProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn supports_audio_in(&self) -> bool {
        true
    }

    fn coordinate_space(&self) -> CoordinateSpace {
        CoordinateSpace::Norm1000
    }

    fn last_timing(&self) -> StreamTiming {
        self.timing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError> {
        let key = self
            .api_key
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| ProviderError::config("no Gemini API key (set GEMINI_API_KEY)"))?
            .to_string();

        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url, self.model
        );
        let mut headers = HashMap::new();
        headers.insert("x-goog-api-key".to_string(), key);
        headers.insert("content-type".to_string(), "application/json".to_string());

        let current_thinking = self
            .thinking
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut payload = build_gemini_payload(
            &req.messages,
            &req.images,
            req.max_tokens,
            current_thinking.as_ref(),
        );

        let mut retried = false;
        let mut events = loop {
            {
                let mut guard = self.timing.lock().unwrap_or_else(|e| e.into_inner());
                *guard = StreamTiming::new();
            }
            match sse_json_stream(
                &url,
                &headers,
                &payload,
                Some(Arc::clone(&self.timing)),
                &self.base_url,
                &self.name,
            )
            .await
            {
                Ok(stream) => break stream,
                Err(err) if drop_thinking_for_retry(&mut payload, &err) => {
                    retried = true;
                    continue;
                }
                Err(err) => return Err(err),
            }
        };

        let timing = Arc::clone(&self.timing);
        let thinking_slot = Arc::clone(&self.thinking);
        let (tx, rx) = tokio::sync::mpsc::channel(32);

        tokio::spawn(async move {
            let mut yielded = false;
            while let Some(ev_res) = events.next().await {
                let ev = match ev_res {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                if let Some(err) = ev.get("error") {
                    let status = err
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let raw_msg = err.get("message").and_then(Value::as_str).unwrap_or("");
                    let detail: String =
                        redact_provider_text(raw_msg, &[]).chars().take(200).collect();
                    let msg = if detail.is_empty() {
                        format!("Gemini error: {status}")
                    } else {
                        format!("Gemini error: {status}: {detail}")
                    };
                    let _ = tx.send(Err(ProviderError::new(msg))).await;
                    return;
                }
                if let Some(candidates) = ev.get("candidates").and_then(Value::as_array) {
                    for cand in candidates {
                        if let Some(parts) = cand
                            .get("content")
                            .and_then(|c| c.get("parts"))
                            .and_then(Value::as_array)
                        {
                            for part in parts {
                                let is_thought =
                                    part.get("thought").and_then(Value::as_bool).unwrap_or(false);
                                if is_thought {
                                    continue;
                                }
                                if let Some(text) = part.get("text").and_then(Value::as_str)
                                    && !text.is_empty()
                                {
                                    if let Ok(mut guard) = timing.lock() {
                                        guard.mark_token();
                                    }
                                    if !yielded {
                                        yielded = !retried || !text.trim().is_empty();
                                    }
                                    if tx.send(Ok(PlanChunk::plain(text))).await.is_err() {
                                        return;
                                    }
                                }
                            }
                        }
                        if cand.get("finishReason").and_then(Value::as_str) == Some("MAX_TOKENS")
                            && let Ok(mut guard) = timing.lock()
                        {
                            guard.truncated = true;
                        }
                    }
                }
                if let Some(usage) = ev.get("usageMetadata")
                    && let Ok(mut guard) = timing.lock()
                {
                    if let Some(p) = usage.get("promptTokenCount").and_then(Value::as_u64) {
                        guard.input_tokens = Some(p);
                    }
                    if let Some(c) = usage.get("candidatesTokenCount").and_then(Value::as_u64) {
                        guard.output_tokens = Some(c);
                    }
                }
            }
            if retried && yielded
                && let Ok(mut guard) = thinking_slot.lock()
            {
                *guard = None;
            }
            if let Ok(mut guard) = timing.lock() {
                guard.mark_done();
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}

// ---------------------------------------------------------------------------
// Gemini Computer Use (`gemini_computer_use.py`)
// ---------------------------------------------------------------------------

pub fn format_say(text: &str) -> String {
    let cleaned = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let body = if cleaned.is_empty() {
        "action noted"
    } else {
        &cleaned
    };
    format!("say {}", quote_command_arg(body))
}

/// Map a normalized 0-999 coordinate to `[0, size - 1]` screenshot pixels.
pub fn denormalize_coord(value: f64, size: u32) -> Result<u32, String> {
    if size == 0 {
        return Err(format!("screenshot dimension must be positive, got {size}"));
    }
    if !value.is_finite() {
        return Err(format!("invalid coordinate: {value}"));
    }
    let clamped = value.clamp(0.0, (GRID_SIZE - 1) as f64);
    let px = ((clamped / GRID_SIZE as f64) * size as f64) as u32;
    Ok(px.min(size - 1))
}

/// Map a normalized `(x, y)` pair on the 0-999 grid to screenshot pixels.
pub fn denormalize_point(x: f64, y: f64, width: u32, height: u32) -> Result<(u32, u32), String> {
    Ok((denormalize_coord(x, width)?, denormalize_coord(y, height)?))
}

/// Map a 0-999 scroll magnitude into positive screenshot pixels.
pub fn denormalize_magnitude(magnitude: f64, axis_size: u32) -> Result<i32, String> {
    if axis_size == 0 {
        return Err(format!("axis dimension must be positive, got {axis_size}"));
    }
    if !magnitude.is_finite() {
        return Err(format!("invalid scroll magnitude: {magnitude}"));
    }
    let clamped = magnitude.abs().clamp(0.0, GRID_SIZE as f64);
    let px = ((clamped / GRID_SIZE as f64) * axis_size as f64).round() as i32;
    Ok(px.max(1))
}

/// Normalize a Gemini Computer Use key name (X11/Playwright/W3C) into canonical Freefall key name.
pub fn normalize_gemini_key(raw: &str) -> Option<String> {
    if raw == " " {
        return Some("space".to_string());
    }
    let token = raw.trim().to_lowercase();
    if token.is_empty() {
        return None;
    }
    if token == "delete" {
        return Some("forwarddelete".to_string());
    }
    let mapped = match token.as_str() {
        "control_l" | "ctrl_l" | "ctrl" | "ctl" | "⌃" => "control",
        "control_r" | "ctrl_r" | "rightctrl" => "rightcontrol",
        "shift_l" | "⇧" => "shift",
        "shift_r" => "rightshift",
        "alt_l" | "option_l" | "alt" | "opt" | "⌥" => "option",
        "alt_r" | "option_r" | "rightalt" => "rightoption",
        "super_l" | "meta_l" | "command_l" | "command" | "meta" | "super" | "win" | "⌘" => "cmd",
        "super_r" | "meta_r" | "command_r" | "rightwin" => "rightcmd",
        "caps_lock" => "capslock",
        "arrow_left" | "arrowleft" => "left",
        "arrow_right" | "arrowright" => "right",
        "arrow_up" | "arrowup" => "up",
        "arrow_down" | "arrowdown" => "down",
        "kp_enter" | "linefeed" | "enter" | "ret" | "↩" => "return",
        "esc" => "escape",
        "backspace" | "bksp" => "delete",
        "del" => "forwarddelete",
        "prior" | "pgup" | "page_up" => "pageup",
        "next" | "pgdn" | "page_down" => "pagedown",
        "spacebar" => "space",
        "bracketleft" => "[",
        "bracketright" => "]",
        "apostrophe" | "quote" => "'",
        "grave" | "backtick" => "`",
        "minus" => "-",
        "equal" | "equals" => "=",
        "plus" => "+",
        "comma" => ",",
        "period" => ".",
        "slash" => "/",
        "backslash" => "\\",
        "semicolon" => ";",
        "audio_raise_volume" => "volumeup",
        "audio_lower_volume" => "volumedown",
        "audio_mute" => "mute",
        other => other,
    };

    const VALID_KEYS: &[&str] = &[
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r",
        "s", "t", "u", "v", "w", "x", "y", "z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "=", "+", "-", "]", "[", "'", ";", "\\", ",", "/", ".", "`", "return", "tab", "space",
        "delete", "escape", "forwarddelete", "home", "end", "pageup", "pagedown", "left", "right",
        "down", "up", "help", "capslock", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9",
        "f10", "f11", "f12", "volumeup", "volumedown", "mute", "cmd", "shift", "option", "control",
        "fn", "rightcmd", "rightshift", "rightoption", "rightcontrol",
    ];

    if VALID_KEYS.contains(&mapped) {
        Some(mapped.to_string())
    } else {
        None
    }
}

fn json_num(val: &Value) -> Option<f64> {
    if val.is_boolean() {
        return None;
    }
    val.as_f64().filter(|f| f.is_finite())
}

fn extract_xy(
    data: &Map<String, Value>,
    width: u32,
    height: u32,
    x_key: &str,
    y_key: &str,
) -> Option<(u32, u32)> {
    let x = json_num(data.get(x_key)?)?;
    let y = json_num(data.get(y_key)?)?;
    denormalize_point(x, y, width, height).ok()
}

fn unsupported_say(name: &str, data: &Map<String, Value>, detail: &str) -> String {
    let mut bits = vec![format!("Unsupported Gemini action {name}")];
    if !detail.is_empty() {
        bits.push(detail.to_string());
    }
    if let Some(intent) = data.get("intent").and_then(Value::as_str)
        && !intent.trim().is_empty()
    {
        bits.push(format!("intent: {}", intent.trim()));
    }
    format_say(&bits.join("; "))
}

/// Convert one Gemini Computer Use function call into Freefall command lines.
pub fn action_to_lines(
    name: &str,
    args: Option<&Value>,
    width: u32,
    height: u32,
    require_confirmation_blocks: bool,
) -> Vec<String> {
    let action = name.trim().to_lowercase();
    let empty_map = Map::new();
    let data = args.and_then(Value::as_object).unwrap_or(&empty_map);

    if let Some(safety) = data.get("safety_decision").and_then(Value::as_object) {
        let decision = safety
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_lowercase();
        let explanation = safety
            .get("explanation")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if decision == "blocked" {
            let msg = if explanation.is_empty() {
                format!("Blocked action {action}")
            } else {
                format!("Blocked action {action}: {explanation}")
            };
            return vec![format_say(&msg)];
        }
        if decision == "require_confirmation" && require_confirmation_blocks {
            let msg = if explanation.is_empty() {
                format!("Confirmation required for {action}")
            } else {
                format!("Confirmation required for {action}: {explanation}")
            };
            return vec![format_say(&msg)];
        }
    }

    match action.as_str() {
        "click" | "click_at" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y}")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "double_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("double {x} {y}")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "triple_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y} left x3")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "right_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y} right")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "middle_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y} middle")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "move" | "hover_at" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("move {x} {y}")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "drag_and_drop" => {
            let start = extract_xy(data, width, height, "start_x", "start_y")
                .or_else(|| extract_xy(data, width, height, "x", "y"));
            let end = extract_xy(data, width, height, "end_x", "end_y")
                .or_else(|| extract_xy(data, width, height, "destination_x", "destination_y"));
            match (start, end) {
                (Some((x1, y1)), Some((x2, y2))) => vec![format!("drag {x1} {y1} {x2} {y2}")],
                _ => vec![unsupported_say(
                    &action,
                    data,
                    "missing or invalid drag coordinates",
                )],
            }
        }
        "scroll" | "scroll_at" | "scroll_document" => {
            let pt = if action == "scroll_document"
                && !data.contains_key("x")
                && !data.contains_key("y")
            {
                denormalize_point(500.0, 500.0, width, height).unwrap_or((width / 2, height / 2))
            } else {
                extract_xy(data, width, height, "x", "y").unwrap_or_else(|| {
                    denormalize_point(500.0, 500.0, width, height)
                        .unwrap_or((width / 2, height / 2))
                })
            };
            let direction = data
                .get("direction")
                .and_then(Value::as_str)
                .unwrap_or("down")
                .trim()
                .to_lowercase();
            let raw_mag = data
                .get("magnitude_in_pixels")
                .or_else(|| data.get("magnitude"))
                .and_then(json_num)
                .unwrap_or(DEFAULT_SCROLL_MAGNITUDE);
            let delta = match direction.as_str() {
                "down" => denormalize_magnitude(raw_mag, height).map(|m| (0, m)),
                "up" => denormalize_magnitude(raw_mag, height).map(|m| (0, -m)),
                "right" => denormalize_magnitude(raw_mag, width).map(|m| (m, 0)),
                "left" => denormalize_magnitude(raw_mag, width).map(|m| (-m, 0)),
                _ => {
                    return vec![unsupported_say(
                        &action,
                        data,
                        &format!("unknown scroll direction '{direction}'"),
                    )];
                }
            };
            match delta {
                Ok((dx, dy)) => vec![format!("scroll {} {} {} {}", pt.0, pt.1, dx, dy)],
                Err(e) => vec![unsupported_say(&action, data, &e)],
            }
        }
        "type" | "type_text_at" => {
            let mut lines = Vec::new();
            if data.contains_key("x") && data.contains_key("y") {
                match extract_xy(data, width, height, "x", "y") {
                    Some((x, y)) => lines.push(format!("click {x} {y}")),
                    None => return vec![unsupported_say(&action, data, "invalid x/y for type")],
                }
            }
            if data
                .get("clear_before_typing")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                lines.push("press cmd+a".to_string());
                lines.push("press delete".to_string());
            }
            if let Some(text) = data.get("text").and_then(Value::as_str)
                && !text.is_empty()
            {
                let chars: Vec<(usize, char)> = text.char_indices().collect();
                let mut i = 0;
                while i < chars.len() {
                    let start = chars[i].0;
                    let end_idx = (i + MAX_TYPE_CHARS).min(chars.len());
                    let end = if end_idx < chars.len() {
                        chars[end_idx].0
                    } else {
                        text.len()
                    };
                    lines.push(format!("type {}", quote_command_arg(&text[start..end])));
                    i = end_idx;
                }
            }
            if data
                .get("press_enter")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                lines.push("press return".to_string());
            }
            if lines.is_empty() {
                vec![unsupported_say(&action, data, "empty type text")]
            } else {
                lines
            }
        }
        "press_key" => match data
            .get("key")
            .and_then(Value::as_str)
            .and_then(normalize_gemini_key)
        {
            Some(norm) => vec![format!("press {norm}")],
            None => vec![unsupported_say(
                &action,
                data,
                &format!("unknown key {:?}", data.get("key")),
            )],
        },
        "hotkey" | "key_combination" => {
            let parts: Vec<String> = match data.get("keys") {
                Some(Value::String(s)) => s
                    .split('+')
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect(),
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect(),
                _ => Vec::new(),
            };
            if parts.is_empty() {
                return vec![unsupported_say(&action, data, "missing keys")];
            }
            let mut normalized = Vec::with_capacity(parts.len());
            for p in &parts {
                match normalize_gemini_key(p) {
                    Some(norm) => normalized.push(norm),
                    None => {
                        return vec![unsupported_say(
                            &action,
                            data,
                            &format!("unknown key '{p}'"),
                        )];
                    }
                }
            }
            vec![format!("press {}", normalized.join("+"))]
        }
        "key_down" => match data
            .get("key")
            .and_then(Value::as_str)
            .and_then(normalize_gemini_key)
        {
            Some(norm) => vec![format!("hold {norm}")],
            None => vec![unsupported_say(
                &action,
                data,
                &format!("unknown key {:?}", data.get("key")),
            )],
        },
        "key_up" => match data
            .get("key")
            .and_then(Value::as_str)
            .and_then(normalize_gemini_key)
        {
            Some(norm) => vec![format!("release {norm}")],
            None => vec![unsupported_say(
                &action,
                data,
                &format!("unknown key {:?}", data.get("key")),
            )],
        },
        "wait" | "wait_5_seconds" => {
            let raw_sec = if action == "wait_5_seconds" {
                Some(5.0)
            } else {
                match data.get("seconds") {
                    Some(v) => json_num(v),
                    None => Some(1.0),
                }
            };
            match raw_sec {
                Some(sec) => {
                    let ms = (sec * 1000.0).round().clamp(0.0, MAX_WAIT_MS as f64) as u64;
                    vec![format!("wait {ms}")]
                }
                None => vec![unsupported_say(
                    &action,
                    data,
                    &format!("invalid seconds {:?}", data.get("seconds")),
                )],
            }
        }
        "mouse_down" | "mouse_up" => {
            let raw_btn = data
                .get("button")
                .and_then(Value::as_str)
                .unwrap_or("left")
                .trim()
                .to_lowercase();
            let button = match raw_btn.as_str() {
                "left" | "right" | "middle" => raw_btn.as_str(),
                _ => "left",
            };
            let mut lines = Vec::new();
            if data.contains_key("x") || data.contains_key("y") {
                match extract_xy(data, width, height, "x", "y") {
                    Some((x, y)) => lines.push(format!("move {x} {y}")),
                    None => return vec![unsupported_say(&action, data, "invalid x/y")],
                }
            }
            if action == "mouse_down" {
                lines.push(format!("hold mouse {button}"));
            } else {
                lines.push("release mouse".to_string());
            }
            lines
        }
        _ => {
            let mut detail_parts = Vec::new();
            if action == "long_press"
                && let Some((x, y)) = extract_xy(data, width, height, "x", "y")
            {
                detail_parts.push(format!("at ({x}, {y})"));
            } else if action == "navigate"
                && let Some(u) = data.get("url").and_then(Value::as_str)
            {
                detail_parts.push(format!("url={u}"));
            } else if action == "open_app"
                && let Some(app) = data.get("app_name").and_then(Value::as_str)
            {
                detail_parts.push(format!("app={app}"));
            }
            let act_name = if action.is_empty() { "unknown" } else { &action };
            vec![unsupported_say(act_name, data, &detail_parts.join(", "))]
        }
    }
}

/// Build a Gemini Computer Use `streamGenerateContent` request payload.
#[allow(clippy::too_many_arguments)]
pub fn build_computer_use_payload(
    messages: &[Message],
    images: &[Frame],
    tools: &[ToolSpec],
    max_tokens: u32,
    environment: &str,
    excluded_predefined_functions: &[String],
    enable_prompt_injection_detection: Option<bool>,
    thinking_level: Option<&str>,
) -> Value {
    let system_parts: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "system" && !m.content.is_empty())
        .map(|m| m.content.as_str())
        .collect();

    let mut contents: Vec<Value> = messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| {
            let role = if m.role == "assistant" { "model" } else { "user" };
            json!({ "role": role, "parts": [{ "text": m.content }] })
        })
        .collect();

    if !images.is_empty() {
        let needs_user = contents
            .last()
            .and_then(|v| v.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user {
            contents.push(json!({ "role": "user", "parts": [] }));
        }
        let mut image_parts: Vec<Value> = images
            .iter()
            .map(|f| {
                json!({
                    "inlineData": {
                        "mimeType": f.mime,
                        "data": f.b64(),
                    }
                })
            })
            .collect();
        if let Some(last) = contents.last_mut()
            && let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut)
        {
            image_parts.append(arr);
            *arr = image_parts;
        }
    }

    if contents.is_empty() {
        contents.push(json!({
            "role": "user",
            "parts": [{ "text": "Inspect the screen and choose the next action." }]
        }));
    }

    let mut cu_cfg = Map::new();
    cu_cfg.insert(
        "environment".to_string(),
        Value::String(environment.to_string()),
    );
    if !excluded_predefined_functions.is_empty() {
        cu_cfg.insert(
            "excludedPredefinedFunctions".to_string(),
            json!(excluded_predefined_functions),
        );
    }
    if let Some(detect) = enable_prompt_injection_detection {
        cu_cfg.insert(
            "enablePromptInjectionDetection".to_string(),
            Value::Bool(detect),
        );
    }

    let mut request_tools = vec![json!({ "computerUse": Value::Object(cu_cfg) })];
    if !tools.is_empty() {
        let decls: Vec<Value> = tools
            .iter()
            .map(|t| {
                let mut m = Map::new();
                m.insert("name".to_string(), Value::String(t.name.clone()));
                m.insert(
                    "description".to_string(),
                    Value::String(t.description.clone()),
                );
                if !t.parameters.is_null() {
                    m.insert("parameters".to_string(), t.parameters.clone());
                }
                Value::Object(m)
            })
            .collect();
        request_tools.push(json!({ "functionDeclarations": decls }));
    }

    let level_map = thinking_level.map(|lvl| {
        let mut m = Map::new();
        m.insert("thinkingLevel".to_string(), Value::String(lvl.to_string()));
        m
    });
    let mut gen_cfg = Map::new();
    gen_cfg.insert(
        "maxOutputTokens".to_string(),
        Value::from(output_budget(max_tokens, level_map.as_ref())),
    );
    if let Some(m) = level_map {
        gen_cfg.insert("thinkingConfig".to_string(), Value::Object(m));
    }

    let mut payload = json!({
        "contents": contents,
        "tools": request_tools,
        "generationConfig": Value::Object(gen_cfg),
    });
    if !system_parts.is_empty()
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert(
            "systemInstruction".to_string(),
            json!({ "parts": [{ "text": system_parts.join("\n\n") }] }),
        );
    }
    payload
}

pub struct GeminiComputerUseProvider {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    pub environment: String,
    pub default_width: u32,
    pub default_height: u32,
    pub excluded_predefined_functions: Vec<String>,
    pub enable_prompt_injection_detection: Option<bool>,
    pub require_confirmation_blocks: bool,
    thinking_level: Arc<Mutex<Option<String>>>,
    timing: Arc<Mutex<StreamTiming>>,
}

impl GeminiComputerUseProvider {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let raw = model.into();
        let clean = if raw.trim().is_empty() {
            COMPUTER_USE_DEFAULT_MODEL.to_string()
        } else {
            raw.strip_prefix("models/").unwrap_or(&raw).to_string()
        };
        let default_lvl = default_thinking(&clean)
            .and_then(|m| m.get("thinkingLevel").and_then(Value::as_str).map(str::to_string));
        let base = base_url.into().trim_end_matches('/').to_string();
        Self {
            name: format!("gemini-computer-use:{clean}"),
            model: clean,
            api_key,
            base_url: if base.is_empty() {
                DEFAULT_BASE_URL.to_string()
            } else {
                base
            },
            environment: COMPUTER_USE_DEFAULT_ENV.to_string(),
            default_width: 1280,
            default_height: 800,
            excluded_predefined_functions: Vec::new(),
            enable_prompt_injection_detection: None,
            require_confirmation_blocks: true,
            thinking_level: Arc::new(Mutex::new(default_lvl)),
            timing: Arc::new(Mutex::new(StreamTiming::new())),
        }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        Self::new(model, config.api_key("gemini"), config.base_url("gemini"))
    }
}

#[async_trait]
impl PlannerProvider for GeminiComputerUseProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn coordinate_space(&self) -> CoordinateSpace {
        CoordinateSpace::Pixels
    }

    fn last_timing(&self) -> StreamTiming {
        self.timing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError> {
        let key = self
            .api_key
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| ProviderError::config("no Gemini API key (set GEMINI_API_KEY)"))?
            .to_string();

        let (width, height) = req
            .images
            .last()
            .map(|f| (f.width, f.height))
            .unwrap_or((self.default_width, self.default_height));
        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url, self.model
        );
        let mut headers = HashMap::new();
        headers.insert("x-goog-api-key".to_string(), key);
        headers.insert("content-type".to_string(), "application/json".to_string());

        let lvl = self
            .thinking_level
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut payload = build_computer_use_payload(
            &req.messages,
            &req.images,
            &req.tools,
            req.max_tokens,
            &self.environment,
            &self.excluded_predefined_functions,
            self.enable_prompt_injection_detection,
            lvl.as_deref(),
        );

        let mut retried = false;
        let mut events = loop {
            {
                let mut guard = self.timing.lock().unwrap_or_else(|e| e.into_inner());
                *guard = StreamTiming::new();
            }
            match sse_json_stream(
                &url,
                &headers,
                &payload,
                Some(Arc::clone(&self.timing)),
                &self.base_url,
                &self.name,
            )
            .await
            {
                Ok(stream) => break stream,
                Err(err) if drop_thinking_for_retry(&mut payload, &err) => {
                    retried = true;
                    continue;
                }
                Err(err) => return Err(err),
            }
        };

        let timing = Arc::clone(&self.timing);
        let thinking_slot = Arc::clone(&self.thinking_level);
        let require_confirm = self.require_confirmation_blocks;
        let (tx, rx) = tokio::sync::mpsc::channel(32);

        tokio::spawn(async move {
            let mut text_buffer = String::new();
            let mut yielded = false;

            let flush = |buf: &mut String| -> Option<String> {
                if buf.is_empty() {
                    return None;
                }
                let combined = buf.trim().to_string();
                buf.clear();
                if combined.is_empty() {
                    None
                } else {
                    Some(format!("{}\n", format_say(&combined)))
                }
            };

            while let Some(ev_res) = events.next().await {
                let ev = match ev_res {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                if let Some(err) = ev.get("error") {
                    let status = err
                        .get("status")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or_else(|| err.get("code").map(Value::to_string))
                        .unwrap_or_else(|| "unknown".to_string());
                    let _ = tx
                        .send(Err(ProviderError::new(format!(
                            "Gemini Computer Use error: {status}"
                        ))))
                        .await;
                    return;
                }
                if let Some(usage) = ev.get("usageMetadata")
                    && let Ok(mut guard) = timing.lock()
                {
                    if let Some(p) = usage.get("promptTokenCount").and_then(Value::as_u64) {
                        guard.input_tokens = Some(p);
                    }
                    if let Some(c) = usage.get("candidatesTokenCount").and_then(Value::as_u64) {
                        guard.output_tokens = Some(c);
                    }
                }
                if let Some(candidates) = ev.get("candidates").and_then(Value::as_array) {
                    for cand in candidates {
                        if let Some(parts) = cand
                            .get("content")
                            .and_then(|c| c.get("parts"))
                            .and_then(Value::as_array)
                        {
                            for part in parts {
                                if part.get("thought").and_then(Value::as_bool).unwrap_or(false) {
                                    continue;
                                }
                                if let Some(fc) = part
                                    .get("functionCall")
                                    .or_else(|| part.get("function_call"))
                                    .filter(|v| v.is_object())
                                {
                                    if let Some(pending) = flush(&mut text_buffer) {
                                        if let Ok(mut guard) = timing.lock() {
                                            guard.mark_token();
                                        }
                                        yielded = true;
                                        if tx.send(Ok(PlanChunk::plain(pending))).await.is_err() {
                                            return;
                                        }
                                    }
                                    let fn_name =
                                        fc.get("name").and_then(Value::as_str).unwrap_or("");
                                    let lines = action_to_lines(
                                        fn_name,
                                        fc.get("args"),
                                        width,
                                        height,
                                        require_confirm,
                                    );
                                    for line in lines {
                                        if let Ok(mut guard) = timing.lock() {
                                            guard.mark_token();
                                        }
                                        yielded = true;
                                        if tx
                                            .send(Ok(PlanChunk::plain(format!("{line}\n"))))
                                            .await
                                            .is_err()
                                        {
                                            return;
                                        }
                                    }
                                    continue;
                                }
                                if let Some(text) = part.get("text").and_then(Value::as_str)
                                    && !text.is_empty()
                                {
                                    text_buffer.push_str(text);
                                    if text.contains('\n')
                                        && let Some(pending) = flush(&mut text_buffer)
                                    {
                                        if let Ok(mut guard) = timing.lock() {
                                            guard.mark_token();
                                        }
                                        yielded = true;
                                        if tx.send(Ok(PlanChunk::plain(pending))).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(pending) = flush(&mut text_buffer) {
                if let Ok(mut guard) = timing.lock() {
                    guard.mark_token();
                }
                yielded = true;
                let _ = tx.send(Ok(PlanChunk::plain(pending))).await;
            }
            if retried && yielded
                && let Ok(mut guard) = thinking_slot.lock()
            {
                *guard = None;
            }
            if let Ok(mut guard) = timing.lock() {
                guard.mark_done();
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
