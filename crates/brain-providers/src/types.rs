//! Self-contained types for planner providers, fast decision models, and the model catalog.

use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;
use std::time::Instant;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// HTTP status codes treated as transient server blips that can be retried once.
pub const BLIP_STATUS: &[u16] = &[429, 500, 502, 503, 504];
/// Default retry delay in seconds for a transient blip.
pub const BLIP_WAIT_S: f64 = 1.0;
/// Maximum retry delay in seconds when honouring `Retry-After`.
pub const BLIP_MAX_WAIT_S: f64 = 5.0;

/// Maximum characters emitted in one `type` command line.
pub const MAX_TYPE_CHARS: usize = 2_000;
/// Maximum milliseconds for a single `wait` command line.
pub const MAX_WAIT_MS: u64 = 10_000;

/// Coordinate space used by a planner model when emitting pointer coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum CoordinateSpace {
    #[default]
    Pixels,
    Norm1000,
}

impl CoordinateSpace {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pixels => "pixels",
            Self::Norm1000 => "norm1000",
        }
    }

    /// Convention by model id, for adapters that serve many vendors' models.
    pub fn for_model(model: &str) -> Self {
        static NORM_RE: OnceLock<Regex> = OnceLock::new();
        let re = NORM_RE.get_or_init(|| {
            Regex::new(r"^(?:qwen3-vl|qwen3\.5|holo-?3(?:\.\d+)?)(?:$|[:-])").expect("valid regex")
        });
        let lower = model.to_lowercase();
        let name = lower.rsplit('/').next().unwrap_or(&lower);
        if re.is_match(name) || lower.contains("gemini") {
            Self::Norm1000
        } else {
            Self::Pixels
        }
    }
}

impl fmt::Display for CoordinateSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned by planner providers on HTTP, protocol, configuration, or transport failures.
#[derive(Debug, Clone, Error)]
#[error("{message}")]
pub struct ProviderError {
    pub message: String,
    pub status: Option<u16>,
    pub retry_after: Option<f64>,
    pub is_network: bool,
}

impl ProviderError {
    pub fn new(message: impl Into<String>) -> Self {
        let raw = message.into();
        Self {
            message: crate::http::redact(&raw, &[]),
            status: None,
            retry_after: None,
            is_network: false,
        }
    }

    pub fn http(message: impl Into<String>, status: u16, retry_after: Option<f64>) -> Self {
        let raw = message.into();
        Self {
            message: crate::http::redact(&raw, &[]),
            status: Some(status),
            retry_after,
            is_network: false,
        }
    }

    pub fn network(message: impl Into<String>) -> Self {
        let raw = message.into();
        Self {
            message: crate::http::redact(&raw, &[]),
            status: None,
            retry_after: None,
            is_network: true,
        }
    }

    pub fn config(message: impl Into<String>) -> Self {
        Self::new(message)
    }

    /// HTTP status from `self.status`, falling back to parsing `HTTP <NNN>` in the message.
    pub fn effective_status(&self) -> Option<u16> {
        if self.status.is_some() {
            return self.status;
        }
        static HTTP_STATUS_RE: OnceLock<Regex> = OnceLock::new();
        let re = HTTP_STATUS_RE.get_or_init(|| Regex::new(r"\bHTTP (\d{3})\b").expect("valid regex"));
        re.captures(&self.message)
            .and_then(|c| c.get(1))
            .and_then(|m| m.as_str().parse::<u16>().ok())
    }

    /// Seconds to wait before retrying the turn once more, or `None` when not a transient blip.
    pub fn blip_delay(&self) -> Option<f64> {
        if let Some(status) = self.effective_status()
            && BLIP_STATUS.contains(&status)
        {
            return Some(match self.retry_after {
                Some(wait) => wait.min(BLIP_MAX_WAIT_S),
                None => BLIP_WAIT_S,
            });
        }
        if self.is_network {
            return Some(BLIP_WAIT_S);
        }
        None
    }

    /// Actionable one-sentence hint for the user after a failed model call.
    pub fn next_step(&self) -> Option<&'static str> {
        if let Some(status) = self.effective_status() {
            return match status {
                401 | 403 => Some(
                    "Re-enter the key in Settings > Models (or check the key variable for the command line).",
                ),
                429 => Some("Wait a minute or pick another model."),
                s if BLIP_STATUS.contains(&s) => Some("Try again in a minute or pick another model."),
                _ => None,
            };
        }
        if self.is_network {
            return Some("Check your connection or proxy, then try again.");
        }
        None
    }

    /// True when Ollama/Qwen failed parsing `<tool_call>` XML in its own reply.
    pub fn unreadable_reply(&self) -> bool {
        let lower = self.message.to_lowercase();
        lower.contains("xml syntax error") || lower.contains("tool call parsing failed")
    }

    /// True when the error originated from an HTTP 400 response.
    pub fn is_http_400(&self) -> bool {
        self.status == Some(400) || self.message.starts_with("HTTP 400 from ")
    }

    /// True when OpenRouter refused `reasoning: {enabled: false}` for a mandatory-reasoning model.
    pub fn is_reasoning_mandatory(&self) -> bool {
        self.message.starts_with("HTTP 400 from ")
            && self.message.to_lowercase().contains("reasoning is mandatory")
    }
}

/// Error returned by fast decision backends.
#[derive(Debug, Clone, Error)]
pub enum DeciderError {
    /// The backend answered, but with nothing usable (fail closed: do NOT fall back to local).
    #[error("malformed decision: {0}")]
    Malformed(String),
    /// The backend could not be reached, timed out, or returned 408/429/5xx (may fall back).
    #[error("decider unavailable: {0}")]
    Unavailable(String),
    /// Configuration error (unknown decider, missing key, unsupported model).
    #[error("decider config error: {0}")]
    Config(String),
    /// Invalid question specification.
    #[error("invalid decision question: {0}")]
    Validation(String),
    /// Underlying provider error (for structured decider).
    #[error(transparent)]
    Provider(#[from] ProviderError),
}

impl DeciderError {
    /// Returns true if this error should fail closed rather than falling back to the local decider.
    pub fn fails_closed(&self) -> bool {
        matches!(self, Self::Malformed(_) | Self::Validation(_))
    }
}

/// Wall-clock timing marks for one streamed planner request.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// True if the reply stopped at `max_tokens` (the last line may be truncated).
    pub truncated: bool,
}

impl Default for StreamTiming {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTiming {
    pub fn new() -> Self {
        Self {
            request_start: Instant::now(),
            headers_at: None,
            first_token_at: None,
            done_at: None,
            input_tokens: None,
            output_tokens: None,
            truncated: false,
        }
    }

    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    pub fn mark_done(&mut self) {
        self.done_at = Some(Instant::now());
    }

    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_token_at
            .map(|t| t.saturating_duration_since(self.request_start).as_secs_f64() * 1000.0)
    }

    pub fn total_ms(&self) -> Option<f64> {
        self.done_at
            .map(|t| t.saturating_duration_since(self.request_start).as_secs_f64() * 1000.0)
    }
}

/// A screenshot frame sent to vision-capable models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_frame_mime")]
    pub mime: String,
}

fn default_frame_mime() -> String {
    "image/jpeg".to_string()
}

impl Frame {
    pub fn new(jpeg: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            jpeg,
            width,
            height,
            mime: default_frame_mime(),
        }
    }

    pub fn b64(&self) -> String {
        BASE64_STANDARD.encode(&self.jpeg)
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.b64())
    }
}

/// A single chat message in a planner request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Tool/function specification passed to tool-capable providers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub parameters: serde_json::Value,
}

/// Request payload passed to `PlannerProvider::stream`.
#[derive(Debug, Clone, Default)]
pub struct PlanRequest {
    pub messages: Vec<Message>,
    pub images: Vec<Frame>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: u32,
}

impl PlanRequest {
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            images: Vec::new(),
            tools: Vec::new(),
            max_tokens: 800,
        }
    }

    pub fn with_images(mut self, images: Vec<Frame>) -> Self {
        self.images = images;
        self
    }

    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }
}

/// One streamed chunk yielded by a planner provider.
///
/// Providers that can see the same text twice (retried turns, reconnects,
/// repeated tool calls) set `offset` and `attempt` so downstream guards can
/// deduplicate cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanChunk {
    pub text: String,
    pub offset: Option<usize>,
    pub attempt: u32,
}

impl PlanChunk {
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            offset: None,
            attempt: 0,
        }
    }

    pub fn delta(text: impl Into<String>, offset: usize, attempt: u32) -> Self {
        Self {
            text: text.into(),
            offset: Some(offset),
            attempt,
        }
    }
}

/// Split `"vendor:model"` into `(vendor_lowercase, model_trimmed)`.
pub fn split_spec(spec: &str) -> (String, String) {
    match spec.split_once(':') {
        Some((vendor, rest)) => (vendor.trim().to_lowercase(), rest.trim().to_string()),
        None => (spec.trim().to_lowercase(), String::new()),
    }
}

/// Parsed provider specification plus optional overrides.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderSpec {
    pub vendor: String,
    pub model: String,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
}

impl ProviderSpec {
    pub fn parse(spec: &str) -> Self {
        let (vendor, model) = split_spec(spec);
        Self {
            vendor,
            model,
            api_key: None,
            base_url: None,
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    pub fn canonical_name(&self) -> String {
        if self.model.is_empty() {
            self.vendor.clone()
        } else {
            format!("{}:{}", self.vendor, self.model)
        }
    }
}

/// Configuration passed to provider/decider factories and catalog loaders.
#[derive(Debug, Clone, Default)]
pub struct ProviderConfig {
    /// Explicit API keys by canonical vendor name (overrides env lookup).
    pub api_keys: HashMap<String, String>,
    /// Custom env var names per vendor (overrides `DEFAULT_KEY_ENVS`).
    pub key_envs: HashMap<String, Vec<String>>,
    /// Explicit base URLs by vendor name (overrides `DEFAULT_BASE_URLS`).
    pub base_urls: HashMap<String, String>,
    /// Data directory for caches and Codex workdir (defaults to `~/.freefall`).
    pub data_dir: Option<String>,
    /// Explicit path to the `codex` binary.
    pub codex_bin: Option<String>,
    /// Codex reasoning effort (defaults to `"low"`).
    pub codex_effort: String,
    /// Allow Ollama thinking models to think (defaults to `false`).
    pub ollama_think: bool,
    /// Optional `reasoning_effort` forwarded to OpenAI-compatible servers.
    pub reasoning_effort: String,
}

impl ProviderConfig {
    pub fn new() -> Self {
        Self {
            codex_effort: "low".to_string(),
            ..Self::default()
        }
    }

    /// Resolve API key for `vendor`: explicit `api_keys` map first, then configured or default env vars.
    pub fn api_key(&self, vendor: &str) -> Option<String> {
        let v = vendor.trim().to_lowercase();
        if let Some(k) = self.api_keys.get(&v)
            && !k.trim().is_empty()
        {
            return Some(k.trim().to_string());
        }
        let envs: Vec<&str> = if let Some(custom) = self.key_envs.get(&v) {
            custom.iter().map(String::as_str).collect()
        } else {
            crate::catalog::default_key_envs(&v).to_vec()
        };
        for env_name in envs {
            if let Ok(val) = std::env::var(env_name)
                && !val.trim().is_empty()
            {
                return Some(val.trim().to_string());
            }
        }
        None
    }

    /// Resolve base URL for `vendor`: explicit `base_urls` map first, then `DEFAULT_BASE_URLS`.
    pub fn base_url(&self, vendor: &str) -> String {
        let v = vendor.trim().to_lowercase();
        if let Some(url) = self.base_urls.get(&v)
            && !url.trim().is_empty()
        {
            return url.trim().trim_end_matches('/').to_string();
        }
        crate::catalog::default_base_url(&v)
            .unwrap_or("")
            .trim_end_matches('/')
            .to_string()
    }

    pub fn has_key_env(&self, vendor: &str) -> bool {
        let v = vendor.trim().to_lowercase();
        self.key_envs.contains_key(&v) || !crate::catalog::default_key_envs(&v).is_empty()
    }
}

/// Kind of bounded decision question.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecisionKind {
    Predicate,
    Choice,
    Score,
}

impl DecisionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Predicate => "predicate",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

impl fmt::Display for DecisionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One typed question sent to a `Decider`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionQuestion {
    pub name: String,
    pub kind: DecisionKind,
    pub instructions: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<u8>,
}

impl DecisionQuestion {
    pub fn predicate(name: impl Into<String>, instructions: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: DecisionKind::Predicate,
            instructions: instructions.into(),
            options: None,
            levels: None,
        }
    }

    pub fn choice(
        name: impl Into<String>,
        instructions: impl Into<String>,
        options: Vec<String>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: DecisionKind::Choice,
            instructions: instructions.into(),
            options: Some(options),
            levels: None,
        }
    }

    pub fn score(name: impl Into<String>, instructions: impl Into<String>, levels: u8) -> Self {
        Self {
            name: name.into(),
            kind: DecisionKind::Score,
            instructions: instructions.into(),
            options: None,
            levels: Some(levels),
        }
    }

    /// Standard question: is this transcript chunk addressed to the assistant?
    pub fn addressed_to_agent() -> Self {
        Self::predicate(
            "addressed_to_agent",
            "Is this transcript chunk a request or instruction addressed to the computer \
             assistant (as opposed to background talk, a phone call, or the user talking \
             to someone else)?",
        )
    }

    /// Standard question: which candidate screen element did the user refer to?
    pub fn target(options: Vec<String>) -> Self {
        Self::choice(
            "target",
            "The user referred to something on screen (for example 'this' or 'that'). \
             Which candidate element do they most likely mean?",
            options,
        )
    }

    /// Standard question: did the expected effect happen on screen?
    pub fn step_done() -> Self {
        Self::predicate(
            "step_done",
            "Looking at the latest screenshot, has the expected effect described in the text happened?",
        )
    }

    /// Standard question: is executing this computer action irreversible and high-risk?
    pub fn risk(levels: u8) -> Self {
        Self::score(
            "risk",
            "Is executing this computer action right now irreversible and high-risk? High \
             only for: sending a message, email or post (pressing Send, or Return in a \
             message box), deleting files or data, purchases and payments, entering a \
             password or other credentials. Everything else is low, even when it changes \
             something: opening, navigating, scrolling, typing into ordinary fields, \
             editing a draft, saving, closing or quitting an app, dragging, copying, pasting.",
            levels,
        )
    }

    /// Standard question: is the current plan stale?
    pub fn needs_replan() -> Self {
        Self::predicate(
            "needs_replan",
            "Given the latest screenshot and the plan in the text, is the plan stale \
             (the screen changed in a way that makes the remaining steps wrong, e.g. a \
             dialog, error, login wall or a different app appeared)?",
        )
    }
}

/// Shared observation input passed to `Decider::decide`.
#[derive(Debug, Clone, Default)]
pub struct DecisionInput {
    pub text: String,
    pub images: Vec<Frame>,
    pub state: Option<serde_json::Value>,
}

impl DecisionInput {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            images: Vec::new(),
            state: None,
        }
    }

    pub fn with_images(mut self, images: Vec<Frame>) -> Self {
        self.images = images;
        self
    }

    pub fn with_state(mut self, state: serde_json::Value) -> Self {
        self.state = Some(state);
        self
    }
}

/// Typed answer returned by a `Decider` for one `DecisionQuestion`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionAnswer {
    pub name: String,
    pub kind: DecisionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<HashMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(default)]
    pub latency_ms: f64,
    #[serde(default)]
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

impl DecisionAnswer {
    pub fn new(name: impl Into<String>, kind: DecisionKind, backend: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind,
            probability: None,
            choice: None,
            probabilities: None,
            score: None,
            latency_ms: 0.0,
            backend: backend.into(),
            confidence: None,
        }
    }
}

/// Double-quoted command argument with standard Freefall escapes.
pub fn quote_command_arg(text: &str) -> String {
    let escaped = text
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\n', "\\n")
        .replace('\t', "\\t");
    format!("\"{escaped}\"")
}
