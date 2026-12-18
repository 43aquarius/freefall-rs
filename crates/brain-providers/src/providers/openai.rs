//! OpenAI Responses, OpenAI-Compatible (Ollama/LM Studio/vLLM), OpenRouter, DeepSeek, and Vercel providers.
//!
//! Ported from `openai_responses.py`, `openai_compatible.py`, `openrouter.py`, `deepseek.py`, and `vercel.py`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};
use url::Url;

use crate::http::{is_loopback, redact_provider_text, safe_error_text, sse_json_stream};
use crate::providers::{PlanStream, PlannerProvider};
use crate::types::{
    CoordinateSpace, Frame, Message, PlanChunk, PlanRequest, ProviderConfig, ProviderError,
    StreamTiming, ToolSpec, quote_command_arg,
};

pub const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
pub const VERCEL_DEFAULT_BASE_URL: &str = "https://ai-gateway.vercel.sh/v1";
pub const OLLAMA_PORT: u16 = 11434;
pub const OPENROUTER_REASONING_HEADROOM: u32 = 2048;

// ---------------------------------------------------------------------------
// OpenAI Responses API (`openai_responses.py`)
// ---------------------------------------------------------------------------

pub fn responses_image_part(frame: &Frame) -> Value {
    json!({
        "type": "input_image",
        "image_url": format!("data:image/jpeg;base64,{}", frame.b64()),
    })
}

pub fn build_responses_inputs(messages: &[Message], images: &[Frame]) -> Vec<Value> {
    let mut items: Vec<Value> = messages
        .iter()
        .map(|m| json!({ "role": m.role, "content": m.content }))
        .collect();
    if !images.is_empty() {
        let needs_user = items
            .last()
            .and_then(|v| v.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user {
            items.push(json!({ "role": "user", "content": "" }));
        }
        if let Some(last) = items.last_mut() {
            let text = last
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut parts: Vec<Value> = Vec::new();
            if !text.is_empty() {
                parts.push(json!({ "type": "input_text", "text": text }));
            }
            for f in images {
                parts.push(responses_image_part(f));
            }
            if let Some(obj) = last.as_object_mut() {
                obj.insert("content".to_string(), Value::Array(parts));
            }
        }
    }
    items
}

pub fn build_responses_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    tools: &[ToolSpec],
    max_tokens: u32,
) -> Value {
    let mut body = json!({
        "model": model,
        "input": build_responses_inputs(messages, images),
        "stream": true,
        "store": false,
        "max_output_tokens": max_tokens,
    });
    if !tools.is_empty()
        && let Some(obj) = body.as_object_mut()
    {
        let tool_list: Vec<Value> = tools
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
        obj.insert("tools".to_string(), Value::Array(tool_list));
    }
    body
}

fn responses_event_reason(event: &Value) -> String {
    let err = event
        .get("error")
        .filter(|v| v.is_object())
        .or_else(|| {
            let resp = event.get("response")?.as_object()?;
            resp.get("error")
                .filter(|v| v.is_object())
                .or_else(|| resp.get("incomplete_details").filter(|v| v.is_object()))
        });
    let Some(err_obj) = err else {
        return String::new();
    };
    let wrapped = json!({ "error": err_obj });
    let bytes = serde_json::to_vec(&wrapped).unwrap_or_default();
    let text = safe_error_text(&bytes, 200);
    if text.is_empty() {
        String::new()
    } else {
        format!(": {text}")
    }
}

pub struct OpenAIResponsesProvider {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    timing: Arc<Mutex<StreamTiming>>,
}

impl OpenAIResponsesProvider {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let model = model.into();
        let base_url = base_url.into().trim_end_matches('/').to_string();
        Self {
            name: format!("openai:{model}"),
            model,
            api_key,
            base_url: if base_url.is_empty() {
                OPENAI_DEFAULT_BASE_URL.to_string()
            } else {
                base_url
            },
            timing: Arc::new(Mutex::new(StreamTiming::new())),
        }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        let base = config.base_url("openai");
        Self::new(
            model,
            config.api_key("openai"),
            if base.is_empty() {
                OPENAI_DEFAULT_BASE_URL.to_string()
            } else {
                base
            },
        )
    }
}

#[async_trait]
impl PlannerProvider for OpenAIResponsesProvider {
    fn name(&self) -> &str {
        &self.name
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
            .clone()
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| ProviderError::config("no OpenAI API key (set OPENAI_API_KEY)"))?;

        {
            let mut guard = self.timing.lock().unwrap_or_else(|e| e.into_inner());
            *guard = StreamTiming::new();
        }

        let mut headers = HashMap::new();
        headers.insert("authorization".to_string(), format!("Bearer {key}"));
        headers.insert("content-type".to_string(), "application/json".to_string());

        let payload = build_responses_payload(
            &self.model,
            &req.messages,
            &req.images,
            &req.tools,
            req.max_tokens,
        );
        let url = format!("{}/responses", self.base_url);
        let mut events = sse_json_stream(
            &url,
            &headers,
            &payload,
            Some(Arc::clone(&self.timing)),
            &self.base_url,
            &self.name,
        )
        .await?;

        let timing = Arc::clone(&self.timing);
        let (tx, rx) = tokio::sync::mpsc::channel(32);

        tokio::spawn(async move {
            while let Some(ev_res) = events.next().await {
                let ev = match ev_res {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                match ev.get("type").and_then(Value::as_str) {
                    Some("response.output_text.delta") => {
                        if let Some(delta) = ev.get("delta").and_then(Value::as_str) {
                            if let Ok(mut guard) = timing.lock() {
                                guard.mark_token();
                            }
                            if tx.send(Ok(PlanChunk::plain(delta))).await.is_err() {
                                return;
                            }
                        }
                    }
                    Some("response.completed") => {
                        if let Ok(mut guard) = timing.lock() {
                            guard.mark_done();
                            if let Some(usage) = ev.get("response").and_then(|r| r.get("usage")) {
                                guard.input_tokens =
                                    usage.get("input_tokens").and_then(Value::as_u64);
                                guard.output_tokens =
                                    usage.get("output_tokens").and_then(Value::as_u64);
                            }
                        }
                        return;
                    }
                    Some(
                        kind @ ("error"
                        | "response.failed"
                        | "response.incomplete"
                        | "response.refusal.done"),
                    ) => {
                        let reason = responses_event_reason(&ev);
                        let _ = tx
                            .send(Err(ProviderError::new(format!(
                                "OpenAI Responses: {kind}{reason}"
                            ))))
                            .await;
                        return;
                    }
                    _ => {}
                }
            }
            let _ = tx
                .send(Err(ProviderError::new(
                    "Responses stream ended prematurely",
                )))
                .await;
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}

// ---------------------------------------------------------------------------
// OpenAI-Compatible Chat Completions (`openai_compatible.py`)
// ---------------------------------------------------------------------------

pub fn is_ollama(vendor: &str, base_url: &str) -> bool {
    if vendor == "ollama" {
        return true;
    }
    if let Ok(parsed) = Url::parse(base_url)
        && parsed.port() == Some(OLLAMA_PORT)
        && let Some(host) = parsed.host_str()
    {
        return is_loopback(host);
    }
    false
}

pub fn build_chat_completions_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
) -> Value {
    let mut out: Vec<Value> = messages
        .iter()
        .map(|m| json!({ "role": m.role, "content": m.content }))
        .collect();
    if !images.is_empty() {
        let needs_user = out
            .last()
            .and_then(|v| v.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user {
            out.push(json!({ "role": "user", "content": "" }));
        }
        if let Some(last) = out.last_mut() {
            let text = last
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut parts: Vec<Value> = images
                .iter()
                .map(|f| json!({ "type": "image_url", "image_url": { "url": f.data_url() } }))
                .collect();
            if !text.is_empty() {
                parts.push(json!({ "type": "text", "text": text }));
            }
            if let Some(obj) = last.as_object_mut() {
                obj.insert("content".to_string(), Value::Array(parts));
            }
        }
    }
    json!({
        "model": model,
        "messages": out,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream_options": { "include_usage": true },
    })
}

pub struct OpenAICompatibleProvider {
    pub vendor: String,
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    pub think_off: bool,
    pub reasoning_effort: String,
    pub coord_space: CoordinateSpace,
    timing: Arc<Mutex<StreamTiming>>,
}

impl OpenAICompatibleProvider {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        vendor: impl Into<String>,
        think_off: bool,
        reasoning_effort: impl Into<String>,
    ) -> Self {
        let model = model.into();
        let vendor = vendor.into();
        let coord_space = CoordinateSpace::for_model(&model);
        Self {
            name: format!("{vendor}:{model}"),
            vendor,
            model,
            api_key,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            think_off,
            reasoning_effort: reasoning_effort.into().trim().to_string(),
            coord_space,
            timing: Arc::new(Mutex::new(StreamTiming::new())),
        }
    }

    pub fn from_config(model: &str, vendor: &str, config: &ProviderConfig) -> Self {
        let key_vendor = if config.has_key_env(vendor) {
            vendor
        } else {
            "openai-compatible"
        };
        let base_url = config.base_url(vendor);
        let think_off = is_ollama(vendor, &base_url) && !config.ollama_think;
        Self::new(
            model,
            config.api_key(key_vendor),
            base_url,
            vendor,
            think_off,
            &config.reasoning_effort,
        )
    }

    pub fn headers(&self) -> HashMap<String, String> {
        let mut h = HashMap::new();
        h.insert("content-type".to_string(), "application/json".to_string());
        if let Some(ref key) = self.api_key
            && !key.is_empty()
        {
            h.insert("authorization".to_string(), format!("Bearer {key}"));
        }
        h
    }

    pub fn build_payload(&self, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
        let mut p = build_chat_completions_payload(&self.model, messages, images, max_tokens);
        if let Some(obj) = p.as_object_mut() {
            if self.think_off {
                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String("none".to_string()),
                );
                obj.insert("think".to_string(), Value::Bool(false));
            } else if !self.reasoning_effort.is_empty() {
                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String(self.reasoning_effort.clone()),
                );
            }
        }
        p
    }

    async fn stream_with_payload(
        &self,
        headers: HashMap<String, String>,
        payload: Value,
    ) -> Result<PlanStream, ProviderError> {
        if self.base_url.is_empty() {
            return Err(ProviderError::config(format!(
                "no base URL for {}",
                self.vendor
            )));
        }
        {
            let mut guard = self.timing.lock().unwrap_or_else(|e| e.into_inner());
            *guard = StreamTiming::new();
        }
        let url = format!("{}/chat/completions", self.base_url);
        let mut events = sse_json_stream(
            &url,
            &headers,
            &payload,
            Some(Arc::clone(&self.timing)),
            &self.base_url,
            &self.name,
        )
        .await?;

        let timing = Arc::clone(&self.timing);
        let vendor = self.vendor.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(32);

        tokio::spawn(async move {
            while let Some(ev_res) = events.next().await {
                let ev = match ev_res {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                if let Some(err) = ev.get("error") {
                    let msg = err
                        .as_object()
                        .and_then(|m| m.get("message"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| err.to_string());
                    let scrubbed: String = redact_provider_text(&msg, &[]).chars().take(200).collect();
                    let _ = tx
                        .send(Err(ProviderError::new(format!("{vendor} error: {scrubbed}"))))
                        .await;
                    return;
                }
                if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
                    for choice in choices {
                        if let Some(text) = choice
                            .get("delta")
                            .and_then(|d| d.get("content"))
                            .and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            if let Ok(mut guard) = timing.lock() {
                                guard.mark_token();
                            }
                            if tx.send(Ok(PlanChunk::plain(text))).await.is_err() {
                                return;
                            }
                        }
                        if choice.get("finish_reason").and_then(Value::as_str) == Some("length")
                            && let Ok(mut guard) = timing.lock()
                        {
                            guard.truncated = true;
                        }
                    }
                }
                if let Some(usage) = ev.get("usage").and_then(Value::as_object)
                    && let Ok(mut guard) = timing.lock()
                {
                    if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                        guard.input_tokens = Some(p);
                    }
                    if let Some(c) = usage.get("completion_tokens").and_then(Value::as_u64) {
                        guard.output_tokens = Some(c);
                    }
                }
            }
            if let Ok(mut guard) = timing.lock() {
                guard.mark_done();
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}

#[async_trait]
impl PlannerProvider for OpenAICompatibleProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn coordinate_space(&self) -> CoordinateSpace {
        self.coord_space
    }

    fn last_timing(&self) -> StreamTiming {
        self.timing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError> {
        let headers = self.headers();
        let payload = self.build_payload(&req.messages, &req.images, req.max_tokens);
        self.stream_with_payload(headers, payload).await
    }
}

// ---------------------------------------------------------------------------
// OpenRouter (`openrouter.py`)
// ---------------------------------------------------------------------------

pub struct OpenRouterProvider {
    inner: OpenAICompatibleProvider,
    reasoning_required: AtomicBool,
}

impl OpenRouterProvider {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        Self {
            inner: OpenAICompatibleProvider::new(model, api_key, base_url, "openrouter", false, ""),
            reasoning_required: AtomicBool::new(false),
        }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        Self::new(model, config.api_key("openrouter"), config.base_url("openrouter"))
    }

    pub fn headers(&self) -> Result<HashMap<String, String>, ProviderError> {
        if self.inner.api_key.as_deref().unwrap_or("").is_empty() {
            return Err(ProviderError::config(
                "no OpenRouter API key (set OPENROUTER_API_KEY)",
            ));
        }
        let mut h = self.inner.headers();
        h.insert("x-title".to_string(), "Freefall".to_string());
        Ok(h)
    }

    pub fn build_payload(&self, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
        let required = self.reasoning_required.load(Ordering::Relaxed);
        let budget = if required {
            max_tokens.saturating_add(OPENROUTER_REASONING_HEADROOM)
        } else {
            max_tokens
        };
        let mut p = self.inner.build_payload(messages, images, budget);
        if let Some(obj) = p.as_object_mut() {
            if required {
                obj.insert(
                    "reasoning".to_string(),
                    json!({ "effort": "low", "exclude": true }),
                );
            } else {
                obj.insert("reasoning".to_string(), json!({ "enabled": false }));
            }
            obj.insert("usage".to_string(), json!({ "include": true }));
        }
        p
    }
}

#[async_trait]
impl PlannerProvider for OpenRouterProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn coordinate_space(&self) -> CoordinateSpace {
        self.inner.coordinate_space()
    }

    fn last_timing(&self) -> StreamTiming {
        self.inner.last_timing()
    }

    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError> {
        let headers = self.headers()?;
        let payload = self.build_payload(&req.messages, &req.images, req.max_tokens);
        match self.inner.stream_with_payload(headers.clone(), payload).await {
            Ok(stream) => Ok(stream),
            Err(err) => {
                if self.reasoning_required.load(Ordering::Relaxed)
                    || !err.is_reasoning_mandatory()
                {
                    return Err(err);
                }
                self.reasoning_required.store(true, Ordering::Relaxed);
                let retry_payload = self.build_payload(&req.messages, &req.images, req.max_tokens);
                self.inner.stream_with_payload(headers, retry_payload).await
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DeepSeek (`deepseek.py`)
// ---------------------------------------------------------------------------

pub struct DeepSeekProvider {
    inner: OpenAICompatibleProvider,
}

impl DeepSeekProvider {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let mut inner =
            OpenAICompatibleProvider::new(model, api_key, base_url, "deepseek", false, "");
        inner.coord_space = CoordinateSpace::Norm1000;
        Self { inner }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        Self::new(model, config.api_key("deepseek"), config.base_url("deepseek"))
    }

    pub fn build_payload(&self, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
        let mut p = self.inner.build_payload(messages, images, max_tokens);
        if let Some(obj) = p.as_object_mut() {
            obj.insert("thinking".to_string(), json!({ "type": "disabled" }));
        }
        p
    }
}

#[async_trait]
impl PlannerProvider for DeepSeekProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn coordinate_space(&self) -> CoordinateSpace {
        CoordinateSpace::Norm1000
    }

    fn last_timing(&self) -> StreamTiming {
        self.inner.last_timing()
    }

    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError> {
        if self.inner.api_key.as_deref().unwrap_or("").is_empty() {
            return Err(ProviderError::config(
                "no DeepSeek API key (set DEEPSEEK_API_KEY)",
            ));
        }
        let headers = self.inner.headers();
        let payload = self.build_payload(&req.messages, &req.images, req.max_tokens);
        self.inner.stream_with_payload(headers, payload).await
    }
}

// ---------------------------------------------------------------------------
// Vercel AI Gateway (`vercel.py`)
// ---------------------------------------------------------------------------

fn format_tool_arg(value: &Value) -> String {
    match value {
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                if f.fract() == 0.0 && f.is_finite() {
                    format!("{}", f as i64)
                } else {
                    f.to_string()
                }
            } else {
                n.to_string()
            }
        }
        Value::String(s) => quote_command_arg(s),
        other => quote_command_arg(&other.to_string()),
    }
}

/// Convert one OpenAI-style function tool call into a Freefall command line.
pub fn tool_call_line(name: &str, arguments: &str, tools: &[ToolSpec]) -> String {
    let name = name.trim();
    let args_map = serde_json::from_str::<Value>(arguments.trim())
        .ok()
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    if args_map.len() == 1 {
        for key in ["line", "command"] {
            if let Some(s) = args_map.get(key).and_then(Value::as_str) {
                return s.trim().to_string();
            }
        }
    }

    let mut order: Vec<String> = Vec::new();
    if let Some(spec) = tools.iter().find(|t| t.name == name)
        && let Some(props) = spec.parameters.get("properties").and_then(Value::as_object)
    {
        for k in props.keys() {
            order.push(k.clone());
        }
    }
    for k in args_map.keys() {
        if !order.contains(k) {
            order.push(k.clone());
        }
    }

    let mut parts = vec![name.to_string()];
    for k in order {
        if let Some(val) = args_map.get(&k)
            && !val.is_null()
        {
            parts.push(format_tool_arg(val));
        }
    }
    parts.join(" ")
}

pub struct VercelProvider {
    inner: OpenAICompatibleProvider,
}

impl VercelProvider {
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let base = base_url.into();
        let base = if base.trim().is_empty() {
            VERCEL_DEFAULT_BASE_URL.to_string()
        } else {
            base
        };
        Self {
            inner: OpenAICompatibleProvider::new(model, api_key, base, "vercel", false, ""),
        }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        let base = config.base_url("vercel");
        Self::new(
            model,
            config.api_key("vercel"),
            if base.is_empty() {
                VERCEL_DEFAULT_BASE_URL.to_string()
            } else {
                base
            },
        )
    }

    pub fn build_payload(
        &self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
    ) -> Value {
        let mut p = self.inner.build_payload(messages, images, max_tokens);
        if !tools.is_empty()
            && let Some(obj) = p.as_object_mut()
        {
            let tool_list: Vec<Value> = tools
                .iter()
                .map(|t| {
                    let params = if t.parameters.is_null() {
                        json!({ "type": "object", "properties": {} })
                    } else {
                        t.parameters.clone()
                    };
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": params,
                        }
                    })
                })
                .collect();
            obj.insert("tools".to_string(), Value::Array(tool_list));
            obj.insert(
                "tool_choice".to_string(),
                Value::String("auto".to_string()),
            );
        }
        p
    }
}

#[async_trait]
impl PlannerProvider for VercelProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn coordinate_space(&self) -> CoordinateSpace {
        self.inner.coordinate_space()
    }

    fn last_timing(&self) -> StreamTiming {
        self.inner.last_timing()
    }

    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError> {
        if self.inner.api_key.as_deref().unwrap_or("").is_empty() {
            return Err(ProviderError::config(
                "no Vercel AI Gateway key (set AI_GATEWAY_API_KEY)",
            ));
        }
        if self.inner.base_url.is_empty() {
            return Err(ProviderError::config("no base URL for vercel"));
        }
        {
            let mut guard = self.inner.timing.lock().unwrap_or_else(|e| e.into_inner());
            *guard = StreamTiming::new();
        }
        let headers = self.inner.headers();
        let payload = self.build_payload(&req.messages, &req.images, &req.tools, req.max_tokens);
        let url = format!("{}/chat/completions", self.inner.base_url);
        let mut events = sse_json_stream(
            &url,
            &headers,
            &payload,
            Some(Arc::clone(&self.inner.timing)),
            &self.inner.base_url,
            self.inner.name(),
        )
        .await?;

        let timing = Arc::clone(&self.inner.timing);
        let tools = req.tools;
        let (tx, rx) = tokio::sync::mpsc::channel(32);

        tokio::spawn(async move {
            let mut calls: BTreeMap<usize, (String, String)> = BTreeMap::new();
            while let Some(ev_res) = events.next().await {
                let ev = match ev_res {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                if let Some(err) = ev.get("error") {
                    let msg = err
                        .as_object()
                        .and_then(|m| m.get("message"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| err.to_string());
                    let scrubbed: String = redact_provider_text(&msg, &[]).chars().take(200).collect();
                    let _ = tx
                        .send(Err(ProviderError::new(format!("vercel error: {scrubbed}"))))
                        .await;
                    return;
                }
                if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
                    for choice in choices {
                        if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
                            if let Some(text) = delta.get("content").and_then(Value::as_str)
                                && !text.is_empty()
                            {
                                if let Ok(mut guard) = timing.lock() {
                                    guard.mark_token();
                                }
                                if tx.send(Ok(PlanChunk::plain(text))).await.is_err() {
                                    return;
                                }
                            }
                            if let Some(tool_calls) =
                                delta.get("tool_calls").and_then(Value::as_array)
                            {
                                for tc in tool_calls {
                                    let idx = tc
                                        .get("index")
                                        .and_then(Value::as_u64)
                                        .map(|n| n as usize)
                                        .unwrap_or(calls.len());
                                    let entry = calls.entry(idx).or_default();
                                    if let Some(fn_obj) = tc.get("function") {
                                        if let Some(n) = fn_obj.get("name").and_then(Value::as_str)
                                        {
                                            entry.0.push_str(n);
                                        }
                                        if let Some(a) =
                                            fn_obj.get("arguments").and_then(Value::as_str)
                                        {
                                            entry.1.push_str(a);
                                        }
                                    }
                                }
                            }
                        }
                        if choice.get("finish_reason").and_then(Value::as_str) == Some("length")
                            && let Ok(mut guard) = timing.lock()
                        {
                            guard.truncated = true;
                        }
                    }
                }
                if let Some(usage) = ev.get("usage").and_then(Value::as_object)
                    && let Ok(mut guard) = timing.lock()
                {
                    if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                        guard.input_tokens = Some(p);
                    }
                    if let Some(c) = usage.get("completion_tokens").and_then(Value::as_u64) {
                        guard.output_tokens = Some(c);
                    }
                }
            }
            for (_, (name, arguments)) in calls {
                if !name.is_empty() {
                    if let Ok(mut guard) = timing.lock() {
                        guard.mark_token();
                    }
                    let line = format!("\n{}\n", tool_call_line(&name, &arguments, &tools));
                    if tx.send(Ok(PlanChunk::plain(line))).await.is_err() {
                        return;
                    }
                }
            }
            if let Ok(mut guard) = timing.lock() {
                guard.mark_done();
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
