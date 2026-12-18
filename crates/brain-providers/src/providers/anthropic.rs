//! Anthropic Messages API (streaming SSE).
//!
//! Ported from `freefall/providers/anthropic.py`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::http::sse_json_stream;
use crate::providers::{PlanStream, PlannerProvider};
use crate::types::{Frame, Message, PlanChunk, PlanRequest, ProviderConfig, ProviderError, StreamTiming};

pub const API_VERSION: &str = "2023-06-01";
pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com/v1";

/// Build the Anthropic `/messages` JSON request payload.
pub fn build_payload(model: &str, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
    let system: String = messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    let mut convo: Vec<Value> = messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| {
            json!({
                "role": m.role,
                "content": [{ "type": "text", "text": m.content }],
            })
        })
        .collect();

    if !images.is_empty() {
        let needs_user = convo
            .last()
            .and_then(|v| v.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user {
            convo.push(json!({ "role": "user", "content": [] }));
        }
        let mut blocks: Vec<Value> = images
            .iter()
            .map(|f| {
                json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": f.mime,
                        "data": f.b64(),
                    }
                })
            })
            .collect();
        if let Some(last) = convo.last_mut()
            && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
        {
            // Images before the text of the last user turn, as Anthropic recommends.
            blocks.append(arr);
            *arr = blocks;
        }
    }

    let mut payload = json!({
        "model": model,
        "max_tokens": max_tokens,
        "messages": convo,
        "stream": true,
    });
    if !system.is_empty()
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("system".to_string(), Value::String(system));
    }
    payload
}

pub struct AnthropicProvider {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    timing: Arc<Mutex<StreamTiming>>,
}

impl AnthropicProvider {
    pub fn new(model: impl Into<String>, api_key: Option<String>, base_url: impl Into<String>) -> Self {
        let model = model.into();
        let base_url = base_url.into().trim_end_matches('/').to_string();
        Self {
            name: format!("anthropic:{model}"),
            model,
            api_key,
            base_url: if base_url.is_empty() {
                DEFAULT_BASE_URL.to_string()
            } else {
                base_url
            },
            timing: Arc::new(Mutex::new(StreamTiming::new())),
        }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        Self::new(model, config.api_key("anthropic"), config.base_url("anthropic"))
    }
}

#[async_trait]
impl PlannerProvider for AnthropicProvider {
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
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| ProviderError::config("no Anthropic API key (set ANTHROPIC_API_KEY)"))?;

        {
            let mut guard = self.timing.lock().unwrap_or_else(|e| e.into_inner());
            *guard = StreamTiming::new();
        }

        let mut headers = HashMap::new();
        headers.insert("x-api-key".to_string(), key.to_string());
        headers.insert("anthropic-version".to_string(), API_VERSION.to_string());
        headers.insert("content-type".to_string(), "application/json".to_string());

        let payload = build_payload(&self.model, &req.messages, &req.images, req.max_tokens);
        let url = format!("{}/messages", self.base_url);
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
                    Some("content_block_delta") => {
                        let Some(delta) = ev.get("delta").and_then(Value::as_object) else {
                            let _ = tx
                                .send(Err(ProviderError::new(
                                    "Anthropic sent an invalid content block delta",
                                )))
                                .await;
                            return;
                        };
                        if delta.get("type").and_then(Value::as_str) != Some("text_delta") {
                            continue;
                        }
                        let Some(text) = delta.get("text").and_then(Value::as_str) else {
                            let _ = tx
                                .send(Err(ProviderError::new(
                                    "Anthropic sent an invalid content block delta",
                                )))
                                .await;
                            return;
                        };
                        if !text.is_empty() {
                            if let Ok(mut guard) = timing.lock() {
                                guard.mark_token();
                            }
                            if tx.send(Ok(PlanChunk::plain(text))).await.is_err() {
                                return;
                            }
                        }
                    }
                    Some("message_start") => {
                        if let Some(tokens) = ev
                            .get("message")
                            .and_then(|m| m.get("usage"))
                            .and_then(|u| u.get("input_tokens"))
                            .and_then(Value::as_u64)
                            && let Ok(mut guard) = timing.lock()
                        {
                            guard.input_tokens = Some(tokens);
                        }
                    }
                    Some("message_delta") => {
                        if let Ok(mut guard) = timing.lock() {
                            if let Some(tokens) = ev
                                .get("usage")
                                .and_then(|u| u.get("output_tokens"))
                                .and_then(Value::as_u64)
                            {
                                guard.output_tokens = Some(tokens);
                            }
                            if ev
                                .get("delta")
                                .and_then(|d| d.get("stop_reason"))
                                .and_then(Value::as_str)
                                == Some("max_tokens")
                            {
                                guard.truncated = true;
                            }
                        }
                    }
                    Some("error") => {
                        let err_type = ev
                            .get("error")
                            .and_then(|e| e.get("type"))
                            .and_then(Value::as_str)
                            .unwrap_or("unknown");
                        let _ = tx
                            .send(Err(ProviderError::new(format!("Anthropic error: {err_type}"))))
                            .await;
                        return;
                    }
                    Some("message_stop") => {
                        if let Ok(mut guard) = timing.lock() {
                            guard.mark_done();
                        }
                        return;
                    }
                    _ => {}
                }
            }
            let _ = tx
                .send(Err(ProviderError::new(
                    "Anthropic stream ended before message_stop",
                )))
                .await;
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
