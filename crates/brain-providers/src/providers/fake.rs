//! Scripted provider for offline tests and dry-run demos.
//!
//! Ported from `freefall/providers/fake.py`.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use crate::providers::{PlanStream, PlannerProvider};
use crate::types::{Frame, Message, PlanChunk, PlanRequest, ProviderError, StreamTiming};

pub const DEFAULT_SCRIPT: &str = "open \"Safari\"\nwait 500\ndone \"opened Safari (scripted)\"\n";

/// Build the dry-run demo script, clamping coordinates to the screenshot center when smaller than 640x360.
pub fn demo_script(frame: Option<&Frame>) -> String {
    let (mut x, mut y) = (640u32, 360u32);
    if let Some(f) = frame
        && (x >= f.width || y >= f.height)
    {
        x = f.width / 2;
        y = f.height / 2;
    }
    format!(
        "say \"This is a dry run. I plan every click and key, and post nothing.\"\n\
         move {x} {y}\n\
         click {x} {y}\n\
         type \"hello from Freefall\"\n\
         done \"dry run finished, nothing was sent to your apps\"\n"
    )
}

/// Deterministic splitmix64 PRNG for `unreliable()` chunk delivery tests.
struct SimpleRng(u64);

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

/// Cut `text` into `PlanChunk` deltas simulating duplicates, neighbour swaps, late copies, and restarts.
pub fn unreliable_chunks(
    text: &str,
    chunk_size: usize,
    seed: u64,
    restart_after: Option<usize>,
) -> Vec<PlanChunk> {
    let chunk_size = chunk_size.max(1);
    let mut parts: Vec<PlanChunk> = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        let start_byte = chars[i].0;
        let end_idx = (i + chunk_size).min(chars.len());
        let end_byte = if end_idx < chars.len() {
            chars[end_idx].0
        } else {
            text.len()
        };
        parts.push(PlanChunk::delta(&text[start_byte..end_byte], start_byte, 0));
        i = end_idx;
    }

    let mut rng = SimpleRng::new(seed);
    let mut out: Vec<PlanChunk> = Vec::new();
    for p in &parts {
        out.push(p.clone());
        if rng.next_f64() < 0.25 {
            out.push(p.clone());
        }
    }
    let mut idx = 0;
    while idx + 1 < out.len() {
        if rng.next_f64() < 0.5 {
            out.swap(idx, idx + 1);
        }
        idx += 3;
    }
    if parts.len() > 2 {
        let early = &parts[rng.gen_range(parts.len() / 2)];
        let insert_at = out.len().saturating_sub(1);
        out.insert(insert_at, early.clone());
    }
    if let Some(cut) = restart_after {
        out.truncate(cut);
        for p in &parts {
            out.push(PlanChunk::delta(
                p.text.clone(),
                p.offset.unwrap_or(0),
                1,
            ));
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct FakeCall {
    pub messages: Vec<Message>,
    pub images_count: usize,
}

/// Scripted offline planner provider.
pub struct FakeProvider {
    pub model: String,
    pub name: String,
    pub scripts: Vec<String>,
    pub chunk_size: usize,
    pub delay: Duration,
    pub first_token_delay: Duration,
    pub unreliable_seed: Option<u64>,
    pub restart_after: Option<usize>,
    calls: Arc<Mutex<Vec<FakeCall>>>,
    timing: Arc<Mutex<StreamTiming>>,
}

impl FakeProvider {
    pub fn new(model: impl Into<String>, scripts: Vec<String>) -> Self {
        let model_str = model.into();
        let model_clean = if model_str.is_empty() {
            "scripted".to_string()
        } else {
            model_str
        };
        let scripts = if scripts.is_empty() {
            if model_clean == "demo" {
                vec![demo_script(None)]
            } else {
                vec![DEFAULT_SCRIPT.to_string()]
            }
        } else {
            scripts
        };
        Self {
            name: format!("fake:{model_clean}"),
            model: model_clean,
            scripts,
            chunk_size: 7,
            delay: Duration::ZERO,
            first_token_delay: Duration::ZERO,
            unreliable_seed: None,
            restart_after: None,
            calls: Arc::new(Mutex::new(Vec::new())),
            timing: Arc::new(Mutex::new(StreamTiming::new())),
        }
    }

    pub fn with_script(model: impl Into<String>, script: impl Into<String>) -> Self {
        Self::new(model, vec![script.into()])
    }

    pub fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size.max(1);
        self
    }

    pub fn with_delays(mut self, first_token_delay: Duration, chunk_delay: Duration) -> Self {
        self.first_token_delay = first_token_delay;
        self.delay = chunk_delay;
        self
    }

    pub fn with_unreliable(mut self, seed: u64, restart_after: Option<usize>) -> Self {
        self.unreliable_seed = Some(seed);
        self.restart_after = restart_after;
        self
    }

    pub fn calls(&self) -> Vec<FakeCall> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn from_env(model: &str) -> Result<Self, ProviderError> {
        let mut scripts = if model == "demo" {
            vec![demo_script(None)]
        } else {
            Vec::new()
        };

        if scripts.is_empty()
            && let Ok(path) = std::env::var("FREEFALL_FAKE_SCRIPT_FILE")
            && !path.is_empty()
        {
            let raw = std::fs::read_to_string(Path::new(&path)).map_err(|e| {
                ProviderError::config(format!(
                    "FREEFALL_FAKE_SCRIPT_FILE: cannot read {path} ({e})"
                ))
            })?;
            if !raw.trim().is_empty() {
                scripts = raw
                    .split("\n---\n")
                    .map(|part| format!("{}\n", part.trim_matches('\n')))
                    .collect();
            }
        }

        let delay_ms = std::env::var("FREEFALL_FAKE_CHUNK_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        let ttft_ms = std::env::var("FREEFALL_FAKE_TTFT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        let seed = std::env::var("FREEFALL_FAKE_UNRELIABLE")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());

        let mut provider = Self::new(model, scripts).with_delays(
            Duration::from_secs_f64((ttft_ms / 1000.0).max(0.0)),
            Duration::from_secs_f64((delay_ms / 1000.0).max(0.0)),
        );
        provider.unreliable_seed = seed;
        Ok(provider)
    }
}

#[async_trait]
impl PlannerProvider for FakeProvider {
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
        let call_index = {
            let mut calls = self.calls.lock().unwrap_or_else(|e| e.into_inner());
            calls.push(FakeCall {
                messages: req.messages,
                images_count: req.images.len(),
            });
            calls.len() - 1
        };

        let script_idx = call_index.min(self.scripts.len() - 1);
        let mut text = self.scripts[script_idx].clone();
        if self.model == "demo" && text == demo_script(None) && !req.images.is_empty() {
            text = demo_script(req.images.last());
        }

        let pieces: Vec<PlanChunk> = if let Some(seed) = self.unreliable_seed {
            unreliable_chunks(
                &text,
                self.chunk_size,
                seed.wrapping_add(call_index as u64),
                self.restart_after,
            )
        } else {
            let mut out = Vec::new();
            let chars: Vec<(usize, char)> = text.char_indices().collect();
            let mut i = 0;
            while i < chars.len() {
                let start = chars[i].0;
                let end_idx = (i + self.chunk_size).min(chars.len());
                let end = if end_idx < chars.len() {
                    chars[end_idx].0
                } else {
                    text.len()
                };
                out.push(PlanChunk::plain(&text[start..end]));
                i = end_idx;
            }
            out
        };

        let timing = Arc::clone(&self.timing);
        {
            let mut guard = timing.lock().unwrap_or_else(|e| e.into_inner());
            *guard = StreamTiming::new();
        }
        let first_token_delay = self.first_token_delay;
        let delay = self.delay;

        let (tx, rx) = tokio::sync::mpsc::channel(32);
        tokio::spawn(async move {
            if !first_token_delay.is_zero() {
                tokio::time::sleep(first_token_delay).await;
            }
            if let Ok(mut guard) = timing.lock() {
                guard.mark_headers();
            }
            for piece in pieces {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if let Ok(mut guard) = timing.lock() {
                    guard.mark_token();
                }
                if tx.send(Ok(piece)).await.is_err() {
                    return;
                }
            }
            if let Ok(mut guard) = timing.lock() {
                guard.mark_done();
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
