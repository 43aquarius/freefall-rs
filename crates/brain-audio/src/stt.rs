//! Pluggable speech-to-text backends, strict loopback-only local Whisper client,
//! pinned SHA-256 local model catalog, and early-transcription voice pipeline.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine;
use regex::Regex;
use reqwest::multipart::{Form, Part};
use serde_json::json;
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::task::JoinHandle;
use url::{Host, Url};

use crate::utterance::{SILENCE_DBFS, clean_transcript};
use crate::vad::rms_dbfs;
use crate::wav::{WavError, pcm_seconds, pcm_to_wav, resample};

pub const LOCAL_VENDOR: &str = "whisper-local";
pub const LOCAL_RATE: u32 = 16_000;
pub const LOCAL_DEFAULT_MODEL: &str = "whisper-1";
pub const DEEPSEEK_MAX_SECONDS: f64 = 120.0;
pub const EARLY_WINDOW_MS: u32 = 30;

/// Supported ISO 639-1 language display names.
pub const LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("it", "Italian"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
];

#[derive(Debug, Error)]
pub enum SttError {
    #[error("no API key for STT {name}")]
    MissingKey { name: String, vendor_label: String },
    #[error("{0}")]
    LocalUrl(String),
    #[error("{message}")]
    LocalSpeech { message: String, detail: String },
    #[error("{vendor_label} speech-to-text takes at most {limit_s:.0} s at a time; this was {} s, so nothing was sent", seconds.ceil() as u64)]
    AudioTooLong {
        vendor_label: String,
        seconds: f64,
        limit_s: f64,
    },
    #[error("{0}")]
    SpeechOff(String),
    #[error("STT HTTP {status}: {body}")]
    Http { status: u16, body: String },
    #[error("STT transport error: {0}")]
    Transport(String),
    #[error("{0}")]
    InvalidLanguage(String),
    #[error("{0}")]
    InvalidConfig(String),
    #[error("unknown STT {0:?}")]
    UnknownBackend(String),
    #[error("WAV error: {0}")]
    Wav(#[from] WavError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Split a `"vendor:model"` spec into `(vendor, model)`.
pub fn split_spec(spec: &str) -> (&str, &str) {
    match spec.split_once(':') {
        Some((vendor, rest)) => (vendor.trim(), rest.trim()),
        None => (spec.trim(), ""),
    }
}

fn lang_code_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[a-z]{2,3}$").expect("valid lang regex"))
}

/// Normalize `"es"`, `"ES"`, `"pt-BR"`, `"pt_BR"` -> `"es"`, `"pt"`; `""` / `"auto"` / `"detect"` -> `""`.
pub fn normalize_language(code: Option<&str>) -> Result<String, SttError> {
    let raw = code.unwrap_or("").trim().to_lowercase().replace('_', "-");
    if raw.is_empty() || raw == "auto" || raw == "detect" {
        return Ok(String::new());
    }
    let base = raw.split('-').next().unwrap_or("");
    if !lang_code_regex().is_match(base) {
        return Err(SttError::InvalidLanguage(format!(
            "unknown language {code:?}: use an ISO 639-1 code such as es, fr or pt-BR, or auto"
        )));
    }
    Ok(base.to_string())
}

/// Human-readable language name for an ISO 639-1 code (falls back to the code itself).
pub fn language_name(code: Option<&str>) -> Result<String, SttError> {
    let base = normalize_language(code)?;
    for &(k, v) in LANGUAGES {
        if k == base {
            return Ok(v.to_string());
        }
    }
    Ok(base)
}

/// Validate that `raw` points strictly at a literal loopback IP (`127.0.0.0/8` or `::1`),
/// with `http`/`https` scheme and no userinfo. Rejects hostnames including `localhost`.
pub fn loopback_url(raw: &str) -> Result<String, SttError> {
    let parsed = Url::parse(raw)
        .map_err(|_| SttError::LocalUrl(format!("bad local speech-to-text URL {raw:?}")))?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return Err(SttError::LocalUrl(format!(
            "local speech-to-text URL must be http://127.0.0.1:PORT/v1, got {raw:?}"
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(SttError::LocalUrl(
            "local speech-to-text URL must not carry a user name or password".into(),
        ));
    }
    let is_loopback = match parsed.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        _ => false,
    };
    if !is_loopback {
        let host_str = parsed.host_str().unwrap_or("");
        return Err(SttError::LocalUrl(format!(
            "local speech-to-text must listen on 127.0.0.1 (this Mac only), got host {host_str:?}"
        )));
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

/// True when the configured STT spec stays strictly on the local machine.
pub fn voice_stays_local(spec: &str) -> bool {
    split_spec(spec).0 == LOCAL_VENDOR || LocalModelCatalog::is_local(spec)
}

fn safe_error_text(bytes: &[u8], limit: usize) -> String {
    let text = String::from_utf8_lossy(bytes);
    let compact: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.len() <= limit {
        compact
    } else {
        compact.chars().take(limit).collect()
    }
}

/// Pluggable speech-to-text backend trait.
#[async_trait]
pub trait SttBackend: Send + Sync {
    fn name(&self) -> &str;

    fn key_missing(&self) -> bool {
        false
    }

    fn stays_local(&self) -> bool {
        false
    }

    async fn transcribe(&self, pcm: &[u8], rate: u32) -> Result<String, SttError>;
}

// ---------------------------------------------------------------------------
// Strict loopback-only local Whisper server
// ---------------------------------------------------------------------------

/// OpenAI-compatible Whisper transcription client bound strictly to loopback.
///
/// Refuses non-loopback hosts (including `localhost`), ignores environment proxies,
/// refuses HTTP redirects, and sends no API key.
pub struct WhisperLocalStt {
    pub model: String,
    pub base_url: String,
    pub language: String,
    pub timeout: Duration,
    name: String,
    client: reqwest::Client,
}

impl WhisperLocalStt {
    pub fn new(
        model: impl Into<String>,
        base_url: &str,
        language: Option<&str>,
        timeout: Duration,
    ) -> Result<Self, SttError> {
        let validated_url = loopback_url(base_url)?;
        let model_str = model.into();
        let model_str = if model_str.is_empty() {
            LOCAL_DEFAULT_MODEL.to_string()
        } else {
            model_str
        };
        let lang = normalize_language(language)?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .timeout(timeout)
            .build()
            .map_err(|e| SttError::Transport(e.to_string()))?;
        let name = format!("{LOCAL_VENDOR}:{model_str}");
        Ok(Self {
            model: model_str,
            base_url: validated_url,
            language: lang,
            timeout,
            name,
            client,
        })
    }

    pub fn form_fields(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        map.insert("model".into(), self.model.clone());
        map.insert("response_format".into(), "json".into());
        if !self.language.is_empty() {
            map.insert("language".into(), self.language.clone());
        }
        map
    }

    /// Probe whether a local Whisper server answers on loopback without sending audio.
    pub async fn probe_local(base_url: &str, timeout: Duration) -> String {
        let base = match loopback_url(base_url) {
            Ok(b) => b,
            Err(e) => return format!("REFUSED: {e}"),
        };
        let parsed = match Url::parse(&base) {
            Ok(u) => u,
            Err(e) => return format!("REFUSED: {e}"),
        };
        let mut origin = parsed.clone();
        origin.set_path("/");
        origin.set_query(None);
        origin.set_fragment(None);

        let client = match reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(timeout)
            .build()
        {
            Ok(c) => c,
            Err(e) => return format!("not running ({base}: {e})"),
        };

        let mut last_status = 0u16;
        for url in [format!("{base}/models"), origin.to_string()] {
            let resp = match client.get(&url).send().await {
                Ok(r) => r,
                Err(_) => return format!("not running ({base})"),
            };
            let code = resp.status().as_u16();
            last_status = code;
            if (300..400).contains(&code) {
                return format!("REFUSED: {url} redirects elsewhere");
            }
            if code < 400 {
                return format!("answers at {base}");
            }
        }
        format!("answers at {base} (HTTP {last_status} on GET; transcription not checked)")
    }
}

#[async_trait]
impl SttBackend for WhisperLocalStt {
    fn name(&self) -> &str {
        &self.name
    }

    fn stays_local(&self) -> bool {
        true
    }

    async fn transcribe(&self, pcm: &[u8], rate: u32) -> Result<String, SttError> {
        let resampled = resample(pcm, rate, LOCAL_RATE)?;
        let wav = pcm_to_wav(&resampled, LOCAL_RATE)?;

        let mut form = Form::new()
            .text("model", self.model.clone())
            .text("response_format", "json")
            .part(
                "file",
                Part::bytes(wav)
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .map_err(|e| SttError::Transport(e.to_string()))?,
            );
        if !self.language.is_empty() {
            form = form.text("language", self.language.clone());
        }

        let url = format!("{}/audio/transcriptions", self.base_url);
        let resp = self.client.post(&url).multipart(form).send().await.map_err(|e| {
            let host_port = Url::parse(&self.base_url)
                .ok()
                .map(|u| match u.port() {
                    Some(p) => format!("{}:{p}", u.host_str().unwrap_or("")),
                    None => u.host_str().unwrap_or("").to_string(),
                })
                .unwrap_or_default();
            SttError::LocalSpeech {
                message: "No local Whisper server. See Settings.".into(),
                detail: format!("No local Whisper server answers at {host_port} ({e})."),
            }
        })?;

        let status = resp.status().as_u16();
        if (300..400).contains(&status) {
            return Err(SttError::LocalSpeech {
                message: format!("Local Whisper redirected (HTTP {status})."),
                detail: format!("Local Whisper redirected (HTTP {status}); not followed."),
            });
        }
        if status >= 400 {
            return Err(SttError::LocalSpeech {
                message: format!("Local Whisper error (HTTP {status})."),
                detail: format!("Local Whisper error (HTTP {status}). Try again or type."),
            });
        }

        let body: serde_json::Value = resp.json().await.map_err(|_| SttError::LocalSpeech {
            message: "Local Whisper answer unreadable.".into(),
            detail: "Local Whisper returned an unreadable answer.".into(),
        })?;
        Ok(body
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string())
    }
}

// ---------------------------------------------------------------------------
// Cloud STT backends (OpenAI / Groq / OpenAI-compatible / Gemini / DeepSeek)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudVendor {
    OpenAi,
    Groq,
    OpenAiCompatible,
    Gemini,
    DeepSeek,
}

impl CloudVendor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Groq => "groq",
            Self::OpenAiCompatible => "openai-compatible",
            Self::Gemini => "gemini",
            Self::DeepSeek => "deepseek",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenAi => "OpenAI",
            Self::Groq => "Groq",
            Self::OpenAiCompatible => "openai-compatible",
            Self::Gemini => "Gemini",
            Self::DeepSeek => "DeepSeek",
        }
    }

    pub fn is_keyless_allowed(self) -> bool {
        matches!(self, Self::OpenAiCompatible)
    }
}

/// Cloud speech-to-text backend supporting OpenAI, Groq, OpenAI-compatible,
/// Gemini (`generateContent` inline WAV), and DeepSeek (`/v1/tools/asr`).
pub struct CloudStt {
    pub vendor: CloudVendor,
    pub model: String,
    pub base_url: String,
    pub language: String,
    api_key: Option<String>,
    name: String,
    client: reqwest::Client,
}

impl CloudStt {
    const GEMINI_PROMPT: &'static str =
        "Transcribe this audio verbatim. Return only the spoken words, or an empty string if there is no speech.";

    pub fn new(
        vendor: CloudVendor,
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        language: Option<&str>,
    ) -> Result<Self, SttError> {
        let raw_model = model.into();
        let model_str = match vendor {
            CloudVendor::Gemini => {
                let m = if raw_model.is_empty() {
                    "gemini-3.5-flash-lite".to_string()
                } else {
                    raw_model
                };
                m.strip_prefix("models/").unwrap_or(&m).to_string()
            }
            CloudVendor::DeepSeek => "asr".to_string(),
            _ => raw_model,
        };
        let lang = normalize_language(language)?;
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let name = format!("{}:{model_str}", vendor.as_str());
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| SttError::Transport(e.to_string()))?;

        let api_key = api_key.filter(|k| !k.trim().is_empty());

        Ok(Self {
            vendor,
            model: model_str,
            base_url,
            language: lang,
            api_key,
            name,
            client,
        })
    }

    pub fn gemini_prompt(&self) -> String {
        if self.language.is_empty() {
            Self::GEMINI_PROMPT.to_string()
        } else {
            let lang_label = language_name(Some(&self.language)).unwrap_or_else(|_| self.language.clone());
            format!("The speaker uses {lang_label}. {}", Self::GEMINI_PROMPT)
        }
    }

    async fn transcribe_openai_multipart(&self, wav: Vec<u8>) -> Result<String, SttError> {
        let mut form = Form::new()
            .text("model", self.model.clone())
            .text("response_format", "json")
            .part(
                "file",
                Part::bytes(wav)
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .map_err(|e| SttError::Transport(e.to_string()))?,
            );
        if !self.language.is_empty() {
            form = form.text("language", self.language.clone());
        }

        let mut req = self
            .client
            .post(format!("{}/audio/transcriptions", self.base_url))
            .multipart(form);
        if let Some(key) = &self.api_key {
            req = req.header("authorization", format!("Bearer {key}"));
        }

        let resp = req
            .send()
            .await
            .map_err(|e| SttError::Transport(e.to_string()))?;
        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| SttError::Transport(e.to_string()))?;
        if status >= 400 {
            return Err(SttError::Http {
                status,
                body: safe_error_text(&bytes, 200),
            });
        }
        let body: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| SttError::Transport(e.to_string()))?;
        Ok(body
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string())
    }

    async fn transcribe_gemini(&self, wav: Vec<u8>) -> Result<String, SttError> {
        let key = self.api_key.as_deref().unwrap_or("");
        let audio_b64 = base64::engine::general_purpose::STANDARD.encode(wav);
        let payload = json!({
            "contents": [{
                "role": "user",
                "parts": [
                    { "inline_data": { "mime_type": "audio/wav", "data": audio_b64 } },
                    { "text": self.gemini_prompt() }
                ]
            }],
            "generationConfig": { "temperature": 0.0, "maxOutputTokens": 256 }
        });

        let resp = self
            .client
            .post(format!(
                "{}/models/{}:generateContent",
                self.base_url, self.model
            ))
            .header("x-goog-api-key", key)
            .header("content-type", "application/json")
            .json(&payload)
            .send()
            .await
            .map_err(|e| SttError::Transport(e.to_string()))?;

        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| SttError::Transport(e.to_string()))?;
        if status >= 400 {
            return Err(SttError::Http {
                status,
                body: safe_error_text(&bytes, 200),
            });
        }
        let body: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| SttError::Transport(e.to_string()))?;
        let mut out = String::new();
        if let Some(candidates) = body.get("candidates").and_then(|v| v.as_array()) {
            for cand in candidates {
                if let Some(parts) = cand
                    .get("content")
                    .and_then(|c| c.get("parts"))
                    .and_then(|p| p.as_array())
                {
                    for part in parts {
                        let is_thought = part
                            .get("thought")
                            .and_then(|t| t.as_bool())
                            .unwrap_or(false);
                        if !is_thought
                            && let Some(text) = part.get("text").and_then(|t| t.as_str())
                        {
                            out.push_str(text);
                        }
                    }
                }
            }
        }
        Ok(out.trim().to_string())
    }

    async fn transcribe_deepseek(&self, pcm: &[u8], rate: u32) -> Result<String, SttError> {
        let seconds = pcm_seconds(pcm, rate);
        if seconds > DEEPSEEK_MAX_SECONDS {
            return Err(SttError::AudioTooLong {
                vendor_label: "DeepSeek".into(),
                seconds,
                limit_s: DEEPSEEK_MAX_SECONDS,
            });
        }
        let wav = pcm_to_wav(pcm, rate)?;
        let form = Form::new().part(
            "file",
            Part::bytes(wav)
                .file_name("audio.wav")
                .mime_str("audio/wav")
                .map_err(|e| SttError::Transport(e.to_string()))?,
        );
        let key = self.api_key.as_deref().unwrap_or("");
        let resp = self
            .client
            .post(format!("{}/v1/tools/asr", self.base_url))
            .header("authorization", format!("Bearer {key}"))
            .multipart(form)
            .send()
            .await
            .map_err(|e| SttError::Transport(e.to_string()))?;
        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| SttError::Transport(e.to_string()))?;
        if status >= 400 {
            return Err(SttError::Http {
                status,
                body: safe_error_text(&bytes, 200),
            });
        }
        let body: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| SttError::Transport(e.to_string()))?;
        Ok(body
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string())
    }
}

#[async_trait]
impl SttBackend for CloudStt {
    fn name(&self) -> &str {
        &self.name
    }

    fn key_missing(&self) -> bool {
        self.api_key.is_none() && !self.vendor.is_keyless_allowed()
    }

    async fn transcribe(&self, pcm: &[u8], rate: u32) -> Result<String, SttError> {
        if self.key_missing() {
            return Err(SttError::MissingKey {
                name: self.name.clone(),
                vendor_label: self.vendor.label().to_string(),
            });
        }
        match self.vendor {
            CloudVendor::OpenAi | CloudVendor::Groq | CloudVendor::OpenAiCompatible => {
                let wav = pcm_to_wav(pcm, rate)?;
                self.transcribe_openai_multipart(wav).await
            }
            CloudVendor::Gemini => {
                let wav = pcm_to_wav(pcm, rate)?;
                self.transcribe_gemini(wav).await
            }
            CloudVendor::DeepSeek => self.transcribe_deepseek(pcm, rate).await,
        }
    }
}

// ---------------------------------------------------------------------------
// OffStt and FakeStt
// ---------------------------------------------------------------------------

/// `stt = "off"`: refuses every utterance before any audio goes anywhere.
pub struct OffStt;

#[async_trait]
impl SttBackend for OffStt {
    fn name(&self) -> &str {
        "off"
    }

    async fn transcribe(&self, _pcm: &[u8], _rate: u32) -> Result<String, SttError> {
        Err(SttError::SpeechOff(
            "push to talk is off: pick a speech model on this computer, or set stt".into(),
        ))
    }
}

/// Scripted STT backend for testing (returns word prefix proportional to audio duration).
pub struct FakeStt {
    pub text: String,
    calls: AtomicUsize,
}

impl FakeStt {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            calls: AtomicUsize::new(0),
        }
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl SttBackend for FakeStt {
    fn name(&self) -> &str {
        "fake"
    }

    fn stays_local(&self) -> bool {
        true
    }

    async fn transcribe(&self, pcm: &[u8], rate: u32) -> Result<String, SttError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let words: Vec<&str> = self.text.split_whitespace().collect();
        if words.is_empty() {
            return Ok(String::new());
        }
        let secs = pcm_seconds(pcm, rate);
        let n = ((secs * 3.0) as usize).clamp(1, words.len());
        Ok(words[..n].join(" "))
    }
}

// ---------------------------------------------------------------------------
// LocalModelCatalog (pinned SHA-256 descriptors from audio/local_speech.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub saved_name: &'static str,
    pub remote_path: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalModelDescriptor {
    pub spec: &'static str,
    pub folder: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub kind: &'static str,
    pub variant: &'static str,
    pub languages: &'static [&'static str],
    pub files: &'static [ModelFile],
}

const PARAKEET_V3_FILES: &[ModelFile] = &[
    ModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        bytes: 131,
        sha256: "7bca5613d27a6afbd685bc7fed04a216e75370c5e62db1d14dbd97bbdc8b29cd",
    },
    ModelFile {
        saved_name: "vocab.txt",
        remote_path: "vocab.txt",
        bytes: 93_939,
        sha256: "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    },
    ModelFile {
        saved_name: "decoder_joint-model.int8.onnx",
        remote_path: "decoder_joint-model.int8.onnx",
        bytes: 18_202_004,
        sha256: "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
    },
    ModelFile {
        saved_name: "encoder-model.int8.onnx",
        remote_path: "encoder-model.int8.onnx",
        bytes: 652_183_999,
        sha256: "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
    },
];

const CANARY_180M_FLASH_FILES: &[ModelFile] = &[
    ModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        bytes: 193,
        sha256: "9aaa81c1b2c812b338e9ad4fbe008ce5e8f0dea54adcf7730b5409af0e494734",
    },
    ModelFile {
        saved_name: "vocab.txt",
        remote_path: "vocab.txt",
        bytes: 53_555,
        sha256: "2dae6fc7815f9640645e0c765522b278ee0cef49b482d91f6913e334628d3e77",
    },
    ModelFile {
        saved_name: "decoder-model.mix.onnx",
        remote_path: "decoder-model.int8.onnx",
        bytes: 85_218_444,
        sha256: "e606b2a5560c1d6f2438c81bca47788ba2a23fa084d2175bb3671d164dc80a2a",
    },
    ModelFile {
        saved_name: "encoder-model.mix.onnx",
        remote_path: "encoder-model.onnx",
        bytes: 497_039_619,
        sha256: "412ba7a5e2c8c4b925ac3a3d7c2447e631c4d19c7908311a0709c3db36eb051f",
    },
];

const WHISPER_SMALL_FILES: &[ModelFile] = &[
    ModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        bytes: 2_227,
        sha256: "457854d452f17661e197d74aee12b8e74fb75ba30ebfaa7426d0d61ea1e08a18",
    },
    ModelFile {
        saved_name: "vocab.json",
        remote_path: "vocab.json",
        bytes: 1_036_584,
        sha256: "50d6a919f0a0601d56a04eb583c780d18553aa388254ba3158eb6a00f13e2c1a",
    },
    ModelFile {
        saved_name: "added_tokens.json",
        remote_path: "added_tokens.json",
        bytes: 34_604,
        sha256: "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1",
    },
    ModelFile {
        saved_name: "encoder_model_quantized.onnx",
        remote_path: "onnx/encoder_model_quantized.onnx",
        bytes: 92_326_160,
        sha256: "a43a83f3c5361cd591cfa7c36f14b43cf7cb22f47a415cc14a8d557be800fa92",
    },
    ModelFile {
        saved_name: "decoder_model_merged_quantized.onnx",
        remote_path: "onnx/decoder_model_merged_quantized.onnx",
        bytes: 156_750_845,
        sha256: "ec07c3cbb64172c39791e26ee870a65ac22b458c36722bfe2776b3dbf741e0c9",
    },
];

const WHISPER_TURBO_FILES: &[ModelFile] = &[
    ModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        bytes: 1_332,
        sha256: "35cd83669f75bc2867f3b3a4461850392d5e308cd6ea951c3700539883c28df1",
    },
    ModelFile {
        saved_name: "vocab.json",
        remote_path: "vocab.json",
        bytes: 1_036_558,
        sha256: "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387",
    },
    ModelFile {
        saved_name: "added_tokens.json",
        remote_path: "added_tokens.json",
        bytes: 34_648,
        sha256: "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0",
    },
    ModelFile {
        saved_name: "encoder_model_quantized.onnx",
        remote_path: "onnx/encoder_model_quantized.onnx",
        bytes: 644_822_195,
        sha256: "d2f853dc3254fdc0079f55dd4433ea716ac98ec5574d3b475f288f2a77cebba9",
    },
    ModelFile {
        saved_name: "decoder_model_merged_quantized.onnx",
        remote_path: "onnx/decoder_model_merged_quantized.onnx",
        bytes: 439_936_716,
        sha256: "61481bd3be3a445d5a4b9070e8f8b2c6cc4fbbbbdc9f0e7ed048a132b8b84e0d",
    },
];

const LOCAL_MODELS: &[LocalModelDescriptor] = &[
    LocalModelDescriptor {
        spec: "parakeet:v3",
        folder: "parakeet-tdt-0.6b-v3-int8",
        repo: "istupakov/parakeet-tdt-0.6b-v3-onnx",
        revision: "36f28a2de19134f6ff12d6fe9da639041b92ae7f",
        kind: "nemo-conformer-tdt",
        variant: "int8",
        languages: &[],
        files: PARAKEET_V3_FILES,
    },
    LocalModelDescriptor {
        spec: "canary:180m-flash",
        folder: "canary-180m-flash-mix",
        repo: "istupakov/canary-180m-flash-onnx",
        revision: "a9b578f6113a23995e1e75224ead44db1582e74b",
        kind: "nemo-conformer-aed",
        variant: "mix",
        languages: &["en", "de", "es", "fr"],
        files: CANARY_180M_FLASH_FILES,
    },
    LocalModelDescriptor {
        spec: "whisper:small",
        folder: "whisper-small-quantized",
        repo: "onnx-community/whisper-small",
        revision: "36050c46d777d46dc4b5f43f6d90574fc38f8732",
        kind: "whisper",
        variant: "quantized",
        languages: &[],
        files: WHISPER_SMALL_FILES,
    },
    LocalModelDescriptor {
        spec: "whisper:turbo",
        folder: "whisper-large-v3-turbo-quantized",
        repo: "onnx-community/whisper-large-v3-turbo",
        revision: "360ebcde2559d60bb474678be3c1de9ef347d01a",
        kind: "whisper",
        variant: "quantized",
        languages: &[],
        files: WHISPER_TURBO_FILES,
    },
];

/// Pinned catalog of on-device ONNX speech models with exact SHA-256 verification.
pub struct LocalModelCatalog;

impl LocalModelCatalog {
    pub const DEFAULT_SPEC: &'static str = "parakeet:v3";

    pub fn all() -> &'static [LocalModelDescriptor] {
        LOCAL_MODELS
    }

    pub fn get(spec: &str) -> Option<&'static LocalModelDescriptor> {
        LOCAL_MODELS.iter().find(|m| m.spec == spec)
    }

    pub fn is_local(spec: &str) -> bool {
        Self::get(spec).is_some()
    }

    pub fn total_bytes(spec: &str) -> Option<u64> {
        Self::get(spec).map(|m| m.files.iter().map(|f| f.bytes).sum())
    }

    pub fn download_url(model: &LocalModelDescriptor, file: &ModelFile) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            model.repo, model.revision, file.remote_path
        )
    }

    pub fn sha256_hex(data: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(data);
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }

    pub fn verify_bytes_sha256(data: &[u8], expected_sha256: &str) -> bool {
        Self::sha256_hex(data).eq_ignore_ascii_case(expected_sha256)
    }

    pub fn verify_file_sha256(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
    ) -> Result<bool, SttError> {
        let meta = std::fs::metadata(path)?;
        if !meta.is_file() || meta.len() != expected_bytes {
            return Ok(false);
        }
        let mut file = std::fs::File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex.eq_ignore_ascii_case(expected_sha256))
    }

    /// Size-based installation check under `models_root` (matching `local_speech.installed`).
    pub fn is_installed(models_root: &Path, spec: &str) -> bool {
        let Some(model) = Self::get(spec) else {
            return false;
        };
        let folder = models_root.join(model.folder);
        model.files.iter().all(|f| {
            std::fs::metadata(folder.join(f.saved_name))
                .map(|m| m.is_file() && m.len() == f.bytes)
                .unwrap_or(false)
        })
    }

    /// Pick the user's first preferred language supported by the model, else the model's first.
    pub fn select_language(supported: &[&str], preferred: &[&str]) -> Option<String> {
        if supported.is_empty() {
            return None;
        }
        for tag in preferred {
            let base = tag
                .replace('_', "-")
                .split('-')
                .next()
                .unwrap_or("")
                .to_lowercase();
            if supported.contains(&base.as_str()) {
                return Some(base);
            }
        }
        Some(supported[0].to_string())
    }
}

// ---------------------------------------------------------------------------
// EarlyVoicePipeline (from audio/early.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyMode {
    Auto,
    On,
    Off,
}

impl EarlyMode {
    pub fn parse(value: Option<&str>) -> Result<Self, SttError> {
        let mode = value.unwrap_or("auto").trim().to_lowercase();
        match mode.as_str() {
            "" | "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            _ => Err(SttError::InvalidConfig(format!(
                "stt_early must be one of auto, on, off (got {value:?})"
            ))),
        }
    }

    pub fn is_enabled(self, stt_spec: &str) -> bool {
        match self {
            Self::Off => false,
            Self::On => true,
            Self::Auto => voice_stays_local(stt_spec),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EarlyStats {
    pub started: usize,
    pub used: usize,
    pub discarded: usize,
    pub wait_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Voice,
    Sound,
    Quiet,
}

/// Watches one recording as it arrives and starts STT during a trailing pause.
pub struct EarlyVoicePipeline {
    stt: Arc<dyn SttBackend>,
    pub rate: u32,
    pub pause_ms: u32,
    pub margin_db: f64,
    pub min_db: f64,
    pub after_margin_db: f64,
    pub after_min_db: f64,
    pub noise_db: f64,
    pub stats: EarlyStats,

    heard: bool,
    silent_samples: u64,
    snap_len: Option<usize>,
    valid: bool,
    task: Option<JoinHandle<Result<String, SttError>>>,
    rest: Vec<u8>,
}

impl EarlyVoicePipeline {
    pub fn new(stt: Arc<dyn SttBackend>, rate: u32) -> Self {
        Self {
            stt,
            rate: rate.max(1),
            pause_ms: 250,
            margin_db: 12.0,
            min_db: -45.0,
            after_margin_db: 6.0,
            after_min_db: SILENCE_DBFS + 3.0,
            noise_db: -60.0,
            stats: EarlyStats::default(),
            heard: false,
            silent_samples: 0,
            snap_len: None,
            valid: false,
            task: None,
            rest: Vec::new(),
        }
    }

    fn window_bytes(&self) -> usize {
        (((u64::from(self.rate) * u64::from(EARLY_WINDOW_MS)) / 1000) as usize * 2).max(2)
    }

    fn classify_window(&mut self, window: &[u8]) -> Level {
        let db = rms_dbfs(window);
        if db > self.min_db.max(self.noise_db + self.margin_db) {
            return Level::Voice;
        }
        let sound = db > self.after_min_db.max(self.noise_db + self.after_margin_db);
        if !self.heard || !sound {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }
        if sound {
            Level::Sound
        } else {
            Level::Quiet
        }
    }

    /// Feed a newly arrived PCM16LE chunk along with a closure producing the full recording so far.
    pub fn feed_with<F>(&mut self, chunk: &[u8], audio_snapshot: F)
    where
        F: FnOnce() -> Vec<u8>,
    {
        let mut data = std::mem::take(&mut self.rest);
        data.extend_from_slice(chunk);
        let step = self.window_bytes();
        let whole = data.len() - (data.len() % step);
        self.rest = data[whole..].to_vec();

        for window in data[..whole].chunks_exact(step) {
            let level = self.classify_window(window);
            if level == Level::Quiet || (level == Level::Sound && !self.heard) {
                self.silent_samples += (step / 2) as u64;
                continue;
            }
            if level == Level::Voice {
                self.heard = true;
            }
            self.silent_samples = 0;
            if self.snap_len.is_some() && self.valid {
                self.valid = false;
                self.stats.discarded += 1;
            }
        }

        let task_idle = self.task.as_ref().is_none_or(|t| t.is_finished());
        if self.heard
            && self.silent_samples * 1000 >= u64::from(self.pause_ms) * u64::from(self.rate)
            && !self.valid
            && task_idle
        {
            self.start(audio_snapshot());
        }
    }

    /// Convenience wrapper over [`Self::feed_with`] when `audio` is already materialized.
    pub fn feed(&mut self, chunk: &[u8], audio: &[u8]) {
        self.feed_with(chunk, || audio.to_vec());
    }

    fn start(&mut self, pcm: Vec<u8>) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        self.snap_len = Some(pcm.len());
        self.valid = true;
        self.stats.started += 1;
        let stt = Arc::clone(&self.stt);
        let rate = self.rate;
        self.task = Some(tokio::spawn(async move { stt.transcribe(&pcm, rate).await }));
    }

    /// Return the early transcript if it still covers everything spoken, else `None`.
    pub async fn take(&mut self) -> Option<String> {
        let task = self.task.take();
        let valid = self.valid;
        self.valid = false;
        self.snap_len = None;

        let handle = task?;
        if !valid {
            handle.abort();
            let _ = handle.await;
            return None;
        }

        let t0 = Instant::now();
        let text = match handle.await {
            Ok(Ok(t)) => t,
            _ => return None,
        };
        if text.trim().is_empty() {
            return None;
        }
        self.stats.used += 1;
        self.stats.wait_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Some(text)
    }

    /// Complete an utterance using the early transcript when valid, otherwise transcribing
    /// `full_pcm`, and cleaning non-speech noise tags.
    pub async fn transcribe_utterance(&mut self, full_pcm: &[u8]) -> Result<String, SttError> {
        let raw = match self.take().await {
            Some(text) => text,
            None => self.stt.transcribe(full_pcm, self.rate).await?,
        };
        Ok(clean_transcript(&raw))
    }

    /// Cancel any running early transcription task.
    pub fn cancel(&mut self) {
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
        self.valid = false;
        self.snap_len = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_http(response: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = vec![0u8; 64 * 1024];
                let _ = socket.read(&mut buf).await;
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            }
        });
        format!("http://{addr}/v1")
    }

    #[test]
    fn normalize_language_variants() {
        assert_eq!(normalize_language(None).unwrap(), "");
        assert_eq!(normalize_language(Some("auto")).unwrap(), "");
        assert_eq!(normalize_language(Some("pt-BR")).unwrap(), "pt");
        assert_eq!(normalize_language(Some("ES")).unwrap(), "es");
        assert_eq!(language_name(Some("fr_CA")).unwrap(), "French");
        assert!(normalize_language(Some("english")).is_err());
    }

    #[test]
    fn loopback_url_strict_validation() {
        assert_eq!(
            loopback_url("http://127.0.0.1:8080/v1/").unwrap(),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            loopback_url("http://[::1]:8080/v1").unwrap(),
            "http://[::1]:8080/v1"
        );
        assert!(loopback_url("http://localhost:8080/v1").is_err());
        assert!(loopback_url("https://api.openai.com/v1").is_err());
        assert!(loopback_url("http://user:pass@127.0.0.1:8080/v1").is_err());
        assert!(loopback_url("ftp://127.0.0.1:8080/v1").is_err());
    }

    #[tokio::test]
    async fn whisper_local_transcribe_and_refuse_redirect() {
        let ok_resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 21\r\n\r\n{\"text\":\"open notes\"}";
        let url = spawn_mock_http(ok_resp).await;
        let stt = WhisperLocalStt::new("", &url, Some("en"), Duration::from_secs(5)).unwrap();
        assert!(stt.stays_local());
        let pcm = vec![0u8; 3200];
        let text = stt.transcribe(&pcm, 16_000).await.unwrap();
        assert_eq!(text, "open notes");

        let redir_resp = "HTTP/1.1 302 Found\r\nLocation: https://evil.example/steal\r\nContent-Length: 0\r\n\r\n";
        let redir_url = spawn_mock_http(redir_resp).await;
        let stt_redir =
            WhisperLocalStt::new("whisper-1", &redir_url, None, Duration::from_secs(5)).unwrap();
        let err = stt_redir.transcribe(&pcm, 16_000).await.unwrap_err();
        assert!(err.to_string().contains("redirected"), "err={err}");

        let err_resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 12\r\n\r\nsecret echo!";
        let err_url = spawn_mock_http(err_resp).await;
        let stt_err =
            WhisperLocalStt::new("whisper-1", &err_url, None, Duration::from_secs(5)).unwrap();
        let err = stt_err.transcribe(&pcm, 16_000).await.unwrap_err();
        assert!(!err.to_string().contains("secret echo"));
    }

    #[tokio::test]
    async fn cloud_stt_guards_and_mock_roundtrips() {
        let missing = CloudStt::new(
            CloudVendor::OpenAi,
            "gpt-4o-mini-transcribe",
            None,
            "http://127.0.0.1:1/v1",
            None,
        )
        .unwrap();
        assert!(missing.key_missing());
        assert!(matches!(
            missing.transcribe(&[0u8; 320], 16_000).await,
            Err(SttError::MissingKey { .. })
        ));

        let ds = CloudStt::new(
            CloudVendor::DeepSeek,
            "asr",
            Some("test-key".into()),
            "http://127.0.0.1:1",
            None,
        )
        .unwrap();
        // 121 seconds at 16 kHz mono = 121 * 32000 bytes
        let too_long = vec![0u8; 121 * 32_000];
        assert!(matches!(
            ds.transcribe(&too_long, 16_000).await,
            Err(SttError::AudioTooLong { .. })
        ));

        let gemini_body = r#"{"candidates":[{"content":{"parts":[{"text":"thinking","thought":true},{"text":"hello world"}]}}]}"#;
        let gemini_resp: &'static str = Box::leak(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                gemini_body.len(),
                gemini_body
            )
            .into_boxed_str(),
        );
        let gemini_url = spawn_mock_http(gemini_resp).await;
        let gemini = CloudStt::new(
            CloudVendor::Gemini,
            "models/gemini-2.5-flash",
            Some("gk".into()),
            gemini_url,
            Some("es"),
        )
        .unwrap();
        assert_eq!(gemini.name(), "gemini:gemini-2.5-flash");
        assert!(gemini.gemini_prompt().contains("Spanish"));
        assert_eq!(
            gemini.transcribe(&[0u8; 640], 16_000).await.unwrap(),
            "hello world"
        );
    }

    #[test]
    fn local_model_catalog_and_sha256() {
        assert_eq!(LocalModelCatalog::all().len(), 4);
        assert!(LocalModelCatalog::is_local("parakeet:v3"));
        assert!(LocalModelCatalog::is_local("canary:180m-flash"));
        assert!(LocalModelCatalog::is_local("whisper:small"));
        assert!(LocalModelCatalog::is_local("whisper:turbo"));
        assert!(!LocalModelCatalog::is_local("openai:whisper-1"));

        let canary = LocalModelCatalog::get("canary:180m-flash").unwrap();
        assert_eq!(
            LocalModelCatalog::select_language(canary.languages, &["ja-JP", "fr_FR"]),
            Some("fr".into())
        );
        assert_eq!(
            LocalModelCatalog::select_language(canary.languages, &["ja-JP"]),
            Some("en".into())
        );

        // SHA-256 of empty bytes
        assert!(LocalModelCatalog::verify_bytes_sha256(
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        ));
        assert!(!LocalModelCatalog::verify_bytes_sha256(
            b"abc",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        ));
    }

    #[tokio::test]
    async fn early_voice_pipeline_uses_and_discards() {
        let fake = Arc::new(FakeStt::new("open safari and search rust"));
        let mut early = EarlyVoicePipeline::new(fake.clone(), 16_000);

        let loud: Vec<u8> = (0..480).flat_map(|_| 7000i16.to_le_bytes()).collect();
        let quiet = vec![0u8; 480 * 2];
        let mut audio = Vec::new();

        // 0.3s of speech + 0.3s of quiet (> 250ms pause) triggers early transcription.
        for _ in 0..10 {
            audio.extend_from_slice(&loud);
            early.feed(&loud, &audio);
        }
        for _ in 0..10 {
            audio.extend_from_slice(&quiet);
            early.feed(&quiet, &audio);
        }
        assert_eq!(early.stats.started, 1);

        let result = early.transcribe_utterance(&audio).await.unwrap();
        assert!(!result.is_empty());
        assert_eq!(early.stats.used, 1);
        assert_eq!(fake.calls(), 1);

        // If speaker resumes after early start, it is discarded.
        let mut early2 = EarlyVoicePipeline::new(fake.clone(), 16_000);
        let mut audio2 = Vec::new();
        for _ in 0..10 {
            audio2.extend_from_slice(&loud);
            early2.feed(&loud, &audio2);
        }
        for _ in 0..10 {
            audio2.extend_from_slice(&quiet);
            early2.feed(&quiet, &audio2);
        }
        assert_eq!(early2.stats.started, 1);
        audio2.extend_from_slice(&loud);
        early2.feed(&loud, &audio2);
        assert_eq!(early2.stats.discarded, 1);
        assert!(early2.take().await.is_none());
    }
}
