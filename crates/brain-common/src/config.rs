//! Typed configuration from TOML + environment + CLI overrides, platform
//! resolution, and data directory diagnostics.
//!
//! Port of `freefall/config.py`, `freefall/platforms.py`, and
//! `freefall/datadir.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;
use url::Url;
use uuid::Uuid;

use crate::privacy::NOTES_FILE_NAME;
use crate::redact::remember_env;

// ------------------------------------------------------------------ platforms.py

pub const PLATFORMS: [&str; 3] = ["macos", "windows", "linux"];

pub fn platform_display_name(platform: &str) -> Option<&'static str> {
    match platform {
        "macos" => Some("macOS"),
        "windows" => Some("Windows"),
        "linux" => Some("Linux"),
        _ => None,
    }
}

/// The brain's own OS: `"windows"` on Windows, else `"macos"` (matches Python
/// `platforms.local_platform()`).
pub fn local_platform() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows"
    } else {
        "macos"
    }
}

/// Resolve a client platform string or fall back to [`local_platform`].
pub fn resolve_platform(platform: Option<&str>) -> Result<&'static str, ConfigError> {
    match platform {
        None => Ok(local_platform()),
        Some("macos") => Ok("macos"),
        Some("windows") => Ok("windows"),
        Some("linux") => Ok("linux"),
        Some(other) => Err(ConfigError::InvalidValue(format!("unknown platform '{other}'"))),
    }
}

// ------------------------------------------------------------------ config.py

pub const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
pub const DEFAULT_MAX_TURNS: usize = 6;
pub const DRIVE_MAX_TURNS: usize = 10;

pub const CWD_CONFIG_FILE: &str = "freefall.toml";

pub const CWD_CONFIG_UNTRUSTED: &[&str] = &[
    "base_urls",
    "keys",
    "key_envs",
    "decider",
    "allowed_providers",
    "allowed_deciders",
    "risk_check",
    "risk_threshold",
    "risk_timeout_s",
    "risk_fast_path",
    "confirmations",
    "drive_allowed",
    "pointer",
    "dexter_url",
    "dexter_allow_cleartext",
    "codex_bin",
    "provider",
    "stt",
    "stt_early",
    "live_provider",
    "grounder",
    "data_dir",
    "runs_dir",
    "log_sessions",
    "display",
    "pointer_guard_box",
    "app_notes",
    "reasoning_effort",
];

pub const FREEFALL_ENVS: &[(&str, &str)] = &[
    ("FREEFALL_POINTER", "pointer"),
    ("FREEFALL_DEXTER_URL", "dexter_url"),
    ("FREEFALL_POINTER_GUARD_BOX", "pointer_guard_box"),
    ("FREEFALL_DEXTER_ALLOW_CLEARTEXT", "dexter_allow_cleartext"),
];

pub const ROUTING_VENDORS: &[&str] = &["openrouter", "vercel"];

pub fn default_key_envs() -> BTreeMap<String, Vec<String>> {
    BTreeMap::from([
        ("openai".into(), vec!["OPENAI_API_KEY".into()]),
        ("anthropic".into(), vec!["ANTHROPIC_API_KEY".into(), "CLAUDE_API_KEY".into()]),
        ("gemini".into(), vec!["GEMINI_API_KEY".into(), "GOOGLE_API_KEY".into()]),
        ("openrouter".into(), vec!["OPENROUTER_API_KEY".into()]),
        ("deepseek".into(), vec!["DEEPSEEK_API_KEY".into()]),
        ("vercel".into(), vec!["AI_GATEWAY_API_KEY".into()]),
        ("openai-compatible".into(), vec!["OPENAI_COMPATIBLE_API_KEY".into()]),
        ("ollama".into(), vec!["OLLAMA_API_KEY".into()]),
        ("deepgram".into(), vec!["DEEPGRAM_API_KEY".into()]),
        ("typesafe".into(), vec!["TYPESAFE_API_KEY".into()]),
        ("dashscope".into(), vec!["DASHSCOPE_API_KEY".into()]),
        ("dexter".into(), vec!["FREEFALL_DEXTER_KEY".into()]),
    ])
}

pub fn default_base_urls() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("openai".into(), "https://api.openai.com/v1".into()),
        ("anthropic".into(), "https://api.anthropic.com/v1".into()),
        ("gemini".into(), "https://generativelanguage.googleapis.com/v1beta".into()),
        ("openrouter".into(), "https://openrouter.ai/api/v1".into()),
        ("deepseek".into(), "https://api.deepseek.com".into()),
        ("vercel".into(), "https://ai-gateway.vercel.sh/v1".into()),
        ("ollama".into(), "http://localhost:11434/v1".into()),
        ("lmstudio".into(), "http://localhost:1234/v1".into()),
        ("vllm".into(), "http://localhost:8000/v1".into()),
        ("openai-compatible".into(), "http://localhost:8000/v1".into()),
        ("whisper-local".into(), "http://127.0.0.1:8178/v1".into()),
    ])
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("cannot read config {path}: {detail}")]
    Read { path: String, detail: String },
    #[error("{0}")]
    InvalidValue(String),
    #[error("cannot write config {path}: {detail}")]
    Write { path: String, detail: String },
}

/// True when `host` refers to the local loopback interface (`localhost`,
/// `127.0.0.0/8`, `::1`, or IPv4-mapped `::ffff:127.x.x.x`).
pub fn is_loopback(host: Option<&str>) -> bool {
    let Some(raw) = host else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let name = raw
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    let name = name.trim_end_matches('.');
    if name == "localhost" {
        return true;
    }
    let Ok(ip) = name.parse::<IpAddr>() else {
        return false;
    };
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                mapped.is_loopback()
            } else {
                v6.is_loopback()
            }
        }
    }
}

/// Proxy setting for WebSocket connections: `None` (direct) for loopback hosts,
/// `Some(true)` (system proxy) otherwise.
pub fn ws_proxy(url: &str) -> Option<bool> {
    let host = Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_string));
    if is_loopback(host.as_deref()) {
        None
    } else {
        Some(true)
    }
}

/// Validate a provider base URL against credential leaks and remote cleartext HTTP.
pub fn check_base_url(vendor: &str, url: &str) -> Result<(), ConfigError> {
    let cleartext_ok = std::env::var("FREEFALL_ALLOW_CLEARTEXT_BASE_URL").ok().as_deref() == Some("1");
    check_base_url_with_cleartext(vendor, url, cleartext_ok)
}

/// Validate a provider base URL with an explicit `cleartext_ok` flag.
pub fn check_base_url_with_cleartext(vendor: &str, url: &str, cleartext_ok: bool) -> Result<(), ConfigError> {
    let parsed = Url::parse(url)
        .map_err(|_| ConfigError::InvalidValue(format!("base URL for '{vendor}' is not a valid URL")))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ConfigError::InvalidValue(format!(
            "base URL for '{vendor}' must not contain credentials"
        )));
    }
    if let Some(after_scheme) = url.split_once("://").map(|(_, r)| r) {
        let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
        if authority.contains('@') {
            return Err(ConfigError::InvalidValue(format!(
                "base URL for '{vendor}' must not contain credentials"
            )));
        }
    }
    let scheme = parsed.scheme();
    let Some(host) = parsed.host_str() else {
        return Err(ConfigError::InvalidValue(format!(
            "base URL for '{vendor}' must be an http:// or https:// URL"
        )));
    };
    if !matches!(scheme, "http" | "https") {
        return Err(ConfigError::InvalidValue(format!(
            "base URL for '{vendor}' must be an http:// or https:// URL"
        )));
    }
    if scheme == "http" && !is_loopback(Some(host)) && !cleartext_ok {
        return Err(ConfigError::InvalidValue(format!(
            "base URL for '{vendor}' uses cleartext http:// to '{host}', which would send keys and screenshots unencrypted; use https://, an SSH tunnel to a local port, or set FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1"
        )));
    }
    Ok(())
}

/// Split `"openrouter:google/gemini-2.5-flash"` into `("openrouter", "google/gemini-2.5-flash")`.
pub fn split_spec(spec: &str) -> (String, String) {
    match spec.split_once(':') {
        Some((vendor, rest)) => (vendor.trim().to_ascii_lowercase(), rest.trim().to_string()),
        None => (spec.trim().to_ascii_lowercase(), String::new()),
    }
}

/// Ollama `[ollama]` `think` option: boolean or list of model names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OllamaThink {
    Bool(bool),
    Models(Vec<String>),
}

impl Default for OllamaThink {
    fn default() -> Self {
        OllamaThink::Bool(false)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OllamaConfig {
    #[serde(default)]
    pub think: OllamaThink,
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn expand_tilde(path: impl AsRef<Path>) -> PathBuf {
    let p = path.as_ref();
    let s = p.to_string_lossy();
    if s == "~" {
        return home_dir();
    }
    if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
        return home_dir().join(rest);
    }
    p.to_path_buf()
}

pub fn default_user_config_path() -> PathBuf {
    home_dir().join(".config").join("freefall").join("config.toml")
}

/// Complete typed Freefall configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FreefallConfig {
    pub provider: String,
    pub decider: String,
    pub dry_run: bool,

    // capture
    pub max_edge: usize,
    pub fps: f64,
    pub jpeg_quality: u8,
    pub change_threshold: f64,
    pub heartbeat_s: f64,
    pub ring_size: usize,
    pub display: i32,
    pub exclude_bundle_ids: Vec<String>,

    // brain
    pub max_turns: usize,
    pub max_seconds: f64,
    pub max_tokens: usize,
    pub frames_per_turn: usize,
    pub app_response_timeout_s: f64,
    pub coordinate_space: String,

    // safety
    pub risk_threshold: f64,
    pub risk_timeout_s: f64,
    pub risk_check: String,
    pub risk_fast_path: bool,
    pub confirmations: bool,
    pub allowed_providers: Vec<String>,
    pub allowed_deciders: Vec<String>,
    pub drive_allowed: bool,

    // pointer lane
    pub pointer: String,
    pub dexter_url: String,
    pub pointer_max_seconds: f64,
    pub pointer_max_presses: usize,
    pub pointer_guard_box: String,
    pub dexter_allow_cleartext: bool,

    // voice
    pub stt: String,
    pub stt_language: String,
    pub partial_every_s: f64,
    pub stt_early: String,

    // live mode
    pub live_provider: String,
    pub grounder: String,
    pub live_silence_ms: u64,

    // codex / ollama / reasoning
    pub codex_bin: String,
    pub codex_effort: String,
    pub ollama: OllamaConfig,
    pub reasoning_effort: String,

    // storage
    pub runs_dir: String,
    pub log_sessions: bool,
    pub data_dir: String,
    pub app_notes: bool,

    pub key_envs: BTreeMap<String, Vec<String>>,
    pub base_urls: BTreeMap<String, String>,

    // internal fields populated by load_config
    #[serde(skip)]
    pub named: BTreeSet<String>,
    #[serde(skip)]
    pub kept_local: Vec<String>,
    #[serde(skip)]
    pub provider_note: String,
}

/// Alias matching Python's `Config`.
pub type Config = FreefallConfig;

impl Default for FreefallConfig {
    fn default() -> Self {
        Self {
            provider: "openrouter:anthropic/claude-haiku-5.5".into(),
            decider: "openai:gpt-6-luna".into(),
            dry_run: true,
            max_edge: 1280,
            fps: 4.0,
            jpeg_quality: 70,
            change_threshold: 1.5,
            heartbeat_s: 2.0,
            ring_size: 8,
            display: 0,
            exclude_bundle_ids: Vec::new(),
            max_turns: 0,
            max_seconds: 120.0,
            max_tokens: 600,
            frames_per_turn: 1,
            app_response_timeout_s: 1.5,
            coordinate_space: "auto".into(),
            risk_threshold: 0.6,
            risk_timeout_s: 2.5,
            risk_check: "mutating".into(),
            risk_fast_path: true,
            confirmations: true,
            allowed_providers: Vec::new(),
            allowed_deciders: Vec::new(),
            drive_allowed: false,
            pointer: String::new(),
            dexter_url: String::new(),
            pointer_max_seconds: 20.0,
            pointer_max_presses: 2,
            pointer_guard_box: String::new(),
            dexter_allow_cleartext: false,
            stt: "openai:gpt-4o-mini-transcribe".into(),
            stt_language: String::new(),
            partial_every_s: 1.0,
            stt_early: "auto".into(),
            live_provider: "gemini-live:gemini-live-1".into(),
            grounder: "gemini-computer-use:gemini-3.5-flash-lite".into(),
            live_silence_ms: 300,
            codex_bin: String::new(),
            codex_effort: "low".into(),
            ollama: OllamaConfig::default(),
            reasoning_effort: String::new(),
            runs_dir: "runs".into(),
            log_sessions: false,
            data_dir: home_dir().join(".freefall").to_string_lossy().into_owned(),
            app_notes: true,
            key_envs: default_key_envs(),
            base_urls: default_base_urls(),
            named: BTreeSet::new(),
            kept_local: Vec::new(),
            provider_note: String::new(),
        }
    }
}

impl FreefallConfig {
    /// Read the first non-empty API key value from environment variables for `vendor`.
    pub fn api_key(&self, vendor: &str) -> Option<String> {
        for name in self.key_envs.get(vendor)? {
            if let Ok(v) = std::env::var(name)
                && !v.is_empty()
            {
                return Some(v);
            }
        }
        None
    }

    /// Name of the env var that supplies the key for `vendor` (never the value).
    pub fn api_key_source(&self, vendor: &str) -> Option<String> {
        for name in self.key_envs.get(vendor)? {
            if let Ok(v) = std::env::var(name)
                && !v.is_empty()
            {
                return Some(name.clone());
            }
        }
        None
    }

    /// Configured base URL for `vendor` before [`check_base_url`].
    pub fn base_url_unchecked(&self, vendor: &str) -> String {
        let env_name = format!("FREEFALL_{}_BASE_URL", vendor.to_ascii_uppercase().replace('-', "_"));
        let env_val = std::env::var(&env_name).ok().filter(|v| !v.is_empty());
        let raw = env_val
            .or_else(|| self.base_urls.get(vendor).cloned())
            .unwrap_or_default();
        raw.trim_end_matches('/').to_string()
    }

    /// Validated base URL for `vendor`.
    pub fn base_url(&self, vendor: &str) -> Result<String, ConfigError> {
        let url = self.base_url_unchecked(vendor);
        if !url.is_empty() {
            check_base_url(vendor, &url)?;
        }
        Ok(url)
    }

    /// True when config keeps Ollama thinking enabled for `model`.
    pub fn ollama_think(&self, model: &str) -> bool {
        match &self.ollama.think {
            OllamaThink::Bool(b) => *b,
            OllamaThink::Models(list) => list.iter().any(|m| m == model),
        }
    }

    /// Prepend `env_name` as the primary key env var for `vendor` and register it with [`redact`].
    pub fn set_key_env(&mut self, vendor: &str, env_name: &str) {
        remember_env(env_name);
        let envs = self.key_envs.entry(vendor.to_string()).or_default();
        envs.retain(|e| e != env_name);
        envs.insert(0, env_name.to_string());
    }

    /// Effective turn limit for `mode` (`"dry-run"`, `"background"`, `"drive"`, `"guide"`).
    pub fn turns_for(&self, mode: &str) -> usize {
        if self.max_turns > 0 {
            return self.max_turns;
        }
        if mode == "drive" {
            DRIVE_MAX_TURNS
        } else {
            DEFAULT_MAX_TURNS
        }
    }

    /// JSON representation for logs (env var names only, never secret values).
    pub fn public_dict(&self) -> Value {
        let mut val = serde_json::to_value(self).unwrap_or(Value::Object(Map::new()));
        if let Value::Object(ref mut obj) = val {
            obj.insert(
                "named".into(),
                Value::Array(self.named.iter().cloned().map(Value::String).collect()),
            );
            obj.insert(
                "kept_local".into(),
                Value::Array(self.kept_local.iter().cloned().map(Value::String).collect()),
            );
            obj.insert("provider_note".into(), Value::String(self.provider_note.clone()));
        }
        val
    }

    /// Serialize this configuration to TOML.
    pub fn to_toml(&self) -> Result<String, ConfigError> {
        toml::to_string_pretty(self).map_err(|e| ConfigError::InvalidValue(e.to_string()))
    }

    /// Save this configuration atomically as TOML to `path`.
    pub fn save_toml(&self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        let path = expand_tilde(path);
        let body = self.to_toml()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| ConfigError::Write {
                path: path.display().to_string(),
                detail: e.to_string(),
            })?;
        }
        let tmp = path.with_extension(format!("toml.{}.tmp", Uuid::new_v4().simple()));
        if let Err(e) = fs::write(&tmp, body).and_then(|()| fs::rename(&tmp, &path)) {
            let _ = fs::remove_file(&tmp);
            return Err(ConfigError::Write {
                path: path.display().to_string(),
                detail: e.to_string(),
            });
        }
        Ok(())
    }
}

fn service_of(spec: &str) -> Vec<String> {
    let (vendor, rest) = split_spec(spec);
    if matches!(vendor.as_str(), "structured" | "jev" | "typesafe") {
        let norm = if vendor == "typesafe" {
            "jev".to_string()
        } else {
            vendor
        };
        let mut out = vec![norm];
        if rest.contains(':') {
            out.extend(service_of(&rest));
        }
        return out;
    }
    if ROUTING_VENDORS.contains(&vendor.as_str()) {
        let company = match rest.split_once('/') {
            Some((c, _)) => c.trim().to_ascii_lowercase(),
            None => rest.trim().to_ascii_lowercase(),
        };
        return vec![vendor, company];
    }
    vec![vendor]
}

fn apply_app_provider(cfg: &mut FreefallConfig, app: &str, user_named: bool) {
    if user_named && service_of(&cfg.provider) == service_of(app) {
        if cfg.provider != app {
            cfg.provider_note = format!(
                "planner {} from your config file or environment, not the app's {}",
                cfg.provider, app
            );
        }
        return;
    }
    if user_named && cfg.provider != app {
        cfg.provider_note = format!(
            "your config file or environment names planner {}, but the app chose {} on another service, so the app's choice is used (change it in Settings > Models)",
            cfg.provider, app
        );
    }
    cfg.provider = app.to_string();
}

fn toml_as_str<'a>(key: &str, val: &'a toml::Value) -> Result<&'a str, ConfigError> {
    val.as_str()
        .ok_or_else(|| ConfigError::InvalidValue(format!("config '{key}' must be a string, got {val}")))
}

fn toml_as_bool(key: &str, val: &toml::Value) -> Result<bool, ConfigError> {
    val.as_bool()
        .ok_or_else(|| ConfigError::InvalidValue(format!("config '{key}' must be a boolean, got {val}")))
}

fn toml_as_int(key: &str, val: &toml::Value) -> Result<i64, ConfigError> {
    val.as_integer()
        .ok_or_else(|| ConfigError::InvalidValue(format!("config '{key}' must be an integer, got {val}")))
}

fn toml_as_f64(key: &str, val: &toml::Value) -> Result<f64, ConfigError> {
    if let Some(f) = val.as_float() {
        return Ok(f);
    }
    if let Some(i) = val.as_integer() {
        return Ok(i as f64);
    }
    Err(ConfigError::InvalidValue(format!(
        "config '{key}' must be a number, got {val}"
    )))
}

fn toml_as_str_list(key: &str, val: &toml::Value) -> Result<Vec<String>, ConfigError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ConfigError::InvalidValue(format!("config '{key}' must be a list of strings, got {val}")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| ConfigError::InvalidValue(format!("config '{key}' must be a list of strings, got {val}")))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn apply_toml_table(cfg: &mut FreefallConfig, table: &toml::Table, is_cwd: bool) -> Result<BTreeSet<String>, ConfigError> {
    let mut applied = BTreeSet::new();
    for (raw_key, val) in table {
        let key = raw_key.replace('-', "_");
        if is_cwd && CWD_CONFIG_UNTRUSTED.contains(&key.as_str()) {
            tracing::warn!(
                key = %raw_key,
                "ignoring untrusted key from ./freefall.toml"
            );
            continue;
        }
        match key.as_str() {
            "provider" => cfg.provider = toml_as_str(&key, val)?.to_string(),
            "decider" => cfg.decider = toml_as_str(&key, val)?.to_string(),
            "dry_run" => cfg.dry_run = toml_as_bool(&key, val)?,
            "max_edge" => cfg.max_edge = toml_as_int(&key, val)?.max(0) as usize,
            "fps" => cfg.fps = toml_as_f64(&key, val)?,
            "jpeg_quality" => cfg.jpeg_quality = toml_as_int(&key, val)?.clamp(1, 100) as u8,
            "change_threshold" => cfg.change_threshold = toml_as_f64(&key, val)?,
            "heartbeat_s" => cfg.heartbeat_s = toml_as_f64(&key, val)?,
            "ring_size" => {
                let v = toml_as_int(&key, val)?;
                if v < 1 {
                    return Err(ConfigError::InvalidValue("ring_size must be at least 1".into()));
                }
                cfg.ring_size = v as usize;
            }
            "display" => cfg.display = toml_as_int(&key, val)? as i32,
            "exclude_bundle_ids" => {
                let more = toml_as_str_list(&key, val)?;
                if is_cwd {
                    for b in more {
                        if !cfg.exclude_bundle_ids.contains(&b) {
                            cfg.exclude_bundle_ids.push(b);
                        }
                    }
                } else {
                    cfg.exclude_bundle_ids = more;
                }
            }
            "max_turns" => {
                let v = toml_as_int(&key, val)?;
                if v < 0 {
                    return Err(ConfigError::InvalidValue(
                        "max_turns must be 0 (the mode's default) or more".into(),
                    ));
                }
                cfg.max_turns = v as usize;
            }
            "max_seconds" => cfg.max_seconds = toml_as_f64(&key, val)?,
            "max_tokens" => cfg.max_tokens = toml_as_int(&key, val)?.max(0) as usize,
            "frames_per_turn" => {
                let v = toml_as_int(&key, val)?;
                if v < 1 {
                    return Err(ConfigError::InvalidValue("frames_per_turn must be at least 1".into()));
                }
                cfg.frames_per_turn = v as usize;
            }
            "app_response_timeout_s" => cfg.app_response_timeout_s = toml_as_f64(&key, val)?,
            "coordinate_space" => cfg.coordinate_space = toml_as_str(&key, val)?.to_string(),
            "risk_threshold" => cfg.risk_threshold = toml_as_f64(&key, val)?,
            "risk_timeout_s" => cfg.risk_timeout_s = toml_as_f64(&key, val)?,
            "risk_check" => cfg.risk_check = toml_as_str(&key, val)?.to_string(),
            "risk_fast_path" => cfg.risk_fast_path = toml_as_bool(&key, val)?,
            "confirmations" => cfg.confirmations = toml_as_bool(&key, val)?,
            "allowed_providers" => cfg.allowed_providers = toml_as_str_list(&key, val)?,
            "allowed_deciders" => cfg.allowed_deciders = toml_as_str_list(&key, val)?,
            "drive_allowed" => cfg.drive_allowed = toml_as_bool(&key, val)?,
            "pointer" => cfg.pointer = toml_as_str(&key, val)?.to_string(),
            "dexter_url" => cfg.dexter_url = toml_as_str(&key, val)?.to_string(),
            "pointer_max_seconds" => cfg.pointer_max_seconds = toml_as_f64(&key, val)?,
            "pointer_max_presses" => cfg.pointer_max_presses = toml_as_int(&key, val)?.max(0) as usize,
            "pointer_guard_box" => cfg.pointer_guard_box = toml_as_str(&key, val)?.to_string(),
            "dexter_allow_cleartext" => cfg.dexter_allow_cleartext = toml_as_bool(&key, val)?,
            "stt" => cfg.stt = toml_as_str(&key, val)?.to_string(),
            "stt_language" => cfg.stt_language = toml_as_str(&key, val)?.to_string(),
            "partial_every_s" => cfg.partial_every_s = toml_as_f64(&key, val)?,
            "stt_early" => cfg.stt_early = toml_as_str(&key, val)?.to_string(),
            "live_provider" => cfg.live_provider = toml_as_str(&key, val)?.to_string(),
            "grounder" => cfg.grounder = toml_as_str(&key, val)?.to_string(),
            "live_silence_ms" => cfg.live_silence_ms = toml_as_int(&key, val)?.max(0) as u64,
            "codex_bin" => cfg.codex_bin = toml_as_str(&key, val)?.to_string(),
            "codex_effort" => cfg.codex_effort = toml_as_str(&key, val)?.to_string(),
            "reasoning_effort" => cfg.reasoning_effort = toml_as_str(&key, val)?.to_string(),
            "runs_dir" => cfg.runs_dir = toml_as_str(&key, val)?.to_string(),
            "log_sessions" => cfg.log_sessions = toml_as_bool(&key, val)?,
            "data_dir" => cfg.data_dir = toml_as_str(&key, val)?.to_string(),
            "app_notes" => cfg.app_notes = toml_as_bool(&key, val)?,
            "keys" => {
                let tbl = val
                    .as_table()
                    .ok_or_else(|| ConfigError::InvalidValue("config 'keys' must be a table of strings".into()))?;
                for (vendor, env_val) in tbl {
                    let env_name = env_val
                        .as_str()
                        .ok_or_else(|| ConfigError::InvalidValue("config 'keys' must be a table of strings".into()))?;
                    cfg.set_key_env(vendor, env_name);
                }
            }
            "base_urls" => {
                let tbl = val
                    .as_table()
                    .ok_or_else(|| ConfigError::InvalidValue("config 'base_urls' must be a table of strings".into()))?;
                for (vendor, url_val) in tbl {
                    let url_str = url_val.as_str().ok_or_else(|| {
                        ConfigError::InvalidValue("config 'base_urls' must be a table of strings".into())
                    })?;
                    cfg.base_urls.insert(vendor.clone(), url_str.to_string());
                }
            }
            "ollama" => {
                let tbl = val
                    .as_table()
                    .ok_or_else(|| ConfigError::InvalidValue(format!("config 'ollama' must be a table, got {val}")))?;
                for k in tbl.keys() {
                    if k != "think" {
                        return Err(ConfigError::InvalidValue(format!(
                            "config 'ollama' has unknown keys: {k}"
                        )));
                    }
                }
                if let Some(think) = tbl.get("think") {
                    if let Some(b) = think.as_bool() {
                        cfg.ollama.think = OllamaThink::Bool(b);
                    } else if let Some(arr) = think.as_array() {
                        let mut models = Vec::with_capacity(arr.len());
                        for item in arr {
                            let s = item.as_str().ok_or_else(|| {
                                ConfigError::InvalidValue(format!(
                                    "config 'ollama.think' must be true, false or a list of model names, got {think}"
                                ))
                            })?;
                            models.push(s.to_string());
                        }
                        cfg.ollama.think = OllamaThink::Models(models);
                    } else {
                        return Err(ConfigError::InvalidValue(format!(
                            "config 'ollama.think' must be true, false or a list of model names, got {think}"
                        )));
                    }
                }
            }
            _ => continue,
        }
        applied.insert(key);
    }
    Ok(applied)
}

fn parse_bool_env(raw: &str) -> bool {
    matches!(raw.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

fn parse_i64_env(env: &str, raw: &str) -> Result<i64, ConfigError> {
    raw.parse::<i64>()
        .map_err(|_| ConfigError::InvalidValue(format!("{env} must be an integer, got '{raw}'")))
}

fn parse_f64_env(env: &str, raw: &str) -> Result<f64, ConfigError> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| ConfigError::InvalidValue(format!("{env} must be a number, got '{raw}'")))?;
    if !v.is_finite() {
        return Err(ConfigError::InvalidValue(format!(
            "{env} must be a finite number, got '{raw}'"
        )));
    }
    Ok(v)
}

fn parse_list_env(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn apply_env_map(cfg: &mut FreefallConfig, env: &HashMap<String, String>) -> Result<BTreeSet<String>, ConfigError> {
    let mut named = BTreeSet::new();
    let get = |k: &str| env.get(k).map(String::as_str);

    macro_rules! env_str {
        ($field:ident, $var:literal) => {
            if let Some(raw) = get($var) {
                cfg.$field = raw.to_string();
                named.insert(stringify!($field).to_string());
            }
        };
    }
    macro_rules! env_bool {
        ($field:ident, $var:literal) => {
            if let Some(raw) = get($var) {
                cfg.$field = parse_bool_env(raw);
                named.insert(stringify!($field).to_string());
            }
        };
    }
    macro_rules! env_f64 {
        ($field:ident, $var:literal) => {
            if let Some(raw) = get($var) {
                cfg.$field = parse_f64_env($var, raw)?;
                named.insert(stringify!($field).to_string());
            }
        };
    }
    macro_rules! env_list {
        ($field:ident, $var:literal) => {
            if let Some(raw) = get($var) {
                cfg.$field = parse_list_env(raw);
                named.insert(stringify!($field).to_string());
            }
        };
    }

    env_str!(provider, "FREEFALL_PROVIDER");
    env_str!(decider, "FREEFALL_DECIDER");
    env_bool!(dry_run, "FREEFALL_DRY_RUN");
    if let Some(raw) = get("FREEFALL_MAX_EDGE") {
        cfg.max_edge = parse_i64_env("FREEFALL_MAX_EDGE", raw)?.max(0) as usize;
        named.insert("max_edge".into());
    }
    env_f64!(fps, "FREEFALL_FPS");
    if let Some(raw) = get("FREEFALL_JPEG_QUALITY") {
        cfg.jpeg_quality = parse_i64_env("FREEFALL_JPEG_QUALITY", raw)?.clamp(1, 100) as u8;
        named.insert("jpeg_quality".into());
    }
    env_f64!(change_threshold, "FREEFALL_CHANGE_THRESHOLD");
    env_f64!(heartbeat_s, "FREEFALL_HEARTBEAT_S");
    if let Some(raw) = get("FREEFALL_RING_SIZE") {
        let v = parse_i64_env("FREEFALL_RING_SIZE", raw)?;
        if v < 1 {
            return Err(ConfigError::InvalidValue(
                "ring_size must be at least 1 (check FREEFALL_RING_SIZE or the config file)".into(),
            ));
        }
        cfg.ring_size = v as usize;
        named.insert("ring_size".into());
    }
    if let Some(raw) = get("FREEFALL_DISPLAY") {
        cfg.display = parse_i64_env("FREEFALL_DISPLAY", raw)? as i32;
        named.insert("display".into());
    }
    env_list!(exclude_bundle_ids, "FREEFALL_EXCLUDE_BUNDLE_IDS");
    if let Some(raw) = get("FREEFALL_MAX_TURNS") {
        let v = parse_i64_env("FREEFALL_MAX_TURNS", raw)?;
        if v < 0 {
            return Err(ConfigError::InvalidValue(
                "max_turns must be 0 (the mode's default) or more (check --max-turns, FREEFALL_MAX_TURNS or the config file)".into(),
            ));
        }
        cfg.max_turns = v as usize;
        named.insert("max_turns".into());
    }
    env_f64!(max_seconds, "FREEFALL_MAX_SECONDS");
    if let Some(raw) = get("FREEFALL_MAX_TOKENS") {
        cfg.max_tokens = parse_i64_env("FREEFALL_MAX_TOKENS", raw)?.max(0) as usize;
        named.insert("max_tokens".into());
    }
    if let Some(raw) = get("FREEFALL_FRAMES_PER_TURN") {
        let v = parse_i64_env("FREEFALL_FRAMES_PER_TURN", raw)?;
        if v < 1 {
            return Err(ConfigError::InvalidValue(
                "frames_per_turn must be at least 1 (check FREEFALL_FRAMES_PER_TURN or the config file)".into(),
            ));
        }
        cfg.frames_per_turn = v as usize;
        named.insert("frames_per_turn".into());
    }
    env_f64!(app_response_timeout_s, "FREEFALL_APP_RESPONSE_TIMEOUT_S");
    env_str!(coordinate_space, "FREEFALL_COORDINATE_SPACE");
    env_f64!(risk_threshold, "FREEFALL_RISK_THRESHOLD");
    env_f64!(risk_timeout_s, "FREEFALL_RISK_TIMEOUT_S");
    env_str!(risk_check, "FREEFALL_RISK_CHECK");
    env_bool!(risk_fast_path, "FREEFALL_RISK_FAST_PATH");
    env_bool!(confirmations, "FREEFALL_CONFIRMATIONS");
    env_list!(allowed_providers, "FREEFALL_ALLOWED_PROVIDERS");
    env_list!(allowed_deciders, "FREEFALL_ALLOWED_DECIDERS");
    env_bool!(drive_allowed, "FREEFALL_DRIVE_ALLOWED");
    env_str!(pointer, "FREEFALL_POINTER");
    env_str!(dexter_url, "FREEFALL_DEXTER_URL");
    env_f64!(pointer_max_seconds, "FREEFALL_POINTER_MAX_SECONDS");
    if let Some(raw) = get("FREEFALL_POINTER_MAX_PRESSES") {
        cfg.pointer_max_presses = parse_i64_env("FREEFALL_POINTER_MAX_PRESSES", raw)?.max(0) as usize;
        named.insert("pointer_max_presses".into());
    }
    env_str!(pointer_guard_box, "FREEFALL_POINTER_GUARD_BOX");
    env_bool!(dexter_allow_cleartext, "FREEFALL_DEXTER_ALLOW_CLEARTEXT");
    env_str!(stt, "FREEFALL_STT");
    env_str!(stt_language, "FREEFALL_STT_LANGUAGE");
    env_f64!(partial_every_s, "FREEFALL_PARTIAL_EVERY_S");
    env_str!(stt_early, "FREEFALL_STT_EARLY");
    env_str!(live_provider, "FREEFALL_LIVE_PROVIDER");
    env_str!(grounder, "FREEFALL_GROUNDER");
    if let Some(raw) = get("FREEFALL_LIVE_SILENCE_MS") {
        cfg.live_silence_ms = parse_i64_env("FREEFALL_LIVE_SILENCE_MS", raw)?.max(0) as u64;
        named.insert("live_silence_ms".into());
    }
    env_str!(codex_bin, "FREEFALL_CODEX_BIN");
    env_str!(codex_effort, "FREEFALL_CODEX_EFFORT");
    env_str!(reasoning_effort, "FREEFALL_REASONING_EFFORT");
    env_str!(runs_dir, "FREEFALL_RUNS_DIR");
    env_bool!(log_sessions, "FREEFALL_LOG_SESSIONS");
    env_str!(data_dir, "FREEFALL_DATA_DIR");
    env_bool!(app_notes, "FREEFALL_APP_NOTES");

    Ok(named)
}

/// Load configuration from built-in defaults, TOML file(s), environment
/// variables, optional overrides, and optional `app_provider`.
pub fn load_config(
    path: Option<&Path>,
    overrides: Option<&toml::Table>,
    app_provider: Option<&str>,
) -> Result<FreefallConfig, ConfigError> {
    let env: HashMap<String, String> = std::env::vars().collect();
    load_config_with_env(path, overrides, app_provider, &env)
}

/// Deterministic variant of [`load_config`] accepting an explicit environment map.
pub fn load_config_with_env(
    path: Option<&Path>,
    overrides: Option<&toml::Table>,
    app_provider: Option<&str>,
    env: &HashMap<String, String>,
) -> Result<FreefallConfig, ConfigError> {
    let mut cfg = FreefallConfig::default();
    let mut named = BTreeSet::new();

    let paths: Vec<(PathBuf, bool)> = match path {
        Some(p) => vec![(expand_tilde(p), false)],
        None => vec![
            (default_user_config_path(), false),
            (PathBuf::from(CWD_CONFIG_FILE), true),
        ],
    };

    for (p, is_cwd) in paths {
        if !p.is_file() {
            if path.is_none() {
                continue;
            }
            if p.exists() {
                return Err(ConfigError::Read {
                    path: p.display().to_string(),
                    detail: "not a regular file".into(),
                });
            }
        } else {
            let meta = fs::metadata(&p).map_err(|e| ConfigError::Read {
                path: p.display().to_string(),
                detail: e.to_string(),
            })?;
            if meta.len() > MAX_CONFIG_BYTES {
                return Err(ConfigError::Read {
                    path: p.display().to_string(),
                    detail: format!("larger than {MAX_CONFIG_BYTES} bytes"),
                });
            }
        }
        let bytes = fs::read(&p).map_err(|e| ConfigError::Read {
            path: p.display().to_string(),
            detail: e.to_string(),
        })?;
        let text = std::str::from_utf8(bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes))
            .map_err(|e| ConfigError::Read {
                path: p.display().to_string(),
                detail: e.to_string(),
            })?;
        let data: toml::Table = toml::from_str(text).map_err(|e| ConfigError::Read {
            path: p.display().to_string(),
            detail: e.to_string(),
        })?;
        named.extend(apply_toml_table(&mut cfg, &data, is_cwd)?);
    }

    named.extend(apply_env_map(&mut cfg, env)?);

    let override_has_provider = overrides.is_some_and(|o| o.contains_key("provider"));
    if let Some(ov) = overrides {
        named.extend(apply_toml_table(&mut cfg, ov, false)?);
    }

    if let Some(app) = app_provider
        && !app.is_empty()
        && !override_has_provider
    {
        apply_app_provider(&mut cfg, app, named.contains("provider"));
        named.insert("provider".into());
    }

    cfg.named = named;

    if cfg.data_dir.trim().is_empty() {
        return Err(ConfigError::InvalidValue(
            "data_dir cannot be blank (check FREEFALL_DATA_DIR or the config file)".into(),
        ));
    }
    if cfg.runs_dir.trim().is_empty() {
        return Err(ConfigError::InvalidValue(
            "runs_dir cannot be blank (check --runs-dir, FREEFALL_RUNS_DIR or the config file)".into(),
        ));
    }
    if cfg.ring_size < 1 {
        return Err(ConfigError::InvalidValue(
            "ring_size must be at least 1 (check FREEFALL_RING_SIZE or the config file)".into(),
        ));
    }
    if cfg.frames_per_turn < 1 {
        return Err(ConfigError::InvalidValue(
            "frames_per_turn must be at least 1 (check FREEFALL_FRAMES_PER_TURN or the config file)".into(),
        ));
    }
    let early = if cfg.stt_early.trim().is_empty() {
        "auto".to_string()
    } else {
        cfg.stt_early.trim().to_ascii_lowercase()
    };
    if !matches!(early.as_str(), "auto" | "on" | "off") {
        return Err(ConfigError::InvalidValue(format!(
            "stt_early must be auto, on or off, not '{}' (check FREEFALL_STT_EARLY or the config file)",
            cfg.stt_early
        )));
    }
    cfg.stt_early = early;

    cfg.kept_local = crate::safety::keep_local(&mut cfg);
    Ok(cfg)
}

// ------------------------------------------------------------------ datadir.py

pub const TASKS_FILE: &str = "tasks.sqlite";
pub const CATALOG_DIR: &str = "catalog";
pub const RUNS_DIR: &str = "runs";

fn log_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\d{8}-\d{6}-[0-9a-f]{6}\.jsonl$").unwrap())
}

/// One store in the Freefall data folder: name, description, byte size, and
/// any detected problem.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Store {
    pub name: String,
    pub holds: String,
    pub size: u64,
    pub problem: String,
}

pub fn human_size(size: u64) -> String {
    if size < 1024 {
        format!("{size} B")
    } else if size < 1024 * 1024 {
        format!("{:.0} KB", size as f64 / 1024.0)
    } else {
        format!("{:.1} MB", size as f64 / (1024.0 * 1024.0))
    }
}

fn tree_size(path: &Path) -> u64 {
    if path.is_file() {
        return fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }
    let mut total = 0u64;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            total += fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        } else if p.is_dir() {
            total += tree_size(&p);
        }
    }
    total
}

fn folder_privacy(folder: &Path) -> (&'static str, String) {
    let Ok(meta) = fs::metadata(folder) else {
        return ("missing", "not created yet".into());
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mode = meta.mode() & 0o7777;
        if mode & 0o077 != 0 {
            return (
                "shared",
                format!("mode {mode:04o}: other users can read it"),
            );
        }
        ("private", format!("mode {mode:04o}"))
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        ("private", "your user profile's access rules apply".into())
    }
}

fn folder_writable(folder: &Path) -> String {
    if !folder.is_dir() {
        return "missing".into();
    }
    let probe = folder.join(format!(".doctor-{}.tmp", Uuid::new_v4().simple()));
    match fs::File::create_new(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            "writable".into()
        }
        Err(e) => format!("not writable ({e})"),
    }
}

fn notes_problem(path: &Path) -> String {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return String::new(),
        Err(e) => return format!("cannot be read ({e})"),
    };
    if text.trim().is_empty() {
        return String::new();
    }
    let Ok(val) = serde_json::from_str::<Value>(&text) else {
        return "is not valid JSON (fix or delete it, or run: freefall notes clear)".into();
    };
    if val.as_object().and_then(|o| o.get("apps")).and_then(|v| v.as_object()).is_none() {
        return "has no apps table (fix or delete it, or run: freefall notes clear)".into();
    }
    String::new()
}

fn tasks_problem(path: &Path) -> String {
    if !path.exists() {
        return String::new();
    }
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return format!("cannot be opened ({e})"),
    };
    if bytes.len() < 16 || &bytes[..16] != b"SQLite format 3\0" {
        return "cannot be read (not a valid SQLite database)".into();
    }
    String::new()
}

fn catalog_problem(folder: &Path) -> String {
    if !folder.is_dir() {
        return String::new();
    }
    let Ok(entries) = fs::read_dir(folder) else {
        return String::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    paths.sort();
    for path in paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?");
        let Ok(text) = fs::read_to_string(&path) else {
            return format!("{name} cannot be read (it is fetched again on the next lookup)");
        };
        let Ok(val) = serde_json::from_str::<Value>(&text) else {
            return format!("{name} cannot be read (it is fetched again on the next lookup)");
        };
        if val.as_object().and_then(|o| o.get("models")).and_then(|v| v.as_array()).is_none() {
            return format!("{name} has no model list (it is fetched again on the next lookup)");
        }
    }
    String::new()
}

/// Inspect every store in `data_dir` (read-only).
pub fn stores(data_dir: impl AsRef<Path>) -> Vec<Store> {
    let folder = expand_tilde(data_dir);
    let mut out = Vec::new();

    let notes = folder.join(NOTES_FILE_NAME);
    if notes.exists() {
        out.push(Store {
            name: NOTES_FILE_NAME.into(),
            holds: "per-app notes".into(),
            size: tree_size(&notes),
            problem: notes_problem(&notes),
        });
    }
    let tasks = folder.join(TASKS_FILE);
    if tasks.exists() {
        out.push(Store {
            name: TASKS_FILE.into(),
            holds: "tasks, notes and history".into(),
            size: tree_size(&tasks),
            problem: tasks_problem(&tasks),
        });
    }
    let catalog = folder.join(CATALOG_DIR);
    if catalog.is_dir() {
        let lists = fs::read_dir(&catalog)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
                    .count()
            })
            .unwrap_or(0);
        out.push(Store {
            name: format!("{CATALOG_DIR}/"),
            holds: format!("{lists} saved model list(s)"),
            size: tree_size(&catalog),
            problem: catalog_problem(&catalog),
        });
    }
    let runs = folder.join(RUNS_DIR);
    if runs.is_dir() {
        let logs = fs::read_dir(&runs)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| {
                        let p = e.path();
                        p.is_file()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| log_name_re().is_match(n))
                    })
                    .count()
            })
            .unwrap_or(0);
        out.push(Store {
            name: format!("{RUNS_DIR}/"),
            holds: format!("{logs} timing log(s)"),
            size: tree_size(&runs),
            problem: String::new(),
        });
    }
    out
}

/// Diagnostic lines printed by `freefall doctor` for the data folder.
pub fn report(data_dir: impl AsRef<Path>) -> Vec<String> {
    let folder = expand_tilde(data_dir);
    let (privacy, why) = folder_privacy(&folder);
    let writable = folder_writable(&folder);
    let mut lines = vec![format!(
        "\nData folder: {} ({privacy}, {writable}; {why})",
        folder.display()
    )];
    let items = stores(&folder);
    if items.is_empty() {
        lines.push("  nothing stored yet".into());
        return lines;
    }
    let width = items.iter().map(|s| s.name.len()).max().unwrap_or(0);
    for store in items {
        let detail = if store.problem.is_empty() {
            store.holds
        } else {
            store.problem
        };
        lines.push(format!(
            "  {:<width$}  {:>8}  {detail}",
            store.name,
            human_size(store.size),
            width = width
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_and_ws_proxy_rules() {
        assert!(is_loopback(Some("localhost")));
        assert!(is_loopback(Some("LOCALHOST.")));
        assert!(is_loopback(Some("127.0.0.1")));
        assert!(is_loopback(Some("127.1.2.3")));
        assert!(is_loopback(Some("::1")));
        assert!(is_loopback(Some("[::1]")));
        assert!(is_loopback(Some("::ffff:127.0.0.1")));
        assert!(!is_loopback(Some("example.com")));
        assert!(!is_loopback(None));

        assert_eq!(ws_proxy("ws://127.0.0.1:8765/v1/session"), None);
        assert_eq!(ws_proxy("wss://api.example.com/ws"), Some(true));
    }

    #[test]
    fn check_base_url_blocks_credentials_and_remote_http() {
        assert!(check_base_url_with_cleartext("openai", "https://api.openai.com/v1", false).is_ok());
        assert!(check_base_url_with_cleartext("ollama", "http://127.0.0.1:11434/v1", false).is_ok());
        assert!(check_base_url_with_cleartext("openai", "http://api.example.com/v1", false).is_err());
        assert!(check_base_url_with_cleartext("openai", "http://api.example.com/v1", true).is_ok());
        assert!(check_base_url_with_cleartext("openai", "https://user:pass@api.openai.com/v1", false).is_err());
        assert!(check_base_url_with_cleartext("openai", "ftp://api.openai.com", false).is_err());
    }

    #[test]
    fn split_spec_and_platforms() {
        assert_eq!(
            split_spec("OpenRouter: google/gemini-2.5-flash"),
            ("openrouter".into(), "google/gemini-2.5-flash".into())
        );
        assert_eq!(split_spec("local"), ("local".into(), String::new()));
        assert_eq!(resolve_platform(Some("linux")).unwrap(), "linux");
        assert!(resolve_platform(Some("solaris")).is_err());
        assert_eq!(platform_display_name("macos"), Some("macOS"));
    }

    #[test]
    fn toml_load_save_and_env_overrides() {
        let dir = std::env::temp_dir().join(format!("freefall-cfg-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        fs::write(
            &path,
            r#"
provider = "ollama:qwen3-vl:8b"
max_turns = 12
[ollama]
think = ["qwen3-vl:8b"]
"#,
        )
        .unwrap();

        let mut env = HashMap::new();
        env.insert("FREEFALL_FPS".into(), "8.5".into());
        env.insert("FREEFALL_DRY_RUN".into(), "false".into());
        let cfg = load_config_with_env(Some(&path), None, None, &env).unwrap();
        assert_eq!(cfg.provider, "ollama:qwen3-vl:8b");
        assert_eq!(cfg.max_turns, 12);
        assert_eq!(cfg.turns_for("dry-run"), 12);
        assert_eq!(cfg.fps, 8.5);
        assert!(!cfg.dry_run);
        assert!(cfg.ollama_think("qwen3-vl:8b"));
        assert!(!cfg.ollama_think("llama3"));
        assert_eq!(cfg.decider, "local");
        assert_eq!(cfg.stt, "off");

        let saved = dir.join("saved.toml");
        cfg.save_toml(&saved).unwrap();
        let reloaded = load_config_with_env(Some(&saved), None, None, &HashMap::new()).unwrap();
        assert_eq!(reloaded.provider, cfg.provider);
        assert_eq!(reloaded.max_turns, 12);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn datadir_report_lists_stores_and_problems() {
        let dir = std::env::temp_dir().join(format!("freefall-dd-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(dir.join("runs")).unwrap();
        fs::create_dir_all(dir.join("catalog")).unwrap();
        fs::write(dir.join(NOTES_FILE_NAME), "{not json").unwrap();
        fs::write(dir.join("runs/20261218-010203-abcdef.jsonl"), "{}\n").unwrap();
        fs::write(dir.join("catalog/openai.json"), r#"{"models":[]}"#).unwrap();

        let st = stores(&dir);
        assert_eq!(st.len(), 3);
        assert!(st[0].problem.contains("not valid JSON"));
        assert!(st[1].problem.is_empty());
        assert_eq!(st[2].holds, "1 timing log(s)");

        let lines = report(&dir);
        assert!(lines.iter().any(|l| l.contains("app-notes.json")));
        assert!(lines.iter().any(|l| l.contains("1 timing log(s)")));

        let _ = fs::remove_dir_all(&dir);
    }
}
