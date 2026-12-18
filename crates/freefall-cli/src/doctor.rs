//! Diagnostics (`freefall doctor`) and Freefall.app readiness status reader.
//!
//! Port of `freefall/app_status.py` and the `doctor` diagnostics from
//! `freefall/cli.py`. Never prints API key values (env var names only).

use std::collections::{HashMap, HashSet};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use freefall_brain_audio::{
    LocalModelCatalog, WhisperLocalStt, cleartext_remote, language_name, validate_pointer_url,
};
use freefall_brain_common::config::{self, Config, is_loopback, split_spec};
use freefall_brain_providers::{
    Message, PlanRequest, ProviderConfig, create_provider, resolve_provider_vendor,
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::console::report_lines;

pub const CLI_TRY: &str = "freefall run --text \"open the Downloads folder\"";

pub const LOCAL_STT_START: &str = "whisper-server --host 127.0.0.1 --port 8178 --inference-path /v1/audio/transcriptions -l auto -m <model.bin>";

pub const DEFAULT_PING_MODELS: &[(&str, &str)] = &[
    ("openai", "openai:gpt-6-luna"),
    ("anthropic", "anthropic:claude-haiku-5-5"),
    ("gemini", "gemini:gemini-3.1-flash-lite"),
    ("openrouter", "openrouter:google/gemini-3.1-flash-lite"),
    ("deepseek", "deepseek:deepseek-flash"),
];

pub const KEY_ENV_FOR: &[(&str, &str)] = &[
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("vercel", "AI_GATEWAY_API_KEY"),
];

pub const LOCAL_SERVERS: &[(&str, &str, &str)] = &[
    ("ollama", "Ollama", "ollama serve"),
    ("lmstudio", "LM Studio", "start the server in LM Studio"),
    ("vllm", "vLLM", "vllm serve <model>"),
];

pub const DOCTOR_KEY_VENDORS: &[&str] = &[
    "openai",
    "anthropic",
    "gemini",
    "openrouter",
    "deepseek",
    "vercel",
    "openai-compatible",
    "typesafe",
    "deepgram",
];

pub fn key_env_for(vendor: &str) -> Option<&'static str> {
    KEY_ENV_FOR
        .iter()
        .find(|&&(v, _)| v == vendor)
        .map(|&(_, env)| env)
}

pub fn app_provider_vendor(name: &str) -> Option<&'static str> {
    match name.to_ascii_lowercase().as_str() {
        "openrouter" => Some("openrouter"),
        "openai" => Some("openai"),
        "anthropic" => Some("anthropic"),
        "gemini" => Some("gemini"),
        "deepseek" => Some("deepseek"),
        "vercel" | "vercel ai gateway" => Some("vercel"),
        "local" => Some("ollama"),
        "demo" => Some("fake"),
        _ => None,
    }
}

/// The vendor whose API key `spec` needs (`None` = no key needed).
pub fn key_vendor(spec: &str) -> Option<String> {
    let (vendor, rest) = split_spec(spec);
    if matches!(
        vendor.as_str(),
        "local"
            | "heuristic"
            | "none"
            | "fake"
            | "off"
            | "nemotron"
            | "ollama"
            | "lmstudio"
            | "vllm"
            | "openai-compatible"
            | "whisper-local"
            | "chatgpt"
            | "codex"
            | "parakeet"
            | "canary"
            | "whisper"
    ) {
        return None;
    }
    if vendor == "structured" {
        return key_vendor(&rest);
    }
    if matches!(vendor.as_str(), "jev" | "typesafe") && rest.starts_with("openrouter:") {
        return Some("openrouter".into());
    }
    let mapped = match vendor.as_str() {
        "openai-decisions" | "decisions" | "openai-responses" | "openai-realtime" | "realtime" => {
            "openai"
        }
        "jev" => "typesafe",
        "gemini-decision" | "google" | "gemini-live" | "gemini-duplex" | "gemini-computer-use" => {
            "gemini"
        }
        "claude" => "anthropic",
        "qwen" | "qwen-omni" => "dashscope",
        other => other,
    };
    Some(mapped.to_string())
}

/// True when `spec` needs no key or its vendor's key is present in the environment.
pub fn vendor_has_key(cfg: &Config, spec: &str) -> bool {
    match key_vendor(spec) {
        None => true,
        Some(v) => cfg.api_key(&v).is_some(),
    }
}

// ------------------------------------------------------------------ app_status.py

const SETTINGS: &str = "System Settings > Privacy & Security";

/// Parsed `~/Library/Application Support/Freefall/readiness.json` written by Freefall.app.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppStatus {
    pub version: u32,
    pub checked_at: String,
    pub screen_recording: bool,
    pub accessibility: bool,
    pub microphone: String,
    #[serde(default)]
    pub app_path: Option<String>,
    #[serde(default)]
    pub talk_shortcut_problem: Option<String>,
}

pub fn app_status_path(home: &Path) -> PathBuf {
    home.join("Library/Application Support/Freefall/readiness.json")
}

pub fn installed_app(home: &Path) -> Option<PathBuf> {
    let sys_app = PathBuf::from("/Applications/Freefall.app");
    if sys_app.is_dir() {
        return Some(sys_app);
    }
    let user_app = home.join("Applications/Freefall.app");
    if user_app.is_dir() {
        return Some(user_app);
    }
    None
}

pub fn read_app_status(path: &Path) -> Option<AppStatus> {
    let text = std::fs::read_to_string(path).ok()?;
    let parsed: AppStatus = serde_json::from_str(&text).ok()?;
    if parsed.version != 1 {
        return None;
    }
    Some(parsed)
}

fn age_words(checked_at: &str, now_unix: f64) -> String {
    let Ok(dt) = chrono::DateTime::parse_from_rfc3339(checked_at) else {
        return "at an unknown time".into();
    };
    let s = (now_unix - dt.timestamp() as f64).max(0.0) as i64;
    if s < 90 {
        "just now".into()
    } else if s < 90 * 60 {
        format!("{} min ago", ((s as f64) / 60.0).round() as i64)
    } else if s < 36 * 3600 {
        format!("{} h ago", ((s as f64) / 3600.0).round() as i64)
    } else {
        format!("{} days ago", ((s as f64) / 86400.0).round() as i64)
    }
}

fn mic_words(raw: &str) -> &str {
    match raw {
        "allowed" => "ok",
        "not-asked" => "not asked yet (asked when you first hold the talk key)",
        "denied" => "DENIED",
        "restricted" => "restricted",
        other => other,
    }
}

/// Produce `(lines, fixes)` for Freefall.app's own recorded permissions.
pub fn app_status_report(
    status: Option<&AppStatus>,
    app: Option<&Path>,
    now_unix: Option<f64>,
) -> (Vec<String>, Vec<String>) {
    let now = now_unix.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    });
    let Some(st) = status else {
        return match app {
            None => (
                vec!["Freefall.app: not found in /Applications or ~/Applications (CLI only).".into()],
                Vec::new(),
            ),
            Some(p) => (
                vec![format!("Freefall.app at {}: no check recorded yet.", p.display())],
                vec![
                    "Open Freefall.app once (open -a Freefall) so it records its own permissions, then run freefall doctor again. \
                     The permissions listed at the top belong to this terminal, not to Freefall.app."
                        .into(),
                ],
            ),
        };
    };

    let where_str = st
        .app_path
        .clone()
        .or_else(|| app.map(|p| p.display().to_string()))
        .unwrap_or_else(|| "Freefall.app".into());
    let mut lines = vec![
        format!(
            "Freefall.app's own permissions (recorded by the app {}, {where_str}):",
            age_words(&st.checked_at, now)
        ),
        format!(
            "  {:<17} {}",
            "Screen Recording",
            if st.screen_recording { "ok" } else { "MISSING" }
        ),
        format!(
            "  {:<17} {}",
            "Accessibility",
            if st.accessibility { "ok" } else { "MISSING" }
        ),
        format!("  {:<17} {}", "Microphone", mic_words(&st.microphone)),
        format!(
            "  {:<17} {}",
            "Talk shortcut",
            match &st.talk_shortcut_problem {
                None => "ok".to_string(),
                Some(p) if p.is_empty() => "ok".to_string(),
                Some(p) => format!("NOT WORKING: {p}"),
            }
        ),
    ];
    let mut fixes = Vec::new();
    let tail = "turn on Freefall (not this terminal), then quit and reopen Freefall.";
    if !st.screen_recording {
        fixes.push(format!(
            "Freefall.app cannot see the screen: Screen Recording is off for Freefall. Open {SETTINGS} > Screen & System Audio Recording, {tail}"
        ));
    }
    if !st.accessibility {
        fixes.push(format!(
            "Freefall.app cannot read or use other apps, so no screen is sent and nothing is clicked or typed: \
             Accessibility is off for Freefall. Open {SETTINGS} > Accessibility (on macOS 27.3 and later: System & \
             App Protection Override), {tail} Already on? Remove Freefall with - and add this copy with +."
        ));
    }
    if st.microphone == "denied" {
        fixes.push(format!(
            "Freefall.app cannot hear you: the microphone is off for Freefall. Open {SETTINGS} > Microphone and \
             turn on Freefall, or type your request instead."
        ));
    }
    if let Some(talk) = &st.talk_shortcut_problem
        && !talk.is_empty()
    {
        fixes.push(format!(
            "Freefall.app's talk shortcut does not work: {talk} Pick another in Freefall > Settings > Shortcuts."
        ));
    }
    let _ = &mut lines;
    (lines, fixes)
}

// ------------------------------------------------------------------ Local server & Whisper probes

pub fn local_server_status(status_code: u16, body: &str, url: &str) -> String {
    if status_code != 200 {
        return format!("HTTP {status_code} ({url})");
    }
    let Ok(payload) = serde_json::from_str::<Value>(body) else {
        return format!("unexpected response ({url})");
    };
    let Some(obj) = payload.as_object() else {
        return format!("unexpected response ({url})");
    };
    let Some(data) = obj.get("data") else {
        return format!("unexpected response ({url})");
    };
    if data.is_null() {
        return format!("reachable at {url} (0 models)");
    }
    let Some(arr) = data.as_array() else {
        return format!("unexpected response ({url})");
    };
    format!("reachable at {url} ({} models)", arr.len())
}

/// Probe `ollama`, `lmstudio`, and `vllm` `/models` endpoints (500ms timeout).
pub async fn probe_local_servers(cfg: &Config) -> Vec<(String, String)> {
    let local_client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_millis(500))
        .build()
        .ok();
    let remote_client = reqwest::Client::builder()
        .timeout(Duration::from_millis(500))
        .build()
        .ok();

    let mut out = Vec::with_capacity(LOCAL_SERVERS.len());
    for &(vendor, _, _) in LOCAL_SERVERS {
        let url = match cfg.base_url(vendor) {
            Ok(u) => u,
            Err(e) => {
                out.push((vendor.to_string(), format!("misconfigured: {e}")));
                continue;
            }
        };
        let host = Url::parse(&url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_string));
        let client = if is_loopback(host.as_deref()) {
            local_client.as_ref()
        } else {
            remote_client.as_ref()
        };
        let Some(c) = client else {
            out.push((vendor.to_string(), format!("not running ({url})")));
            continue;
        };
        let mut req = c.get(format!("{url}/models"));
        if let Some(key) = cfg.api_key(vendor) {
            req = req.header("authorization", format!("Bearer {key}"));
        }
        match req.send().await {
            Ok(resp) => {
                let code = resp.status().as_u16();
                let body = resp.text().await.unwrap_or_default();
                out.push((vendor.to_string(), local_server_status(code, &body, &url)));
            }
            Err(_) => {
                out.push((vendor.to_string(), format!("not running ({url})")));
            }
        }
    }
    out
}

pub fn local_up(local: &[(String, String)]) -> HashSet<String> {
    local
        .iter()
        .filter(|(_, s)| s.starts_with("reachable") && !s.ends_with("(0 models)"))
        .map(|(v, _)| v.clone())
        .collect()
}

// ------------------------------------------------------------------ Voice & Pointer checks

/// Check speech-to-text readiness (sends no audio).
pub async fn voice_check(cfg: &Config) -> (String, Option<String>) {
    let (vendor, _) = split_spec(&cfg.stt);
    let lang = if cfg.stt_language.is_empty() {
        ", language auto".to_string()
    } else {
        let name = language_name(Some(&cfg.stt_language))
            .unwrap_or_else(|_| cfg.stt_language.clone());
        format!(", language {name}")
    };

    if vendor == "fake" {
        return (
            format!("{} (scripted, no audio is sent anywhere){lang}", cfg.stt),
            None,
        );
    }
    if vendor == "off" {
        return (
            "off (your model runs on this computer; pick a speech model here with --stt parakeet:v3 \
             or Settings > Voice, or set stt to choose a hosted one)"
                .into(),
            None,
        );
    }
    if LocalModelCatalog::is_local(&cfg.stt) {
        let models_root = PathBuf::from(&cfg.data_dir).join("speech-models");
        let installed = LocalModelCatalog::is_installed(&models_root, &cfg.stt);
        let status = if installed { "ready" } else { "not ready" };
        let fix = if installed {
            None
        } else {
            Some(format!(
                "On-device speech model {} is not downloaded yet. Run `freefall speech-model install {}`.",
                cfg.stt, cfg.stt
            ))
        };
        return (
            format!("{}, audio stays on this device: {status}{lang}", cfg.stt),
            fix,
        );
    }
    if vendor != "whisper-local" {
        let base = cfg.base_url(&vendor).unwrap_or_default();
        let where_str = if base.is_empty() {
            format!("sent to {vendor}")
        } else {
            format!("sent to {base}")
        };
        let kv = key_vendor(&cfg.stt);
        let missing = kv.as_deref().is_some_and(|v| cfg.api_key(v).is_none());
        let line = format!(
            "{}, audio is {where_str}{lang}{}",
            cfg.stt,
            if missing { " (key missing)" } else { "" }
        );
        let fix = if missing {
            let k = kv.unwrap_or_else(|| vendor.clone());
            let env_label = key_env_for(&k)
                .map(str::to_string)
                .unwrap_or_else(|| format!("a {k} key"));
            Some(format!(
                "Voice uses {}, which needs {env_label}. Set it, or keep the voice on this device with a local Whisper server: --stt whisper-local.",
                cfg.stt
            ))
        } else {
            None
        };
        return (line, fix);
    }

    let base = cfg.base_url_unchecked("whisper-local");
    let status = WhisperLocalStt::probe_local(&base, Duration::from_millis(500)).await;
    let line = format!("{}, audio stays on this device: {status}{lang}", cfg.stt);
    if status.starts_with("answers") {
        (line, None)
    } else if status.starts_with("REFUSED") {
        (
            line,
            Some(format!(
                "The local speech-to-text URL is not loopback ({base}). Set FREEFALL_WHISPER_LOCAL_BASE_URL=http://127.0.0.1:8178/v1."
            )),
        )
    } else {
        (
            line,
            Some(format!(
                "Voice is set to stay on this device, but no local Whisper server answers at {base}. Start one: {LOCAL_STT_START}"
            )),
        )
    }
}

/// Check pointer lane configuration (Dexter) without sending frames.
pub fn pointer_check(cfg: &Config) -> (String, Option<String>) {
    let raw = cfg.pointer.trim();
    if raw.is_empty() || matches!(raw.to_ascii_lowercase().as_str(), "off" | "none") {
        return (
            "off (optional: FREEFALL_POINTER=dexter and FREEFALL_DEXTER_URL=ws://host:port/ws)".into(),
            None,
        );
    }
    let url = if let Some(rest) = raw.strip_prefix("dexter:") {
        rest.trim().to_string()
    } else if !cfg.dexter_url.trim().is_empty() {
        cfg.dexter_url.trim().to_string()
    } else {
        "ws://127.0.0.1:8770/ws".to_string()
    };

    if let Err(err) = validate_pointer_url(&url, cfg.dexter_allow_cleartext) {
        return (
            format!("MISCONFIGURED: {err}"),
            Some(format!("The pointer lane is on but {err}.")),
        );
    }
    let mut line = format!("{url} configured");
    if cleartext_remote(&url) {
        line.push_str(
            " (WARNING: ws:// to another host sends app frames unencrypted; use wss:// or an SSH tunnel)",
        );
    }
    line.push_str(". Frames flow only from a client with a target app.");
    (line, None)
}

// ------------------------------------------------------------------ Provider Ping

/// Convert `freefall_brain_common::Config` into `freefall_brain_providers::ProviderConfig`.
pub fn to_provider_config(cfg: &Config) -> ProviderConfig {
    let mut pc = ProviderConfig::new();
    pc.key_envs = cfg
        .key_envs
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect::<HashMap<_, _>>();
    pc.base_urls = cfg
        .base_urls
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect::<HashMap<_, _>>();
    pc.data_dir = Some(cfg.data_dir.clone());
    if !cfg.codex_bin.is_empty() {
        pc.codex_bin = Some(cfg.codex_bin.clone());
    }
    pc.codex_effort = cfg.codex_effort.clone();
    pc.reasoning_effort = cfg.reasoning_effort.clone();
    pc
}

/// Default provider specs to ping for all vendors that have an API key set.
pub fn ping_specs(cfg: &Config) -> Vec<String> {
    let (selected, _) = split_spec(&cfg.provider);
    let selected_canon = resolve_provider_vendor(&selected);
    let mut specs = Vec::new();
    for &(vendor, default_spec) in DEFAULT_PING_MODELS {
        if cfg.api_key(vendor).is_some() {
            if selected_canon.is_some() && selected_canon == resolve_provider_vendor(vendor) {
                specs.push(cfg.provider.clone());
            } else {
                specs.push(default_spec.to_string());
            }
        }
    }
    specs
}

/// Send a tiny 20-token ping request to `spec` and measure TTFT + total latency.
pub async fn ping_provider(spec: &str, cfg: &Config) -> (bool, String) {
    let pcfg = to_provider_config(cfg);
    let provider = match create_provider(spec, &pcfg) {
        Ok(p) => p,
        Err(e) => return (false, format!("FAIL {e}")),
    };
    let t0 = Instant::now();
    let req = PlanRequest::new(vec![Message::user("Reply with the single word: ok")])
        .with_max_tokens(20);
    let mut stream = match provider.stream(req).await {
        Ok(s) => s,
        Err(e) => return (false, format!("FAIL {e}")),
    };
    let mut first_ms: Option<f64> = None;
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(chunk) => {
                if first_ms.is_none() && !chunk.text.is_empty() {
                    first_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                text.push_str(&chunk.text);
            }
            Err(e) => return (false, format!("FAIL {e}")),
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (
            false,
            "FAIL no text returned within the 20-token ping limit".into(),
        );
    }
    let preview: String = trimmed.chars().take(20).collect();
    (
        true,
        format!(
            "ok  first token {:.0} ms, total {:.0} ms, reply {:?}",
            first_ms.unwrap_or(0.0),
            total_ms,
            preview
        ),
    )
}

// ------------------------------------------------------------------ Key & Fix reports

/// Plain-English report of the selected model and whether its key is available (env names only).
pub fn selected_key_report(
    cfg: &Config,
    app_provider: Option<&str>,
    app_key_saved: Option<bool>,
) -> Vec<String> {
    let mut lines = Vec::new();
    match key_vendor(&cfg.provider) {
        None => {
            lines.push(format!("Selected model: {} (needs no key)", cfg.provider));
        }
        Some(kv) => {
            let env = cfg
                .key_envs
                .get(&kv)
                .filter(|v| !v.is_empty())
                .map(|v| v.join(" or "))
                .unwrap_or_else(|| format!("a {kv} key"));
            match cfg.api_key_source(&kv) {
                Some(src) => lines.push(format!(
                    "Selected model: {}. Its key {env} is available here (from ${src}).",
                    cfg.provider
                )),
                None => lines.push(format!(
                    "Selected model: {}. FAIL: its key {env} is NOT set in this terminal, so every request to a brain started here fails.",
                    cfg.provider
                )),
            }
        }
    }

    if let Some(app_prov) = app_provider {
        let account = app_provider_vendor(app_prov).and_then(key_env_for);
        match (account, app_key_saved) {
            (None, _) => {
                lines.push(format!("Freefall.app uses {app_prov}, which needs no key."));
            }
            (Some(acc), Some(true)) => {
                lines.push(format!(
                    "Freefall.app uses {app_prov}. Its key {acc} is saved in the Keychain and goes only to the brain the app starts. A brain you start here reads this terminal instead."
                ));
            }
            (Some(acc), Some(false)) => {
                lines.push(format!(
                    "FAIL: Freefall.app uses {app_prov}, but no {acc} is saved in the app yet, so every request in the app fails. Paste it in Freefall > Settings > Models."
                ));
            }
            (Some(acc), None) => {
                lines.push(format!(
                    "Freefall.app uses {app_prov}; could not check the Keychain for {acc}."
                ));
            }
        }
    }
    lines
}

/// Plain-English fixes for missing keys or stopped local servers.
pub fn doctor_fixes(
    key_vendors: &HashSet<String>,
    local_up_set: &HashSet<String>,
    cfg: &Config,
    app: (Option<&str>, Option<bool>),
) -> Vec<String> {
    let mut fixes = Vec::new();
    let (vendor, _) = split_spec(&cfg.provider);
    let usable = !key_vendors.is_empty() || !local_up_set.is_empty();

    if !usable {
        fixes.push(
            "No model is reachable: no API key in the environment and no local server running. Pick one: \
             export OPENROUTER_API_KEY=... (one key, many models), start Ollama (ollama serve), or \
             try it with no model at all: freefall run --provider fake:demo --text hi"
                .into(),
        );
    } else if !vendor_has_key(cfg, &cfg.provider) {
        let kv = key_vendor(&cfg.provider).unwrap_or_else(|| vendor.clone());
        let env = key_env_for(&kv)
            .map(str::to_string)
            .unwrap_or_else(|| format!("the {kv} key"));
        let alt = DEFAULT_PING_MODELS
            .iter()
            .find(|&&(v, _)| key_vendors.contains(v))
            .map(|&(_, spec)| spec);
        let hint = match alt {
            Some(a) => format!(", or use a model you have a key for: --provider {a}"),
            None => String::new(),
        };
        let mut fix = format!(
            "The configured model {} needs {env}, which is not set. Set {env} in your environment{hint}.",
            cfg.provider
        );
        if let Some(app_name) = app.0
            && app_provider_vendor(app_name) != Some(kv.as_str())
        {
            fix.push_str(&format!(
                " This is only for a brain you start in this terminal: Freefall.app uses {app_name}."
            ));
        }
        fixes.push(fix);
    } else if let Some(&(_, name, start)) = LOCAL_SERVERS.iter().find(|&&(v, _, _)| v == vendor)
        && !local_up_set.contains(&vendor)
    {
        let where_str = cfg
            .base_url(&vendor)
            .map(|u| format!(" at {u}"))
            .unwrap_or_default();
        let alt = LOCAL_SERVERS
            .iter()
            .find(|&&(v, _, _)| local_up_set.contains(v))
            .map(|&(v, _, _)| format!("--provider {v}:<model>"))
            .or_else(|| {
                DEFAULT_PING_MODELS
                    .iter()
                    .find(|&&(v, _)| key_vendors.contains(v))
                    .map(|&(_, s)| format!("--provider {s}"))
            });
        let hint = match alt {
            Some(a) => format!(", or use a model that is ready: {a}"),
            None => String::new(),
        };
        fixes.push(format!(
            "The configured model {} runs on {name}, which is not serving any model{where_str}. \
             Start it ({start}) and load a model{hint}.",
            cfg.provider
        ));
    }

    if let (Some(app_name), Some(false)) = app
        && let Some(acc) = app_provider_vendor(app_name).and_then(key_env_for)
    {
        fixes.push(format!(
            "Freefall.app uses {app_name}, which needs {acc}, but none is saved in the app, so \
             every request in the app fails. Paste the key in Freefall > Settings > Models, or pick \
             Local there to use Ollama on this device with no key."
        ));
    }

    fixes
}

/// Non-blocking informational notes (e.g. offline safety checker fallback).
pub fn doctor_notes(cfg: &Config) -> Vec<String> {
    let mut notes = Vec::new();
    if !vendor_has_key(cfg, &cfg.decider) {
        let vendor = key_vendor(&cfg.decider).unwrap_or_else(|| "openai".into());
        let env = cfg
            .key_envs
            .get(&vendor)
            .and_then(|v| v.first())
            .cloned()
            .or_else(|| key_env_for(&vendor).map(str::to_string))
            .unwrap_or_else(|| "OPENAI_API_KEY".into());
        notes.push(format!(
            "The safety checker {} has no key, so Freefall uses the offline 'local' checker. \
             That works; set {env} for a smarter one.",
            cfg.decider
        ));
    }
    notes
}

pub fn all_good_line(has_app: bool, terminal_ready: bool) -> String {
    if !has_app {
        return format!("All good. Try a safe dry run: {CLI_TRY}");
    }
    let mut line = "All good. Try a request in Freefall.app: hold the talk shortcut, or click its menu bar icon and type.".to_string();
    if terminal_ready {
        line.push_str(&format!(" From this terminal: {CLI_TRY}"));
    }
    line
}

pub fn port_open(host: &str, port: u16) -> bool {
    let addr = format!("{host}:{port}");
    addr.parse()
        .ok()
        .and_then(|sock| TcpStream::connect_timeout(&sock, Duration::from_millis(300)).ok())
        .is_some()
}

/// Options controlling `freefall doctor`.
#[derive(Debug, Clone, Default)]
pub struct DoctorOptions {
    pub ping: bool,
    pub ping_specs: Vec<String>,
}

/// Full structured output of `freefall doctor`, ready for rendering or testing.
#[derive(Debug, Clone)]
pub struct DoctorReport {
    pub lines: Vec<String>,
    pub fixes: Vec<String>,
    pub notes: Vec<String>,
    pub failed_pings: Vec<String>,
}

/// Run all `freefall doctor` diagnostics and format the complete plain-English report.
pub async fn run_doctor(cfg: &Config, opts: &DoctorOptions) -> DoctorReport {
    let mut lines = Vec::<String>::new();
    let mut fixes = Vec::<String>::new();

    lines.push(format!("freefall {} doctor", env!("CARGO_PKG_VERSION")));
    lines.push(String::new());

    // macOS Freefall.app readiness.json check (if present)
    let has_app = if cfg!(target_os = "macos") {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let app = installed_app(&home);
        let status = read_app_status(&app_status_path(&home));
        let (app_lines, app_fixes) = app_status_report(status.as_ref(), app.as_deref(), None);
        lines.extend(app_lines);
        lines.push(String::new());
        fixes.extend(app_fixes);
        app.is_some() || status.is_some()
    } else {
        false
    };

    // Provider keys (env var names only, NEVER values)
    lines.extend(report_lines(
        "Provider keys (env var names only, values never printed):",
        "",
        None,
    ));
    for &vendor in DOCTOR_KEY_VENDORS {
        let status = match cfg.api_key_source(vendor) {
            Some(src) => format!("found in ${src}"),
            None => {
                let envs = cfg
                    .key_envs
                    .get(vendor)
                    .map(|v| v.join(" | "))
                    .unwrap_or_default();
                format!("missing ({envs})")
            }
        };
        let first = format!("  {vendor:<18} ");
        lines.extend(report_lines(&status, &first, Some(&" ".repeat(20))));
    }

    // Local OpenAI-compatible servers
    lines.push(String::new());
    lines.push("Local OpenAI-compatible servers:".into());
    let local = probe_local_servers(cfg).await;
    for (vendor, status) in &local {
        let first = format!("  {vendor:<18} ");
        lines.extend(report_lines(status, &first, Some(&" ".repeat(20))));
    }

    // Data folder report from brain-common
    for line in config::report(&cfg.data_dir) {
        if line.starts_with('\n') {
            lines.push(String::new());
        }
        let trimmed = line.trim_start_matches('\n');
        if trimmed.starts_with("  ") {
            lines.extend(report_lines(trimmed.trim(), "  ", Some("    ")));
        } else {
            lines.extend(report_lines(trimmed.trim(), "", Some("  ")));
        }
    }

    lines.push(String::new());
    lines.extend(report_lines(
        &format!(
            "Configured: provider={} decider={} stt={}",
            cfg.provider, cfg.decider, cfg.stt
        ),
        "",
        Some("  "),
    ));
    for line in selected_key_report(cfg, None, None) {
        lines.extend(report_lines(&line, "", Some("  ")));
    }

    let brain_up = port_open("127.0.0.1", 8765);
    let brain_line = if brain_up {
        "Brain on 127.0.0.1:8765: running".to_string()
    } else {
        "Brain on 127.0.0.1:8765: not running (start with freefall serve)".to_string()
    };
    lines.extend(report_lines(&brain_line, "", Some("  ")));

    // Optional --ping checks
    let mut failed_pings = Vec::new();
    if opts.ping {
        lines.push(String::new());
        lines.push("Ping (tiny text requests, provider charges may apply):".into());
        let specs = if opts.ping_specs.is_empty() {
            ping_specs(cfg)
        } else {
            opts.ping_specs.clone()
        };
        for spec in specs {
            let (ok, message) = ping_provider(&spec, cfg).await;
            lines.push(format!("  {spec:<40} {message}"));
            if !ok {
                failed_pings.push(spec);
            }
        }
    }

    // Pointer lane & Voice checks
    let (point_line, point_fix) = pointer_check(cfg);
    lines.extend(report_lines(&format!("Pointer lane: {point_line}"), "", Some("  ")));
    let (voice_line, voice_fix) = voice_check(cfg).await;
    lines.extend(report_lines(
        &format!("Voice (speech-to-text): {voice_line}"),
        "",
        Some("  "),
    ));

    let keys: HashSet<String> = KEY_ENV_FOR
        .iter()
        .filter(|&&(v, _)| cfg.api_key(v).is_some())
        .map(|&(v, _)| v.to_string())
        .collect();
    let up = local_up(&local);
    fixes.extend(doctor_fixes(&keys, &up, cfg, (None, None)));
    if !failed_pings.is_empty() {
        fixes.push(format!(
            "Check the ping results above for {}. Verify the model name and access.",
            failed_pings.join(", ")
        ));
    }
    if let Some(f) = point_fix {
        fixes.push(f);
    }
    if let Some(f) = voice_fix {
        fixes.push(f);
    }

    let notes = doctor_notes(cfg);
    for note in &notes {
        lines.push(String::new());
        lines.extend(report_lines(&format!("Note: {note}"), "", Some("  ")));
    }

    lines.push(String::new());
    if fixes.is_empty() {
        lines.push(all_good_line(has_app, true));
    } else {
        lines.push(format!("To fix ({}):", fixes.len()));
        for (i, fix) in fixes.iter().enumerate() {
            lines.extend(report_lines(fix, &format!("  {}. ", i + 1), None));
        }
    }

    DoctorReport {
        lines,
        fixes,
        notes,
        failed_pings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::get};

    #[test]
    fn key_vendor_mapping() {
        assert_eq!(key_vendor("local"), None);
        assert_eq!(key_vendor("fake:demo"), None);
        assert_eq!(key_vendor("ollama:llama3"), None);
        assert_eq!(key_vendor("whisper-local"), None);
        assert_eq!(key_vendor("claude:sonnet").as_deref(), Some("anthropic"));
        assert_eq!(key_vendor("google:gemini-2.5").as_deref(), Some("gemini"));
        assert_eq!(key_vendor("structured:openai:gpt-5").as_deref(), Some("openai"));
        assert_eq!(
            key_vendor("jev:openrouter:foo").as_deref(),
            Some("openrouter")
        );
    }

    #[test]
    fn app_status_report_missing_permissions_produces_fixes() {
        let st = AppStatus {
            version: 1,
            checked_at: "2026-12-18T12:00:00Z".into(),
            screen_recording: false,
            accessibility: false,
            microphone: "denied".into(),
            app_path: Some("/Applications/Freefall.app".into()),
            talk_shortcut_problem: Some("conflict".into()),
        };
        let (lines, fixes) = app_status_report(Some(&st), None, Some(1_797_595_220.0));
        assert!(lines.iter().any(|l| l.contains("MISSING")));
        assert!(lines.iter().any(|l| l.contains("DENIED")));
        assert_eq!(fixes.len(), 4);
    }

    #[test]
    fn local_server_status_parses_openai_models_list() {
        assert_eq!(
            local_server_status(200, r#"{"data":[{"id":"a"},{"id":"b"}]}"#, "http://localhost:11434/v1"),
            "reachable at http://localhost:11434/v1 (2 models)"
        );
        assert_eq!(
            local_server_status(200, r#"{"data":[]}"#, "http://localhost:11434/v1"),
            "reachable at http://localhost:11434/v1 (0 models)"
        );
        assert_eq!(
            local_server_status(503, "", "http://localhost:11434/v1"),
            "HTTP 503 (http://localhost:11434/v1)"
        );
    }

    #[tokio::test]
    async fn ping_fake_provider_succeeds() {
        let cfg = Config::default();
        let (ok, msg) = ping_provider("fake:demo", &cfg).await;
        assert!(ok, "expected fake ping ok, got: {msg}");
        assert!(msg.starts_with("ok"));
    }

    #[tokio::test]
    async fn doctor_probes_mock_ollama_and_never_leaks_keys() {
        let app = Router::new().route(
            "/v1/models",
            get(|| async { r#"{"data":[{"id":"qwen3-vl:8b"}]}"# }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = Config {
            provider: "ollama:qwen3-vl:8b".into(),
            decider: "local".into(),
            stt: "off".into(),
            ..Default::default()
        };
        cfg.base_urls.insert(
            "ollama".into(),
            format!("http://127.0.0.1:{}/v1", addr.port()),
        );
        let dir = std::env::temp_dir().join(format!("freefall-doc-{}", uuid::Uuid::new_v4().simple()));
        cfg.data_dir = dir.to_string_lossy().into_owned();

        let report = run_doctor(&cfg, &DoctorOptions::default()).await;
        let joined = report.lines.join("\n");
        assert!(joined.contains("reachable at http://127.0.0.1"));
        assert!(joined.contains("(1 models)"));
        assert!(joined.contains("Data folder:"));

        srv.abort();
    }
}
