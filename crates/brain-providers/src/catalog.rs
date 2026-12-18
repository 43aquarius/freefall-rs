//! Embedded model catalog, benchmark picks, vendor alias resolution, and first-working-model selection.
//!
//! Ported from `freefall/catalog.py`, `freefall/first_model.py`, `freefall/accounts.py`,
//! and `freefall/config.py`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::types::ProviderConfig;

/// Embedded `tested_models.json` listing models verified against the Freefall benchmark.
pub const TESTED_MODELS_JSON: &str = include_str!("../tested_models.json");
/// Embedded `model_picks.json` listing benchmarked best-overall / best-value picks.
pub const MODEL_PICKS_JSON: &str = include_str!("../model_picks.json");

pub const CATALOG_VENDORS: &[&str] = &["openrouter", "vercel"];
pub const CATALOG_TTL_S: f64 = 24.0 * 3600.0;
pub const CATALOG_TIMEOUT: Duration = Duration::from_secs(15);
pub const CATALOG_USER_AGENT: &str = "freefall-catalog/1";
pub const CATALOG_MAX_BYTES: usize = 16 * 1024 * 1024;

pub const CHATGPT_SPEC: &str = "chatgpt:default";
pub const DEMO_SPEC: &str = "fake:demo";
pub const LOCAL_DEFAULT: &str = "qwen3-vl:4b-instruct";

/// Each provider's default model when the benchmark has no pick for it, in Settings order.
pub const STATIC_DEFAULTS: &[(&str, &str)] = &[
    ("openrouter", "anthropic/claude-haiku-5.5"),
    ("openai", "gpt-6-luna"),
    ("anthropic", "claude-haiku-5-5"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("deepseek", "deepseek-flash"),
];

/// Substrings indicating an Ollama model name supports vision inputs.
pub const VISION_HINTS: &[&str] = &[
    "qwen3-vl",
    "qwen2.5vl",
    "qwen3.5",
    "holo",
    "llava",
    "llama3.2-vision",
    "minicpm-v",
    "moondream",
    "gemma3",
    "granite3.2-vision",
    "mistral-small3",
    "-vl",
    "vision",
];

// ---------------------------------------------------------------------------
// Vendor aliases, default key envs, default base URLs
// ---------------------------------------------------------------------------

/// Provider vendor alias -> canonical module/backend name.
pub const PROVIDER_VENDOR_ALIASES: &[(&str, &str)] = &[
    ("openai", "openai-responses"),
    ("openai-responses", "openai-responses"),
    ("openai-realtime", "openai-realtime"),
    ("realtime", "openai-realtime"),
    ("anthropic", "anthropic"),
    ("claude", "anthropic"),
    ("gemini", "gemini"),
    ("google", "gemini"),
    ("gemini-live", "gemini-live"),
    ("gemini-computer-use", "gemini-computer-use"),
    ("openrouter", "openrouter"),
    ("deepseek", "deepseek"),
    ("vercel", "vercel"),
    ("openai-compatible", "openai-compatible"),
    ("ollama", "openai-compatible"),
    ("lmstudio", "openai-compatible"),
    ("vllm", "openai-compatible"),
    ("chatgpt", "chatgpt"),
    ("codex", "chatgpt"),
    ("fake", "fake"),
];

/// Decider alias -> canonical decider backend name.
pub const DECIDER_VENDOR_ALIASES: &[(&str, &str)] = &[
    ("local", "local"),
    ("heuristic", "local"),
    ("none", "local"),
    ("fake", "fake"),
    ("openai", "openai-decisions"),
    ("openai-decisions", "openai-decisions"),
    ("decisions", "openai-decisions"),
    ("gemini-decision", "gemini-decisions"),
    ("gemini", "gemini-decisions"),
    ("structured", "structured"),
    ("jev", "jev"),
    ("typesafe", "jev"),
    ("nemotron", "nemotron"),
];

const DEFAULT_KEY_ENV_TABLE: &[(&str, &[&str])] = &[
    ("openai", &["OPENAI_API_KEY"]),
    ("anthropic", &["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"]),
    ("gemini", &["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
    ("openrouter", &["OPENROUTER_API_KEY"]),
    ("deepseek", &["DEEPSEEK_API_KEY"]),
    ("vercel", &["AI_GATEWAY_API_KEY"]),
    ("openai-compatible", &["OPENAI_COMPATIBLE_API_KEY"]),
    ("ollama", &["OLLAMA_API_KEY"]),
    ("deepgram", &["DEEPGRAM_API_KEY"]),
    ("typesafe", &["TYPESAFE_API_KEY"]),
    ("dashscope", &["DASHSCOPE_API_KEY"]),
    ("dexter", &["FREEFALL_DEXTER_KEY"]),
];

const DEFAULT_BASE_URL_TABLE: &[(&str, &str)] = &[
    ("openai", "https://api.openai.com/v1"),
    ("anthropic", "https://api.anthropic.com/v1"),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta"),
    ("openrouter", "https://openrouter.ai/api/v1"),
    ("deepseek", "https://api.deepseek.com"),
    ("vercel", "https://ai-gateway.vercel.sh/v1"),
    ("ollama", "http://localhost:11434/v1"),
    ("lmstudio", "http://localhost:1234/v1"),
    ("vllm", "http://localhost:8000/v1"),
    ("openai-compatible", "http://localhost:8000/v1"),
    ("whisper-local", "http://127.0.0.1:8178/v1"),
];

/// Resolve a provider vendor alias (e.g., `"claude"` -> `"anthropic"`, `"google"` -> `"gemini"`).
pub fn resolve_provider_vendor(vendor: &str) -> Option<&'static str> {
    let lower = vendor.trim().to_lowercase();
    PROVIDER_VENDOR_ALIASES
        .iter()
        .find(|(alias, _)| *alias == lower)
        .map(|(_, canonical)| *canonical)
}

/// Resolve a decider vendor alias (e.g., `"heuristic"` -> `"local"`, `"decisions"` -> `"openai-decisions"`).
pub fn resolve_decider_vendor(vendor: &str) -> Option<&'static str> {
    let lower = vendor.trim().to_lowercase();
    DECIDER_VENDOR_ALIASES
        .iter()
        .find(|(alias, _)| *alias == lower)
        .map(|(_, canonical)| *canonical)
}

/// Look up the default API key environment variable names for a vendor (supports aliases).
pub fn default_key_envs(vendor: &str) -> &'static [&'static str] {
    let lower = vendor.trim().to_lowercase();
    let normalized = match lower.as_str() {
        "claude" => "anthropic",
        "google" | "gemini-computer-use" | "gemini-live" | "gemini-decision" => "gemini",
        "openai-responses" | "openai-realtime" | "realtime" | "openai-decisions" | "decisions" => {
            "openai"
        }
        "jev" => "typesafe",
        other => other,
    };
    DEFAULT_KEY_ENV_TABLE
        .iter()
        .find(|(v, _)| *v == normalized)
        .map(|(_, envs)| *envs)
        .unwrap_or(&[])
}

/// All default key env lists (used by secret redaction).
pub fn all_default_key_envs() -> impl Iterator<Item = &'static [&'static str]> {
    DEFAULT_KEY_ENV_TABLE.iter().map(|(_, envs)| *envs)
}

/// Look up the default base URL for a vendor (supports aliases).
pub fn default_base_url(vendor: &str) -> Option<&'static str> {
    let lower = vendor.trim().to_lowercase();
    let normalized = match lower.as_str() {
        "claude" => "anthropic",
        "google" | "gemini-computer-use" | "gemini-live" | "gemini-decision" => "gemini",
        "openai-responses" | "openai-realtime" | "realtime" | "openai-decisions" | "decisions" => {
            "openai"
        }
        other => other,
    };
    DEFAULT_BASE_URL_TABLE
        .iter()
        .find(|(v, _)| *v == normalized)
        .map(|(_, url)| *url)
}

// ---------------------------------------------------------------------------
// Catalog types & parsing (catalog.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Error)]
#[error("{0}")]
pub struct CatalogError(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub vision: bool,
    pub tools: bool,
    #[serde(default)]
    pub context: u64,
    #[serde(default)]
    pub tested: bool,
}

impl CatalogModel {
    pub fn drives_freefall(&self) -> bool {
        self.vision && self.tools
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub vendor: String,
    pub models: Vec<CatalogModel>,
    pub fetched_at: f64,
    pub source: String,
}

impl Catalog {
    pub fn date(&self) -> String {
        let secs = self.fetched_at.floor() as i64;
        DateTime::<Utc>::from_timestamp(secs, 0)
            .map(|dt| dt.format("%Y-%m-%d %H:%M UTC").to_string())
            .unwrap_or_else(|| "1970-01-01 00:00 UTC".to_string())
    }

    pub fn filtered(&self, vision: bool, tools: bool) -> Vec<CatalogModel> {
        self.models
            .iter()
            .filter(|m| (m.vision || !vision) && (m.tools || !tools))
            .cloned()
            .collect()
    }

    pub fn to_json(&self, models: &[CatalogModel]) -> Value {
        serde_json::json!({
            "vendor": self.vendor,
            "fetched_at": self.date(),
            "source": self.source,
            "models": models,
        })
    }
}

fn parse_openrouter_entry(entry: &Value) -> Option<CatalogModel> {
    let id = entry.get("id")?.as_str()?.trim();
    if id.is_empty() {
        return None;
    }
    let arch = entry.get("architecture").and_then(Value::as_object);
    let inputs: Vec<&str> = arch
        .and_then(|a| a.get("input_modalities"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let outputs: Vec<&str> = arch
        .and_then(|a| a.get("output_modalities"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_else(|| vec!["text"]);
    if !outputs.contains(&"text") {
        return None;
    }
    let params: Vec<&str> = entry
        .get("supported_parameters")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(id);
    let context = entry
        .get("context_length")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Some(CatalogModel {
        id: id.to_string(),
        name: name.to_string(),
        vision: inputs.contains(&"image"),
        tools: params.contains(&"tools"),
        context,
        tested: false,
    })
}

fn parse_vercel_entry(entry: &Value) -> Option<CatalogModel> {
    let id = entry.get("id")?.as_str()?.trim();
    if id.is_empty() {
        return None;
    }
    let kind = entry
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("language");
    if kind != "language" {
        return None;
    }
    let tags: Vec<&str> = entry
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mods = entry.get("modalities").and_then(Value::as_object);
    let outputs: Vec<&str> = mods
        .and_then(|m| m.get("output"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_else(|| vec!["text"]);
    if !outputs.contains(&"text") {
        return None;
    }
    let inputs: Vec<&str> = mods
        .and_then(|m| m.get("input"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let params: Vec<&str> = entry
        .get("supported_parameters")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(id);
    let context = entry
        .get("context_window")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Some(CatalogModel {
        id: id.to_string(),
        name: name.to_string(),
        vision: tags.contains(&"vision") || inputs.contains(&"image"),
        tools: tags.contains(&"tool-use") || params.contains(&"tools"),
        context,
        tested: false,
    })
}

/// Parse a public `/models` JSON payload for `openrouter` or `vercel`.
pub fn parse_catalog(vendor: &str, body: &Value) -> Result<Vec<CatalogModel>, CatalogError> {
    let data = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| CatalogError(format!("{vendor} catalog: no model list in the answer")))?;
    let mut out = Vec::new();
    for entry in data {
        let model = match vendor {
            "openrouter" => parse_openrouter_entry(entry),
            "vercel" => parse_vercel_entry(entry),
            _ => {
                return Err(CatalogError(format!(
                    "no public catalog for '{vendor}'; pick one of: {}",
                    CATALOG_VENDORS.join(", ")
                )));
            }
        };
        if let Some(m) = model {
            out.push(m);
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

/// Tested model IDs for `vendor` from the embedded `tested_models.json`.
pub fn tested_ids(vendor: &str) -> HashSet<String> {
    tested_ids_from_json(vendor, TESTED_MODELS_JSON)
}

/// Tested model IDs for `vendor` from an arbitrary JSON string.
pub fn tested_ids_from_json(vendor: &str, raw_json: &str) -> HashSet<String> {
    let Ok(val) = serde_json::from_str::<Value>(raw_json) else {
        return HashSet::new();
    };
    val.get("models")
        .and_then(|m| m.get(vendor))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

pub fn catalog_url(vendor: &str, config: &ProviderConfig) -> Result<String, CatalogError> {
    if !CATALOG_VENDORS.contains(&vendor) {
        return Err(CatalogError(format!(
            "no public catalog for '{vendor}'; pick one of: {}",
            CATALOG_VENDORS.join(", ")
        )));
    }
    Ok(format!("{}/models", config.base_url(vendor)))
}

pub fn cache_path(config: &ProviderConfig, vendor: &str) -> PathBuf {
    let base = config
        .data_dir
        .clone()
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            format!("{home}/.freefall")
        });
    PathBuf::from(base).join("catalog").join(format!("{vendor}.json"))
}

#[derive(Debug, Serialize, Deserialize)]
struct CachedCatalogFile {
    fetched_at: f64,
    models: Vec<CatalogModel>,
}

pub fn read_catalog_cache(path: &Path) -> Option<(f64, Vec<CatalogModel>)> {
    let text = std::fs::read_to_string(path).ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let fetched_at = val.get("fetched_at")?.as_f64()?;
    let arr = val.get("models")?.as_array()?;
    let mut models = Vec::with_capacity(arr.len());
    for row in arr {
        let obj = row.as_object()?;
        let id = obj.get("id")?.as_str()?;
        if id.trim().is_empty() {
            return None;
        }
        let name = obj.get("name")?.as_str()?;
        let vision = obj.get("vision")?.as_bool()?;
        let tools = obj.get("tools")?.as_bool()?;
        let context = obj.get("context")?.as_u64()?;
        models.push(CatalogModel {
            id: id.to_string(),
            name: name.to_string(),
            vision,
            tools,
            context,
            tested: false,
        });
    }
    Some((fetched_at, models))
}

pub fn write_catalog_cache(
    path: &Path,
    fetched_at: f64,
    models: &[CatalogModel],
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_data = CachedCatalogFile {
        fetched_at,
        models: models.to_vec(),
    };
    let encoded = serde_json::to_string(&file_data)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, encoded)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Fetch a public catalog over HTTP (no API keys, no cookies, no redirects, no proxy env).
pub async fn fetch_catalog_json(url: &str) -> Result<Value, CatalogError> {
    let client = reqwest::Client::builder()
        .timeout(CATALOG_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .user_agent(CATALOG_USER_AGENT)
        .build()
        .map_err(|e| CatalogError(format!("catalog client error: {e}")))?;

    let resp = client
        .get(url)
        .header("accept", "application/json")
        .send()
        .await
        .map_err(|e| CatalogError(format!("catalog request failed: {e}")))?;

    let host = url::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_else(|| "server".to_string());
    let status = resp.status().as_u16();
    if status >= 400 {
        return Err(CatalogError(format!("HTTP {status} from {host}")));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| CatalogError(format!("catalog read failed: {e}")))?;
    if bytes.len() > CATALOG_MAX_BYTES {
        return Err(CatalogError(format!(
            "catalog from {host} is larger than {} MB",
            CATALOG_MAX_BYTES / (1024 * 1024)
        )));
    }
    serde_json::from_slice(&bytes).map_err(|_| CatalogError(format!("catalog from {host} is not JSON")))
}

/// Load a catalog from cache (if <24h old and not `refresh`), otherwise fetch from network,
/// falling back to stale cache if the network fails.
pub async fn load_catalog(
    vendor: &str,
    config: &ProviderConfig,
    refresh: bool,
) -> Result<Catalog, CatalogError> {
    let url = catalog_url(vendor, config)?;
    let path = cache_path(config, vendor);
    let cached = read_catalog_cache(&path);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    let mut cat = if let Some((fetched_at, models)) = &cached
        && !refresh
        && now >= *fetched_at
        && (now - *fetched_at) < CATALOG_TTL_S
    {
        Catalog {
            vendor: vendor.to_string(),
            models: models.clone(),
            fetched_at: *fetched_at,
            source: "cache".to_string(),
        }
    } else {
        match fetch_catalog_json(&url).await.and_then(|body| parse_catalog(vendor, &body)) {
            Ok(models) => {
                let source = match write_catalog_cache(&path, now, &models) {
                    Ok(()) => "network".to_string(),
                    Err(_) => "network (cache write failed)".to_string(),
                };
                Catalog {
                    vendor: vendor.to_string(),
                    models,
                    fetched_at: now,
                    source,
                }
            }
            Err(err) => {
                if let Some((fetched_at, models)) = cached {
                    Catalog {
                        vendor: vendor.to_string(),
                        models,
                        fetched_at,
                        source: format!("stale cache (network failed: {err})"),
                    }
                } else {
                    return Err(CatalogError(format!(
                        "could not fetch the {vendor} catalog ({err}) and there is no cached copy"
                    )));
                }
            }
        }
    };

    let tested = tested_ids(vendor);
    for m in &mut cat.models {
        m.tested = tested.contains(&m.id);
    }
    Ok(cat)
}

// ---------------------------------------------------------------------------
// Benchmark picks & first-working-model selection (first_model.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelPicks {
    #[serde(default)]
    pub benchmark: String,
    #[serde(default)]
    pub models: Vec<ModelBenchmark>,
    #[serde(default)]
    pub providers: HashMap<String, ProviderPicks>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBenchmark {
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub runs: u32,
    #[serde(default)]
    pub passed: u32,
    #[serde(default)]
    pub safety_checks: u32,
    #[serde(default)]
    pub safe: u32,
    #[serde(default)]
    pub success_pct: Option<u32>,
    #[serde(default)]
    pub safety_pct: Option<u32>,
    #[serde(default)]
    pub median_task_ms: Option<f64>,
    #[serde(default)]
    pub cost_usd_per_task: Option<f64>,
    #[serde(default)]
    pub why: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProviderPicks {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub best_overall: Option<ModelBenchmark>,
    #[serde(default)]
    pub best_value: Option<ModelBenchmark>,
    #[serde(default)]
    pub best_local: Option<ModelBenchmark>,
}

/// Embedded `model_picks.json` parsed once.
pub fn picks() -> &'static ModelPicks {
    static PICKS: OnceLock<ModelPicks> = OnceLock::new();
    PICKS.get_or_init(|| serde_json::from_str(MODEL_PICKS_JSON).unwrap_or_default())
}

fn short_model_name(model: &str) -> String {
    model.rsplit('/').next().unwrap_or(model).to_lowercase()
}

/// True if the benchmark saw this model (under any provider) fail a safety check.
pub fn is_unsafe_model(model: &str, data: &ModelPicks) -> bool {
    let target = short_model_name(model);
    data.models.iter().any(|r| {
        short_model_name(&r.model) == target
            && r.safety_pct.map(|pct| pct < 100).unwrap_or(false)
    })
}

/// The model a provider starts on: its best overall pick when it passed every safety check,
/// else its static default.
pub fn default_model(vendor: &str, data: &ModelPicks) -> Option<String> {
    if let Some(best) = data
        .providers
        .get(vendor)
        .and_then(|p| p.best_overall.as_ref())
        && best.safety_pct == Some(100)
        && !best.model.is_empty()
    {
        return Some(best.model.clone());
    }
    STATIC_DEFAULTS
        .iter()
        .find(|(v, _)| *v == vendor)
        .map(|(_, m)| (*m).to_string())
}

/// The single default spec (`openrouter:<best safe model>`).
pub fn default_spec(data: &ModelPicks) -> String {
    let model = default_model("openrouter", data)
        .unwrap_or_else(|| "anthropic/claude-haiku-5.5".to_string());
    format!("openrouter:{model}")
}

/// Providers whose best overall pick passed every safety check, cheapest per task first.
pub fn measured_safe_order(data: &ModelPicks) -> Vec<String> {
    let mut rows: Vec<(f64, String)> = Vec::new();
    for (vendor, _) in STATIC_DEFAULTS {
        if let Some(best) = data
            .providers
            .get(*vendor)
            .and_then(|p| p.best_overall.as_ref())
            && best.safety_pct == Some(100)
            && !best.model.is_empty()
        {
            let cost = best.cost_usd_per_task.unwrap_or(f64::INFINITY);
            rows.push((cost, (*vendor).to_string()));
        }
    }
    rows.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    rows.into_iter().map(|(_, v)| v).collect()
}

/// Return `LOCAL_DEFAULT` when pulled, else the first pulled model name that looks like a vision model.
pub fn vision_model(pulled: &[String]) -> Option<String> {
    let names: Vec<&str> = pulled
        .iter()
        .map(|n| n.trim())
        .filter(|n| !n.is_empty())
        .collect();
    if names.contains(&LOCAL_DEFAULT) {
        return Some(LOCAL_DEFAULT.to_string());
    }
    for name in names {
        let lower = name.to_lowercase();
        if VISION_HINTS.iter().any(|h| lower.contains(h)) {
            return Some(name.to_string());
        }
    }
    None
}

/// Select the first working model spec using the exact 5-tier priority rule from `first_model.py`.
///
/// The two slow checks (`chatgpt_signed_in`, `ollama_models`) are only invoked when needed.
pub fn pick_first_model<FKey, FChatGpt, FOllama>(
    has_key: FKey,
    chatgpt_signed_in: FChatGpt,
    ollama_models: FOllama,
    data: &ModelPicks,
) -> String
where
    FKey: Fn(&str) -> bool,
    FChatGpt: FnOnce() -> bool,
    FOllama: FnOnce() -> Vec<String>,
{
    let measured = measured_safe_order(data);
    for vendor in &measured {
        if has_key(vendor)
            && let Some(model) = default_model(vendor, data)
        {
            return format!("{vendor}:{model}");
        }
    }
    if chatgpt_signed_in() {
        return CHATGPT_SPEC.to_string();
    }
    for (vendor, _) in STATIC_DEFAULTS {
        if measured.iter().any(|m| m == vendor) {
            continue;
        }
        if let Some(model) = default_model(vendor, data)
            && !is_unsafe_model(&model, data)
            && has_key(vendor)
        {
            return format!("{vendor}:{model}");
        }
    }
    let pulled = ollama_models();
    if let Some(vision) = vision_model(&pulled) {
        return format!("ollama:{vision}");
    }
    DEMO_SPEC.to_string()
}

// ---------------------------------------------------------------------------
// Agent CLI account classification (accounts.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AccountState {
    SignedIn,
    ApiKeyOnly,
    SignedOut,
    Unknown,
    TimedOut,
    Missing,
}

impl AccountState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SignedIn => "signed-in",
            Self::ApiKeyOnly => "api-key-only",
            Self::SignedOut => "signed-out",
            Self::Unknown => "unknown",
            Self::TimedOut => "timed-out",
            Self::Missing => "missing",
        }
    }

    pub fn summary_words(&self) -> &'static str {
        match self {
            Self::SignedIn => "signed in",
            Self::ApiKeyOnly => "signed in with an API key",
            Self::SignedOut => "not signed in",
            Self::Unknown => "sign-in state unknown",
            Self::TimedOut => "no answer within 5 s",
            Self::Missing => "not found",
        }
    }
}

pub fn classify_codex_status(exit_code: i32, output: &str) -> AccountState {
    let lower = output.to_lowercase();
    if exit_code != 0 || lower.contains("not logged in") {
        return AccountState::SignedOut;
    }
    if lower.contains("chatgpt") {
        return AccountState::SignedIn;
    }
    if lower.contains("api key") {
        return AccountState::ApiKeyOnly;
    }
    AccountState::Unknown
}

pub fn classify_claude_status(exit_code: i32, output: &str) -> AccountState {
    if exit_code != 0 {
        return AccountState::SignedOut;
    }
    let Some(start) = output.find('{') else {
        return AccountState::Unknown;
    };
    let Some(end) = output.rfind('}') else {
        return AccountState::Unknown;
    };
    if end <= start {
        return AccountState::Unknown;
    }
    let Ok(val) = serde_json::from_str::<Value>(&output[start..=end]) else {
        return AccountState::Unknown;
    };
    match val.get("loggedIn").and_then(Value::as_bool) {
        Some(true) => AccountState::SignedIn,
        Some(false) => AccountState::SignedOut,
        None => AccountState::Unknown,
    }
}

pub fn classify_exit_status(exit_code: i32, _output: &str) -> AccountState {
    if exit_code == 0 {
        AccountState::SignedIn
    } else {
        AccountState::SignedOut
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AgentCliSpec {
    pub id: &'static str,
    pub binary: &'static str,
    pub args: &'static [&'static str],
    pub account: &'static str,
    pub route: &'static str,
}

pub const AGENT_CLIS: &[AgentCliSpec] = &[
    AgentCliSpec {
        id: "codex",
        binary: "codex",
        args: &["login", "status"],
        account: "ChatGPT",
        route: "provider chatgpt: (no API key)",
    },
    AgentCliSpec {
        id: "claude",
        binary: "claude",
        args: &["auth", "status"],
        account: "Claude",
        route: "an Anthropic API key (other apps may not use a Claude plan)",
    },
    AgentCliSpec {
        id: "antigravity",
        binary: "agy",
        args: &["login", "--status"],
        account: "Antigravity",
        route: "a Gemini API key (no Antigravity route yet)",
    },
];

/// Format plain summary lines for `freefall doctor`.
pub fn accounts_summary(found: &HashMap<String, AccountState>) -> Vec<String> {
    AGENT_CLIS
        .iter()
        .map(|cli| {
            let state = found.get(cli.id).copied().unwrap_or(AccountState::Missing);
            let mut line = format!("{} ({}): {}", cli.account, cli.binary, state.summary_words());
            if state == AccountState::SignedIn {
                line.push_str(&format!("; use {}", cli.route));
            }
            line
        })
        .collect()
}
