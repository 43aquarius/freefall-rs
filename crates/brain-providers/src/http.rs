//! Shared HTTP helpers, origin-pooled `reqwest::Client`, SSE parser, and credential redaction.
//!
//! Ported from `freefall/providers/_http.py` and `freefall/redact.py`.

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use futures_util::{Stream, StreamExt};
use regex::Regex;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;
use url::Url;

use crate::types::{ProviderError, StreamTiming};

pub const USER_AGENT: &str = "freefall/0.1";
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(60);
/// Local model servers (Ollama, LM Studio, vLLM) may take >60s to prefill large screenshots.
pub const LOCAL_READ_TIMEOUT: Duration = Duration::from_secs(300);

pub const REDACT_MARK: &str = "[redacted]";
const MAX_REDACT_SCAN: usize = 64 * 1024;
const MIN_SECRET_LEN: usize = 8;
const SECRET_SUFFIXES: &[&str] = &["_API_KEY", "_KEY", "_TOKEN", "_SECRET"];

/// Returns true if `host` refers to the local loopback interface.
///
/// Handles `localhost`, `localhost.`, `[::1]`, `127.0.0.0/8`, `::1`, and IPv4-mapped `::ffff:127.x.x.x`.
pub fn is_loopback(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return false;
    }
    let name = trimmed
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_lowercase();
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
            if v6.is_loopback() {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped() {
                return v4.is_loopback();
            }
            false
        }
    }
}

/// Returns `LOCAL_READ_TIMEOUT` (300s) for loopback URLs and `DEFAULT_READ_TIMEOUT` (60s) otherwise.
pub fn timeout_for(url: &str) -> Duration {
    match Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_string)) {
        Some(host) if is_loopback(&host) => LOCAL_READ_TIMEOUT,
        _ => DEFAULT_READ_TIMEOUT,
    }
}

/// Extract `scheme://host[:port]` without path or query string.
pub fn origin(url: &str) -> String {
    match Url::parse(url) {
        Ok(u) => {
            let host = u.host_str().unwrap_or("");
            match u.port() {
                Some(port) => format!("{}://{}:{}", u.scheme(), host, port),
                None => format!("{}://{}", u.scheme(), host),
            }
        }
        Err(_) => url.to_string(),
    }
}

/// Validate a provider base URL to prevent credential leakage or cleartext remote traffic.
pub fn check_base_url(vendor: &str, url: &str) -> Result<(), ProviderError> {
    let parsed = Url::parse(url)
        .map_err(|_| ProviderError::config(format!("base URL for '{vendor}' is not a valid URL")))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ProviderError::config(format!(
            "base URL for '{vendor}' must not contain credentials"
        )));
    }
    let scheme = parsed.scheme();
    let Some(host) = parsed.host_str() else {
        return Err(ProviderError::config(format!(
            "base URL for '{vendor}' must be an http:// or https:// URL"
        )));
    };
    if scheme != "http" && scheme != "https" {
        return Err(ProviderError::config(format!(
            "base URL for '{vendor}' must be an http:// or https:// URL"
        )));
    }
    let cleartext_ok = std::env::var("FREEFALL_ALLOW_CLEARTEXT_BASE_URL")
        .map(|v| v == "1")
        .unwrap_or(false);
    if scheme == "http" && !is_loopback(host) && !cleartext_ok {
        return Err(ProviderError::config(format!(
            "base URL for '{vendor}' uses cleartext http:// to '{host}', which would send keys and \
             screenshots unencrypted; use https://, an SSH tunnel to a local port, or set \
             FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1"
        )));
    }
    Ok(())
}

/// Origin-pooled HTTP clients so TLS sessions are reused per origin.
static CLIENT_POOL: OnceLock<Mutex<HashMap<String, reqwest::Client>>> = OnceLock::new();

fn build_client(base_url: &str) -> Result<reqwest::Client, ProviderError> {
    let host = Url::parse(base_url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_default();
    let loopback = is_loopback(&host);
    let mut builder = reqwest::Client::builder()
        .connect_timeout(DEFAULT_CONNECT_TIMEOUT)
        .timeout(if loopback {
            LOCAL_READ_TIMEOUT
        } else {
            DEFAULT_READ_TIMEOUT
        })
        .user_agent(USER_AGENT);
    if loopback {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| ProviderError::network(format!("failed to build HTTP client: {e}")))
}

/// Return a pooled `reqwest::Client` keyed by origin.
pub fn client_for(base_url: &str) -> Result<reqwest::Client, ProviderError> {
    let key = if base_url.is_empty() {
        String::new()
    } else {
        origin(base_url)
    };
    let pool = CLIENT_POOL.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.get(&key) {
        return Ok(existing.clone());
    }
    let client = build_client(base_url)?;
    guard.insert(key, client.clone());
    Ok(client)
}

/// Clear all pooled HTTP clients (primarily for tests).
pub fn clear_client_pool() {
    if let Some(pool) = CLIENT_POOL.get() {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }
}

/// Parse `Retry-After` in seconds (numeric delta form; HTTP dates are ignored).
pub fn parse_retry_after(value: Option<&str>) -> Option<f64> {
    let s = value?.trim().parse::<f64>().ok()?;
    if s >= 0.0 && s.is_finite() {
        Some(s)
    } else {
        None
    }
}

/// Hint appended to 404 responses naming the requested model spec.
pub fn model_not_found_hint(model_spec: &str) -> String {
    let vendor = model_spec.split(':').next().unwrap_or(model_spec);
    format!(
        " Freefall asked this server for the model \"{model_spec}\", from the `provider` setting. \
         Pick a model the server has: in the app, Settings > Models; in ~/.config/freefall/config.toml, \
         provider = \"{vendor}:<model name>\"."
    )
}

// ---------------------------------------------------------------------------
// Credential redaction (from freefall/redact.py)
// ---------------------------------------------------------------------------

fn configured_secrets() -> Vec<String> {
    let mut names: HashSet<String> = HashSet::new();
    for envs in crate::catalog::all_default_key_envs() {
        for name in envs {
            names.insert((*name).to_string());
        }
    }
    let mut values: HashSet<String> = HashSet::new();
    for (k, v) in std::env::vars() {
        let upper = k.to_uppercase();
        if names.contains(&k) || SECRET_SUFFIXES.iter().any(|s| upper.ends_with(s)) {
            if v.len() >= MIN_SECRET_LEN {
                values.insert(v);
            }
        }
    }
    let mut list: Vec<String> = values.into_iter().collect();
    list.sort_by(|a, b| b.len().cmp(&a.len()));
    list
}

fn scrub_url_credentials_in_text(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    static TOKEN_RE: OnceLock<Regex> = OnceLock::new();
    let re = TOKEN_RE.get_or_init(|| Regex::new(r"\S+").expect("valid regex"));
    re.replace_all(text, |caps: &regex::Captures<'_>| {
        let token = &caps[0];
        if let Some(start) = token.find("://")
            && let Some(at) = token.rfind('@')
            && at >= start + 3
        {
            return format!("{}://{}{}", &token[..start], REDACT_MARK, &token[at..]);
        }
        token.to_string()
    })
    .into_owned()
}

struct RedactPatterns {
    bearer_basic: Regex,
    auth_known_scheme: Regex,
    auth_unknown_scheme: fancy_regex::Regex,
    query_param: Regex,
    header_kv: fancy_regex::Regex,
    sig_kv: Regex,
    sk_token: Regex,
    slack_token: Regex,
    vercel_token: Regex,
    google_token: Regex,
    jwt_token: Regex,
}

fn redact_patterns() -> &'static RedactPatterns {
    static PATS: OnceLock<RedactPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let auth_schemes = r"(?:Token|ApiKey|API-Key|OAuth|Digest|Negotiate|Hawk|Mutual|HOBA|MAC|HMAC|AWS4-HMAC-SHA256|SCRAM-SHA-[0-9]+)";
        RedactPatterns {
            bearer_basic: Regex::new(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}").unwrap(),
            auth_known_scheme: Regex::new(&format!(
                r#"(?i)(authorization"?\s*[:=]\s*"?{auth_schemes}\s+)[^\s"',;&\}}]{{6,}}"#
            ))
            .unwrap(),
            auth_unknown_scheme: fancy_regex::Regex::new(&format!(
                r#"(?i)(authorization"?\s*[:=]\s*"?)(?!\s*(?:(?:Bearer|Basic)|{auth_schemes})\b)[^\r\n"']+"#
            ))
            .unwrap(),
            query_param: Regex::new(
                r#"(?i)([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret|sig|signature|x-amz-signature|x-amz-security-token|x-amz-credential|x-goog-signature|x-goog-credential)=)[^&\s"'<>]+"#,
            )
            .unwrap(),
            header_kv: fancy_regex::Regex::new(&format!(
                r#"(?i)((?:x-goog-api-key|x-api-key|api[_-]?key|access[_-]?token|authorization)"?\s*[:=]\s*"?)(?!Bearer\b|Basic\b|{auth_schemes}\b)[^\s"',;&\}}]{{6,}}"#
            ))
            .unwrap(),
            sig_kv: Regex::new(
                r#"(?i)(\b(?:signature|accountkey|sharedaccesskey|sharedaccesssignature)"?\s*=\s*"?)[^\s"',;&\}}]{6,}"#,
            )
            .unwrap(),
            sk_token: Regex::new(r"\bsk-[A-Za-z0-9_\-]{8,}").unwrap(),
            slack_token: Regex::new(r"\bxox[abposr]-[A-Za-z0-9\-]{8,}").unwrap(),
            vercel_token: Regex::new(r"\bvck_[A-Za-z0-9_\-]{16,}").unwrap(),
            google_token: Regex::new(r"\bAIza[0-9A-Za-z_\-]{30,}").unwrap(),
            jwt_token: Regex::new(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}").unwrap(),
        }
    })
}

/// Scrub configured env secrets, `extra` values, URL credentials, and common token shapes.
pub fn redact(text: &str, extra: &[&str]) -> String {
    if text.is_empty() {
        return String::new();
    }
    let scan_end = floor_char_boundary(text, MAX_REDACT_SCAN);
    let mut out = text[..scan_end].to_string();

    let mut secrets: Vec<String> = configured_secrets();
    for s in extra {
        if s.len() >= MIN_SECRET_LEN {
            secrets.push((*s).to_string());
        }
    }
    secrets.sort_by(|a, b| b.len().cmp(&a.len()));
    secrets.dedup();
    for secret in &secrets {
        if out.contains(secret.as_str()) {
            out = out.replace(secret.as_str(), REDACT_MARK);
        }
    }

    out = scrub_url_credentials_in_text(&out);

    let p = redact_patterns();
    out = p
        .bearer_basic
        .replace_all(&out, format!("$1 {REDACT_MARK}"))
        .into_owned();
    out = p
        .auth_known_scheme
        .replace_all(&out, format!("$1{REDACT_MARK}"))
        .into_owned();
    out = p
        .auth_unknown_scheme
        .replace_all(&out, format!("$1{REDACT_MARK}"))
        .into_owned();
    out = p
        .query_param
        .replace_all(&out, format!("$1{REDACT_MARK}"))
        .into_owned();
    out = p
        .header_kv
        .replace_all(&out, format!("$1{REDACT_MARK}"))
        .into_owned();
    out = p
        .sig_kv
        .replace_all(&out, format!("$1{REDACT_MARK}"))
        .into_owned();
    out = p.sk_token.replace_all(&out, REDACT_MARK).into_owned();
    out = p.slack_token.replace_all(&out, REDACT_MARK).into_owned();
    out = p.vercel_token.replace_all(&out, REDACT_MARK).into_owned();
    out = p.google_token.replace_all(&out, REDACT_MARK).into_owned();
    out = p.jwt_token.replace_all(&out, REDACT_MARK).into_owned();

    out
}

fn looks_random(piece: &str) -> bool {
    if piece.len() < 16 {
        return false;
    }
    let digits = piece.chars().filter(|c| c.is_ascii_digit()).count();
    let letters = piece.chars().filter(|c| c.is_ascii_alphabetic()).count();
    let distinct: HashSet<char> = piece.chars().collect();
    digits >= 2 && letters >= 2 && distinct.len() >= 10
}

fn looks_base64(run: &str) -> bool {
    let compact: Vec<char> = run.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if compact.len() < 20 {
        return false;
    }
    let compact_str: String = compact.iter().collect();
    if !looks_random(&compact_str) {
        return false;
    }
    let kinds: Vec<u8> = compact
        .iter()
        .map(|c| {
            if c.is_ascii_digit() {
                0
            } else if c.is_ascii_uppercase() {
                1
            } else {
                2
            }
        })
        .collect();
    let switches = kinds.windows(2).filter(|w| w[0] != w[1]).count();
    (switches as f64) >= 0.3 * (compact.len() as f64)
}

/// Scrub unknown high-entropy or masked key-like runs while preserving support IDs (`req_...`, `gen-...`).
pub fn scrub_long_tokens(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    static KEYISH_RE: OnceLock<Regex> = OnceLock::new();
    static SUPPORT_RE: OnceLock<Regex> = OnceLock::new();
    static ID_LABEL_RE: OnceLock<Regex> = OnceLock::new();

    let keyish = KEYISH_RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_\-*+/=]{12,}").unwrap());
    let support = SUPPORT_RE.get_or_init(|| Regex::new(r"(?i)^(?:req_|gen-)[A-Za-z0-9]").unwrap());
    let id_label = ID_LABEL_RE.get_or_init(|| {
        Regex::new(
            r#"(?i)\b(?:request[\s_-]?id|cf[\s_-]?ray|trace[\s_-]?id|trace|correlation[\s_-]?id)["']?\s*(?:[:=]|is)?\s*["'`(]?\s*$"#,
        )
        .unwrap()
    });

    let scan_end = floor_char_boundary(text, MAX_REDACT_SCAN);
    let slice = &text[..scan_end];
    let mut out = String::with_capacity(slice.len());
    let mut last = 0;

    for m in keyish.find_iter(slice) {
        out.push_str(&slice[last..m.start()]);
        let run = m.as_str();
        let before_start = floor_char_boundary(slice, m.start().saturating_sub(40));
        let before = &slice[before_start..m.start()];
        let is_support = support.is_match(run) || id_label.is_match(before);
        let should_scrub = if is_support {
            false
        } else if run.contains("****") && run.chars().any(|c| c.is_ascii_alphanumeric()) {
            true
        } else if run
            .split(|c: char| matches!(c, '-' | '_' | '*' | '+' | '/' | '='))
            .any(looks_random)
        {
            true
        } else if (run.contains('+') || run.contains('/') || run.contains('=')) && looks_base64(run) {
            true
        } else {
            false
        };
        if should_scrub {
            out.push_str(REDACT_MARK);
        } else {
            out.push_str(run);
        }
        last = m.end();
    }
    out.push_str(&slice[last..]);
    out
}

/// `redact`, then `scrub_long_tokens`: intended for provider error messages.
pub fn redact_provider_text(text: &str, extra: &[&str]) -> String {
    scrub_long_tokens(&redact(text, extra))
}

/// Extract the human-readable error message from a provider HTTP body, scrubbed and truncated to `limit`.
pub fn safe_error_text(body: &[u8], limit: usize) -> String {
    let raw = String::from_utf8_lossy(body);
    let mut text = raw.into_owned();
    if let Ok(data) = serde_json::from_str::<Value>(&text) {
        let mut err = match &data {
            Value::Object(map) => map.get("error").unwrap_or(&data),
            _ => &data,
        };
        if let Value::Array(arr) = err
            && let Some(first) = arr.first()
        {
            if let Value::Object(map) = first {
                err = map.get("error").unwrap_or(first);
            }
        }
        match err {
            Value::Object(map) => {
                let msg = map
                    .get("message")
                    .or_else(|| map.get("type"))
                    .or_else(|| map.get("status"))
                    .and_then(|v| match v {
                        Value::String(s) if !s.is_empty() => Some(s.clone()),
                        Value::Null => None,
                        other => Some(other.to_string()),
                    })
                    .unwrap_or_else(|| err.to_string());
                let code = map.get("code").or_else(|| map.get("status")).and_then(|v| match v {
                    Value::String(s) if !s.is_empty() => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                });
                text = match code {
                    Some(c) if !msg.contains(&c) => format!("{msg} ({c})"),
                    _ => msg,
                };
            }
            Value::String(s) => text = s.clone(),
            other => text = other.to_string(),
        }
    }
    let scrubbed = redact_provider_text(&text, &[]);
    truncate_chars(&scrubbed, limit)
}

fn truncate_chars(s: &str, limit: usize) -> String {
    if s.chars().count() <= limit {
        s.to_string()
    } else {
        s.chars().take(limit).collect()
    }
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

// ---------------------------------------------------------------------------
// Incremental SSE JSON parser
// ---------------------------------------------------------------------------

/// Incremental Server-Sent Events (`data:`) JSON parser.
///
/// Handles standard blank-line event boundaries, multi-line JSON objects,
/// `[DONE]` sentinels, and OpenAI-compatible servers that omit blank lines
/// between complete JSON objects.
#[derive(Debug, Default)]
pub struct SseParser {
    line_buf: String,
    pending: Vec<String>,
    saw_data: bool,
    done: bool,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn saw_data(&self) -> bool {
        self.saw_data
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feed raw bytes from an HTTP chunk and return all parsed JSON object events.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Value> {
        if self.done {
            return Vec::new();
        }
        let chunk = String::from_utf8_lossy(bytes);
        self.line_buf.push_str(&chunk);
        let mut events = Vec::new();
        while let Some(pos) = self.line_buf.find('\n') {
            let line = self.line_buf[..pos].trim_end_matches('\r').to_string();
            self.line_buf.drain(..=pos);
            events.extend(self.push_line(&line));
            if self.done {
                break;
            }
        }
        events
    }

    /// Feed one complete line (without trailing `\r` or `\n`).
    pub fn push_line(&mut self, line: &str) -> Vec<Value> {
        if self.done {
            return Vec::new();
        }
        if line.is_empty() {
            return self.flush_pending();
        }
        let Some(rest) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let data = rest.trim();
        if data.is_empty() {
            return Vec::new();
        }
        self.saw_data = true;
        if data == "[DONE]" {
            self.done = true;
            return self.flush_pending();
        }
        if !self.pending.is_empty() {
            self.pending.push(data.to_string());
            return Vec::new();
        }
        match serde_json::from_str::<Value>(data) {
            Ok(Value::Object(map)) => vec![Value::Object(map)],
            Ok(_) => Vec::new(),
            Err(err) => {
                // Only an incomplete first line (EOF error) can continue across newlines.
                if err.is_eof() {
                    self.pending.push(data.to_string());
                }
                Vec::new()
            }
        }
    }

    /// Flush any remaining buffered line/event when the HTTP stream finishes.
    pub fn finish(&mut self, host: &str, content_type: &str) -> Result<Vec<Value>, ProviderError> {
        let mut events = Vec::new();
        if !self.done && !self.line_buf.is_empty() {
            let tail = std::mem::take(&mut self.line_buf);
            let line = tail.trim_end_matches('\r');
            events.extend(self.push_line(line));
        }
        events.extend(self.flush_pending());
        if !self.saw_data {
            let kind = content_type.split(';').next().unwrap_or("").trim();
            let kind = if kind.is_empty() { "no content type" } else { kind };
            return Err(ProviderError::new(format!(
                "{host} sent no stream events (reply type {kind})"
            )));
        }
        Ok(events)
    }

    fn flush_pending(&mut self) -> Vec<Value> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let raw = self.pending.join("\n");
        self.pending.clear();
        match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Object(map)) => vec![Value::Object(map)],
            _ => Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Async HTTP JSON & SSE helpers
// ---------------------------------------------------------------------------

pub type SseEventStream = Pin<Box<dyn Stream<Item = Result<Value, ProviderError>> + Send>>;

fn build_headers(headers: &HashMap<String, String>) -> Result<HeaderMap, ProviderError> {
    let mut map = HeaderMap::new();
    for (k, v) in headers {
        let name = HeaderName::from_bytes(k.as_bytes())
            .map_err(|e| ProviderError::config(format!("invalid header name '{k}': {e}")))?;
        let val = HeaderValue::from_str(v)
            .map_err(|e| ProviderError::config(format!("invalid header value for '{k}': {e}")))?;
        map.insert(name, val);
    }
    Ok(map)
}

/// POST `payload` and stream parsed SSE `data:` JSON objects.
pub async fn sse_json_stream(
    url: &str,
    headers: &HashMap<String, String>,
    payload: &Value,
    timing: Option<Arc<Mutex<StreamTiming>>>,
    base_url: &str,
    model_spec: &str,
) -> Result<SseEventStream, ProviderError> {
    let pool_key = if base_url.is_empty() {
        origin(url)
    } else {
        base_url.to_string()
    };
    let client = client_for(&pool_key)?;
    let header_map = build_headers(headers)?;
    let resp = client
        .post(url)
        .headers(header_map)
        .json(payload)
        .send()
        .await
        .map_err(|e| ProviderError::network(format!("HTTP request failed: {e}")))?;

    if let Some(ref t) = timing
        && let Ok(mut guard) = t.lock()
    {
        guard.mark_headers();
    }

    let status = resp.status().as_u16();
    let host = Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_else(|| "server".to_string());

    if status >= 400 {
        let retry_after = parse_retry_after(
            resp.headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok()),
        );
        let body = resp
            .bytes()
            .await
            .map_err(|e| ProviderError::network(format!("failed to read error body: {e}")))?;
        let mut text = format!("HTTP {status} from {host}: {}", safe_error_text(&body, 400));
        if status == 404 && !model_spec.is_empty() {
            text.push_str(&model_not_found_hint(model_spec));
        }
        return Err(ProviderError::http(text, status, retry_after));
    }

    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Value, ProviderError>>(32);
    tokio::spawn(async move {
        let mut parser = SseParser::new();
        let mut bytes_stream = resp.bytes_stream();
        while let Some(chunk_res) = bytes_stream.next().await {
            match chunk_res {
                Ok(bytes) => {
                    for ev in parser.push_bytes(&bytes) {
                        if tx.send(Ok(ev)).await.is_err() {
                            return;
                        }
                    }
                    if parser.is_done() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx
                        .send(Err(ProviderError::network(format!("stream read error: {e}"))))
                        .await;
                    return;
                }
            }
        }
        match parser.finish(&host, &content_type) {
            Ok(tail) => {
                for ev in tail {
                    if tx.send(Ok(ev)).await.is_err() {
                        return;
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(Err(e)).await;
            }
        }
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    Ok(Box::pin(stream))
}

/// POST `payload` and return the decoded JSON response body.
pub async fn post_json(
    url: &str,
    headers: &HashMap<String, String>,
    payload: &Value,
    base_url: &str,
    timeout: Option<Duration>,
) -> Result<Value, ProviderError> {
    let pool_key = if base_url.is_empty() {
        origin(url)
    } else {
        base_url.to_string()
    };
    let client = client_for(&pool_key)?;
    let header_map = build_headers(headers)?;
    let req = client
        .post(url)
        .headers(header_map)
        .timeout(timeout.unwrap_or_else(|| timeout_for(url)))
        .json(payload);
    let resp = req
        .send()
        .await
        .map_err(|e| ProviderError::network(format!("HTTP request failed: {e}")))?;
    let status = resp.status().as_u16();
    let host = Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_else(|| "server".to_string());
    if status >= 400 {
        let retry_after = parse_retry_after(
            resp.headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok()),
        );
        let body = resp
            .bytes()
            .await
            .map_err(|e| ProviderError::network(format!("failed to read error body: {e}")))?;
        return Err(ProviderError::http(
            format!("HTTP {status} from {host}: {}", safe_error_text(&body, 400)),
            status,
            retry_after,
        ));
    }
    resp.json::<Value>()
        .await
        .map_err(|e| ProviderError::new(format!("{host} sent a reply that is not valid JSON: {e}")))
}
