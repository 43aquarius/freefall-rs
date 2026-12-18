//! Scrub credentials from text before it is shown or logged.
//!
//! Port of `freefall/redact.py`: replaces configured API key values, proxy
//! passwords, URL credentials, common token shapes, and unknown long random
//! key-like tokens with `[redacted]` while preserving support/request IDs and
//! readable error context.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use fancy_regex::Regex as FancyRegex;
use regex::Regex;
use url::Url;

/// Replacement marker inserted in place of scrubbed secrets.
pub const MARK: &str = "[redacted]";

/// Maximum prefix scanned by [`redact`] and [`scrub_long_tokens`] (64 KiB).
pub const MAX_SCAN: usize = 64 * 1024;

const MIN_SECRET_LEN: usize = 8;
const LONG_PIECE: usize = 16;
const BASE64_MIN: usize = 20;

const SECRET_SUFFIXES: [&str; 4] = ["_API_KEY", "_KEY", "_TOKEN", "_SECRET"];

const DEFAULT_SECRET_ENVS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "AI_GATEWAY_API_KEY",
    "OPENAI_COMPATIBLE_API_KEY",
    "OLLAMA_API_KEY",
    "DEEPGRAM_API_KEY",
    "TYPESAFE_API_KEY",
    "DASHSCOPE_API_KEY",
    "FREEFALL_DEXTER_KEY",
];

const AUTH_SCHEMES: &str = concat!(
    "(?:Token|ApiKey|API-Key|OAuth|Digest|Negotiate|Hawk|Mutual|HOBA",
    "|MAC|HMAC|AWS4-HMAC-SHA256|SCRAM-SHA-[0-9]+)"
);

fn extra_envs() -> &'static Mutex<HashSet<String>> {
    static ENVS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    ENVS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Treat env var `name` as holding a secret from now on.
pub fn remember_env(name: &str) {
    if !name.is_empty()
        && let Ok(mut guard) = extra_envs().lock()
    {
        guard.insert(name.to_string());
    }
}

fn secret_env_names() -> HashSet<String> {
    let mut names: HashSet<String> = DEFAULT_SECRET_ENVS.iter().map(|s| (*s).to_string()).collect();
    if let Ok(guard) = extra_envs().lock() {
        names.extend(guard.iter().cloned());
    }
    for (k, _) in std::env::vars() {
        let up = k.to_ascii_uppercase();
        if SECRET_SUFFIXES.iter().any(|suf| up.ends_with(suf)) {
            names.insert(k);
        }
    }
    names
}

/// Values of every key env var that is set, longest first.
pub fn configured_secrets() -> Vec<String> {
    let mut values: HashSet<String> = HashSet::new();
    for name in secret_env_names() {
        if let Ok(v) = std::env::var(&name)
            && v.len() >= MIN_SECRET_LEN
        {
            values.insert(v);
        }
    }
    let mut out: Vec<String> = values.into_iter().collect();
    out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    out
}

/// Percent-decode a string (lossy UTF-8), matching `urllib.parse.unquote`.
fn percent_decode(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Passwords in `*_PROXY` environment variables, raw and percent-decoded.
pub fn proxy_passwords() -> Vec<String> {
    let mut out = HashSet::new();
    for (k, v) in std::env::vars() {
        let up = k.to_ascii_uppercase();
        if !(up.ends_with("_PROXY") || up == "PROXY") || v.trim().is_empty() {
            continue;
        }
        let candidate = if v.contains("://") {
            v.clone()
        } else {
            format!("http://{v}")
        };
        if let Ok(parsed) = Url::parse(&candidate)
            && let Some(pw) = parsed.password()
            && !pw.is_empty()
        {
            out.insert(pw.to_string());
            out.insert(percent_decode(pw));
        }
    }
    let mut sorted: Vec<String> = out.into_iter().collect();
    sorted.sort();
    sorted
}

fn slice_max_scan(text: &str) -> &str {
    if text.len() <= MAX_SCAN {
        return text;
    }
    let mut end = MAX_SCAN;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn scrub_url_credentials_in_text(text: &str) -> String {
    static TOKEN_RE: OnceLock<Regex> = OnceLock::new();
    let re = TOKEN_RE.get_or_init(|| Regex::new(r"\S+").unwrap());
    re.replace_all(text, |caps: &regex::Captures<'_>| {
        let token = &caps[0];
        let Some(start) = token.find("://") else {
            return token.to_string();
        };
        let Some(at) = token.rfind('@') else {
            return token.to_string();
        };
        if at < start + 3 {
            return token.to_string();
        }
        format!("{}://{MARK}{}", &token[..start], &token[at..])
    })
    .into_owned()
}

enum CompiledPattern {
    Simple(Regex, String),
    Fancy(FancyRegex, String),
}

fn patterns() -> &'static [CompiledPattern] {
    static PATS: OnceLock<Vec<CompiledPattern>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            // Authorization: Bearer <token>, Basic <token>
            CompiledPattern::Simple(
                Regex::new(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}").unwrap(),
                format!("$1 {MARK}"),
            ),
            // Authorization: <known scheme> <token>
            CompiledPattern::Simple(
                Regex::new(&format!(
                    r#"(?i)(authorization"?\s*[:=]\s*"?{AUTH_SCHEMES}\s+)[^\s"',;&\}}]{{6,}}"#
                ))
                .unwrap(),
                format!("$1{MARK}"),
            ),
            // Authorization: unknown scheme (negative lookahead)
            CompiledPattern::Fancy(
                FancyRegex::new(&format!(
                    r#"(?i)(authorization"?\s*[:=]\s*"?)(?!\s*(?:(?:Bearer|Basic)|{AUTH_SCHEMES})\b)[^\r\n"']+"#
                ))
                .unwrap(),
                format!("$1{MARK}"),
            ),
            // Query parameters: ?key=... &api_key=... &sig=... etc.
            CompiledPattern::Simple(
                Regex::new(
                    r#"(?i)([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret|sig|signature|x-amz-signature|x-amz-security-token|x-amz-credential|x-goog-signature|x-goog-credential)=)[^&\s"'<>]+"#,
                )
                .unwrap(),
                format!("$1{MARK}"),
            ),
            // Header / JSON fields: api-key, x-api-key, access_token, authorization
            CompiledPattern::Fancy(
                FancyRegex::new(&format!(
                    r#"(?i)((?:x-goog-api-key|x-api-key|api[_-]?key|access[_-]?token|authorization)"?\s*[:=]\s*"?)(?!Bearer\b|Basic\b|{AUTH_SCHEMES}\b)[^\s"',;&\}}]{{6,}}"#
                ))
                .unwrap(),
                format!("$1{MARK}"),
            ),
            // AWS SigV4 Signature= and Azure AccountKey=/SharedAccessKey=/SharedAccessSignature=
            CompiledPattern::Simple(
                Regex::new(
                    r#"(?i)(\b(?:signature|accountkey|sharedaccesskey|sharedaccesssignature)"?\s*=\s*"?)[^\s"',;&\}]{6,}"#,
                )
                .unwrap(),
                format!("$1{MARK}"),
            ),
            // OpenAI, OpenRouter, Anthropic, DashScope: sk-...
            CompiledPattern::Simple(Regex::new(r"\bsk-[A-Za-z0-9_\-]{8,}").unwrap(), MARK.to_string()),
            // Slack tokens: xoxb-, xoxp-, xoxa-, xoxo-, xoxs-, xoxr-
            CompiledPattern::Simple(Regex::new(r"\bxox[abposr]-[A-Za-z0-9\-]{8,}").unwrap(), MARK.to_string()),
            // Vercel AI Gateway keys
            CompiledPattern::Simple(Regex::new(r"\bvck_[A-Za-z0-9_\-]{16,}").unwrap(), MARK.to_string()),
            // Google API keys
            CompiledPattern::Simple(Regex::new(r"\bAIza[0-9A-Za-z_\-]{30,}").unwrap(), MARK.to_string()),
            // JWTs: eyJ...
            CompiledPattern::Simple(
                Regex::new(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}").unwrap(),
                MARK.to_string(),
            ),
        ]
    })
}

/// Scrub configured key values, proxy passwords, `extra` values, URL credentials,
/// and common token shapes from `text`.
pub fn redact(text: &str, extra: &[&str]) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut out = slice_max_scan(text).to_string();

    let mut values_set: HashSet<String> = configured_secrets().into_iter().collect();
    for pw in proxy_passwords() {
        if pw.len() >= MIN_SECRET_LEN {
            values_set.insert(pw);
        }
    }
    for v in extra {
        if v.len() >= MIN_SECRET_LEN {
            values_set.insert((*v).to_string());
        }
    }
    let mut values: Vec<String> = values_set.into_iter().collect();
    values.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    for value in values {
        if out.contains(&value) {
            out = out.replace(&value, MARK);
        }
    }

    if out.contains("://") {
        out = scrub_url_credentials_in_text(&out);
    }

    for pat in patterns() {
        out = match pat {
            CompiledPattern::Simple(re, repl) => re.replace_all(&out, repl.as_str()).into_owned(),
            CompiledPattern::Fancy(re, repl) => re.replace_all(&out, repl.as_str()).into_owned(),
        };
    }
    out
}

fn looks_random(piece: &str) -> bool {
    if piece.chars().count() < LONG_PIECE {
        return false;
    }
    let mut digits = 0usize;
    let mut letters = 0usize;
    let mut distinct = HashSet::new();
    for c in piece.chars() {
        if c.is_ascii_digit() {
            digits += 1;
        } else if c.is_ascii_alphabetic() {
            letters += 1;
        }
        distinct.insert(c);
    }
    digits >= 2 && letters >= 2 && distinct.len() >= 10
}

fn looks_base64(run: &str) -> bool {
    let compact: String = run.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if compact.len() < BASE64_MIN || !looks_random(&compact) {
        return false;
    }
    let kinds: Vec<u8> = compact
        .bytes()
        .map(|b| {
            if b.is_ascii_digit() {
                0
            } else if b.is_ascii_uppercase() {
                1
            } else {
                2
            }
        })
        .collect();
    let switches = kinds.windows(2).filter(|w| w[0] != w[1]).count();
    (switches as f64) >= 0.3 * (compact.len() as f64)
}

fn is_support_id(full_text: &str, start: usize, run: &str) -> bool {
    static SUPPORT_ID: OnceLock<Regex> = OnceLock::new();
    static ID_LABEL: OnceLock<Regex> = OnceLock::new();
    let support_re = SUPPORT_ID.get_or_init(|| Regex::new(r"(?i)^(?:req_|gen-)[A-Za-z0-9]").unwrap());
    if support_re.is_match(run) {
        return true;
    }
    let label_re = ID_LABEL.get_or_init(|| {
        Regex::new(r#"(?i)\b(?:request[\s_-]?id|cf[\s_-]?ray|trace[\s_-]?id|trace|correlation[\s_-]?id)["']?\s*(?:[:=]|is)?\s*["'`(]?\s*$"#).unwrap()
    });
    let mut window_start = start.saturating_sub(40);
    while window_start < start && !full_text.is_char_boundary(window_start) {
        window_start += 1;
    }
    label_re.is_match(&full_text[window_start..start])
}

/// Scrub key-like tokens of unknown shape: long random runs, base64 secrets,
/// or masked keys containing `****`, while keeping support/request/trace IDs.
pub fn scrub_long_tokens(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    static KEYISH: OnceLock<Regex> = OnceLock::new();
    let re = KEYISH.get_or_init(|| Regex::new(r"[A-Za-z0-9_\-*+/=]{12,}").unwrap());
    let scanned = slice_max_scan(text);

    let mut out = String::with_capacity(scanned.len());
    let mut last = 0usize;
    for m in re.find_iter(scanned) {
        out.push_str(&scanned[last..m.start()]);
        let run = m.as_str();
        let scrub = if is_support_id(scanned, m.start(), run) {
            false
        } else if run.contains("****") && run.bytes().any(|b| b.is_ascii_alphanumeric()) {
            true
        } else if run.split(['-', '_', '*', '+', '/', '=']).any(looks_random) {
            true
        } else if run.contains(['+', '/', '=']) && looks_base64(run) {
            true
        } else {
            false
        };
        if scrub {
            out.push_str(MARK);
        } else {
            out.push_str(run);
        }
        last = m.end();
    }
    out.push_str(&scanned[last..]);
    out
}

/// [`redact`], then [`scrub_long_tokens`]: for a provider's error message.
pub fn redact_provider_text(text: &str, extra: &[&str]) -> String {
    scrub_long_tokens(&redact(text, extra))
}

fn url_end(url: &str) -> usize {
    let mut end = url.len();
    let host_start = url.find("://").map(|i| i + 3).unwrap_or(0);
    let host_end = url[host_start..]
        .find(['/', '?', '#'])
        .map(|i| host_start + i)
        .unwrap_or(end);
    if let Some(paren) = url[host_start..host_end].find(['(', ')']) {
        end = host_start + paren;
    }
    let mut open_at: Vec<usize> = Vec::new();
    for (i, ch) in url[..end].char_indices() {
        if ch == '(' {
            open_at.push(i);
        } else if ch == ')' {
            if open_at.pop().is_none() {
                end = i;
                break;
            }
        }
    }
    if let Some(&first_open) = open_at.first()
        && first_open < end
    {
        end = first_open;
    }
    while end > 0 {
        let ch = url[..end].chars().next_back().unwrap();
        if matches!(ch, '.' | ',' | ';' | ':' | '!' | '?') {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn url_origin_one(whole: &str) -> String {
    let end = url_end(whole);
    let (mut url_part, tail_part) = (&whole[..end], &whole[end..]);
    let tail = if tail_part.contains("://") {
        scrub_url_origins(tail_part)
    } else {
        tail_part.to_string()
    };
    let owned: String;
    if let Some(scheme_end) = url_part.find("://")
        && let Some(at) = url_part.rfind('@')
        && at > scheme_end
    {
        owned = format!("{}{}", &url_part[..scheme_end + 3], &url_part[at + 1..]);
        url_part = &owned;
    }
    let Ok(parts) = Url::parse(url_part) else {
        return format!("[url]{tail}");
    };
    let Some(host) = parts.host_str() else {
        return format!("[url]{tail}");
    };
    let has_rest = !parts.path().trim_matches('/').is_empty() || parts.query().is_some() || parts.fragment().is_some();
    let rest = if has_rest { "/…" } else { "" };
    match parts.port() {
        Some(port) => format!("{}://{host}:{port}{rest}{tail}", parts.scheme()),
        None => format!("{}://{host}{rest}{tail}", parts.scheme()),
    }
}

/// Cut every URL in `text` to `scheme://host[:port](/…)` with credentials, path,
/// and query removed.
pub fn scrub_url_origins(text: &str) -> String {
    static URL_RE: OnceLock<Regex> = OnceLock::new();
    let re = URL_RE.get_or_init(|| Regex::new(r#"\b[A-Za-z][A-Za-z0-9+.\-]*://[^\s'"<>]+"#).unwrap());
    re.replace_all(text, |caps: &regex::Captures<'_>| url_origin_one(&caps[0]))
        .into_owned()
}

/// Format an error into a single safe line for display and logging.
///
/// Secrets are scrubbed before truncation so a key is never left half-visible,
/// URLs are reduced to scheme + host, and whitespace/newlines are collapsed.
pub fn error_text(name: &str, detail: &str, host: Option<&str>, limit: usize) -> String {
    let detail_trimmed = detail.trim();
    let detail_str = if name == "JSONDecodeError" {
        format!("the reply was not valid JSON ({detail_trimmed})")
    } else {
        detail_trimmed.to_string()
    };
    let mut text = if name == "ProviderError" && !detail_str.is_empty() {
        detail_str.clone()
    } else if !detail_str.is_empty() {
        format!("{name}: {detail_str}")
    } else {
        name.to_string()
    };
    if let Some(h) = host
        && !h.is_empty()
        && !detail_str.contains(h)
    {
        text.push_str(&format!(" ({h})"));
    }
    let scrubbed = scrub_url_origins(&redact(&text, &[]));
    let collapsed: String = scrubbed.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(limit).collect()
}

/// Convenience wrapper for [`error_text`] from any `std::error::Error`.
pub fn error_text_from_err(err: &dyn std::error::Error, host: Option<&str>, limit: usize) -> String {
    error_text("Error", &err.to_string(), host, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_bearer_headers_query_keys_and_token_shapes() {
        let s = "Authorization: Bearer sk-proj-1234567890abcdef and ?key=secretvalue123&ok=1";
        let out = redact(s, &[]);
        assert!(!out.contains("sk-proj-1234567890abcdef"));
        assert!(!out.contains("secretvalue123"));
        assert!(out.contains("Bearer [redacted]"));
        assert!(out.contains("?key=[redacted]&ok=1"));

        let slack = redact("token xoxb-1234567890-abcdef", &[]);
        assert_eq!(slack, "token [redacted]");

        let jwt = redact("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sig12345", &[]);
        assert_eq!(jwt, "jwt [redacted]");

        let url = redact("proxy http://alice:p@ss/word@proxy.local:8080 failed", &[]);
        assert_eq!(url, "proxy http://[redacted]@proxy.local:8080 failed");
    }

    #[test]
    fn redacts_extra_secrets_longest_first() {
        let out = redact("leaked mysecretvalue12345", &["mysecret", "mysecretvalue12345"]);
        assert_eq!(out, "leaked [redacted]");
    }

    #[test]
    fn scrub_long_tokens_preserves_support_ids_and_scrubs_random_keys() {
        let kept = scrub_long_tokens("failed request_id: 8f1a2b3c4d5e6f70-CDG req_abc1234567890xyz gen-1234567890abcdef");
        assert!(kept.contains("8f1a2b3c4d5e6f70-CDG"));
        assert!(kept.contains("req_abc1234567890xyz"));
        assert!(kept.contains("gen-1234567890abcdef"));

        let masked = scrub_long_tokens("bad key gsk_ab12****************wxyz");
        assert_eq!(masked, "bad key [redacted]");

        let random = scrub_long_tokens("bad token aB3dE6gH9jK2mN5pQ8rS");
        assert_eq!(random, "bad token [redacted]");
    }

    #[test]
    fn error_text_cuts_urls_and_collapses_lines() {
        let msg = error_text(
            "HTTPStatusError",
            "401 at https://api.example.com:8443/v1/chat?key=secret123456\n(retry 2)",
            None,
            300,
        );
        assert_eq!(msg, "HTTPStatusError: 401 at https://api.example.com:8443/… (retry 2)");
    }
}
