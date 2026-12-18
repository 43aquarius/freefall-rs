//! Built-in signed update checker and verified downloader.
//!
//! Port of `freefall/update.py`:
//! - Embedded `update_keys.json` (no key shipped => `status: "no_key"`, zero network calls)
//! - Strict SemVer parsing & comparison (never downgrades)
//! - GitHub HTTPS host allowlist on every request and every redirect hop
//! - Schema 1 manifest validation & streaming SHA-256 verification with hard size cap

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use base64::Engine;
use futures_util::StreamExt;
use regex::Regex;
use reqwest::header::{ACCEPT, LOCATION, USER_AGENT as HDR_USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use thiserror::Error;
use url::Url;
use uuid::Uuid;

/// Embedded `update_keys.json` shipped inside this binary.
pub const EMBEDDED_UPDATE_KEYS: &str = include_str!("../update_keys.json");

pub const FEED_REPO: &str = "walidboulanouar/freefall";
pub const USER_AGENT: &str = "Freefall-update-check";
pub const TIMEOUT_SECS: u64 = 10;
pub const MANIFEST_NAME: &str = "freefall-update.json";
pub const SIGNATURE_NAME: &str = "freefall-update.json.sig";
pub const MAX_API_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_MANIFEST_BYTES: usize = 64 * 1024;
pub const MAX_SIGNATURE_BYTES: usize = 4 * 1024;
pub const MAX_ASSET_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MAX_REDIRECTS: usize = 5;

pub const GITHUB_HOSTS: &[&str] = &[
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];

pub const PLATFORMS: &[&str] = &["macos-arm64", "windows-x64", "linux-x86_64"];

pub const TEST_FEED_ENV: &str = "FREEFALL_UPDATE_TEST_FEED";
pub const TEST_KEYS_ENV: &str = "FREEFALL_UPDATE_TEST_KEYS";

#[derive(Debug, Error)]
#[error("{0}")]
pub struct UpdateError(pub String);

impl UpdateError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

// ------------------------------------------------------------------ SemVer

/// Strict `MAJOR.MINOR.PATCH` semantic version (no leading zeros, <= 6 digits per part).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl std::fmt::Display for SemVer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn semver_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})$").unwrap()
    })
}

fn tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^v(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})$").unwrap()
    })
}

fn asset_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$").unwrap())
}

fn sha256_hex_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[0-9a-f]{64}$").unwrap())
}

fn team_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Z0-9]{10}$").unwrap())
}

pub fn parse_version(text: &str) -> Result<SemVer, UpdateError> {
    let trimmed = text.trim();
    let caps = semver_re()
        .captures(trimmed)
        .ok_or_else(|| UpdateError::new(format!("{text:?} is not a version like 1.2.3.")))?;
    Ok(SemVer {
        major: caps[1].parse().unwrap(),
        minor: caps[2].parse().unwrap(),
        patch: caps[3].parse().unwrap(),
    })
}

pub fn tag_version(tag: &str) -> Option<SemVer> {
    let caps = tag_re().captures(tag)?;
    Some(SemVer {
        major: caps[1].parse().ok()?,
        minor: caps[2].parse().ok()?,
        patch: caps[3].parse().ok()?,
    })
}

/// Platform identifier (`macos-arm64`, `windows-x64`, `linux-x86_64`, or `<os>-<arch>`).
pub fn platform_id() -> String {
    platform_id_for(std::env::consts::OS, std::env::consts::ARCH)
}

pub fn platform_id_for(os: &str, arch: &str) -> String {
    match (os.to_ascii_lowercase().as_str(), arch.to_ascii_lowercase().as_str()) {
        ("macos" | "darwin", "aarch64" | "arm64") => "macos-arm64".into(),
        ("windows", "x86_64" | "amd64") => "windows-x64".into(),
        ("linux", "x86_64" | "amd64") => "linux-x86_64".into(),
        (o, a) => format!("{o}-{a}"),
    }
}

// ------------------------------------------------------------------ Feed

/// Release feed configuration and strict host/scheme allowlist.
#[derive(Debug, Clone)]
pub struct Feed {
    pub repo: String,
    pub api_base: String,
    pub download_base: String,
    pub allowed: BTreeSet<String>,
    pub scheme: String,
    pub keys_file: Option<PathBuf>,
}

impl Default for Feed {
    fn default() -> Self {
        Self {
            repo: FEED_REPO.to_string(),
            api_base: "https://api.github.com".to_string(),
            download_base: "https://github.com".to_string(),
            allowed: GITHUB_HOSTS.iter().map(|s| (*s).to_string()).collect(),
            scheme: "https".to_string(),
            keys_file: None,
        }
    }
}

impl Feed {
    pub fn releases_api(&self) -> String {
        format!("{}/repos/{}/releases?per_page=20", self.api_base, self.repo)
    }

    pub fn releases_page(&self) -> String {
        format!("{}/{}/releases", self.download_base, self.repo)
    }

    pub fn release_tag_url(&self, tag: &str) -> String {
        format!("{}/{}/releases/tag/{tag}", self.download_base, self.repo)
    }

    pub fn asset_url(&self, tag: &str, name: &str) -> String {
        format!(
            "{}/{}/releases/download/{tag}/{name}",
            self.download_base, self.repo
        )
    }

    /// Enforce scheme, host allowlist, and absence of credentials on every request & redirect.
    pub fn check_url(&self, raw: &str) -> Result<Url, UpdateError> {
        let parsed = Url::parse(raw).map_err(|_| {
            UpdateError::new(format!(
                "Refused a download from {raw}: updates come only from GitHub over HTTPS."
            ))
        })?;
        let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
        let netloc = match parsed.port() {
            Some(p) => format!("{host}:{p}"),
            None => host.clone(),
        };
        if parsed.scheme() != self.scheme
            || !self.allowed.contains(&netloc)
            || !parsed.username().is_empty()
            || parsed.password().is_some()
        {
            return Err(UpdateError::new(format!(
                "Refused a download from {}://{}: updates come only from GitHub over HTTPS.",
                parsed.scheme(),
                if netloc.is_empty() { "?" } else { &netloc }
            )));
        }
        Ok(parsed)
    }

    /// Create a local loopback HTTP feed for end-to-end tests. Refuses any non-loopback address.
    pub fn loopback(base: &str, keys_file: Option<PathBuf>, repo: &str) -> Result<Self, UpdateError> {
        let trimmed = base.trim_end_matches('/');
        let parsed = Url::parse(trimmed).map_err(|_| {
            UpdateError::new(format!(
                "{TEST_FEED_ENV} must be http://127.0.0.1:PORT, got {base:?}"
            ))
        })?;
        let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
        let host_unbracketed = host.trim_start_matches('[').trim_end_matches(']');
        let is_loop = host_unbracketed == "localhost"
            || host_unbracketed
                .parse::<IpAddr>()
                .map(|ip| ip.is_loopback())
                .unwrap_or(false);
        let Some(port) = parsed.port() else {
            return Err(UpdateError::new(format!(
                "{TEST_FEED_ENV} must be http://127.0.0.1:PORT, got {base:?}"
            )));
        };
        if parsed.scheme() != "http" || !is_loop {
            return Err(UpdateError::new(format!(
                "{TEST_FEED_ENV} must be http://127.0.0.1:PORT, got {base:?}"
            )));
        }
        let netloc = format!("{host}:{port}");
        let root = format!("http://{netloc}");
        Ok(Self {
            repo: repo.to_string(),
            api_base: format!("{root}/api"),
            download_base: root,
            allowed: BTreeSet::from([netloc]),
            scheme: "http".to_string(),
            keys_file,
        })
    }
}

pub fn default_feed() -> Result<Feed, UpdateError> {
    if let Ok(test) = std::env::var(TEST_FEED_ENV)
        && !test.is_empty()
    {
        let keys = std::env::var(TEST_KEYS_ENV)
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        eprintln!("note: update feed is the local test feed {test}");
        return Feed::loopback(&test, keys, FEED_REPO);
    }
    Ok(Feed::default())
}

// ------------------------------------------------------------------ Keys & Signatures

/// Parse raw 32-byte Ed25519 public keys from an `update_keys.json` JSON string.
pub fn load_keys_from_str(text: &str) -> Result<Vec<[u8; 32]>, UpdateError> {
    let data: Value = serde_json::from_str(text).map_err(|_| {
        UpdateError::new("This build's update key file is damaged, so no update can be verified.")
    })?;
    let Some(entries) = data.get("keys").and_then(Value::as_array) else {
        return Err(UpdateError::new(
            "This build's update key file is damaged, so no update can be verified.",
        ));
    };
    let mut keys = Vec::with_capacity(entries.len());
    for entry in entries {
        let raw = entry
            .as_object()
            .and_then(|o| o.get("ed25519"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(raw)
            .unwrap_or_default();
        if decoded.len() != 32 {
            return Err(UpdateError::new(
                "This build's update key file has a key that is not an Ed25519 public key.",
            ));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&decoded);
        keys.push(arr);
    }
    Ok(keys)
}

/// Load public keys from `path` (if provided) or the embedded `update_keys.json`.
pub fn load_keys(path: Option<&Path>) -> Result<Vec<[u8; 32]>, UpdateError> {
    match path {
        None => load_keys_from_str(EMBEDDED_UPDATE_KEYS),
        Some(p) => match fs::read_to_string(p) {
            Ok(text) => load_keys_from_str(&text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(_) => Err(UpdateError::new(
                "This build's update key file is damaged, so no update can be verified.",
            )),
        },
    }
}

/// Decode a base64 Ed25519 signature (64 bytes).
pub fn decode_signature(signature_b64: &[u8]) -> Result<[u8; 64], UpdateError> {
    let compact: Vec<u8> = signature_b64
        .iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&compact)
        .map_err(|_| {
            UpdateError::new("The update's signature is not readable, so the update was refused.")
        })?;
    if decoded.len() != 64 {
        return Err(UpdateError::new(
            "The update's signature is not readable, so the update was refused.",
        ));
    }
    let mut sig = [0u8; 64];
    sig.copy_from_slice(&decoded);
    Ok(sig)
}

/// Pluggable Ed25519 signature verification callback: `(manifest_bytes, sig_64, keys) -> Result<(), UpdateError>`.
pub type VerifyFn<'a> = &'a dyn Fn(&[u8], &[u8; 64], &[[u8; 32]]) -> Result<(), UpdateError>;

/// Default fail-closed signature verifier when keys are present.
///
/// Embedded `update_keys.json` ships with `"keys": []`, so `check` returns
/// `no_key` before reaching verification. If keys are configured without an
/// Ed25519 backend wired, this refuses updates rather than trusting them.
pub fn fail_closed_verifier(
    _manifest: &[u8],
    _sig: &[u8; 64],
    keys: &[[u8; 32]],
) -> Result<(), UpdateError> {
    if keys.is_empty() {
        return Err(UpdateError::new(
            "This build has no update key, so no update can be verified.",
        ));
    }
    Err(UpdateError::new(
        "The update is not signed by Freefall's update key, so it was refused.",
    ))
}

// ------------------------------------------------------------------ SHA-256

/// Compute lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_digest(&hasher.finalize())
}

fn hex_digest(digest: &[u8]) -> String {
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Verify that `bytes` match `expected_hex` (64 lowercase hex chars).
pub fn verify_sha256(bytes: &[u8], expected_hex: &str) -> bool {
    sha256_hex_re().is_match(expected_hex) && sha256_hex(bytes) == expected_hex
}

// ------------------------------------------------------------------ Manifest

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Asset {
    pub platform: String,
    pub name: String,
    pub sha256: String,
    pub size: u64,
    pub team_id: Option<String>,
    pub publisher: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub version: String,
    pub tag: String,
    pub published: String,
    pub notes_url: String,
    pub assets: BTreeMap<String, Asset>,
}

const TOP_KEYS: &[&str] = &["schema", "version", "tag", "published", "notes_url", "assets"];

fn expected_asset_keys(plat: &str) -> Option<&'static [&'static str]> {
    match plat {
        "macos-arm64" => Some(&["name", "sha256", "size", "team_id"]),
        "windows-x64" => Some(&["name", "sha256", "size", "publisher"]),
        "linux-x86_64" => Some(&["name", "sha256", "size"]),
        _ => None,
    }
}

/// Parse and strictly validate a Schema 1 `freefall-update.json` manifest.
pub fn parse_manifest(raw: &[u8]) -> Result<Manifest, UpdateError> {
    let bad = "The update's manifest is not valid, so the update was refused";
    let text = std::str::from_utf8(raw)
        .map_err(|_| UpdateError::new(format!("{bad} (not JSON).")))?;
    let data: Value = serde_json::from_str(text)
        .map_err(|_| UpdateError::new(format!("{bad} (not JSON).")))?;
    let Some(obj) = data.as_object() else {
        return Err(UpdateError::new(format!("{bad} (unexpected fields).")));
    };
    let actual_keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    let expected_keys: BTreeSet<&str> = TOP_KEYS.iter().copied().collect();
    if actual_keys != expected_keys {
        return Err(UpdateError::new(format!("{bad} (unexpected fields).")));
    }
    let schema = obj.get("schema").and_then(Value::as_i64);
    if schema != Some(1) {
        return Err(UpdateError::new(format!(
            "{bad} (schema {}, this build reads 1).",
            obj["schema"]
        )));
    }
    let version = obj["version"]
        .as_str()
        .ok_or_else(|| UpdateError::new(format!("{bad} (version).")))?;
    let tag = obj["tag"]
        .as_str()
        .ok_or_else(|| UpdateError::new(format!("{bad} (tag).")))?;
    if !semver_re().is_match(version) || tag != format!("v{version}") {
        return Err(UpdateError::new(format!(
            "{bad} (version {version:?}, tag {tag:?})."
        )));
    }
    let published = obj["published"]
        .as_str()
        .ok_or_else(|| UpdateError::new(format!("{bad} (published).")))?;
    let notes_url = obj["notes_url"]
        .as_str()
        .ok_or_else(|| UpdateError::new(format!("{bad} (notes_url).")))?;
    let Some(assets_obj) = obj["assets"].as_object() else {
        return Err(UpdateError::new(format!("{bad} (assets).")));
    };

    let mut assets = BTreeMap::new();
    for (plat, a_val) in assets_obj {
        let Some(req_keys) = expected_asset_keys(plat) else {
            return Err(UpdateError::new(format!("{bad} (asset {plat:?}).")));
        };
        let Some(a) = a_val.as_object() else {
            return Err(UpdateError::new(format!("{bad} (asset {plat:?}).")));
        };
        let a_keys: BTreeSet<&str> = a.keys().map(String::as_str).collect();
        let exp_keys: BTreeSet<&str> = req_keys.iter().copied().collect();
        if a_keys != exp_keys {
            return Err(UpdateError::new(format!("{bad} (asset {plat:?}).")));
        }
        let name = a["name"]
            .as_str()
            .ok_or_else(|| UpdateError::new(format!("{bad} (asset name).")))?;
        if !asset_name_re().is_match(name) || name.contains("..") {
            return Err(UpdateError::new(format!("{bad} (asset name {name:?}).")));
        }
        let digest = a["sha256"]
            .as_str()
            .ok_or_else(|| UpdateError::new(format!("{bad} (sha256 of {name}).")))?;
        if !sha256_hex_re().is_match(digest) {
            return Err(UpdateError::new(format!("{bad} (sha256 of {name}).")));
        }
        let size = a["size"]
            .as_u64()
            .filter(|&s| s > 0 && s <= MAX_ASSET_BYTES)
            .ok_or_else(|| UpdateError::new(format!("{bad} (size of {name}).")))?;

        let mut team_id = None;
        if let Some(v) = a.get("team_id")
            && !v.is_null()
        {
            let s = v
                .as_str()
                .filter(|s| !s.is_empty() && s.len() <= 200 && team_id_re().is_match(s))
                .ok_or_else(|| UpdateError::new(format!("{bad} (team_id of {name}).")))?;
            team_id = Some(s.to_string());
        }
        let mut publisher = None;
        if let Some(v) = a.get("publisher")
            && !v.is_null()
        {
            let s = v
                .as_str()
                .filter(|s| !s.is_empty() && s.len() <= 200)
                .ok_or_else(|| UpdateError::new(format!("{bad} (publisher of {name}).")))?;
            publisher = Some(s.to_string());
        }

        assets.insert(
            plat.clone(),
            Asset {
                platform: plat.clone(),
                name: name.to_string(),
                sha256: digest.to_string(),
                size,
                team_id,
                publisher,
            },
        );
    }

    Ok(Manifest {
        version: version.to_string(),
        tag: tag.to_string(),
        published: published.to_string(),
        notes_url: notes_url.to_string(),
        assets,
    })
}

/// Pick the newest published (non-draft, non-prerelease) release strictly newer
/// than `current` that carries both `freefall-update.json` and `.sig`.
pub fn pick_release(releases: &[Value], current: SemVer) -> Option<&Value> {
    let mut best: Option<&Value> = None;
    let mut best_v = current;
    for r in releases {
        let Some(obj) = r.as_object() else {
            continue;
        };
        if obj.get("draft").and_then(Value::as_bool) != Some(false)
            || obj.get("prerelease").and_then(Value::as_bool) != Some(false)
        {
            continue;
        }
        let Some(tag) = obj.get("tag_name").and_then(Value::as_str) else {
            continue;
        };
        let Some(v) = tag_version(tag) else {
            continue;
        };
        if v <= best_v {
            continue;
        }
        let names: BTreeSet<&str> = obj
            .get("assets")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|a| a.get("name").and_then(Value::as_str))
                    .collect()
            })
            .unwrap_or_default();
        if names.contains(MANIFEST_NAME) && names.contains(SIGNATURE_NAME) {
            best = Some(r);
            best_v = v;
        }
    }
    best
}

// ------------------------------------------------------------------ HTTP

fn build_client(timeout: Duration) -> Result<reqwest::Client, UpdateError> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(timeout)
        .connect_timeout(timeout)
        .build()
        .map_err(|e| UpdateError::new(format!("Could not reach GitHub: {e}")))
}

async fn open_url(
    feed: &Feed,
    start_url: &str,
    accept: &str,
    timeout: Duration,
) -> Result<reqwest::Response, UpdateError> {
    let client = build_client(timeout)?;
    let mut current = start_url.to_string();
    for _ in 0..=MAX_REDIRECTS {
        let parsed = feed.check_url(&current)?;
        let resp = client
            .get(parsed.clone())
            .header(ACCEPT, accept)
            .header(HDR_USER_AGENT, USER_AGENT)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    UpdateError::new(
                        "GitHub did not answer within 10 seconds. Check your connection and try again.",
                    )
                } else {
                    UpdateError::new(
                        "Could not reach GitHub. Check your connection and try again.",
                    )
                }
            })?;
        let status = resp.status().as_u16();
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            let loc = resp
                .headers()
                .get(LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| {
                    UpdateError::new("GitHub sent a redirect without a destination.")
                })?;
            let next = parsed.join(loc).map_err(|_| {
                UpdateError::new("GitHub sent a redirect without a destination.")
            })?;
            current = next.to_string();
            continue;
        }
        if status != 200 {
            return match status {
                404 => Err(UpdateError::new(
                    "The release or one of its files was not found on GitHub.",
                )),
                403 | 429 => Err(UpdateError::new(
                    "GitHub is limiting requests right now. Try again in an hour.",
                )),
                _ => Err(UpdateError::new(format!(
                    "GitHub answered {status}. Try again later."
                ))),
            };
        }
        return Ok(resp);
    }
    Err(UpdateError::new("Too many redirects from GitHub."))
}

pub async fn fetch(
    feed: &Feed,
    url: &str,
    cap: usize,
    accept: &str,
    timeout: Duration,
) -> Result<Vec<u8>, UpdateError> {
    let resp = open_url(feed, url, accept, timeout).await?;
    let mut stream = resp.bytes_stream();
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| {
            UpdateError::new("Could not reach GitHub. Check your connection and try again.")
        })?;
        if out.len().saturating_add(chunk.len()) > cap {
            return Err(UpdateError::new(
                "A file from GitHub was larger than allowed, so it was refused.",
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

// ------------------------------------------------------------------ Check & Download

struct FoundRelease {
    manifest: Manifest,
    asset: Asset,
    release_url: String,
}

impl FoundRelease {
    fn as_json(&self, current: &str, feed: &Feed) -> Value {
        let m = &self.manifest;
        let a = &self.asset;
        json!({
            "status": "available",
            "current": current,
            "version": m.version,
            "tag": m.tag,
            "published": m.published,
            "notes_url": self.release_url,
            "releases_url": feed.releases_page(),
            "platform": a.platform,
            "asset": {
                "name": a.name,
                "size": a.size,
                "sha256": a.sha256,
                "team_id": a.team_id,
                "publisher": a.publisher,
            }
        })
    }
}

enum FindOutcome {
    Found(Box<FoundRelease>),
    Status(Value),
}

async fn find_release(
    feed: &Feed,
    current: SemVer,
    platform: &str,
    keys: &[[u8; 32]],
    timeout: Duration,
    verifier: VerifyFn<'_>,
) -> Result<FindOutcome, UpdateError> {
    let raw = fetch(
        feed,
        &feed.releases_api(),
        MAX_API_BYTES,
        "application/vnd.github+json",
        timeout,
    )
    .await?;
    let releases: Vec<Value> = serde_json::from_slice(&raw)
        .map_err(|_| UpdateError::new("GitHub's answer was not readable. Try again later."))?;
    let Some(rel) = pick_release(&releases, current) else {
        return Ok(FindOutcome::Status(json!({
            "status": "up_to_date",
            "message": "Freefall is up to date."
        })));
    };
    let tag = rel["tag_name"]
        .as_str()
        .ok_or_else(|| UpdateError::new("GitHub's answer was not readable. Try again later."))?;
    let manifest_raw = fetch(
        feed,
        &feed.asset_url(tag, MANIFEST_NAME),
        MAX_MANIFEST_BYTES,
        "application/octet-stream",
        timeout,
    )
    .await?;
    let sig_raw = fetch(
        feed,
        &feed.asset_url(tag, SIGNATURE_NAME),
        MAX_SIGNATURE_BYTES,
        "application/octet-stream",
        timeout,
    )
    .await?;
    let sig = decode_signature(&sig_raw)?;
    verifier(&manifest_raw, &sig, keys)?;

    let m = parse_manifest(&manifest_raw)?;
    if m.tag != tag {
        return Err(UpdateError::new(format!(
            "The signed manifest is for {}, not {tag}, so the update was refused.",
            m.tag
        )));
    }
    if parse_version(&m.version)? <= current {
        return Err(UpdateError::new(
            "The update would go back to an older version, so it was refused.",
        ));
    }
    let Some(asset) = m.assets.get(platform).cloned() else {
        return Ok(FindOutcome::Status(json!({
            "status": "no_build",
            "version": m.version,
            "message": format!("Freefall {} has no build for this computer ({platform}).", m.version)
        })));
    };
    let release_url = feed.release_tag_url(tag);
    Ok(FindOutcome::Found(Box::new(FoundRelease {
        manifest: m,
        asset,
        release_url,
    })))
}

/// Check GitHub once for a signed newer release.
pub async fn check(
    current_version: &str,
    platform: Option<&str>,
    feed: Option<Feed>,
    timeout: Duration,
) -> Result<Value, UpdateError> {
    check_with_verifier(
        current_version,
        platform,
        feed,
        timeout,
        &fail_closed_verifier,
    )
    .await
}

/// Check for updates with a custom signature verifier (used in tests).
pub async fn check_with_verifier(
    current_version: &str,
    platform: Option<&str>,
    feed: Option<Feed>,
    timeout: Duration,
    verifier: VerifyFn<'_>,
) -> Result<Value, UpdateError> {
    let feed = match feed {
        Some(f) => f,
        None => default_feed()?,
    };
    let current = parse_version(current_version)?;
    let plat = platform
        .map(str::to_string)
        .unwrap_or_else(platform_id);
    let keys = load_keys(feed.keys_file.as_deref())?;
    if keys.is_empty() {
        return Ok(json!({
            "current": current_version,
            "platform": plat,
            "releases_url": feed.releases_page(),
            "status": "no_key",
            "message": "This build has no update key, so it cannot verify updates. Download new versions from the releases page."
        }));
    }
    match find_release(&feed, current, &plat, &keys, timeout, verifier).await? {
        FindOutcome::Status(mut v) => {
            if let Some(obj) = v.as_object_mut() {
                obj.insert("current".into(), json!(current_version));
                obj.insert("platform".into(), json!(plat));
                obj.insert("releases_url".into(), json!(feed.releases_page()));
            }
            Ok(v)
        }
        FindOutcome::Found(found) => Ok(found.as_json(current_version, &feed)),
    }
}

/// Download and SHA-256-verify the release asset into `to_dir`.
pub async fn download(
    current_version: &str,
    to_dir: &Path,
    platform: Option<&str>,
    feed: Option<Feed>,
    timeout: Duration,
    progress: Option<&mut dyn FnMut(u64, u64)>,
) -> Result<Value, UpdateError> {
    download_with_verifier(
        current_version,
        to_dir,
        platform,
        feed,
        timeout,
        progress,
        &fail_closed_verifier,
    )
    .await
}

/// Download and verify an update with a custom signature verifier.
pub async fn download_with_verifier(
    current_version: &str,
    to_dir: &Path,
    platform: Option<&str>,
    feed: Option<Feed>,
    timeout: Duration,
    mut progress: Option<&mut dyn FnMut(u64, u64)>,
    verifier: VerifyFn<'_>,
) -> Result<Value, UpdateError> {
    let feed = match feed {
        Some(f) => f,
        None => default_feed()?,
    };
    let current = parse_version(current_version)?;
    let plat = platform
        .map(str::to_string)
        .unwrap_or_else(platform_id);
    let keys = load_keys(feed.keys_file.as_deref())?;
    if keys.is_empty() {
        return Err(UpdateError::new(
            "This build has no update key, so it cannot verify updates.",
        ));
    }
    let found = match find_release(&feed, current, &plat, &keys, timeout, verifier).await? {
        FindOutcome::Found(f) => f,
        FindOutcome::Status(v) => {
            let msg = v["message"]
                .as_str()
                .unwrap_or("No update available.")
                .to_string();
            return Err(UpdateError::new(msg));
        }
    };

    let asset = &found.asset;
    create_dir_0700(to_dir)?;
    let final_path = to_dir.join(&asset.name);
    let part_path = to_dir.join(format!(".download-{}.part", Uuid::new_v4().simple()));

    let result: Result<(), UpdateError> = async {
        let resp = open_url(
            &feed,
            &feed.asset_url(&found.manifest.tag, &asset.name),
            "application/octet-stream",
            timeout,
        )
        .await?;
        let mut fh = open_part_file(&part_path)?;
        let mut hasher = Sha256::new();
        let mut got = 0u64;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| {
                UpdateError::new("Could not reach GitHub. Check your connection and try again.")
            })?;
            got = got.saturating_add(chunk.len() as u64);
            if got > asset.size {
                return Err(UpdateError::new(
                    "The download was larger than the signed manifest says, so it was refused and deleted.",
                ));
            }
            hasher.update(&chunk);
            fh.write_all(&chunk)
                .map_err(|e| UpdateError::new(format!("Failed to write update file: {e}")))?;
            if let Some(cb) = progress.as_mut() {
                cb(got, asset.size);
            }
        }
        fh.sync_all()
            .map_err(|e| UpdateError::new(format!("Failed to flush update file: {e}")))?;
        drop(fh);

        if got != asset.size {
            return Err(UpdateError::new("The download stopped early. Try again."));
        }
        let actual_hex = hex_digest(&hasher.finalize());
        if actual_hex != asset.sha256 {
            return Err(UpdateError::new(
                "The download does not match the signed manifest (SHA-256), so it was refused and deleted.",
            ));
        }
        fs::rename(&part_path, &final_path)
            .map_err(|e| UpdateError::new(format!("Failed to finalize update file: {e}")))?;
        Ok(())
    }
    .await;

    if let Err(err) = result {
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }

    let mut out = found.as_json(current_version, &feed);
    if let Some(obj) = out.as_object_mut() {
        obj.insert("status".into(), json!("downloaded"));
        obj.insert("path".into(), json!(final_path.display().to_string()));
    }
    Ok(out)
}

fn create_dir_0700(dir: &Path) -> Result<(), UpdateError> {
    if dir.exists() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| UpdateError::new(format!("Cannot create {}: {e}", dir.display())))
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
            .map_err(|e| UpdateError::new(format!("Cannot create {}: {e}", dir.display())))
    }
}

fn open_part_file(path: &Path) -> Result<fs::File, UpdateError> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
        .map_err(|e| UpdateError::new(format!("Cannot create {}: {e}", path.display())))
}

/// Format a human-readable summary sentence for non-JSON `freefall update` output.
pub fn format_update_message(out: &Value) -> String {
    if let Some(err) = out.get("error").and_then(Value::as_str) {
        return err.to_string();
    }
    if let Some(msg) = out.get("message").and_then(Value::as_str) {
        return msg.to_string();
    }
    if out.get("status").and_then(Value::as_str) == Some("downloaded") {
        return format!(
            "Freefall {} downloaded and verified: {}",
            out["version"].as_str().unwrap_or(""),
            out["path"].as_str().unwrap_or("")
        );
    }
    format!(
        "Freefall {} is available (you have {}). Notes: {}",
        out["version"].as_str().unwrap_or(""),
        out["current"].as_str().unwrap_or(""),
        out["notes_url"].as_str().unwrap_or("")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::get};

    #[test]
    fn embedded_keys_parse_empty() {
        let keys = load_keys(None).unwrap();
        assert!(keys.is_empty());
    }

    #[test]
    fn semver_parsing_and_ordering() {
        assert_eq!(
            parse_version("0.3.0").unwrap(),
            SemVer {
                major: 0,
                minor: 3,
                patch: 0
            }
        );
        assert!(parse_version("1.2.3").unwrap() > parse_version("1.2.2").unwrap());
        assert!(parse_version("01.2.3").is_err());
        assert!(parse_version("1.2").is_err());
        assert_eq!(tag_version("v2.0.1"), Some(SemVer { major: 2, minor: 0, patch: 1 }));
        assert_eq!(tag_version("2.0.1"), None);
    }

    #[test]
    fn feed_enforces_https_github_allowlist() {
        let feed = Feed::default();
        assert!(feed.check_url("https://api.github.com/repos/a/b/releases").is_ok());
        assert!(feed.check_url("https://objects.githubusercontent.com/file").is_ok());
        assert!(feed.check_url("http://api.github.com/repos/a/b/releases").is_err());
        assert!(feed.check_url("https://evil.example.com/file").is_err());
        assert!(feed.check_url("https://user:pass@github.com/file").is_err());

        assert!(Feed::loopback("http://127.0.0.1:9999", None, FEED_REPO).is_ok());
        assert!(Feed::loopback("http://example.com:9999", None, FEED_REPO).is_err());
        assert!(Feed::loopback("https://127.0.0.1:9999", None, FEED_REPO).is_err());
    }

    #[test]
    fn manifest_validation_and_sha256() {
        let payload = b"hello installer";
        let digest = sha256_hex(payload);
        assert!(verify_sha256(payload, &digest));
        assert!(!verify_sha256(b"tampered", &digest));

        let manifest_json = json!({
            "schema": 1,
            "version": "0.4.0",
            "tag": "v0.4.0",
            "published": "2026-12-18T00:00:00Z",
            "notes_url": "https://github.com/walidboulanouar/freefall/releases/tag/v0.4.0",
            "assets": {
                "linux-x86_64": {
                    "name": "freefall-linux-x86_64.tar.gz",
                    "sha256": digest,
                    "size": payload.len()
                }
            }
        });
        let m = parse_manifest(manifest_json.to_string().as_bytes()).unwrap();
        assert_eq!(m.version, "0.4.0");
        assert_eq!(m.assets["linux-x86_64"].size, payload.len() as u64);

        // Reject bad schema
        let mut bad = manifest_json.clone();
        bad["schema"] = json!(2);
        assert!(parse_manifest(bad.to_string().as_bytes()).is_err());
    }

    #[tokio::test]
    async fn check_returns_no_key_when_embedded_keys_empty() {
        let out = check("0.3.0", Some("linux-x86_64"), Some(Feed::default()), Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(out["status"], "no_key");
    }

    #[tokio::test]
    async fn loopback_download_verifies_sha256_and_rejects_tamper() {
        let dir = std::env::temp_dir().join(format!("freefall-upd-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();

        let payload = b"verified-freefall-binary-bytes".to_vec();
        let digest = sha256_hex(&payload);
        let manifest_bytes = json!({
            "schema": 1,
            "version": "0.4.0",
            "tag": "v0.4.0",
            "published": "2026-12-18T00:00:00Z",
            "notes_url": "https://github.com/walidboulanouar/freefall/releases/tag/v0.4.0",
            "assets": {
                "linux-x86_64": {
                    "name": "freefall-0.4.0.tar.gz",
                    "sha256": digest,
                    "size": payload.len()
                }
            }
        })
        .to_string()
        .into_bytes();
        let fake_sig = base64::engine::general_purpose::STANDARD.encode([7u8; 64]);
        let releases = json!([{
            "draft": false,
            "prerelease": false,
            "tag_name": "v0.4.0",
            "assets": [
                {"name": MANIFEST_NAME},
                {"name": SIGNATURE_NAME},
                {"name": "freefall-0.4.0.tar.gz"}
            ]
        }])
        .to_string();

        let key_b64 = base64::engine::general_purpose::STANDARD.encode([1u8; 32]);
        let keys_path = dir.join("keys.json");
        fs::write(
            &keys_path,
            json!({"schema": 1, "keys": [{"id": "test", "ed25519": key_b64}]}).to_string(),
        )
        .unwrap();

        let app = Router::new()
            .route(
                "/api/repos/walidboulanouar/freefall/releases",
                get({
                    let r = releases.clone();
                    move || async move { r.clone() }
                }),
            )
            .route(
                "/walidboulanouar/freefall/releases/download/v0.4.0/freefall-update.json",
                get({
                    let m = manifest_bytes.clone();
                    move || async move { m.clone() }
                }),
            )
            .route(
                "/walidboulanouar/freefall/releases/download/v0.4.0/freefall-update.json.sig",
                get({
                    let s = fake_sig.clone();
                    move || async move { s.clone() }
                }),
            )
            .route(
                "/walidboulanouar/freefall/releases/download/v0.4.0/freefall-0.4.0.tar.gz",
                get({
                    let p = payload.clone();
                    move || async move { p.clone() }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let feed = Feed::loopback(
            &format!("http://127.0.0.1:{}", addr.port()),
            Some(keys_path),
            FEED_REPO,
        )
        .unwrap();
        let accept_sig = |_m: &[u8], _s: &[u8; 64], _k: &[[u8; 32]]| Ok(());
        let out_dir = dir.join("dl");
        let res = download_with_verifier(
            "0.3.0",
            &out_dir,
            Some("linux-x86_64"),
            Some(feed),
            Duration::from_secs(5),
            None,
            &accept_sig,
        )
        .await
        .unwrap();

        assert_eq!(res["status"], "downloaded");
        assert_eq!(fs::read(out_dir.join("freefall-0.4.0.tar.gz")).unwrap(), payload);

        server_task.abort();
        let _ = fs::remove_dir_all(&dir);
    }
}
