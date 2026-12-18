//! Loopback-only (`127.0.0.1`) `axum` WebSocket Brain Server at `/v1/session`
//! speaking `freefall-protocol`, `BrainSession`, binary frame ring ingestion,
//! audio -> `EarlyVoicePipeline`, `session.create` + HMAC-SHA256 `owner_proof`,
//! `task.start`/`task.cancel`/`confirm.reply`/`mode.set`/`routines.set`,
//! MCP local control bridge, and public entry points `serve` and `run_once`.
//!
//! Port of `freefall/server/{__init__,routines,dispatch,session}.py`.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use freefall_brain_audio::{
    EarlyMode, EarlyVoicePipeline, FakeStt, OffStt, SttBackend, clean_transcript, heard_speech,
    is_stop, voice_stays_local,
};
use freefall_brain_common::capture::FrameRing;
use freefall_brain_common::clock::{ActionTiming, SessionClock};
use freefall_brain_common::config::{FreefallConfig, is_loopback, local_platform, resolve_platform};
use freefall_brain_common::privacy::FrameGuard;
use freefall_brain_common::safety::KillSwitch;
use freefall_brain_common::types::{ActionResult, Frame, Mode as CommonMode};
use freefall_brain_providers::{
    Decider, PlannerProvider, ProviderConfig, create_decider, create_provider,
};
use freefall_lines::commands::{Command, Elements};
use freefall_protocol::brain::{
    AxElement, AxResult, ClientEvent, ClockReport, ConfirmReply, FrameMeta, Incoming, LiveState,
    Platform as WirePlatform, Routine, SafetyEvent, SafetyOutcome, SafetyTarget, encode_brain,
};
use freefall_protocol::{
    Commands, ConfirmRequest, ErrorEvent, LabelUpdated, Mode, SESSION_PATH, Say, SessionCreated,
    Target as WireTarget, TaskUpdated, WireCommand, ev,
};
use futures_util::{SinkExt, StreamExt};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::Sha256;
use tokio::net::TcpListener;
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::live::{LiveAgent, LiveSessionBridge, Resolver, create_live_backend};
use crate::loop_runner::{
    BrainConfig, ConfirmHandler, DryRunExecutor, Executor, GateAssessment, LoopObserver,
    PlannerLoop, RunSummary, SafetyGate, StaticConfirmHandler,
};

type HmacSha256 = Hmac<Sha256>;

/// Environment variable holding the optional local owner token.
pub const OWNER_TOKEN_ENV: &str = "FREEFALL_OWNER_TOKEN";
/// Domain separation prefix for client -> brain owner proof.
pub const OWNER_APP_ROLE: &[u8] = b"freefall owner app\n";
/// Domain separation prefix for brain -> client owner proof.
pub const OWNER_BRAIN_ROLE: &[u8] = b"freefall owner brain\n";

/// Fixed binary media header length (`>BdI`: u8 kind, f64 ts, u32 seq).
pub const BINARY_HEADER_LEN: usize = 13;
pub const MEDIA_KIND_FRAME: u8 = 1;
pub const MEDIA_KIND_AUDIO_IN: u8 = 2;
pub const MEDIA_KIND_AUDIO_OUT: u8 = 3;

pub const AUDIO_SAMPLE_RATE: u32 = 24_000;
pub const MAX_TALK_S: f64 = 120.0;
pub const MAX_AUDIO_BYTES: usize = (AUDIO_SAMPLE_RATE as usize) * 2 * (MAX_TALK_S as usize);

pub const MAX_ROUTINES: usize = 32;
pub const MAX_ROUTINE_NAME_LEN: usize = 80;
pub const DEFAULT_CONFIRM_COUNTDOWN_S: f64 = 30.0;

// ---------------------------------------------------------------------------
// Owner proof & binary media framing
// ---------------------------------------------------------------------------

/// Validate a client-supplied owner nonce: 32..=128 ASCII alphanumeric chars.
pub fn validate_owner_nonce(nonce: &str) -> bool {
    let len = nonce.len();
    (32..=128).contains(&len) && nonce.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// Compute lowercase hex `HMAC-SHA256(token, role || nonce)`.
pub fn compute_owner_proof(token: &str, role: &[u8], nonce: &str) -> String {
    let mut mac =
        HmacSha256::new_from_slice(token.as_bytes()).expect("HMAC-SHA256 accepts any key size");
    mac.update(role);
    mac.update(nonce.as_bytes());
    let digest = mac.finalize().into_bytes();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Constant-time comparison for ASCII hex digests.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Encode a binary media frame with 13-byte big-endian `>BdI` header.
pub fn encode_binary_media(kind: u8, ts: f64, seq: u32, payload: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(BINARY_HEADER_LEN + payload.len());
    buf.push(kind);
    buf.extend_from_slice(&ts.to_be_bytes());
    buf.extend_from_slice(&seq.to_be_bytes());
    buf.extend_from_slice(payload);
    buf
}

/// Decode a binary media frame (`>BdI` header + payload slice).
pub fn decode_binary_media(data: &[u8]) -> Result<(u8, f64, u32, &[u8])> {
    if data.len() < BINARY_HEADER_LEN {
        bail!(
            "binary frame too short: {} bytes (need at least {BINARY_HEADER_LEN})",
            data.len()
        );
    }
    let kind = data[0];
    let ts = f64::from_be_bytes(data[1..9].try_into().unwrap());
    let seq = u32::from_be_bytes(data[9..13].try_into().unwrap());
    Ok((kind, ts, seq, &data[BINARY_HEADER_LEN..]))
}

// ---------------------------------------------------------------------------
// Routine catalog (port of server/routines.py)
// ---------------------------------------------------------------------------

/// Normalize a routine name for case-insensitive, whitespace-collapsed lookup.
pub fn normalize_routine_key(name: &str) -> String {
    name.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn is_valid_routine_name(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty()
        && trimmed.chars().count() <= MAX_ROUTINE_NAME_LEN
        && trimmed.chars().all(|c| !c.is_control())
}

/// Per-session catalog of named routines synced via `routines.set`.
#[derive(Debug, Default, Clone)]
pub struct RoutineCatalog {
    entries: HashMap<String, Routine>,
    order: Vec<String>,
}

impl RoutineCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the catalog with up to [`MAX_ROUTINES`] valid routines.
    pub fn set(&mut self, routines: Vec<Routine>) -> usize {
        self.entries.clear();
        self.order.clear();
        for routine in routines {
            if self.entries.len() >= MAX_ROUTINES {
                break;
            }
            if !is_valid_routine_name(&routine.name) {
                continue;
            }
            let key = normalize_routine_key(&routine.name);
            if key.is_empty() || self.entries.contains_key(&key) {
                continue;
            }
            self.order.push(key.clone());
            self.entries.insert(key, routine);
        }
        self.entries.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn names(&self) -> Vec<String> {
        self.order
            .iter()
            .filter_map(|k| self.entries.get(k).map(|r| r.name.clone()))
            .collect()
    }

    /// Match either `"run <name>"` (trimming trailing `.` unless exact) or, when
    /// `routine_only` is true, match `<name>` directly.
    pub fn match_text(&self, text: &str, routine_only: bool) -> Option<&Routine> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        if routine_only {
            let exact = normalize_routine_key(trimmed);
            if let Some(r) = self.entries.get(&exact) {
                return Some(r);
            }
            let no_dot = normalize_routine_key(trimmed.trim_end_matches('.'));
            return self.entries.get(&no_dot);
        }
        let lower = trimmed.to_lowercase();
        let rest = lower.strip_prefix("run ")?;
        let key_exact = normalize_routine_key(rest);
        if let Some(r) = self.entries.get(&key_exact) {
            return Some(r);
        }
        let key_trimmed = normalize_routine_key(rest.trim_end_matches('.'));
        self.entries.get(&key_trimmed)
    }
}

// ---------------------------------------------------------------------------
// Mode conversion helpers
// ---------------------------------------------------------------------------

fn wire_to_common_mode(mode: Mode) -> CommonMode {
    match mode {
        Mode::DryRun => CommonMode::DryRun,
        Mode::Background => CommonMode::Background,
        Mode::Drive => CommonMode::Drive,
        Mode::Guide => CommonMode::Guide,
    }
}

fn wire_platform_str(platform: Option<WirePlatform>) -> Option<&'static str> {
    match platform {
        Some(WirePlatform::Macos) => Some("macos"),
        Some(WirePlatform::Windows) => Some("windows"),
        Some(WirePlatform::Linux) => Some("linux"),
        None => None,
    }
}

// ---------------------------------------------------------------------------
// Provider & config builders
// ---------------------------------------------------------------------------

fn provider_config_from_freefall(cfg: &FreefallConfig, spec: &str) -> ProviderConfig {
    let (vendor, _) = freefall_brain_common::config::split_spec(spec);
    let mut pc = ProviderConfig::default();
    if let Some(key) = cfg.api_key(&vendor) {
        pc.api_keys.insert(vendor.clone(), key);
    }
    if let Ok(url) = cfg.base_url(&vendor)
        && !url.is_empty()
    {
        pc.base_urls.insert(vendor, url);
    }
    pc.reasoning_effort = cfg.reasoning_effort.clone();
    pc
}

fn build_stt_backend(cfg: &FreefallConfig) -> Arc<dyn SttBackend> {
    let spec = cfg.stt.trim().to_ascii_lowercase();
    if spec.is_empty() || spec == "off" || spec == "none" {
        return Arc::new(OffStt);
    }
    if let Some(rest) = spec.strip_prefix("fake:") {
        return Arc::new(FakeStt::new(rest));
    }
    if spec == "fake" {
        return Arc::new(FakeStt::new("click ok"));
    }
    Arc::new(OffStt)
}

// ---------------------------------------------------------------------------
// Outbound WebSocket messages & session control handle
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum OutboundMsg {
    Text(String),
    Binary(Vec<u8>),
}

/// Control commands sent from the MCP local control bridge to a live session.
#[derive(Debug)]
enum ControlCmd {
    StartTask {
        text: String,
        mode: Option<Mode>,
    },
    CancelTask,
    SetMode {
        mode: Mode,
        drive_consent: Option<bool>,
    },
    Say(String),
}

#[derive(Clone)]
struct SessionHandle {
    session_id: String,
    control_tx: mpsc::UnboundedSender<ControlCmd>,
}

// ---------------------------------------------------------------------------
// Hub (shared server state + owner auth + MCP local control bridge)
// ---------------------------------------------------------------------------

/// Shared state across all WebSocket sessions and the MCP local control bridge.
pub struct Hub {
    pub config: FreefallConfig,
    owner_token: Option<String>,
    used_nonces: Mutex<HashSet<String>>,
    next_task_id: AtomicU64,
    sessions: Mutex<HashMap<String, SessionHandle>>,
    provider_override: Option<Arc<dyn PlannerProvider>>,
    decider_override: Option<Arc<dyn Decider>>,
    stt_override: Option<Arc<dyn SttBackend>>,
}

impl Hub {
    pub fn new(config: FreefallConfig) -> Self {
        let owner_token = std::env::var(OWNER_TOKEN_ENV)
            .ok()
            .filter(|s| !s.is_empty());
        Self::with_owner_token(config, owner_token)
    }

    pub fn with_owner_token(config: FreefallConfig, owner_token: Option<String>) -> Self {
        Self {
            config,
            owner_token,
            used_nonces: Mutex::new(HashSet::new()),
            next_task_id: AtomicU64::new(1),
            sessions: Mutex::new(HashMap::new()),
            provider_override: None,
            decider_override: None,
            stt_override: None,
        }
    }

    pub fn with_provider(mut self, provider: Arc<dyn PlannerProvider>) -> Self {
        self.provider_override = Some(provider);
        self
    }

    pub fn with_decider(mut self, decider: Arc<dyn Decider>) -> Self {
        self.decider_override = Some(decider);
        self
    }

    pub fn with_stt(mut self, stt: Arc<dyn SttBackend>) -> Self {
        self.stt_override = Some(stt);
        self
    }

    pub fn next_task_id(&self) -> u64 {
        self.next_task_id.fetch_add(1, Ordering::SeqCst)
    }

    /// Verify `owner_nonce` / `owner_proof` if this Hub requires an owner token.
    /// Returns `Ok(Some(brain_proof))` when authenticated with a token,
    /// `Ok(None)` when no token is configured, or `Err(msg)` on rejection.
    pub fn verify_owner(
        &self,
        owner_nonce: Option<&str>,
        owner_proof: Option<&str>,
    ) -> Result<Option<String>, String> {
        let Some(token) = self.owner_token.as_deref() else {
            return Ok(None);
        };
        let nonce = owner_nonce.ok_or_else(|| "owner_nonce is required".to_string())?;
        let proof = owner_proof.ok_or_else(|| "owner_proof is required".to_string())?;
        if !validate_owner_nonce(nonce) {
            return Err("invalid owner_nonce format".to_string());
        }
        let expected = compute_owner_proof(token, OWNER_APP_ROLE, nonce);
        if !constant_time_eq(&expected, proof) {
            return Err("invalid owner_proof".to_string());
        }
        let mut nonces = self.used_nonces.lock().unwrap();
        if !nonces.insert(nonce.to_string()) {
            return Err("replayed owner_nonce".to_string());
        }
        Ok(Some(compute_owner_proof(token, OWNER_BRAIN_ROLE, nonce)))
    }

    fn register_session(&self, handle: SessionHandle) {
        self.sessions
            .lock()
            .unwrap()
            .insert(handle.session_id.clone(), handle);
    }

    fn unregister_session(&self, session_id: &str) {
        self.sessions.lock().unwrap().remove(session_id);
    }

    pub fn active_session_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.sessions.lock().unwrap().keys().cloned().collect();
        ids.sort();
        ids
    }

    fn resolve_session(&self, session_id: Option<&str>) -> Option<SessionHandle> {
        let map = self.sessions.lock().unwrap();
        if let Some(id) = session_id {
            return map.get(id).cloned();
        }
        map.values().next().cloned()
    }

    fn build_provider(&self) -> Result<Arc<dyn PlannerProvider>> {
        if let Some(p) = &self.provider_override {
            return Ok(Arc::clone(p));
        }
        let pc = provider_config_from_freefall(&self.config, &self.config.provider);
        create_provider(&self.config.provider, &pc)
            .map_err(|e| anyhow!("failed to create provider '{}': {e}", self.config.provider))
    }

    fn build_decider(&self) -> Option<Arc<dyn Decider>> {
        if let Some(d) = &self.decider_override {
            return Some(Arc::clone(d));
        }
        let spec = self.config.decider.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("off") || spec.eq_ignore_ascii_case("none")
        {
            return None;
        }
        let pc = provider_config_from_freefall(&self.config, spec);
        create_decider(spec, &pc).ok()
    }

    fn build_stt(&self) -> Arc<dyn SttBackend> {
        if let Some(s) = &self.stt_override {
            return Arc::clone(s);
        }
        build_stt_backend(&self.config)
    }

    /// Handle one JSON-RPC / local MCP control bridge request.
    ///
    /// Supported methods:
    /// - `"ping"` -> `{"ok": true, "result": {"pong": true}}`
    /// - `"status"` -> provider, decider, active sessions
    /// - `"sessions.list"` -> active session ids
    /// - `"task.start"` -> `{session?, text, mode?}`
    /// - `"task.cancel"` -> `{session?}`
    /// - `"mode.set"` -> `{session?, mode, drive_consent?}`
    /// - `"say"` -> `{session?, text}`
    pub fn handle_control_request(&self, req: &Value) -> Value {
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req
            .get("method")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let result: Result<Value, String> = match method {
            "ping" => Ok(json!({ "pong": true })),
            "status" => Ok(json!({
                "provider": self.config.provider,
                "decider": self.config.decider,
                "sessions": self.active_session_ids(),
            })),
            "sessions.list" => Ok(json!({ "sessions": self.active_session_ids() })),
            "task.start" => {
                let text = params
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if text.is_empty() {
                    Err("params.text is required".to_string())
                } else {
                    let mode = params
                        .get("mode")
                        .and_then(|v| v.as_str())
                        .and_then(Mode::parse);
                    let sid = params.get("session").and_then(|v| v.as_str());
                    match self.resolve_session(sid) {
                        Some(handle) => {
                            let _ = handle.control_tx.send(ControlCmd::StartTask { text, mode });
                            Ok(json!({ "dispatched": true, "session": handle.session_id }))
                        }
                        None => Err("no active session".to_string()),
                    }
                }
            }
            "task.cancel" => {
                let sid = params.get("session").and_then(|v| v.as_str());
                match self.resolve_session(sid) {
                    Some(handle) => {
                        let _ = handle.control_tx.send(ControlCmd::CancelTask);
                        Ok(json!({ "cancelled": true, "session": handle.session_id }))
                    }
                    None => Err("no active session".to_string()),
                }
            }
            "mode.set" => {
                let mode_str = params
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                let Some(mode) = Mode::parse(mode_str) else {
                    return json!({ "id": id, "ok": false, "error": format!("unknown mode '{mode_str}'") });
                };
                let drive_consent = params.get("drive_consent").and_then(|v| v.as_bool());
                let sid = params.get("session").and_then(|v| v.as_str());
                match self.resolve_session(sid) {
                    Some(handle) => {
                        let _ = handle
                            .control_tx
                            .send(ControlCmd::SetMode { mode, drive_consent });
                        Ok(json!({ "mode": mode.as_str(), "session": handle.session_id }))
                    }
                    None => Err("no active session".to_string()),
                }
            }
            "say" => {
                let text = params
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let sid = params.get("session").and_then(|v| v.as_str());
                match self.resolve_session(sid) {
                    Some(handle) => {
                        let _ = handle.control_tx.send(ControlCmd::Say(text));
                        Ok(json!({ "sent": true, "session": handle.session_id }))
                    }
                    None => Err("no active session".to_string()),
                }
            }
            other => Err(format!("unknown control method '{other}'")),
        };

        match result {
            Ok(val) => json!({ "id": id, "ok": true, "result": val }),
            Err(err) => json!({ "id": id, "ok": false, "error": err }),
        }
    }
}

/// Optional Unix-domain socket listener for the local MCP control bridge.
#[cfg(unix)]
pub async fn serve_control_socket(hub: Arc<Hub>, path: impl AsRef<Path>) -> Result<()> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;

    let path = path.as_ref();
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    let listener = UnixListener::bind(path)
        .with_context(|| format!("failed to bind control socket {}", path.display()))?;

    loop {
        let (stream, _) = listener.accept().await?;
        let hub = Arc::clone(&hub);
        tokio::spawn(async move {
            let (reader, mut writer) = stream.into_split();
            let mut lines = BufReader::new(reader).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let resp = match serde_json::from_str::<Value>(&line) {
                    Ok(req) => hub.handle_control_request(&req),
                    Err(e) => {
                        json!({ "id": Value::Null, "ok": false, "error": format!("bad json: {e}") })
                    }
                };
                if let Ok(mut out) = serde_json::to_string(&resp) {
                    out.push('\n');
                    if writer.write_all(out.as_bytes()).await.is_err() {
                        break;
                    }
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Per-session shared state & wire bridges
// ---------------------------------------------------------------------------

struct ActiveTask {
    task_id: u64,
    title: String,
    killswitch: Arc<KillSwitch>,
    interrupted: Arc<Notify>,
    handle: JoinHandle<()>,
}

struct SessionShared {
    session_id: String,
    clock: SessionClock,
    out_tx: mpsc::UnboundedSender<OutboundMsg>,
    mode: Mode,
    platform: String,
    target_app: Option<String>,
    frontmost_app: Option<String>,
    drive_consent: bool,
    confirmations: bool,
    capabilities: Vec<String>,
    frames_held: Option<String>,
    frames_held_since: Option<f64>,
    pointer: (f64, f64),
    frame_ring: FrameRing,
    frame_guard: Option<FrameGuard>,
    latest_meta: Option<FrameMeta>,
    ax_table: Option<String>,
    ax_elements: Option<Vec<AxElement>>,
    ax_truncated: bool,
    memory_text: Option<String>,
    routines: RoutineCatalog,
    pending_cmds: HashMap<String, oneshot::Sender<ActionResult>>,
    pending_confirms: HashMap<String, oneshot::Sender<bool>>,
    pending_ax: HashMap<String, oneshot::Sender<AxResult>>,
    held_modifiers: Vec<String>,
    active_task: Option<ActiveTask>,
    audio_buf: Vec<u8>,
    early_voice: Option<EarlyVoicePipeline>,
    live_active: bool,
    live_task: Option<JoinHandle<()>>,
    live_audio_tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
}

impl SessionShared {
    fn send_event(&self, kind: &str, data: &impl Serialize) {
        let id = Uuid::new_v4().simple().to_string();
        let ts = self.clock.now();
        match encode_brain(kind, &id, &self.session_id, ts, data) {
            Ok(text) => {
                let _ = self.out_tx.send(OutboundMsg::Text(text));
            }
            Err(e) => {
                warn!(kind, error = %e, "failed to encode brain event");
            }
        }
    }

    fn send_error(&self, code: &str, message: impl Into<String>, speech_fallback: Option<bool>) {
        self.send_event(
            ev::ERROR,
            &ErrorEvent {
                code: code.to_string(),
                message: message.into(),
                speech_fallback,
            },
        );
    }

    fn send_say(&self, text: impl Into<String>) {
        self.send_event(ev::SAY, &Say { text: text.into() });
    }

    fn send_label(&self, label: &str, detail: Option<String>) {
        self.send_event(
            ev::LABEL_UPDATED,
            &LabelUpdated {
                label: label.to_string(),
                detail,
            },
        );
    }

    fn send_task_updated(&self, task_id: u64, state: &str, title: impl Into<String>) {
        self.send_event(
            ev::TASK_UPDATED,
            &TaskUpdated {
                task_id: Value::from(task_id),
                state: state.to_string(),
                title: title.into(),
            },
        );
    }

    fn effective_mode(&self, requested: Mode, drive_allowed_cfg: bool) -> Mode {
        if requested == Mode::Drive && (!drive_allowed_cfg || !self.drive_consent) {
            return Mode::DryRun;
        }
        requested
    }
}

/// `Executor` implementation that dispatches commands over the WebSocket wire.
struct WireExecutor {
    shared: Arc<Mutex<SessionShared>>,
    timeout: Duration,
    mode: Mode,
}

#[async_trait]
impl Executor for WireExecutor {
    async fn execute(&self, cmd: &Command, frame: Option<&Frame>) -> ActionResult {
        let cmd_id = format!("cmd_{}", Uuid::new_v4().simple());
        let frame_seq = frame.map(|f| f.seq as u32);
        let target = cmd
            .args
            .get("x")
            .and_then(|v| v.as_f64())
            .zip(cmd.args.get("y").and_then(|v| v.as_f64()))
            .map(|(x, y)| WireTarget {
                x,
                y,
                display: None,
            });

        let wire_cmd = WireCommand {
            cmd_id: cmd_id.clone(),
            line: cmd.raw.clone(),
            seq: Some(cmd.index as u32),
            frame_seq,
            mode: Some(self.mode),
            target,
            element: None,
        };

        let rx = {
            let mut guard = self.shared.lock().unwrap();
            let (tx, rx) = oneshot::channel();
            if !self.mode.posts_nothing() {
                guard.pending_cmds.insert(cmd_id.clone(), tx);
            }
            guard.send_event(
                ev::COMMANDS,
                &Commands {
                    cmds: vec![wire_cmd],
                    frame_seq,
                },
            );
            if self.mode.posts_nothing() {
                let mut res = ActionResult::ok(cmd_id, cmd.raw.clone(), guard.clock.now());
                res.dry_run = self.mode == Mode::DryRun;
                return res;
            }
            rx
        };

        match tokio::time::timeout(self.timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => {
                let at = self.shared.lock().unwrap().clock.now();
                ActionResult::err(cmd_id, cmd.raw.clone(), at, "command channel closed")
            }
            Err(_) => {
                let mut guard = self.shared.lock().unwrap();
                guard.pending_cmds.remove(&cmd_id);
                let at = guard.clock.now();
                ActionResult::err(cmd_id, cmd.raw.clone(), at, "command result timeout")
            }
        }
    }

    fn held_modifiers(&self) -> Vec<String> {
        self.shared.lock().unwrap().held_modifiers.clone()
    }
}

/// `ConfirmHandler` that sends `confirm.request` and awaits `confirm.reply`.
struct WireConfirmHandler {
    shared: Arc<Mutex<SessionShared>>,
    countdown_s: f64,
}

#[async_trait]
impl ConfirmHandler for WireConfirmHandler {
    async fn confirm(&self, cmd: &Command, reason: &str, _risk: Option<f64>) -> bool {
        let confirm_id = format!("cfm_{}", Uuid::new_v4().simple());
        let rx = {
            let mut guard = self.shared.lock().unwrap();
            let (tx, rx) = oneshot::channel();
            guard.pending_confirms.insert(confirm_id.clone(), tx);
            guard.send_event(
                ev::CONFIRM_REQUEST,
                &ConfirmRequest {
                    confirm_id: confirm_id.clone(),
                    cmd_id: Some(format!("cmd_{}", cmd.index)),
                    summary: format!("{} ({})", cmd.raw, reason),
                    countdown_s: self.countdown_s,
                },
            );
            rx
        };

        let wait = Duration::from_secs_f64(self.countdown_s.max(1.0));
        match tokio::time::timeout(wait, rx).await {
            Ok(Ok(approved)) => approved,
            _ => {
                self.shared
                    .lock()
                    .unwrap()
                    .pending_confirms
                    .remove(&confirm_id);
                false
            }
        }
    }
}

/// `LoopObserver` that emits safety, speech, and six-clock telemetry events over WebSocket.
struct WireObserver {
    shared: Arc<Mutex<SessionShared>>,
}

#[async_trait]
impl LoopObserver for WireObserver {
    async fn on_safety_started(&self, cmd_id: &str, cmd: &Command, frame: &Frame) {
        let target = cmd
            .args
            .get("x")
            .and_then(|v| v.as_f64())
            .zip(cmd.args.get("y").and_then(|v| v.as_f64()))
            .map(|(x, y)| SafetyTarget {
                x,
                y,
                display: None,
            });
        let guard = self.shared.lock().unwrap();
        guard.send_event(
            ev::SAFETY_STARTED,
            &SafetyEvent {
                cmd_id: cmd_id.to_string(),
                risk: None,
                outcome: None,
                reason: None,
                target,
                frame_seq: Some(frame.seq as u32),
                withdrawn: None,
            },
        );
    }

    async fn on_safety_finished(&self, cmd_id: &str, assessment: &GateAssessment) {
        let outcome = match assessment.action {
            freefall_gate::Action::Allow => SafetyOutcome::Allow,
            freefall_gate::Action::Confirm => SafetyOutcome::Confirm,
            freefall_gate::Action::Deny => SafetyOutcome::Block,
        };
        let guard = self.shared.lock().unwrap();
        guard.send_event(
            ev::SAFETY_FINISHED,
            &SafetyEvent {
                cmd_id: cmd_id.to_string(),
                risk: assessment.risk,
                outcome: Some(outcome),
                reason: if assessment.reason.is_empty() {
                    None
                } else {
                    Some(assessment.reason.clone())
                },
                target: None,
                frame_seq: None,
                withdrawn: None,
            },
        );
    }

    async fn on_say(&self, text: &str) {
        self.shared.lock().unwrap().send_say(text);
    }

    async fn on_clock_report(&self, cmd_id: &str, timing: &ActionTiming) {
        let c = timing.clocks();
        let guard = self.shared.lock().unwrap();
        guard.send_event(
            ev::CLOCK_REPORT,
            &ClockReport {
                cmd_id: cmd_id.to_string(),
                obs: c.get("observation").copied().flatten(),
                net: c.get("transport").copied().flatten(),
                inf: c.get("inference").copied().flatten(),
                line: c.get("line").copied().flatten(),
                disp: c.get("dispatch").copied().flatten(),
                app: c.get("app_response").copied().flatten(),
                fb: c.get("feedback").copied().flatten(),
            },
        );
    }
}

/// `LiveSessionBridge` wiring [`LiveAgent`] to a [`BrainSession`].
struct WireLiveBridge {
    shared: Arc<Mutex<SessionShared>>,
    hub: Arc<Hub>,
    clock: SessionClock,
    ring: FrameRing,
}

#[async_trait]
impl LiveSessionBridge for WireLiveBridge {
    fn clock(&self) -> &SessionClock {
        &self.clock
    }

    fn ring(&self) -> &FrameRing {
        &self.ring
    }

    fn is_frame_held(&self, frame: &Frame) -> bool {
        let g = self.shared.lock().unwrap();
        if g.frames_held.is_none() {
            return false;
        }
        match g.frames_held_since {
            Some(since) => frame.t >= since,
            None => true,
        }
    }

    async fn emit_event(&self, kind: &str, data: Value) {
        self.shared.lock().unwrap().send_event(kind, &data);
    }

    async fn emit_audio_out(&self, pcm: Vec<u8>) {
        let g = self.shared.lock().unwrap();
        let bin = encode_binary_media(MEDIA_KIND_AUDIO_OUT, g.clock.now(), 0, &pcm);
        let _ = g.out_tx.send(OutboundMsg::Binary(bin));
    }

    async fn live_act(&self, lines: Vec<String>) -> Vec<String> {
        let mode = self.shared.lock().unwrap().mode;
        let exec = WireExecutor {
            shared: Arc::clone(&self.shared),
            timeout: Duration::from_secs_f64(self.hub.config.app_response_timeout_s.max(0.5)),
            mode,
        };
        let mut statuses = Vec::with_capacity(lines.len());
        for (idx, line) in lines.into_iter().enumerate() {
            let cmd = Command {
                verb: line.split_whitespace().next().unwrap_or("click").to_string(),
                args: Map::new(),
                raw: line,
                index: idx as i64,
                source: None,
            };
            let res = exec.execute(&cmd, None).await;
            if res.ok {
                statuses.push("ok".to_string());
            } else {
                statuses.push(res.error.unwrap_or_else(|| "error".to_string()));
            }
        }
        statuses
    }

    async fn delegate_task(&self, text: &str) -> Result<Value, String> {
        let task_id = self.hub.next_task_id();
        self.shared
            .lock()
            .unwrap()
            .send_task_updated(task_id, "queued", text);
        Ok(json!({ "task_id": task_id, "status": "queued" }))
    }

    async fn add_task(&self, text: &str) -> Value {
        let task_id = self.hub.next_task_id();
        self.shared
            .lock()
            .unwrap()
            .send_task_updated(task_id, "queued", text);
        json!({ "task_id": task_id, "title": text, "state": "queued" })
    }

    async fn list_tasks(&self) -> Vec<Value> {
        let g = self.shared.lock().unwrap();
        if let Some(active) = &g.active_task {
            vec![json!({
                "task_id": active.task_id,
                "title": active.title,
                "state": "running"
            })]
        } else {
            Vec::new()
        }
    }

    async fn stop_all(&self) {
        let mut g = self.shared.lock().unwrap();
        if let Some(active) = g.active_task.take() {
            active.killswitch.trigger("live_stop");
            active.interrupted.notify_waiters();
            active.handle.abort();
            g.send_task_updated(active.task_id, "stopped", active.title);
        }
    }
}

// ---------------------------------------------------------------------------
// Extension envelopes (`task.start`, `task.cancel`, `mode.set`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct TaskStartPayload {
    text: String,
    #[serde(default)]
    mode: Option<Mode>,
    #[serde(default)]
    replay: Option<bool>,
    #[serde(default)]
    routine_only: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct TaskCancelPayload {
    #[serde(default)]
    #[allow(dead_code)]
    task_id: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ModeSetPayload {
    mode: Mode,
    #[serde(default)]
    drive_consent: Option<bool>,
}

// ---------------------------------------------------------------------------
// BrainSession
// ---------------------------------------------------------------------------

/// Stateful handler for a single `/v1/session` WebSocket connection.
pub struct BrainSession {
    hub: Arc<Hub>,
    shared: Arc<Mutex<SessionShared>>,
    session_created: bool,
}

impl BrainSession {
    fn new(hub: Arc<Hub>, out_tx: mpsc::UnboundedSender<OutboundMsg>) -> Self {
        let session_id = format!("sess_{}", Uuid::new_v4().simple());
        let ring = FrameRing::new(hub.config.ring_size.max(1));
        let shared = SessionShared {
            session_id,
            clock: SessionClock::new(),
            out_tx,
            mode: Mode::DryRun,
            platform: local_platform().to_string(),
            target_app: None,
            frontmost_app: None,
            drive_consent: false,
            confirmations: hub.config.confirmations,
            capabilities: Vec::new(),
            frames_held: None,
            frames_held_since: None,
            pointer: (0.0, 0.0),
            frame_ring: ring,
            frame_guard: None,
            latest_meta: None,
            ax_table: None,
            ax_elements: None,
            ax_truncated: false,
            memory_text: None,
            routines: RoutineCatalog::new(),
            pending_cmds: HashMap::new(),
            pending_confirms: HashMap::new(),
            pending_ax: HashMap::new(),
            held_modifiers: Vec::new(),
            active_task: None,
            audio_buf: Vec::new(),
            early_voice: None,
            live_active: false,
            live_task: None,
            live_audio_tx: None,
        };
        Self {
            hub,
            shared: Arc::new(Mutex::new(shared)),
            session_created: false,
        }
    }

    fn session_id(&self) -> String {
        self.shared.lock().unwrap().session_id.clone()
    }

    async fn handle_text(&mut self, text: &str) {
        match Incoming::parse(text) {
            Ok(inc) => {
                self.handle_client_event(inc).await;
                return;
            }
            Err(parse_err) => {
                // Accept convenience extension events: task.start, task.cancel, mode.set.
                if let Ok(env) = serde_json::from_str::<freefall_protocol::Envelope>(text) {
                    match env.kind.as_str() {
                        "task.start" => {
                            if !self.session_created {
                                self.shared.lock().unwrap().send_error(
                                    "no_session",
                                    "send session.create first",
                                    None,
                                );
                                return;
                            }
                            match serde_json::from_value::<TaskStartPayload>(env.data) {
                                Ok(p) => {
                                    if let Some(m) = p.mode {
                                        let mut g = self.shared.lock().unwrap();
                                        g.mode = g.effective_mode(m, self.hub.config.drive_allowed);
                                    }
                                    self.start_task(
                                        p.text,
                                        p.replay.unwrap_or(false),
                                        p.routine_only.unwrap_or(false),
                                    )
                                    .await;
                                }
                                Err(e) => {
                                    self.shared.lock().unwrap().send_error(
                                        "bad_event",
                                        format!("bad task.start data: {e}"),
                                        None,
                                    );
                                }
                            }
                            return;
                        }
                        "task.cancel" => {
                            if serde_json::from_value::<TaskCancelPayload>(env.data).is_ok() {
                                self.cancel_active_task("cancelled");
                            }
                            return;
                        }
                        "mode.set" => {
                            match serde_json::from_value::<ModeSetPayload>(env.data) {
                                Ok(p) => {
                                    let mut g = self.shared.lock().unwrap();
                                    if let Some(consent) = p.drive_consent {
                                        g.drive_consent = consent;
                                    }
                                    g.mode =
                                        g.effective_mode(p.mode, self.hub.config.drive_allowed);
                                    let label = format!("mode:{}", g.mode.as_str());
                                    g.send_label(&label, None);
                                }
                                Err(e) => {
                                    self.shared.lock().unwrap().send_error(
                                        "bad_event",
                                        format!("bad mode.set data: {e}"),
                                        None,
                                    );
                                }
                            }
                            return;
                        }
                        _ => {}
                    }
                }
                self.shared
                    .lock()
                    .unwrap()
                    .send_error("bad_event", parse_err, None);
            }
        }
    }

    async fn handle_client_event(&mut self, inc: Incoming) {
        if !self.session_created {
            if let ClientEvent::SessionCreate(sc) = inc.event {
                self.handle_session_create(sc);
            } else {
                self.shared.lock().unwrap().send_error(
                    "no_session",
                    "send session.create first",
                    None,
                );
            }
            return;
        }

        match inc.event {
            ClientEvent::SessionCreate(sc) => {
                self.handle_session_create(sc);
            }
            ClientEvent::InputTextAppend(ita) => {
                let text = ita.text.trim().to_string();
                if text.is_empty() {
                    return;
                }
                if is_stop(&text) {
                    self.cancel_active_task("stopped");
                    self.shared.lock().unwrap().send_say("Stopped.");
                    return;
                }
                self.start_task(
                    text,
                    ita.replay.unwrap_or(false),
                    ita.routine_only.unwrap_or(false),
                )
                .await;
            }
            ClientEvent::InputAudioEnd => {
                self.handle_audio_end().await;
            }
            ClientEvent::CommandResults(results) => {
                let mut g = self.shared.lock().unwrap();
                for r in results.results {
                    if let Some(tx) = g.pending_cmds.remove(&r.cmd_id) {
                        let res = if r.ok {
                            ActionResult::ok(r.cmd_id, String::new(), r.at)
                        } else {
                            ActionResult::err(
                                r.cmd_id,
                                String::new(),
                                r.at,
                                r.error.unwrap_or_else(|| "command failed".to_string()),
                            )
                        };
                        let _ = tx.send(res);
                    }
                }
            }
            ClientEvent::InputNack(nack) => {
                self.cancel_active_task("nack");
                let mut g = self.shared.lock().unwrap();
                for cmd_id in nack.cmd_ids {
                    if let Some(tx) = g.pending_cmds.remove(&cmd_id) {
                        let at = g.clock.now();
                        let _ = tx.send(ActionResult::err(
                            cmd_id,
                            String::new(),
                            at,
                            format!("input nack: {:?}", nack.scope),
                        ));
                    }
                }
            }
            ClientEvent::ConfirmReply(ConfirmReply {
                confirm_id,
                approved,
            }) => {
                let mut g = self.shared.lock().unwrap();
                if let Some(tx) = g.pending_confirms.remove(&confirm_id) {
                    let _ = tx.send(approved);
                }
            }
            ClientEvent::ClientState(st) => {
                let mut g = self.shared.lock().unwrap();
                g.held_modifiers = st.held;
                g.frontmost_app = st.frontmost_app;
                g.pointer = (st.pointer.x, st.pointer.y);
                if let Some(consent) = st.drive_consent {
                    g.drive_consent = consent;
                }
                g.frames_held = st.frames_held;
                g.frames_held_since = st.frames_held_since;
            }
            ClientEvent::FrameMeta(meta) => {
                self.shared.lock().unwrap().latest_meta = Some(meta);
            }
            ClientEvent::AxElements(ax) => {
                let mut g = self.shared.lock().unwrap();
                if !ax.unchanged.unwrap_or(false) {
                    g.ax_table = Some(ax.table);
                    g.ax_elements = ax.elements;
                    g.ax_truncated = ax.truncated.unwrap_or(false);
                }
            }
            ClientEvent::AxResult(ax) => {
                let mut g = self.shared.lock().unwrap();
                if let Some(tx) = g.pending_ax.remove(&ax.query_id) {
                    let _ = tx.send(ax);
                }
            }
            ClientEvent::RoutinesSet(rs) => {
                let count = self.shared.lock().unwrap().routines.set(rs.routines);
                debug!(count, "updated session routine catalog");
            }
            ClientEvent::MemorySet(ms) => {
                let text = ms.text.trim().to_string();
                self.shared.lock().unwrap().memory_text =
                    if text.is_empty() { None } else { Some(text) };
            }
            ClientEvent::TaskDismiss(_) | ClientEvent::TaskFinish(_) => {
                self.cancel_active_task("dismissed");
            }
            ClientEvent::TaskActivate(_) => {}
            ClientEvent::LiveStart(ls) => {
                self.start_live(ls.provider, ls.speak.unwrap_or(false))
                    .await;
            }
            ClientEvent::LiveStop => {
                self.stop_live();
            }
            ClientEvent::AnswerInsert(_) | ClientEvent::DrawEvent(_) => {}
        }
    }

    fn handle_session_create(&mut self, sc: freefall_protocol::brain::SessionCreate) {
        let brain_proof = match self
            .hub
            .verify_owner(sc.owner_nonce.as_deref(), sc.owner_proof.as_deref())
        {
            Ok(p) => p,
            Err(reason) => {
                self.shared
                    .lock()
                    .unwrap()
                    .send_error("unauthorized", reason, None);
                return;
            }
        };

        let platform = resolve_platform(wire_platform_str(sc.platform))
            .unwrap_or_else(|_| local_platform())
            .to_string();

        let mut g = self.shared.lock().unwrap();
        g.platform = platform;
        g.target_app = sc.target_app;
        g.drive_consent = sc.drive_consent.unwrap_or(false);
        g.confirmations = sc.confirmations.unwrap_or(self.hub.config.confirmations);
        g.capabilities = sc.capabilities.unwrap_or_default();
        g.mode = g.effective_mode(sc.mode, self.hub.config.drive_allowed);

        let stt_spec = self.hub.config.stt.clone();
        let voice_local = voice_stays_local(&stt_spec);

        let created = SessionCreated {
            session: g.session_id.clone(),
            brain: format!("freefall-brain-runtime/{}", env!("CARGO_PKG_VERSION")),
            provider: Some(self.hub.config.provider.clone()),
            decider: Some(self.hub.config.decider.clone()),
            stt: Some(stt_spec),
            voice_local: Some(voice_local),
            owner_proof: brain_proof,
        };
        g.send_event(ev::SESSION_CREATED, &created);
        self.session_created = true;
    }

    async fn handle_binary(&mut self, data: &[u8]) {
        if !self.session_created {
            self.shared
                .lock()
                .unwrap()
                .send_error("no_session", "send session.create first", None);
            return;
        }
        let (kind, ts, seq, payload) = match decode_binary_media(data) {
            Ok(v) => v,
            Err(e) => {
                self.shared
                    .lock()
                    .unwrap()
                    .send_error("bad_binary", e.to_string(), None);
                return;
            }
        };

        match kind {
            MEDIA_KIND_FRAME => {
                let mut g = self.shared.lock().unwrap();
                let (width, height) = if let Some(meta) = &g.latest_meta {
                    (meta.width.unwrap_or(1280), meta.height.unwrap_or(720))
                } else {
                    (1280, 720)
                };
                if let Some(guard) = g.frame_guard.as_mut()
                    && !guard.check_frame(payload)
                {
                    return;
                }
                let frame = Frame {
                    jpeg: payload.to_vec(),
                    width,
                    height,
                    t: ts,
                    seq,
                    display: None,
                    changed: true,
                    diff: 0.0,
                    label: String::new(),
                    meta: Map::new(),
                };
                g.frame_ring.push(frame, Some(seq));
            }
            MEDIA_KIND_AUDIO_IN => {
                if payload.len() % 2 != 0 {
                    self.shared.lock().unwrap().send_error(
                        "bad_audio",
                        "PCM16 audio payload must have even byte length",
                        None,
                    );
                    return;
                }
                let live_tx = {
                    let g = self.shared.lock().unwrap();
                    if g.live_active {
                        g.live_audio_tx.clone()
                    } else {
                        None
                    }
                };
                if let Some(tx) = live_tx {
                    let _ = tx.send(payload.to_vec());
                    return;
                }

                let mut g = self.shared.lock().unwrap();
                if g.audio_buf.len() + payload.len() > MAX_AUDIO_BYTES {
                    let remain = MAX_AUDIO_BYTES.saturating_sub(g.audio_buf.len());
                    if remain > 0 {
                        let even = remain - (remain % 2);
                        g.audio_buf.extend_from_slice(&payload[..even]);
                    }
                    return;
                }
                g.audio_buf.extend_from_slice(payload);

                let early_enabled = EarlyMode::parse(Some(&self.hub.config.stt_early))
                    .map(|m| m.is_enabled(&self.hub.config.stt))
                    .unwrap_or(false);
                if early_enabled {
                    if g.early_voice.is_none() {
                        let stt = self.hub.build_stt();
                        g.early_voice = Some(EarlyVoicePipeline::new(stt, AUDIO_SAMPLE_RATE));
                    }
                    let snapshot = g.audio_buf.clone();
                    if let Some(early) = g.early_voice.as_mut() {
                        early.feed(payload, &snapshot);
                    }
                }
            }
            other => {
                debug!(kind = other, "ignoring unknown binary media kind");
            }
        }
    }

    async fn handle_audio_end(&mut self) {
        let (pcm, early) = {
            let mut g = self.shared.lock().unwrap();
            let pcm = std::mem::take(&mut g.audio_buf);
            let early = g.early_voice.take();
            (pcm, early)
        };
        if pcm.is_empty() || !heard_speech(&pcm, AUDIO_SAMPLE_RATE) {
            return;
        }
        let transcript = if let Some(mut ev_pipe) = early {
            ev_pipe.transcribe_utterance(&pcm).await
        } else {
            let stt = self.hub.build_stt();
            stt.transcribe(&pcm, AUDIO_SAMPLE_RATE)
                .await
                .map(|raw| clean_transcript(&raw))
        };

        match transcript {
            Ok(text) if !text.trim().is_empty() => {
                if is_stop(&text) {
                    self.cancel_active_task("stopped");
                    self.shared.lock().unwrap().send_say("Stopped.");
                } else {
                    self.start_task(text, false, false).await;
                }
            }
            Ok(_) => {}
            Err(e) => {
                self.shared.lock().unwrap().send_error(
                    "stt_failed",
                    format!("transcription failed: {e}"),
                    Some(true),
                );
            }
        }
    }

    async fn handle_control_cmd(&mut self, cmd: ControlCmd) {
        match cmd {
            ControlCmd::StartTask { text, mode } => {
                if let Some(m) = mode {
                    let mut g = self.shared.lock().unwrap();
                    g.mode = g.effective_mode(m, self.hub.config.drive_allowed);
                }
                self.start_task(text, false, false).await;
            }
            ControlCmd::CancelTask => {
                self.cancel_active_task("cancelled");
            }
            ControlCmd::SetMode {
                mode,
                drive_consent,
            } => {
                let mut g = self.shared.lock().unwrap();
                if let Some(c) = drive_consent {
                    g.drive_consent = c;
                }
                g.mode = g.effective_mode(mode, self.hub.config.drive_allowed);
                let label = format!("mode:{}", g.mode.as_str());
                g.send_label(&label, None);
            }
            ControlCmd::Say(text) => {
                self.shared.lock().unwrap().send_say(text);
            }
        }
    }

    fn cancel_active_task(&mut self, state: &str) {
        let mut g = self.shared.lock().unwrap();
        if let Some(active) = g.active_task.take() {
            active.killswitch.trigger(state);
            active.interrupted.notify_waiters();
            active.handle.abort();
            g.send_task_updated(active.task_id, state, active.title);
            g.send_label("idle", None);
        }
    }

    async fn start_task(&mut self, raw_text: String, _replay: bool, routine_only: bool) {
        // Resolve routine match if present.
        let effective_text = {
            let g = self.shared.lock().unwrap();
            if let Some(routine) = g.routines.match_text(&raw_text, routine_only) {
                routine.plan.request.clone()
            } else if routine_only {
                g.send_error(
                    "routine_not_found",
                    format!("no routine matched '{raw_text}'"),
                    None,
                );
                return;
            } else {
                raw_text
            }
        };

        // Cancel any previous running task before starting a new one.
        self.cancel_active_task("superseded");

        let provider = match self.hub.build_provider() {
            Ok(p) => p,
            Err(e) => {
                self.shared
                    .lock()
                    .unwrap()
                    .send_error("provider_error", e.to_string(), None);
                return;
            }
        };
        let decider = self.hub.build_decider();
        let task_id = self.hub.next_task_id();
        let killswitch = Arc::new(KillSwitch::default());
        let interrupted = Arc::new(Notify::new());

        let (mode, platform, ring, clock, confirmations, ax_table, ax_truncated, frontmost, pointer) = {
            let g = self.shared.lock().unwrap();
            (
                g.mode,
                g.platform.clone(),
                g.frame_ring.clone(),
                g.clock.clone(),
                g.confirmations,
                g.ax_table.clone(),
                g.ax_truncated,
                g.frontmost_app.clone(),
                g.pointer,
            )
        };

        let common_mode = wire_to_common_mode(mode);
        let mut brain_cfg = BrainConfig::from_freefall_config(&self.hub.config, common_mode);
        brain_cfg.platform = Some(platform.clone());

        let executor: Arc<dyn Executor> = Arc::new(WireExecutor {
            shared: Arc::clone(&self.shared),
            timeout: Duration::from_secs_f64(self.hub.config.app_response_timeout_s.max(0.5)),
            mode,
        });
        let confirm: Arc<dyn ConfirmHandler> = Arc::new(WireConfirmHandler {
            shared: Arc::clone(&self.shared),
            countdown_s: DEFAULT_CONFIRM_COUNTDOWN_S,
        });
        let observer: Arc<dyn LoopObserver> = Arc::new(WireObserver {
            shared: Arc::clone(&self.shared),
        });

        let mut gate_cfg = self.hub.config.clone();
        gate_cfg.confirmations = confirmations;
        let gate = Arc::new(SafetyGate::from_config(
            &gate_cfg,
            Some(&platform),
            decider.clone(),
            confirm,
            !mode.posts_nothing(),
        ));

        let mut planner = PlannerLoop::new(
            provider,
            decider,
            ring,
            executor,
            gate,
            clock,
            Arc::clone(&killswitch),
            brain_cfg,
        )
        .with_observer(observer);
        planner.interrupted = Arc::clone(&interrupted);
        planner.frontmost_app = frontmost;
        planner.cursor_px = Some((pointer.0 as i64, pointer.1 as i64));
        if let Some(tbl) = ax_table {
            let lines: Vec<String> = tbl.lines().map(str::to_string).collect();
            planner.elements = Some(Elements::default());
            planner.element_lines = lines;
            planner.elements_truncated = ax_truncated;
        }

        let title = effective_text.clone();
        {
            let g = self.shared.lock().unwrap();
            g.send_task_updated(task_id, "running", &title);
            g.send_label("working", Some(title.clone()));
        }

        let shared_for_task = Arc::clone(&self.shared);
        let title_for_task = title.clone();
        let handle = tokio::spawn(async move {
            let summary = planner.run(&effective_text).await;
            let mut g = shared_for_task.lock().unwrap();
            if !summary.summary.is_empty() {
                g.send_say(&summary.summary);
            }
            if let Some(err) = &summary.error {
                g.send_error("task_error", err.clone(), None);
            }
            g.send_task_updated(task_id, &summary.status, &title_for_task);
            g.send_label("idle", None);
            if g.active_task.as_ref().is_some_and(|t| t.task_id == task_id) {
                g.active_task = None;
            }
        });

        self.shared.lock().unwrap().active_task = Some(ActiveTask {
            task_id,
            title,
            killswitch,
            interrupted,
            handle,
        });
    }

    async fn start_live(&mut self, provider: Option<String>, speak: bool) {
        self.stop_live();
        let spec = provider.unwrap_or_else(|| self.hub.config.live_provider.clone());
        let backend = match create_live_backend(&spec, &self.hub.config, speak) {
            Ok(b) => b,
            Err(e) => {
                self.shared.lock().unwrap().send_event(
                    ev::LIVE_STATE,
                    &LiveState {
                        on: false,
                        provider: Some(spec),
                        fps: None,
                        audio_rate: None,
                        error: Some(e.to_string()),
                    },
                );
                return;
            }
        };

        let (clock, ring, is_windows) = {
            let g = self.shared.lock().unwrap();
            (g.clock.clone(), g.frame_ring.clone(), g.platform == "windows")
        };

        let bridge: Arc<dyn LiveSessionBridge> = Arc::new(WireLiveBridge {
            shared: Arc::clone(&self.shared),
            hub: Arc::clone(&self.hub),
            clock,
            ring: ring.clone(),
        });
        let decider = self.hub.build_decider();
        let resolver = Arc::new(Resolver::new(None, decider.clone(), None, ring));
        let agent = Arc::new(LiveAgent::new(bridge, backend, resolver, decider, speak));

        if let Err(e) = agent.connect(is_windows).await {
            self.shared.lock().unwrap().send_event(
                ev::LIVE_STATE,
                &LiveState {
                    on: false,
                    provider: Some(spec),
                    fps: None,
                    audio_rate: None,
                    error: Some(e.to_string()),
                },
            );
            return;
        }

        let (audio_tx, mut audio_rx) = mpsc::unbounded_channel::<Vec<u8>>();
        let shared = Arc::clone(&self.shared);
        let task = tokio::spawn(async move {
            while let Some(pcm) = audio_rx.recv().await {
                if let Err(e) = agent.feed_audio(&pcm).await {
                    shared
                        .lock()
                        .unwrap()
                        .send_error("live_error", e.to_string(), None);
                    break;
                }
            }
        });

        let mut g = self.shared.lock().unwrap();
        g.live_active = true;
        g.live_audio_tx = Some(audio_tx);
        g.live_task = Some(task);
        g.send_event(
            ev::LIVE_STATE,
            &LiveState {
                on: true,
                provider: Some(spec),
                fps: Some(self.hub.config.fps),
                audio_rate: Some(AUDIO_SAMPLE_RATE),
                error: None,
            },
        );
    }

    fn stop_live(&mut self) {
        let mut g = self.shared.lock().unwrap();
        let was_active = g.live_active;
        g.live_active = false;
        g.live_audio_tx = None;
        if let Some(t) = g.live_task.take() {
            t.abort();
        }
        if was_active {
            g.send_event(
                ev::LIVE_STATE,
                &LiveState {
                    on: false,
                    provider: None,
                    fps: None,
                    audio_rate: None,
                    error: None,
                },
            );
        }
    }

    fn shutdown(&mut self) {
        self.stop_live();
        self.cancel_active_task("disconnected");
    }
}

// ---------------------------------------------------------------------------
// Axum router & WebSocket upgrade handler
// ---------------------------------------------------------------------------

/// Build the `axum::Router` serving `/v1/session`.
pub fn build_router(hub: Arc<Hub>) -> Router {
    Router::new()
        .route(SESSION_PATH, get(ws_upgrade))
        .with_state(hub)
}

async fn ws_upgrade(ws: WebSocketUpgrade, State(hub): State<Arc<Hub>>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, hub))
}

async fn handle_socket(socket: WebSocket, hub: Arc<Hub>) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<OutboundMsg>();
    let (control_tx, mut control_rx) = mpsc::unbounded_channel::<ControlCmd>();

    let mut session = BrainSession::new(Arc::clone(&hub), out_tx);
    let session_id = session.session_id();
    hub.register_session(SessionHandle {
        session_id: session_id.clone(),
        control_tx,
    });

    let writer = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            let frame = match msg {
                OutboundMsg::Text(t) => WsMessage::Text(t.into()),
                OutboundMsg::Binary(b) => WsMessage::Binary(b.into()),
            };
            if ws_tx.send(frame).await.is_err() {
                break;
            }
        }
    });

    loop {
        tokio::select! {
            ws_item = ws_rx.next() => {
                match ws_item {
                    Some(Ok(WsMessage::Text(text))) => {
                        session.handle_text(text.as_str()).await;
                    }
                    Some(Ok(WsMessage::Binary(data))) => {
                        session.handle_binary(&data).await;
                    }
                    Some(Ok(WsMessage::Close(_))) | None => break,
                    Some(Ok(_)) => {}
                    Some(Err(e)) => {
                        debug!(error = %e, "websocket receive error");
                        break;
                    }
                }
            }
            ctrl = control_rx.recv() => {
                if let Some(cmd) = ctrl {
                    session.handle_control_cmd(cmd).await;
                }
            }
        }
    }

    session.shutdown();
    hub.unregister_session(&session_id);
    writer.abort();
}

// ---------------------------------------------------------------------------
// Public entry points: serve, serve_with_hub, run_once
// ---------------------------------------------------------------------------

/// Bind and serve the loopback-only WebSocket Brain Server at `ws://{host}:{port}/v1/session`.
///
/// Refuses non-loopback hosts so the unencrypted local control socket can never
/// be exposed on a LAN or public interface.
pub async fn serve(config: FreefallConfig, host: &str, port: u16) -> Result<()> {
    if !is_loopback(Some(host)) {
        bail!(
            "refusing to bind brain server to non-loopback host '{host}'; only 127.0.0.1 / ::1 / localhost are allowed"
        );
    }
    let addr: SocketAddr = if host.eq_ignore_ascii_case("localhost") {
        format!("127.0.0.1:{port}").parse()
    } else {
        format!("{host}:{port}").parse()
    }
    .with_context(|| format!("invalid bind address '{host}:{port}'"))?;

    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    info!(%addr, path = SESSION_PATH, "freefall brain server listening");
    let hub = Arc::new(Hub::new(config));
    serve_with_hub(hub, listener).await
}

/// Serve using a pre-bound `TcpListener` and `Arc<Hub>` (ideal for integration tests).
pub async fn serve_with_hub(hub: Arc<Hub>, listener: TcpListener) -> Result<()> {
    let app = build_router(hub);
    axum::serve(listener, app)
        .await
        .context("brain server exited with error")
}

/// Execute a single one-shot task locally against `config` and return its [`RunSummary`].
pub async fn run_once(config: FreefallConfig, text: &str, mode: Mode) -> Result<RunSummary> {
    let provider = {
        let pc = provider_config_from_freefall(&config, &config.provider);
        create_provider(&config.provider, &pc)
            .map_err(|e| anyhow!("failed to create provider '{}': {e}", config.provider))?
    };
    let decider = {
        let spec = config.decider.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("off") || spec.eq_ignore_ascii_case("none")
        {
            None
        } else {
            let pc = provider_config_from_freefall(&config, spec);
            create_decider(spec, &pc).ok()
        }
    };
    run_once_with_provider(config, text, mode, provider, decider).await
}

/// One-shot execution helper with injectable `PlannerProvider` and `Decider`.
pub async fn run_once_with_provider(
    config: FreefallConfig,
    text: &str,
    mode: Mode,
    provider: Arc<dyn PlannerProvider>,
    decider: Option<Arc<dyn Decider>>,
) -> Result<RunSummary> {
    let clock = SessionClock::new();
    let ring = FrameRing::new(config.ring_size.max(1));
    ring.push(
        Frame {
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
            width: 1280,
            height: 720,
            t: clock.now(),
            seq: 1,
            display: None,
            changed: true,
            diff: 0.0,
            label: String::new(),
            meta: Map::new(),
        },
        Some(1),
    );

    let common_mode = wire_to_common_mode(mode);
    let brain_cfg = BrainConfig::from_freefall_config(&config, common_mode);
    let executor: Arc<dyn Executor> = Arc::new(DryRunExecutor::new(clock.clone()));
    let confirm: Arc<dyn ConfirmHandler> = Arc::new(StaticConfirmHandler::deny_all());
    let gate = Arc::new(SafetyGate::from_config(
        &config,
        None,
        decider.clone(),
        confirm,
        false,
    ));
    let killswitch = Arc::new(KillSwitch::default());

    let mut planner = PlannerLoop::new(
        provider, decider, ring, executor, gate, clock, killswitch, brain_cfg,
    );
    Ok(planner.run(text).await)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_brain_providers::providers::fake::FakeProvider;
    use freefall_protocol::brain::{RoutineAction, RoutinePlan, RoutineStep};
    use freefall_protocol::{BrainEvent, Envelope};
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::Message as ClientWsMsg;

    fn make_routine(name: &str, request: &str) -> Routine {
        Routine {
            name: name.to_string(),
            plan: RoutinePlan {
                request: request.to_string(),
                target: "Safari".to_string(),
                steps: vec![RoutineStep {
                    action: RoutineAction::Plan,
                    role: None,
                    label: None,
                    word: None,
                }],
            },
        }
    }

    #[test]
    fn owner_proof_and_nonce_validation() {
        assert!(!validate_owner_nonce("short"));
        assert!(!validate_owner_nonce(&"a".repeat(31)));
        assert!(validate_owner_nonce(&"a".repeat(32)));
        assert!(!validate_owner_nonce(&format!("{}!", "a".repeat(32))));

        let token = "super-secret-token";
        let nonce = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345";
        let app_proof = compute_owner_proof(token, OWNER_APP_ROLE, nonce);
        let brain_proof = compute_owner_proof(token, OWNER_BRAIN_ROLE, nonce);
        assert_eq!(app_proof.len(), 64);
        assert_ne!(app_proof, brain_proof);

        let hub = Hub::with_owner_token(FreefallConfig::default(), Some(token.to_string()));
        let verified = hub
            .verify_owner(Some(nonce), Some(&app_proof))
            .expect("valid proof");
        assert_eq!(verified.as_deref(), Some(brain_proof.as_str()));
        // Replay must fail.
        assert!(hub.verify_owner(Some(nonce), Some(&app_proof)).is_err());
        // Bad proof must fail.
        let nonce2 = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";
        assert!(hub.verify_owner(Some(nonce2), Some(&app_proof)).is_err());
    }

    #[test]
    fn binary_media_roundtrip() {
        let payload = b"jpeg-bytes-here";
        let encoded = encode_binary_media(MEDIA_KIND_FRAME, 12.5, 42, payload);
        assert_eq!(encoded.len(), BINARY_HEADER_LEN + payload.len());
        let (kind, ts, seq, body) = decode_binary_media(&encoded).unwrap();
        assert_eq!(kind, MEDIA_KIND_FRAME);
        assert!((ts - 12.5).abs() < 1e-9);
        assert_eq!(seq, 42);
        assert_eq!(body, payload);
        assert!(decode_binary_media(&[1, 2, 3]).is_err());
    }

    #[test]
    fn routine_catalog_matching() {
        let mut cat = RoutineCatalog::new();
        let n = cat.set(vec![
            make_routine("Morning   Check", "open mail and calendar"),
            make_routine("bad\nname", "ignored"),
        ]);
        assert_eq!(n, 1);
        assert_eq!(cat.names(), vec!["Morning   Check"]);
        assert_eq!(
            cat.match_text("run morning check.", false)
                .unwrap()
                .plan
                .request,
            "open mail and calendar"
        );
        assert_eq!(
            cat.match_text("morning check", true)
                .unwrap()
                .plan
                .request,
            "open mail and calendar"
        );
        assert!(cat.match_text("morning check", false).is_none());
    }

    #[tokio::test]
    async fn serve_rejects_non_loopback() {
        let err = serve(FreefallConfig::default(), "0.0.0.0", 0)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("non-loopback"));
    }

    #[tokio::test]
    async fn run_once_executes_dry_run_with_fake_provider() {
        let provider = Arc::new(FakeProvider::new("fake", vec![
            "click 320 240\ndone \"clicked ok\"".to_string(),
        ]));
        let mut cfg = FreefallConfig::default();
        cfg.dry_run = true;
        let summary =
            run_once_with_provider(cfg, "click the ok button", Mode::DryRun, provider, None)
                .await
                .unwrap();
        assert_eq!(summary.status, "done");
        assert_eq!(summary.summary, "clicked ok");
        assert_eq!(summary.commands, 1);
        assert!(summary.dry_run);
    }

    #[tokio::test]
    async fn live_loopback_ws_handshake_and_dry_run_task() {
        let token = "test-owner-token-123";
        let nonce = "0123456789abcdef0123456789abcdef";
        let app_proof = compute_owner_proof(token, OWNER_APP_ROLE, nonce);
        let expected_brain_proof = compute_owner_proof(token, OWNER_BRAIN_ROLE, nonce);

        let provider = Arc::new(FakeProvider::new("fake", vec![
            "click 400 300\ndone \"pressed submit\"".to_string(),
        ]));
        let mut cfg = FreefallConfig::default();
        cfg.decider = "off".to_string();
        cfg.stt = "fake:click submit".to_string();

        let hub = Arc::new(
            Hub::with_owner_token(cfg, Some(token.to_string())).with_provider(provider),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_hub = Arc::clone(&hub);
        let server_task = tokio::spawn(async move {
            let _ = serve_with_hub(server_hub, listener).await;
        });

        let url = format!("ws://{addr}{SESSION_PATH}");
        let (mut ws, _) = connect_async(&url).await.expect("ws connect");

        // 1. Handshake with owner_proof
        let create_env = Envelope {
            kind: ev::SESSION_CREATE.to_string(),
            id: Some("c1".to_string()),
            session: None,
            ts: 0.1,
            data: json!({
                "client": "freefall-test/1.0",
                "modes": ["dry-run", "guide"],
                "mode": "dry-run",
                "owner_nonce": nonce,
                "owner_proof": app_proof,
            }),
        };
        ws.send(ClientWsMsg::Text(
            serde_json::to_string(&create_env).unwrap().into(),
        ))
        .await
        .unwrap();

        let first = ws.next().await.unwrap().unwrap();
        let ClientWsMsg::Text(first_txt) = first else {
            panic!("expected session.created text frame");
        };
        let BrainEvent::SessionCreated(sc) = BrainEvent::parse(&first_txt).unwrap() else {
            panic!("expected SessionCreated");
        };
        assert_eq!(
            sc.owner_proof.as_deref(),
            Some(expected_brain_proof.as_str())
        );
        assert_eq!(hub.active_session_ids().len(), 1);

        // 2. Send binary JPEG frame into the FrameRing
        let jpeg_frame = encode_binary_media(MEDIA_KIND_FRAME, 0.2, 1, &[0xFF, 0xD8, 0xFF, 0xD9]);
        ws.send(ClientWsMsg::Binary(jpeg_frame.into()))
            .await
            .unwrap();

        // 3. Register a routine via routines.set
        let routines_env = Envelope {
            kind: ev::ROUTINES_SET.to_string(),
            id: Some("c2".to_string()),
            session: Some(sc.session.clone()),
            ts: 0.3,
            data: json!({
                "routines": [{
                    "name": "Submit Form",
                    "plan": {
                        "request": "click the submit button",
                        "target": "Browser",
                        "steps": [{"action": "plan"}]
                    }
                }]
            }),
        };
        ws.send(ClientWsMsg::Text(
            serde_json::to_string(&routines_env).unwrap().into(),
        ))
        .await
        .unwrap();

        // 4. Trigger dry-run task via input.text.append matching routine
        let text_env = Envelope {
            kind: ev::INPUT_TEXT_APPEND.to_string(),
            id: Some("c3".to_string()),
            session: Some(sc.session.clone()),
            ts: 0.4,
            data: json!({ "text": "run submit form" }),
        };
        ws.send(ClientWsMsg::Text(
            serde_json::to_string(&text_env).unwrap().into(),
        ))
        .await
        .unwrap();

        // Collect events until task.updated(done)
        let mut saw_commands = false;
        let mut saw_say = false;
        let mut saw_done = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline && !saw_done {
            let msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
                .await
                .expect("ws recv timeout")
                .unwrap()
                .unwrap();
            if let ClientWsMsg::Text(t) = msg {
                match BrainEvent::parse(&t).unwrap() {
                    BrainEvent::Commands(cmds) => {
                        assert_eq!(cmds.cmds.len(), 1);
                        assert_eq!(cmds.cmds[0].line, "click 400 300");
                        assert_eq!(cmds.cmds[0].mode, Some(Mode::DryRun));
                        saw_commands = true;
                    }
                    BrainEvent::Say(s) => {
                        if s.text.contains("pressed submit") {
                            saw_say = true;
                        }
                    }
                    BrainEvent::TaskUpdated(tu) => {
                        if tu.state == "done" {
                            saw_done = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_commands, "expected computer.commands event");
        assert!(saw_say, "expected say event");
        assert!(saw_done, "expected task.updated(done) event");

        // 5. Verify MCP local control bridge against the active session
        let ping = hub.handle_control_request(&json!({"id": 1, "method": "ping"}));
        assert_eq!(ping["ok"], true);
        let mode_resp = hub.handle_control_request(&json!({
            "id": 2,
            "method": "mode.set",
            "params": { "session": sc.session, "mode": "guide" }
        }));
        assert_eq!(mode_resp["ok"], true);
        assert_eq!(mode_resp["result"]["mode"], "guide");

        let _ = ws.close(None).await;
        server_task.abort();
    }
}
