//! JSON-RPC 2.0 MCP server (stdio + Streamable HTTP on `127.0.0.1:8766`),
//! constant-time Bearer authentication, `Bridge` control-socket client, and all
//! Freefall MCP tools.
//!
//! Port of `freefall/mcp/__init__.py`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, routing::post};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::Sha256;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
#[cfg(windows)]
use tokio::net::TcpStream;

type HmacSha256 = Hmac<Sha256>;

pub const MCP_TOKEN_ENV: &str = "FREEFALL_MCP_TOKEN";
pub const DEFAULT_BRAIN_PORT: u16 = 8765;
pub const DEFAULT_MCP_HTTP: &str = "127.0.0.1:8766";
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

pub const SUPPORTED_MODES: &[&str] = &["dry-run", "background", "drive", "guide"];

#[derive(Debug, Error)]
pub enum McpError {
    #[error("Set FREEFALL_MCP_TOKEN to a random token (32+ printable ASCII characters, no spaces)")]
    InvalidToken,
    #[error("MCP HTTP requires 127.0.0.1")]
    NonLoopbackHost,
    #[error("invalid MCP bind address '{0}' (expected 127.0.0.1:PORT)")]
    InvalidBindAddress(String),
    #[error("~/.freefall must be private (0700)")]
    InsecureSocketDir,
    #[error("no running Freefall brain on control channel ({0}); start one with `freefall serve`")]
    NoBrain(String),
    #[error("{0}")]
    Bridge(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Validate `FREEFALL_MCP_TOKEN`: >= 32 printable ASCII characters, no spaces.
pub fn validate_mcp_token(token: &str) -> Result<(), McpError> {
    if token.len() < 32 || !token.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
        return Err(McpError::InvalidToken);
    }
    Ok(())
}

/// Constant-time byte-slice equality using HMAC-SHA256 verification.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    const KEY: &[u8] = b"freefall-mcp-constant-time-eq-v1";
    let mut mac_a = HmacSha256::new_from_slice(KEY).expect("HMAC accepts any key size");
    mac_a.update(a);
    let tag_a = mac_a.finalize().into_bytes();

    let mut mac_b = HmacSha256::new_from_slice(KEY).expect("HMAC accepts any key size");
    mac_b.update(b);
    mac_b.verify_slice(&tag_a).is_ok() && a.len() == b.len()
}

/// Control-channel path for a local brain listening on `port`.
///
/// POSIX: `~/.freefall/control-<port>.sock` (enforces `0700` directory).
/// Windows: `~/.freefall/control-<port>.json`.
pub fn socket_path(port: u16) -> Result<PathBuf, McpError> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    socket_path_in(&home.join(".freefall"), port)
}

pub fn socket_path_in(directory: &Path, port: u16) -> Result<PathBuf, McpError> {
    #[cfg(windows)]
    {
        std::fs::create_dir_all(directory)?;
        Ok(directory.join(format!("control-{port}.json")))
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        if !directory.exists() {
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(directory)?;
        }
        let mut info = std::fs::metadata(directory)?;
        let mode = info.mode() & 0o777;
        // Safety: tighten group/other read bits if owned by current process and not group/world-writable.
        if (mode & 0o077) != 0 && (mode & 0o022) == 0 {
            std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700))?;
            info = std::fs::metadata(directory)?;
        }
        if (info.mode() & 0o077) != 0 {
            return Err(McpError::InsecureSocketDir);
        }
        Ok(directory.join(format!("control-{port}.sock")))
    }
}

/// Backend abstraction behind [`Bridge`] (real control socket in production, mockable in tests).
#[async_trait]
pub trait BridgeBackend: Send + Sync {
    async fn call(&self, op: &str, args: Map<String, Value>) -> Result<Value, McpError>;
}

/// Control-socket client talking to a running `freefall serve` brain.
#[derive(Clone)]
pub struct Bridge {
    custom_backend: Option<Arc<dyn BridgeBackend>>,
    socket_override: Option<PathBuf>,
    port: u16,
}

impl Default for Bridge {
    fn default() -> Self {
        let port = std::env::var("FREEFALL_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(DEFAULT_BRAIN_PORT);
        Self::new(port)
    }
}

impl Bridge {
    pub fn new(port: u16) -> Self {
        Self {
            custom_backend: None,
            socket_override: None,
            port,
        }
    }

    pub fn with_socket_path(path: PathBuf) -> Self {
        Self {
            custom_backend: None,
            socket_override: Some(path),
            port: DEFAULT_BRAIN_PORT,
        }
    }

    pub fn with_backend(backend: Arc<dyn BridgeBackend>) -> Self {
        Self {
            custom_backend: Some(backend),
            socket_override: None,
            port: DEFAULT_BRAIN_PORT,
        }
    }

    pub async fn call(&self, op: &str, args: Map<String, Value>) -> Result<Value, McpError> {
        if let Some(backend) = &self.custom_backend {
            return backend.call(op, args).await;
        }
        let path = match &self.socket_override {
            Some(p) => p.clone(),
            None => socket_path(self.port)?,
        };
        call_control_socket(&path, op, args).await
    }
}

async fn call_control_socket(
    path: &Path,
    op: &str,
    mut args: Map<String, Value>,
) -> Result<Value, McpError> {
    args.insert("op".into(), Value::String(op.to_string()));

    #[cfg(unix)]
    {
        use tokio::net::UnixStream;
        let stream = UnixStream::connect(path).await.map_err(|e| {
            // TODO(wire-runtime): fall back to an in-process freefall_brain_runtime::Session
            // when no control socket is listening.
            McpError::NoBrain(format!("{}: {e}", path.display()))
        })?;
        exchange_json_line(stream, Value::Object(args)).await
    }

    #[cfg(windows)]
    {
        let text = std::fs::read_to_string(path)
            .map_err(|e| McpError::NoBrain(format!("{}: {e}", path.display())))?;
        let ep: Value = serde_json::from_str(&text)
            .map_err(|e| McpError::NoBrain(format!("malformed endpoint: {e}")))?;
        let port = ep
            .get("port")
            .and_then(Value::as_u64)
            .ok_or_else(|| McpError::NoBrain("missing endpoint port".into()))?
            as u16;
        let token = ep
            .get("token")
            .and_then(Value::as_str)
            .ok_or_else(|| McpError::NoBrain("missing endpoint token".into()))?;
        args.insert("token".into(), Value::String(token.to_string()));
        let stream = tokio::time::timeout(
            Duration::from_secs(5),
            TcpStream::connect(("127.0.0.1", port)),
        )
        .await
        .map_err(|_| McpError::NoBrain("control socket timeout".into()))?
        .map_err(|e| McpError::NoBrain(e.to_string()))?;
        exchange_json_line(stream, Value::Object(args)).await
    }
}

async fn exchange_json_line<S>(stream: S, request: Value) -> Result<Value, McpError>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let (read_half, mut write_half) = tokio::io::split(stream);
    let mut payload = serde_json::to_vec(&request)
        .map_err(|e| McpError::Bridge(format!("failed to encode request: {e}")))?;
    payload.push(b'\n');
    write_half.write_all(&payload).await?;
    write_half.flush().await?;

    let mut reader = BufReader::new(read_half);
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(30), reader.read_line(&mut line))
        .await
        .map_err(|_| McpError::Bridge("control channel timed out waiting for reply".into()))??;
    if n == 0 {
        return Err(McpError::Bridge("control channel closed without reply".into()));
    }
    let resp: Value = serde_json::from_str(&line)
        .map_err(|e| McpError::Bridge(format!("invalid control channel reply: {e}")))?;
    if let Some(err) = resp.get("error").and_then(Value::as_str) {
        return Err(McpError::Bridge(err.to_string()));
    }
    if let Some(val) = resp.get("value") {
        return Ok(val.clone());
    }
    Ok(Value::Null)
}

// ------------------------------------------------------------------ Decision input type

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionArg {
    pub name: String,
    pub kind: String,
    pub instructions: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub levels: Option<u32>,
}

impl DecisionArg {
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.kind.as_str(), "predicate" | "choice" | "score") {
            return Err(format!(
                "invalid decision kind '{}'; expected predicate, choice, or score",
                self.kind
            ));
        }
        if let Some(lv) = self.levels
            && !(2..=10).contains(&lv)
        {
            return Err(format!("levels must be between 2 and 10, got {lv}"));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ MCP Server

/// Freefall JSON-RPC 2.0 MCP server.
pub struct McpServer {
    pub bridge: Bridge,
}

impl McpServer {
    pub fn new(bridge: Bridge) -> Self {
        Self { bridge }
    }

    /// Return the static list of all 9 Freefall MCP tool definitions.
    pub fn tool_definitions() -> Vec<Value> {
        vec![
            json!({
                "name": "freefall_observe",
                "description": "Return the latest JPEG, frame sequence, mode, label and task states.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }),
            json!({
                "name": "freefall_run_task",
                "description": "Start a task in `mode`, or in the app's current mode (Background by default; dry-run without the app). Poll freefall_task_status with task_id. Drive needs explicit app consent.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string" },
                        "mode": { "type": ["string", "null"], "enum": ["dry-run", "background", "drive", "guide", null] },
                        "provider": { "type": ["string", "null"] },
                        "decider": { "type": ["string", "null"] }
                    },
                    "required": ["text"]
                }
            }),
            json!({
                "name": "freefall_task_status",
                "description": "Look up one task by the numeric task_id freefall_run_task returned, as `id`: its state, notes and outcome (\"needs_input\", \"completed\", \"stopped\", or null while running).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "integer" }
                    },
                    "required": ["id"]
                }
            }),
            json!({
                "name": "freefall_tasks",
                "description": "List this session's active, queued, done and stopped tasks.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }),
            json!({
                "name": "freefall_act",
                "description": "Run validated command lines in order through safety in the current mode. Coordinates are JPEG pixels.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "lines": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["lines"]
                }
            }),
            json!({
                "name": "freefall_point",
                "description": "Hand one short mouse step, e.g. 'Click the \"Apply\" button', to the pointer lane (Dexter). Needs FREEFALL_POINTER and a client capturing one target app.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instruction": { "type": "string" }
                    },
                    "required": ["instruction"]
                }
            }),
            json!({
                "name": "freefall_decide",
                "description": "Ask predicate, choice (options) or score (levels) questions about the screen without acting.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "questions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" },
                                    "kind": { "type": "string", "enum": ["predicate", "choice", "score"] },
                                    "instructions": { "type": "string" },
                                    "options": { "type": ["array", "null"], "items": { "type": "string" } },
                                    "levels": { "type": ["integer", "null"], "minimum": 2, "maximum": 10 }
                                },
                                "required": ["name", "kind", "instructions"]
                            }
                        }
                    },
                    "required": ["questions"]
                }
            }),
            json!({
                "name": "freefall_stop",
                "description": "Cancel the current task and pending commands. A fresh frame is required to resume.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }),
            json!({
                "name": "freefall_set_mode",
                "description": "Select a supported input mode while idle. Only the app can grant drive consent.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["dry-run", "background", "drive", "guide"] }
                    },
                    "required": ["mode"]
                }
            }),
        ]
    }

    /// Dispatch one JSON-RPC 2.0 request object. Returns `None` for notifications.
    pub async fn handle_request(&self, req: Value) -> Option<Value> {
        let Some(obj) = req.as_object() else {
            return Some(jsonrpc_error(Value::Null, -32600, "Invalid Request"));
        };
        let id = obj.get("id").cloned();
        let is_notification = id.is_none();
        let resp_id = id.unwrap_or(Value::Null);

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(jsonrpc_error(resp_id, -32600, "jsonrpc must be '2.0'"));
        }
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(jsonrpc_error(resp_id, -32600, "missing method"));
        };
        let params = obj
            .get("params")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "freefall",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            "notifications/initialized" | "notifications/cancelled" => {
                return None;
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": Self::tool_definitions() })),
            "tools/call" => self.handle_tool_call(params).await,
            _ => Err((-32601, format!("Method not found: {method}"))),
        };

        if is_notification {
            return None;
        }
        match result {
            Ok(val) => Some(json!({
                "jsonrpc": "2.0",
                "id": resp_id,
                "result": val
            })),
            Err((code, msg)) => Some(jsonrpc_error(resp_id, code, &msg)),
        }
    }

    async fn handle_tool_call(&self, params: Value) -> Result<Value, (i32, String)> {
        let Some(obj) = params.as_object() else {
            return Err((-32602, "params must be an object".into()));
        };
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            return Err((-32602, "missing tool name".into()));
        };
        let args = obj
            .get("arguments")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();

        match self.dispatch_tool(name, args).await {
            Ok(content) => Ok(json!({
                "content": content,
                "isError": false
            })),
            Err(err) => Ok(json!({
                "content": [{ "type": "text", "text": err }],
                "isError": true
            })),
        }
    }

    async fn dispatch_tool(
        &self,
        name: &str,
        args: Map<String, Value>,
    ) -> Result<Vec<Value>, String> {
        match name {
            "freefall_observe" => {
                let mut data = self
                    .bridge
                    .call("observe", Map::new())
                    .await
                    .map_err(|e| e.to_string())?;
                let jpeg = data
                    .as_object_mut()
                    .and_then(|o| o.remove("jpeg"))
                    .and_then(|v| v.as_str().map(str::to_string))
                    .ok_or_else(|| "observe reply missing jpeg".to_string())?;
                let meta = serde_json::to_string(&data).unwrap_or_else(|_| "{}".into());
                Ok(vec![
                    json!({ "type": "text", "text": meta }),
                    json!({ "type": "image", "data": jpeg, "mimeType": "image/jpeg" }),
                ])
            }
            "freefall_run_task" => {
                let text = args
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "freefall_run_task requires 'text'".to_string())?;
                if let Some(mode) = args.get("mode").and_then(Value::as_str)
                    && !SUPPORTED_MODES.contains(&mode)
                {
                    return Err(format!("unsupported mode '{mode}'"));
                }
                let mut call_args = Map::new();
                call_args.insert("text".into(), json!(text));
                call_args.insert("mode".into(), args.get("mode").cloned().unwrap_or(Value::Null));
                call_args.insert(
                    "provider".into(),
                    args.get("provider").cloned().unwrap_or(Value::Null),
                );
                call_args.insert(
                    "decider".into(),
                    args.get("decider").cloned().unwrap_or(Value::Null),
                );
                let val = self
                    .bridge
                    .call("run_task", call_args)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            "freefall_task_status" => {
                let id = args
                    .get("id")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| "freefall_task_status requires integer 'id'".to_string())?;
                let mut call_args = Map::new();
                call_args.insert("id".into(), json!(id));
                let val = self
                    .bridge
                    .call("task_status", call_args)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            "freefall_tasks" => {
                let val = self
                    .bridge
                    .call("tasks", Map::new())
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            "freefall_act" => {
                let lines = args
                    .get("lines")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "freefall_act requires string array 'lines'".to_string())?;
                if !lines.iter().all(Value::is_string) {
                    return Err("freefall_act 'lines' must contain only strings".into());
                }
                let mut call_args = Map::new();
                call_args.insert("lines".into(), Value::Array(lines.clone()));
                let val = self
                    .bridge
                    .call("act", call_args)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            "freefall_point" => {
                let raw = args
                    .get("instruction")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if raw.is_empty() {
                    return Err(
                        "point needs an instruction, e.g. 'Click the \"Apply\" button'".into(),
                    );
                }
                let quoted = raw.replace('\\', "\\\\").replace('"', "\\\"");
                let mut call_args = Map::new();
                call_args.insert("lines".into(), json!([format!("point \"{quoted}\"")]));
                let val = self
                    .bridge
                    .call("act", call_args)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            "freefall_decide" => {
                let raw_q = args
                    .get("questions")
                    .cloned()
                    .ok_or_else(|| "freefall_decide requires 'questions'".to_string())?;
                let questions: Vec<DecisionArg> = serde_json::from_value(raw_q)
                    .map_err(|e| format!("invalid questions: {e}"))?;
                for q in &questions {
                    q.validate()?;
                }
                let mut call_args = Map::new();
                call_args.insert(
                    "questions".into(),
                    serde_json::to_value(&questions).unwrap_or_else(|_| json!([])),
                );
                let val = self
                    .bridge
                    .call("decide", call_args)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            "freefall_stop" => {
                let val = self
                    .bridge
                    .call("stop", Map::new())
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            "freefall_set_mode" => {
                let mode = args
                    .get("mode")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "freefall_set_mode requires 'mode'".to_string())?;
                if !SUPPORTED_MODES.contains(&mode) {
                    return Err(format!("unsupported mode '{mode}'"));
                }
                let mut call_args = Map::new();
                call_args.insert("mode".into(), json!(mode));
                let val = self
                    .bridge
                    .call("set_mode", call_args)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(vec![text_content(&val)])
            }
            other => Err(format!("unknown tool: {other}")),
        }
    }
}

fn text_content(val: &Value) -> Value {
    json!({
        "type": "text",
        "text": serde_json::to_string(val).unwrap_or_else(|_| "null".into())
    })
}

fn jsonrpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

// ------------------------------------------------------------------ Transports

/// Run the MCP server over newline-delimited JSON-RPC 2.0 on stdio.
pub async fn run_stdio(server: Arc<McpServer>) -> Result<(), McpError> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();
    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => server.handle_request(req).await,
            Err(e) => Some(jsonrpc_error(Value::Null, -32700, &format!("Parse error: {e}"))),
        };
        if let Some(reply) = resp {
            let mut bytes = serde_json::to_vec(&reply)
                .map_err(|e| McpError::Bridge(e.to_string()))?;
            bytes.push(b'\n');
            stdout.write_all(&bytes).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}

#[derive(Clone)]
struct HttpState {
    server: Arc<McpServer>,
    expected_auth: Arc<Vec<u8>>,
}

/// Build the Streamable HTTP `axum::Router` protected by constant-time Bearer auth.
pub fn build_http_router(server: Arc<McpServer>, token: &str) -> Result<Router, McpError> {
    validate_mcp_token(token)?;
    let state = HttpState {
        server,
        expected_auth: Arc::new(format!("Bearer {token}").into_bytes()),
    };
    Ok(Router::new()
        .route("/mcp", post(http_mcp_handler))
        .route("/", post(http_mcp_handler))
        .with_state(state))
}

async fn http_mcp_handler(
    State(state): State<HttpState>,
    headers: HeaderMap,
    body: String,
) -> Response {
    let auth_values: Vec<&HeaderValue> = headers.get_all(header::AUTHORIZATION).iter().collect();
    if auth_values.len() != 1
        || !constant_time_eq(auth_values[0].as_bytes(), &state.expected_auth)
    {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
        )
            .into_response();
    }

    let req = match serde_json::from_str::<Value>(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::OK,
                Json(jsonrpc_error(Value::Null, -32700, &format!("Parse error: {e}"))),
            )
                .into_response();
        }
    };

    match state.server.handle_request(req).await {
        Some(reply) => (StatusCode::OK, Json(reply)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

/// Parse `host:port` for `--http`, strictly requiring `127.0.0.1`.
pub fn parse_http_bind(bind: &str) -> Result<(String, u16), McpError> {
    let (host, port_str) = bind
        .rsplit_once(':')
        .ok_or_else(|| McpError::InvalidBindAddress(bind.to_string()))?;
    if host != "127.0.0.1" {
        return Err(McpError::NonLoopbackHost);
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| McpError::InvalidBindAddress(bind.to_string()))?;
    Ok((host.to_string(), port))
}

/// Run the MCP server over Streamable HTTP on `127.0.0.1:<port>` with `FREEFALL_MCP_TOKEN`.
pub async fn run_http(server: Arc<McpServer>, bind: &str) -> Result<(), McpError> {
    let (host, port) = parse_http_bind(bind)?;
    let token = std::env::var(MCP_TOKEN_ENV).unwrap_or_default();
    let router = build_http_router(server, &token)?;
    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
    tracing::info!(addr = %format!("http://{host}:{port}/mcp"), "MCP Streamable HTTP listening");
    axum::serve(listener, router).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Mutex;

    struct MockBackend {
        calls: Mutex<Vec<(String, Map<String, Value>)>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl BridgeBackend for MockBackend {
        async fn call(&self, op: &str, args: Map<String, Value>) -> Result<Value, McpError> {
            self.calls.lock().await.push((op.to_string(), args.clone()));
            match op {
                "observe" => Ok(json!({
                    "seq": 42,
                    "mode": "background",
                    "label": "Mail",
                    "jpeg": "BASE64JPEG=="
                })),
                "run_task" => Ok(json!({ "task_id": 1001, "status": "queued" })),
                "task_status" => Ok(json!({ "id": args["id"], "outcome": "completed" })),
                "tasks" => Ok(json!([{ "id": 1001, "outcome": "completed" }])),
                "act" => Ok(json!(["ok"])),
                "decide" => Ok(json!([{ "name": "ready", "answer": true }])),
                "stop" => Ok(json!({ "stopped": true })),
                "set_mode" => Ok(json!({ "mode": args["mode"] })),
                _ => Err(McpError::Bridge(format!("unexpected op {op}"))),
            }
        }
    }

    #[test]
    fn token_validation_and_constant_time_eq() {
        assert!(validate_mcp_token("short").is_err());
        assert!(validate_mcp_token("a".repeat(31).as_str()).is_err());
        assert!(validate_mcp_token(&format!("{} {}", "a".repeat(16), "b".repeat(16))).is_err());
        assert!(validate_mcp_token(&"a".repeat(32)).is_ok());

        assert!(constant_time_eq(b"Bearer secret-token", b"Bearer secret-token"));
        assert!(!constant_time_eq(b"Bearer secret-token", b"Bearer secret-tokeN"));
        assert!(!constant_time_eq(b"short", b"longer"));
    }

    #[test]
    fn parse_http_bind_enforces_loopback() {
        assert_eq!(parse_http_bind("127.0.0.1:8766").unwrap(), ("127.0.0.1".into(), 8766));
        assert!(matches!(parse_http_bind("0.0.0.0:8766"), Err(McpError::NonLoopbackHost)));
        assert!(matches!(parse_http_bind("localhost:8766"), Err(McpError::NonLoopbackHost)));
    }

    #[tokio::test]
    async fn mcp_tools_list_and_all_nine_tools() {
        let mock = Arc::new(MockBackend::new());
        let server = McpServer::new(Bridge::with_backend(mock.clone()));

        let init = server
            .handle_request(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .await
            .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "freefall");

        let list = server
            .handle_request(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
            .await
            .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 9);

        // freefall_observe returns text + image content
        let obs = server
            .handle_request(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "freefall_observe", "arguments": {} }
            }))
            .await
            .unwrap();
        assert_eq!(obs["result"]["isError"], false);
        let content = obs["result"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["data"], "BASE64JPEG==");

        // freefall_point escapes quotes and rejects empty
        let pt_err = server
            .handle_request(json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "freefall_point", "arguments": { "instruction": "   " } }
            }))
            .await
            .unwrap();
        assert_eq!(pt_err["result"]["isError"], true);

        let pt_ok = server
            .handle_request(json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": { "name": "freefall_point", "arguments": { "instruction": "Click \"Apply\"" } }
            }))
            .await
            .unwrap();
        assert_eq!(pt_ok["result"]["isError"], false);

        // freefall_set_mode rejects invalid mode
        let bad_mode = server
            .handle_request(json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "freefall_set_mode", "arguments": { "mode": "turbo" } }
            }))
            .await
            .unwrap();
        assert_eq!(bad_mode["result"]["isError"], true);

        // Notification returns None
        let notif = server
            .handle_request(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .await;
        assert!(notif.is_none());
    }

    #[tokio::test]
    async fn mcp_http_bearer_auth_enforced() {
        let mock = Arc::new(MockBackend::new());
        let server = Arc::new(McpServer::new(Bridge::with_backend(mock)));
        let token = "A".repeat(40);
        let router = build_http_router(server, &token).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/mcp", addr.port());

        // Missing auth -> 401
        let r1 = client
            .post(&url)
            .body(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(r1.headers().get(header::WWW_AUTHENTICATE).unwrap(), "Bearer");

        // Wrong token -> 401
        let r2 = client
            .post(&url)
            .header(header::AUTHORIZATION, format!("Bearer {}", "B".repeat(40)))
            .body(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::UNAUTHORIZED);

        // Valid token -> 200 JSON-RPC result
        let r3 = client
            .post(&url)
            .header(header::AUTHORIZATION, format!("Bearer {token}"))
            .body(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::OK);
        let body: Value = r3.json().await.unwrap();
        assert_eq!(body["id"], 1);
        assert_eq!(body["result"], json!({}));

        task.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bridge_talks_over_real_unix_socket() {
        use tokio::net::UnixListener;
        let short = &uuid::Uuid::new_v4().simple().to_string()[..8];
        let dir = PathBuf::from("/tmp").join(format!("ff-{short}"));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("control-8765.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let srv = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (r, mut w) = tokio::io::split(stream);
            let mut line = String::new();
            BufReader::new(r).read_line(&mut line).await.unwrap();
            let req: Value = serde_json::from_str(&line).unwrap();
            let reply = json!({ "value": { "echo_op": req["op"] } });
            w.write_all(format!("{reply}\n").as_bytes()).await.unwrap();
        });

        let bridge = Bridge::with_socket_path(sock);
        let out = bridge.call("stop", Map::new()).await.unwrap();
        assert_eq!(out["echo_op"], "stop");

        srv.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
