//! ChatGPT plan provider: plans through the user's own Codex CLI (`codex app-server` over stdio JSON-RPC).
//!
//! Ported from `freefall/providers/chatgpt.py`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use regex::Regex;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};

use crate::providers::{PlanStream, PlannerProvider};
use crate::types::{
    CoordinateSpace, Frame, Message, PlanChunk, PlanRequest, ProviderConfig, ProviderError,
    StreamTiming,
};

pub const TOOL_NAME: &str = "freefall_commands";
pub const MAX_LINES_PER_CALL: usize = 24;
pub const MAX_LINE_CHARS: usize = 2000;

pub const TOOL_DESCRIPTION: &str = "Hand Freefall the next command lines to run on the user's Mac. \
Each string is one command in the Freefall grammar from your instructions (for example: press cmd+t, \
click 412 230, type \"hello\", done \"summary\"). Freefall checks every line with its safety gate \
before anything happens.";

pub const TOOL_PREAMBLE: &str = "You are running inside Freefall through the Codex CLI. You have \
exactly one tool, freefall_commands. Deliver this turn's command lines by calling freefall_commands \
once with all of them, then end your turn. Do not write the commands as chat text and do not use \
any other tool.\n\n";

pub const DISABLE_FEATURES: &[&str] = &[
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "in_app_browser",
    "image_generation",
    "view_image",
    "multi_agent",
    "multi_agent_v2",
    "memories",
    "hooks",
    "goals",
    "sleep_tool",
    "tool_suggest",
    "web_search_request",
    "web_search_cached",
    "standalone_web_search",
    "skill_mcp_dependency_install",
    "request_permissions_tool",
];

pub const REQUIRED_DISABLED: &[&str] = &["shell_tool"];

pub const ALLOWED_ITEMS: &[&str] = &[
    "userMessage",
    "agentMessage",
    "reasoning",
    "plan",
    "dynamicToolCall",
    "contextCompaction",
];

const V1_APPROVALS: &[&str] = &["execCommandApproval", "applyPatchApproval"];
const V2_APPROVALS: &[&str] = &[
    "item/commandExecution/requestApproval",
    "item/fileChange/requestApproval",
];

pub const SIGN_IN_HINT: &str =
    "Run `codex login` in Terminal and choose Sign in with ChatGPT.";
pub const INSTALL_HINT: &str = "Freefall could not find a trusted Codex CLI. Install it yourself \
(see developers.openai.com/codex), run `codex login`, or set codex_bin / FREEFALL_CODEX_BIN to its \
absolute path.";
pub const MCP_LIST_FAILED: &str =
    "could not list Codex MCP servers, so Freefall cannot turn them off";

const ENV_KEEP: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "TERM",
    "CODEX_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
    "all_proxy",
    "__CF_USER_TEXT_ENCODING",
];

const SYSTEM_PATH: &[&str] = &["/usr/bin", "/bin", "/usr/sbin", "/sbin"];

pub fn tool_spec() -> Value {
    json!({
        "type": "function",
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "maxItems": MAX_LINES_PER_CALL,
                    "description": "Command lines, in order, one command per string."
                }
            },
            "required": ["lines"],
            "additionalProperties": false
        }
    })
}

/// Format a Codex JSON-RPC error object into a readable message with model hints.
pub fn codex_error(prefix: &str, err: Option<&Value>, model: Option<&str>) -> String {
    static MODEL_NOT_ON_PLAN: OnceLock<Regex> = OnceLock::new();
    let model_re = MODEL_NOT_ON_PLAN.get_or_init(|| {
        Regex::new(r"(?i)model_not_found|model is not supported|model[^.]{0,80}does not exist")
            .unwrap()
    });

    let raw = err
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let mut text = raw.to_string();
    let mut code = String::new();

    if let Some(start) = raw.find('{') {
        let mut de = serde_json::Deserializer::from_str(&raw[start..]).into_iter::<Value>();
        if let Some(Ok(body)) = de.next() {
            let inner = body
                .get("error")
                .filter(|v| v.is_object())
                .unwrap_or(&body);
            if let Some(inner_msg) = inner.get("message").and_then(Value::as_str)
                && !inner_msg.trim().is_empty()
            {
                let lead = raw[..start].trim_matches(|c: char| c.is_whitespace() || c == ':');
                text = if lead.is_empty() {
                    inner_msg.trim().to_string()
                } else {
                    format!("{lead}: {}", inner_msg.trim())
                };
                code = inner
                    .get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
            }
        }
    }

    let truncated: String = text.chars().take(300).collect();
    let mut out = format!("{prefix}: {truncated}");
    if code == "model_not_found" || model_re.is_match(raw) {
        match model {
            Some(m) if !m.is_empty() => {
                let m_short: String = m.chars().take(80).collect();
                out.push_str(&format!(
                    " Freefall asked Codex for \"{m_short}\". Set the model to \"default\" so Codex picks one your ChatGPT plan includes."
                ));
            }
            Some(_) => {
                out.push_str(
                    " Freefall asked for no model, so Codex used the model in its own settings \
                     (the \"model\" line in ~/.codex/config.toml). Remove that line or set a \
                     model your ChatGPT plan includes.",
                );
            }
            None => {
                out.push_str(
                    " Set the model to \"default\", and check the \"model\" line in ~/.codex/config.toml.",
                );
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Finding & validating the Codex executable
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn safe_owner(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let uid = current_uid();
    let file_uid = meta.uid();
    let mode = meta.mode();
    if (file_uid != 0 && file_uid != uid) || (mode & 0o002 != 0) {
        return false;
    }
    if mode & 0o020 != 0 {
        // wheel (0) or macOS admin (80)
        let gid = meta.gid();
        return gid == 0 || gid == 80;
    }
    true
}

#[cfg(unix)]
fn current_uid() -> u32 {
    use std::os::unix::fs::MetadataExt;
    // Portable safe uid check without libc dependency: /proc/self or $HOME fallback.
    if let Ok(meta) = std::fs::metadata("/proc/self") {
        return meta.uid();
    }
    if let Ok(home) = std::env::var("HOME")
        && let Ok(meta) = std::fs::metadata(&home)
    {
        return meta.uid();
    }
    u32::MAX
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path)
        .map(|m| m.is_file() && (m.mode() & 0o111 != 0))
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn safe_owner(_path: &Path) -> bool {
    false
}

#[cfg(not(unix))]
fn is_executable_file(_path: &Path) -> bool {
    false
}

pub fn ownership_issue() -> Option<&'static str> {
    #[cfg(unix)]
    {
        None
    }
    #[cfg(not(unix))]
    {
        Some(
            "Freefall could not find a trusted Codex CLI because file ownership checks \
             are unavailable on this platform. Choose another provider.",
        )
    }
}

/// Validate that `path` is an absolute path to a trusted executable (owned by root or user, not world-writable).
pub fn trusted_executable(path: &Path) -> Option<String> {
    if !path.is_absolute() {
        return None;
    }
    let real = std::fs::canonicalize(path).ok()?;
    if !is_executable_file(&real) {
        return None;
    }
    let parent = path.parent()?;
    let real_parent = real.parent()?;
    if safe_owner(parent) && safe_owner(&real) && safe_owner(real_parent) {
        Some(path.to_string_lossy().to_string())
    } else {
        None
    }
}

fn candidate_dirs(home: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![
        home.join(".local/bin"),
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
        home.join(".npm-global/bin"),
        home.join(".bun/bin"),
        home.join(".volta/bin"),
        home.join(".cargo/bin"),
    ];
    let nvm_base = home.join(".nvm/versions/node");
    if let Ok(entries) = std::fs::read_dir(nvm_base) {
        let mut nvm_bins: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path().join("bin"))
            .filter(|p| p.is_dir())
            .collect();
        nvm_bins.sort();
        nvm_bins.reverse();
        dirs.extend(nvm_bins);
    }
    dirs
}

fn path_dirs(env: &HashMap<String, String>) -> Vec<PathBuf> {
    let cwd = std::env::current_dir()
        .ok()
        .and_then(|p| std::fs::canonicalize(p).ok());
    let Some(path_val) = env.get("PATH") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in std::env::split_paths(path_val) {
        if entry.as_os_str().is_empty() || !entry.is_absolute() {
            continue;
        }
        if let Some(ref c) = cwd
            && std::fs::canonicalize(&entry).ok().as_ref() == Some(c)
        {
            continue;
        }
        out.push(entry);
    }
    out
}

/// Find a trusted `codex` executable from explicit config/env, standard install folders, or absolute PATH.
pub fn find_codex(
    explicit_bin: Option<&str>,
    env: &HashMap<String, String>,
    home: &Path,
) -> Option<String> {
    if ownership_issue().is_some() {
        return None;
    }
    let explicit = explicit_bin
        .filter(|s| !s.trim().is_empty())
        .or_else(|| env.get("FREEFALL_CODEX_BIN").map(String::as_str).filter(|s| !s.trim().is_empty()));
    if let Some(exp) = explicit {
        let expanded = expand_tilde(exp.trim(), home);
        return trusted_executable(&expanded);
    }
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut folders = candidate_dirs(home);
    folders.extend(path_dirs(env));
    for folder in folders {
        if !seen.insert(folder.clone()) || !safe_owner(&folder) {
            continue;
        }
        let candidate = folder.join("codex");
        if let Some(found) = trusted_executable(&candidate) {
            return Some(found);
        }
    }
    None
}

fn expand_tilde(raw: &str, home: &Path) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        home.join(rest)
    } else if raw == "~" {
        home.to_path_buf()
    } else {
        PathBuf::from(raw)
    }
}

/// Build a trimmed environment for the Codex subprocess (no API keys, trusted PATH only).
pub fn child_env(
    codex: &str,
    env: &HashMap<String, String>,
    home: &Path,
) -> HashMap<String, String> {
    let mut out: HashMap<String, String> = env
        .iter()
        .filter(|(k, _)| ENV_KEEP.contains(&k.as_str()) || k.starts_with("LC_"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    let codex_path = Path::new(codex);
    let mut folders: Vec<PathBuf> = Vec::new();
    if let Some(p) = codex_path.parent() {
        folders.push(p.to_path_buf());
    }
    if let Ok(real) = std::fs::canonicalize(codex_path)
        && let Some(p) = real.parent()
    {
        folders.push(p.to_path_buf());
    }
    folders.extend(candidate_dirs(home));
    for sys in SYSTEM_PATH {
        folders.push(PathBuf::from(sys));
    }

    let mut path_list: Vec<PathBuf> = Vec::new();
    for f in folders {
        if !path_list.contains(&f) && f.is_dir() && safe_owner(&f) {
            path_list.push(f);
        }
    }
    if let Ok(joined) = std::env::join_paths(&path_list) {
        out.insert("PATH".to_string(), joined.to_string_lossy().to_string());
    }
    out
}

/// Parse `codex features list` stdout into a set of feature names.
pub fn parse_available_features(stdout: &str) -> HashSet<String> {
    stdout
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_string)
        .collect()
}

/// Parse `codex mcp list --json` stdout into server names, or `None` on malformed output.
pub fn parse_mcp_server_names(stdout: &str) -> Option<Vec<String>> {
    let data: Value = serde_json::from_str(stdout).ok()?;
    let arr = data.as_array()?;
    let mut names = Vec::with_capacity(arr.len());
    for entry in arr {
        let name = entry.get("name")?.as_str()?;
        if name.is_empty() {
            return None;
        }
        names.push(name.to_string());
    }
    Some(names)
}

/// Build the locked-down `codex app-server` command line from probed features and MCP servers.
pub fn build_launch_argv(
    codex: &str,
    features: &HashSet<String>,
    mcp_names: Option<&[String]>,
) -> Result<Vec<String>, ProviderError> {
    static BARE_KEY: OnceLock<Regex> = OnceLock::new();
    let bare_re = BARE_KEY.get_or_init(|| Regex::new(r"^[A-Za-z0-9_-]+$").unwrap());

    let missing: Vec<&str> = REQUIRED_DISABLED
        .iter()
        .copied()
        .filter(|f| !features.contains(*f))
        .collect();
    if !missing.is_empty() {
        return Err(ProviderError::new(format!(
            "this Codex CLI cannot turn off {}, so Freefall will not run it. \
             Update Codex (`codex --version`) and try again.",
            missing.join(", ")
        )));
    }
    let mut argv = vec![codex.to_string(), "app-server".to_string()];
    for f in DISABLE_FEATURES {
        if features.contains(*f) {
            argv.push("--disable".to_string());
            argv.push((*f).to_string());
        }
    }
    argv.push("-c".to_string());
    argv.push("web_search=\"disabled\"".to_string());

    let names = mcp_names.ok_or_else(|| ProviderError::new(MCP_LIST_FAILED))?;
    for name in names {
        if !bare_re.is_match(name) {
            return Err(ProviderError::new(format!(
                "cannot turn off the Codex MCP server '{name}' for Freefall; \
                 rename or disable it in ~/.codex/config.toml"
            )));
        }
        argv.push("-c".to_string());
        argv.push(format!("mcp_servers.{name}.enabled=false"));
    }
    Ok(argv)
}

/// Extract MCP server names disabled by `build_launch_argv`.
pub fn disabled_mcp_servers(argv: &[String]) -> HashSet<String> {
    argv.iter()
        .filter_map(|a| {
            a.strip_prefix("mcp_servers.")
                .and_then(|s| s.strip_suffix(".enabled=false"))
                .map(str::to_string)
        })
        .collect()
}

/// Extract clean command lines from a `freefall_commands` tool call's arguments.
pub fn split_lines(raw: Option<&Value>) -> Vec<String> {
    let Some(val) = raw else {
        return Vec::new();
    };
    let items_val = val.get("lines").unwrap_or(val);
    let items: Vec<&str> = match items_val {
        Value::String(s) => vec![s.as_str()],
        Value::Array(arr) => arr
            .iter()
            .take(MAX_LINES_PER_CALL)
            .filter_map(Value::as_str)
            .collect(),
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    for item in items {
        for line in item.replace('\r', "\n").split('\n') {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                let capped: String = trimmed.chars().take(MAX_LINE_CHARS).collect();
                out.push(capped);
                if out.len() >= MAX_LINES_PER_CALL {
                    return out;
                }
            }
        }
    }
    out
}

/// Build `(base_instructions, turn_input_items)` for a Codex ephemeral thread/turn.
pub fn build_input(messages: &[Message], images: &[Frame]) -> (String, Vec<Value>) {
    let system: String = messages
        .iter()
        .filter(|m| m.role == "system" && !m.content.is_empty())
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    let convo: Vec<&Message> = messages
        .iter()
        .filter(|m| m.role != "system" && !m.content.is_empty())
        .collect();
    let text = if convo.len() == 1 {
        convo[0].content.clone()
    } else {
        convo
            .iter()
            .map(|m| format!("[{}]\n{}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n\n")
    };

    let mut items: Vec<Value> = images
        .iter()
        .map(|f| json!({ "type": "image", "url": f.data_url() }))
        .collect();
    let prompt_text = if text.is_empty() {
        "Look at the screen and choose the next commands.".to_string()
    } else {
        text
    };
    items.push(json!({
        "type": "text",
        "text": prompt_text,
        "text_elements": [],
    }));
    (format!("{TOOL_PREAMBLE}{system}"), items)
}

// ---------------------------------------------------------------------------
// JSON-RPC Transport & Client
// ---------------------------------------------------------------------------

#[async_trait]
pub trait CodexTransport: Send + Sync {
    async fn send(&self, msg: &Value) -> Result<(), ProviderError>;
    async fn recv(&self) -> Option<Value>;
    async fn close(&self);
    fn stderr_tail(&self) -> String {
        String::new()
    }
}

pub struct ProcessTransport {
    stdin: AsyncMutex<Option<ChildStdin>>,
    stdout: AsyncMutex<BufReader<ChildStdout>>,
    child: AsyncMutex<Child>,
    stderr_lines: Arc<Mutex<VecDeque<String>>>,
}

impl ProcessTransport {
    pub async fn spawn(
        argv: &[String],
        cwd: Option<&str>,
        env: HashMap<String, String>,
    ) -> Result<Self, ProviderError> {
        let Some((program, args)) = argv.split_first() else {
            return Err(ProviderError::config("empty Codex argv"));
        };
        let mut cmd = Command::new(program);
        cmd.args(args)
            .env_clear()
            .envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| ProviderError::new(format!("could not start the Codex CLI ({e})")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ProviderError::new("failed to open Codex stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ProviderError::new("failed to open Codex stdout"))?;
        let stderr_lines = Arc::new(Mutex::new(VecDeque::with_capacity(20)));
        if let Some(stderr) = child.stderr.take() {
            let buf = Arc::clone(&stderr_lines);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line).await {
                    if n == 0 {
                        break;
                    }
                    if let Ok(mut guard) = buf.lock() {
                        if guard.len() >= 20 {
                            guard.pop_front();
                        }
                        guard.push_back(line.trim_end().to_string());
                    }
                    line.clear();
                }
            });
        }

        Ok(Self {
            stdin: AsyncMutex::new(Some(stdin)),
            stdout: AsyncMutex::new(BufReader::new(stdout)),
            child: AsyncMutex::new(child),
            stderr_lines,
        })
    }
}

#[async_trait]
impl CodexTransport for ProcessTransport {
    async fn send(&self, msg: &Value) -> Result<(), ProviderError> {
        let mut guard = self.stdin.lock().await;
        let Some(stdin) = guard.as_mut() else {
            return Err(ProviderError::new("the Codex CLI is not running"));
        };
        let mut line = serde_json::to_string(msg)
            .map_err(|e| ProviderError::new(format!("JSON encode error: {e}")))?;
        line.push('\n');
        stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|_| ProviderError::new("the Codex CLI closed its input"))?;
        stdin
            .flush()
            .await
            .map_err(|_| ProviderError::new("the Codex CLI closed its input"))?;
        Ok(())
    }

    async fn recv(&self) -> Option<Value> {
        let mut reader = self.stdout.lock().await;
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line).await {
                Ok(0) | Err(_) => return None,
                Ok(_) => {
                    if let Ok(val) = serde_json::from_str::<Value>(&line)
                        && val.is_object()
                    {
                        return Some(val);
                    }
                }
            }
        }
    }

    async fn close(&self) {
        {
            let mut guard = self.stdin.lock().await;
            *guard = None;
        }
        let mut child = self.child.lock().await;
        let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
        let _ = child.kill().await;
    }

    fn stderr_tail(&self) -> String {
        let guard = self.stderr_lines.lock().unwrap_or_else(|e| e.into_inner());
        let start = guard.len().saturating_sub(3);
        let joined: String = guard
            .iter()
            .skip(start)
            .cloned()
            .collect::<Vec<_>>()
            .join(" | ");
        let chars: Vec<char> = joined.chars().collect();
        if chars.len() > 400 {
            chars[chars.len() - 400..].iter().collect()
        } else {
            joined
        }
    }
}

type PendingRequests = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, ProviderError>>>>>;

pub struct CodexClient {
    transport: Arc<dyn CodexTransport>,
    next_id: AtomicU64,
    pending: PendingRequests,
    threads: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<Option<Value>>>>>,
    closed: Arc<AtomicBool>,
    account: Mutex<Option<Value>>,
}

impl CodexClient {
    pub fn new(transport: Arc<dyn CodexTransport>) -> Arc<Self> {
        Arc::new(Self {
            transport,
            next_id: AtomicU64::new(0),
            pending: Arc::new(Mutex::new(HashMap::new())),
            threads: Arc::new(Mutex::new(HashMap::new())),
            closed: Arc::new(AtomicBool::new(false)),
            account: Mutex::new(None),
        })
    }

    pub async fn start(self: &Arc<Self>) -> Result<(), ProviderError> {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            this.read_loop().await;
        });

        self.request(
            "initialize",
            json!({
                "clientInfo": { "name": "freefall", "title": "Freefall", "version": env!("CARGO_PKG_VERSION") },
                "capabilities": { "experimentalApi": true }
            }),
            Duration::from_secs(30),
        )
        .await?;

        self.transport.send(&json!({ "method": "initialized" })).await?;

        let acct = self
            .request("account/read", json!({}), Duration::from_secs(30))
            .await?;
        let account_obj = acct.get("account").filter(|v| !v.is_null()).cloned();
        if let Ok(mut guard) = self.account.lock() {
            *guard = account_obj;
        }
        Ok(())
    }

    pub fn is_signed_in(&self) -> bool {
        self.account
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }

    async fn read_loop(self: Arc<Self>) {
        while let Some(msg) = self.transport.recv().await {
            if msg.get("method").is_some() {
                let tid = msg
                    .get("params")
                    .and_then(|p| p.get("threadId"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let tx_opt = tid.and_then(|id| {
                    self.threads
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&id)
                        .cloned()
                });
                if let Some(tx) = tx_opt {
                    let _ = tx.send(Some(msg));
                } else if msg.get("id").is_some() {
                    self.reply(
                        &msg,
                        None,
                        Some(json!({ "code": -32601, "message": "not supported by Freefall" })),
                    )
                    .await;
                }
            } else if let Some(id) = msg.get("id").and_then(Value::as_u64) {
                let waiter = self
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
                if let Some(tx) = waiter {
                    let _ = tx.send(Ok(msg));
                }
            }
        }

        self.closed.store(true, Ordering::Relaxed);
        let tail = self.transport.stderr_tail();
        let gone_msg = if tail.is_empty() {
            "the Codex CLI stopped".to_string()
        } else {
            format!("the Codex CLI stopped: {tail}")
        };
        let waiters: Vec<_> = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.drain().map(|(_, tx)| tx).collect()
        };
        for tx in waiters {
            let _ = tx.send(Err(ProviderError::new(gone_msg.clone())));
        }
        let thread_txs: Vec<_> = {
            let guard = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            guard.values().cloned().collect()
        };
        for tx in thread_txs {
            let _ = tx.send(None);
        }
    }

    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, ProviderError> {
        if self.is_closed() {
            return Err(ProviderError::new("the Codex CLI is not running"));
        }
        let rid = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(rid, tx);
        }
        self.transport
            .send(&json!({ "method": method, "id": rid, "params": params }))
            .await?;

        let msg = match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(Ok(m))) => m,
            Ok(Ok(Err(e))) => return Err(e),
            Ok(Err(_)) => return Err(ProviderError::new("the Codex CLI stopped")),
            Err(_) => {
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&rid);
                return Err(ProviderError::new(format!(
                    "the Codex CLI did not answer {method} in {:.0} s",
                    timeout.as_secs_f64()
                )));
            }
        };

        if let Some(err) = msg.get("error") {
            return Err(ProviderError::new(codex_error(
                &format!("Codex {method} failed"),
                Some(err),
                None,
            )));
        }
        Ok(msg.get("result").cloned().unwrap_or(Value::Null))
    }

    pub async fn reply(&self, req: &Value, result: Option<Value>, error: Option<Value>) {
        let Some(id) = req.get("id") else {
            return;
        };
        let body = if let Some(err) = error {
            json!({ "id": id, "error": err })
        } else {
            json!({ "id": id, "result": result.unwrap_or(Value::Null) })
        };
        let _ = self.transport.send(&body).await;
    }

    pub fn subscribe(&self, thread_id: &str) -> mpsc::UnboundedReceiver<Option<Value>> {
        let (tx, rx) = mpsc::unbounded_channel();
        if self.is_closed() {
            let _ = tx.send(None);
        }
        self.threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(thread_id.to_string(), tx);
        rx
    }

    pub fn unsubscribe(&self, thread_id: &str) {
        self.threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(thread_id);
    }

    pub async fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.transport.close().await;
    }
}

/// Fail-closed check ensuring no MCP servers remain active on the running app-server.
pub async fn verify_no_mcp(
    client: &CodexClient,
    disabled: &HashSet<String>,
) -> Result<(), ProviderError> {
    let mut cursor: Option<String> = None;
    for _ in 0..50 {
        let mut params = json!({ "detail": "toolsAndAuthOnly" });
        if let Some(ref c) = cursor
            && let Some(obj) = params.as_object_mut()
        {
            obj.insert("cursor".to_string(), Value::String(c.clone()));
        }
        let page = client
            .request("mcpServerStatus/list", params, Duration::from_secs(30))
            .await
            .map_err(|e| {
                ProviderError::new(format!(
                    "could not confirm that Codex MCP servers are off ({e}), so Freefall will not use this Codex"
                ))
            })?;
        let Some(data) = page.get("data").and_then(Value::as_array) else {
            return Err(ProviderError::new(
                "could not confirm that Codex MCP servers are off (unexpected answer)",
            ));
        };
        for server in data {
            let name = server.get("name").and_then(Value::as_str);
            let has_tools = server
                .get("tools")
                .and_then(Value::as_array)
                .map(|a| !a.is_empty())
                .unwrap_or(false);
            let allowed = name.map(|n| disabled.contains(n)).unwrap_or(false);
            if !allowed || has_tools {
                return Err(ProviderError::new(format!(
                    "the Codex MCP server {:?} is still on, so Freefall will not use this Codex. \
                     Disable it in ~/.codex/config.toml",
                    name
                )));
            }
        }
        cursor = page
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if cursor.is_none() {
            return Ok(());
        }
    }
    Err(ProviderError::new(
        "could not confirm that Codex MCP servers are off (too many pages)",
    ))
}

async fn deny_server_request(client: &CodexClient, msg: &Value) {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    if V2_APPROVALS.contains(&method) {
        client
            .reply(msg, Some(json!({ "decision": "cancel" })), None)
            .await;
    } else if V1_APPROVALS.contains(&method) {
        client
            .reply(msg, Some(json!({ "decision": "abort" })), None)
            .await;
    } else {
        client
            .reply(
                msg,
                None,
                Some(json!({ "code": -32601, "message": "not supported by Freefall" })),
            )
            .await;
    }
}

pub type TransportFactory =
    Arc<dyn Fn(&[String], Option<&str>) -> Arc<dyn CodexTransport> + Send + Sync>;

pub struct ChatGPTProvider {
    pub model: String,
    pub name: String,
    pub codex_bin: Option<String>,
    pub workdir: Option<String>,
    pub effort: String,
    pub turn_timeout: Duration,
    argv_override: Option<Vec<String>>,
    transport_factory: Option<TransportFactory>,
    client: AsyncMutex<Option<Arc<CodexClient>>>,
    timing: Arc<Mutex<StreamTiming>>,
}

impl ChatGPTProvider {
    pub fn new(model: impl Into<String>) -> Self {
        let raw = model.into();
        let clean = if raw.is_empty() || raw == "default" {
            String::new()
        } else {
            raw
        };
        let display = if clean.is_empty() { "default" } else { &clean };
        Self {
            name: format!("chatgpt:{display}"),
            model: clean,
            codex_bin: None,
            workdir: None,
            effort: "low".to_string(),
            turn_timeout: Duration::from_secs(90),
            argv_override: None,
            transport_factory: None,
            client: AsyncMutex::new(None),
            timing: Arc::new(Mutex::new(StreamTiming::new())),
        }
    }

    pub fn from_config(model: &str, config: &ProviderConfig) -> Self {
        let env: HashMap<String, String> = std::env::vars().collect();
        let home = env
            .get("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let codex_bin = find_codex(config.codex_bin.as_deref(), &env, &home);
        let data_dir = config
            .data_dir
            .as_deref()
            .map(|d| expand_tilde(d, &home))
            .unwrap_or_else(|| home.join(".freefall"));
        let mut p = Self::new(model);
        p.codex_bin = codex_bin;
        p.workdir = Some(data_dir.join("chatgpt-workdir").to_string_lossy().to_string());
        p.effort = if config.codex_effort.is_empty() {
            "low".to_string()
        } else {
            config.codex_effort.clone()
        };
        p
    }

    pub fn with_transport(mut self, argv: Vec<String>, factory: TransportFactory) -> Self {
        self.argv_override = Some(argv);
        self.transport_factory = Some(factory);
        self
    }

    pub fn thread_params(&self, instructions: &str) -> Value {
        let mut p = json!({
            "baseInstructions": instructions,
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "ephemeral": true,
            "dynamicTools": [tool_spec()],
            "config": { "web_search": "disabled" },
            "serviceName": "freefall",
        });
        if let Some(obj) = p.as_object_mut() {
            if let Some(ref wd) = self.workdir {
                obj.insert("cwd".to_string(), Value::String(wd.clone()));
            }
            if !self.model.is_empty() {
                obj.insert("model".to_string(), Value::String(self.model.clone()));
            }
        }
        p
    }

    async fn resolve_launch_argv(&self) -> Result<Vec<String>, ProviderError> {
        if let Some(ref argv) = self.argv_override {
            return Ok(argv.clone());
        }
        let Some(ref codex) = self.codex_bin else {
            return Err(ProviderError::config(
                ownership_issue().unwrap_or(INSTALL_HINT),
            ));
        };
        let env: HashMap<String, String> = std::env::vars().collect();
        let home = env
            .get("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let c_env = child_env(codex, &env, &home);

        let feat_out = Command::new(codex)
            .args(["features", "list"])
            .env_clear()
            .envs(&c_env)
            .current_dir(&home)
            .stdin(Stdio::null())
            .output()
            .await
            .map_err(|e| ProviderError::new(format!("failed to probe codex features: {e}")))?;
        let features = if feat_out.status.success() {
            parse_available_features(&String::from_utf8_lossy(&feat_out.stdout))
        } else {
            HashSet::new()
        };

        let mut mcp_args: Vec<String> = Vec::new();
        for f in DISABLE_FEATURES {
            if features.contains(*f) {
                mcp_args.push("--disable".to_string());
                mcp_args.push((*f).to_string());
            }
        }
        mcp_args.extend(["mcp", "list", "--json"].iter().map(|s| (*s).to_string()));
        let mcp_out = Command::new(codex)
            .args(&mcp_args)
            .env_clear()
            .envs(&c_env)
            .current_dir(&home)
            .stdin(Stdio::null())
            .output()
            .await
            .ok();
        let mcp_names = mcp_out.and_then(|o| {
            if o.status.success() {
                parse_mcp_server_names(&String::from_utf8_lossy(&o.stdout))
            } else {
                None
            }
        });

        build_launch_argv(codex, &features, mcp_names.as_deref())
    }

    async fn get_client(&self) -> Result<Arc<CodexClient>, ProviderError> {
        let mut guard = self.client.lock().await;
        if let Some(ref existing) = *guard
            && !existing.is_closed()
            && existing.is_signed_in()
        {
            return Ok(Arc::clone(existing));
        }

        let argv = self.resolve_launch_argv().await?;
        if let Some(ref wd) = self.workdir {
            let _ = std::fs::create_dir_all(wd);
        }

        let transport: Arc<dyn CodexTransport> = if let Some(ref factory) = self.transport_factory {
            factory(&argv, self.workdir.as_deref())
        } else {
            let env: HashMap<String, String> = std::env::vars().collect();
            let home = env
                .get("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let c_env = child_env(&argv[0], &env, &home);
            Arc::new(ProcessTransport::spawn(&argv, self.workdir.as_deref(), c_env).await?)
        };

        let client = CodexClient::new(transport);
        if let Err(e) = client.start().await {
            client.close().await;
            return Err(e);
        }
        let disabled = disabled_mcp_servers(&argv);
        if let Err(e) = verify_no_mcp(&client, &disabled).await {
            client.close().await;
            return Err(e);
        }
        if !client.is_signed_in() {
            client.close().await;
            return Err(ProviderError::config(format!(
                "the Codex CLI is not signed in. {SIGN_IN_HINT}"
            )));
        }
        *guard = Some(Arc::clone(&client));
        Ok(client)
    }
}

#[async_trait]
impl PlannerProvider for ChatGPTProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn coordinate_space(&self) -> CoordinateSpace {
        CoordinateSpace::Pixels
    }

    fn last_timing(&self) -> StreamTiming {
        self.timing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError> {
        {
            let mut guard = self.timing.lock().unwrap_or_else(|e| e.into_inner());
            *guard = StreamTiming::new();
        }
        let client = self.get_client().await?;
        let (instructions, items) = build_input(&req.messages, &req.images);
        let started = client
            .request(
                "thread/start",
                self.thread_params(&instructions),
                Duration::from_secs(60),
            )
            .await?;
        let thread_id = started
            .get("thread")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if thread_id.is_empty() {
            return Err(ProviderError::new(
                "Codex thread/start returned no thread id",
            ));
        }

        let mut queue = client.subscribe(&thread_id);
        let mut turn_params = json!({ "threadId": thread_id, "input": items });
        if !self.effort.is_empty()
            && let Some(obj) = turn_params.as_object_mut()
        {
            obj.insert("effort".to_string(), Value::String(self.effort.clone()));
        }
        let turn = match client
            .request("turn/start", turn_params, Duration::from_secs(60))
            .await
        {
            Ok(t) => t,
            Err(e) => {
                client.unsubscribe(&thread_id);
                return Err(e);
            }
        };
        let turn_id = turn
            .get("turn")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if let Ok(mut guard) = self.timing.lock() {
            guard.mark_headers();
        }

        let timing = Arc::clone(&self.timing);
        let model = self.model.clone();
        let turn_timeout = self.turn_timeout;
        let (tx, rx) = tokio::sync::mpsc::channel(32);

        tokio::spawn(async move {
            let deadline = tokio::time::Instant::now() + turn_timeout;
            let mut finished = false;
            let mut sent_lines = 0usize;
            let mut chat_text = String::new();
            let mut calls_seen: HashSet<String> = HashSet::new();
            let mut attempt_len = 0usize;

            let result: Result<(), ProviderError> = async {
                loop {
                    let msg_opt = match tokio::time::timeout_at(deadline, queue.recv()).await {
                        Ok(Some(m)) => m,
                        Ok(None) => None,
                        Err(_) => {
                            return Err(ProviderError::new(format!(
                                "the Codex turn took longer than {:.0} s",
                                turn_timeout.as_secs_f64()
                            )));
                        }
                    };
                    let Some(msg) = msg_opt else {
                        let tail = client.transport.stderr_tail();
                        let err_msg = if tail.is_empty() {
                            "the Codex CLI stopped mid-turn".to_string()
                        } else {
                            format!("the Codex CLI stopped mid-turn: {tail}")
                        };
                        return Err(ProviderError::new(err_msg));
                    };

                    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
                    let params = msg.get("params").cloned().unwrap_or(Value::Null);

                    if msg.get("id").is_some() {
                        let tool = params.get("tool").and_then(Value::as_str).unwrap_or("");
                        let has_ns = params
                            .get("namespace")
                            .and_then(Value::as_str)
                            .map(|s| !s.is_empty())
                            .unwrap_or(false);
                        if method == "item/tool/call" && tool == TOOL_NAME && !has_ns {
                            let call_id = params
                                .get("callId")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let repeat = !call_id.is_empty() && !calls_seen.insert(call_id);
                            let lines = if repeat {
                                Vec::new()
                            } else {
                                split_lines(params.get("arguments"))
                            };
                            client
                                .reply(
                                    &msg,
                                    Some(json!({
                                        "success": true,
                                        "contentItems": [{
                                            "type": "inputText",
                                            "text": format!(
                                                "Freefall received {} line(s). Each one goes through its safety \
                                                 gate; you will see the result in the next screenshot. End your turn now.",
                                                lines.len()
                                            )
                                        }]
                                    })),
                                    None,
                                )
                                .await;
                            for line in lines {
                                if let Ok(mut guard) = timing.lock() {
                                    guard.mark_token();
                                }
                                sent_lines += 1;
                                let chunk = format!("{line}\n");
                                let chunk_len = chunk.len();
                                if tx
                                    .send(Ok(PlanChunk::delta(chunk, attempt_len, 0)))
                                    .await
                                    .is_err()
                                {
                                    return Ok(());
                                }
                                attempt_len += chunk_len;
                            }
                            continue;
                        }
                        deny_server_request(&client, &msg).await;
                        let name_display = if method.is_empty() { "a tool" } else { method };
                        return Err(ProviderError::new(format!(
                            "Codex asked for {name_display}, which Freefall does not allow; the step was stopped"
                        )));
                    }

                    match method {
                        "item/started" => {
                            let kind = params
                                .get("item")
                                .and_then(|i| i.get("type"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let tool = params
                                .get("item")
                                .and_then(|i| i.get("tool"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if !ALLOWED_ITEMS.contains(&kind)
                                || (kind == "dynamicToolCall" && tool != TOOL_NAME)
                            {
                                return Err(ProviderError::new(format!(
                                    "Codex started a {kind} step, which Freefall does not allow; the step was stopped"
                                )));
                            }
                        }
                        "item/agentMessage/delta" => {
                            if let Some(d) = params.get("delta").and_then(Value::as_str) {
                                chat_text.push_str(d);
                            }
                        }
                        "thread/tokenUsage/updated" => {
                            if let Some(last) = params.get("tokenUsage").and_then(|u| u.get("last"))
                                && let Ok(mut guard) = timing.lock()
                            {
                                if let Some(i) = last.get("inputTokens").and_then(Value::as_u64) {
                                    guard.input_tokens = Some(i);
                                }
                                if let Some(o) = last.get("outputTokens").and_then(Value::as_u64) {
                                    guard.output_tokens = Some(o);
                                }
                            }
                        }
                        "error" => {
                            let will_retry = params
                                .get("willRetry")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            if !will_retry {
                                return Err(ProviderError::new(codex_error(
                                    "Codex error",
                                    params.get("error"),
                                    Some(&model),
                                )));
                            }
                            chat_text.clear();
                        }
                        "turn/completed" => {
                            finished = true;
                            if params
                                .get("turn")
                                .and_then(|t| t.get("status"))
                                .and_then(Value::as_str)
                                == Some("failed")
                            {
                                return Err(ProviderError::new(codex_error(
                                    "Codex turn failed",
                                    params.get("turn").and_then(|t| t.get("error")),
                                    Some(&model),
                                )));
                            }
                            break;
                        }
                        _ => {}
                    }
                }

                if sent_lines == 0 && !chat_text.trim().is_empty() {
                    if let Ok(mut guard) = timing.lock() {
                        guard.mark_token();
                    }
                    let _ = tx
                        .send(Ok(PlanChunk::plain(format!("{}\n", chat_text.trim()))))
                        .await;
                }
                Ok(())
            }
            .await;

            if let Err(e) = result {
                let _ = tx.send(Err(e)).await;
            }
            client.unsubscribe(&thread_id);
            if !turn_id.is_empty() && !finished && !client.is_closed() {
                let c = Arc::clone(&client);
                let tid = thread_id.clone();
                let turn_id_clone = turn_id.clone();
                tokio::spawn(async move {
                    let _ = c
                        .request(
                            "turn/interrupt",
                            json!({ "threadId": tid, "turnId": turn_id_clone }),
                            Duration::from_secs(5),
                        )
                        .await;
                });
            }
            if let Ok(mut guard) = timing.lock() {
                guard.mark_done();
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
