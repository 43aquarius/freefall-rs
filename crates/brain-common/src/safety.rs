//! Safety foundation modules: single-agent acting lock, egress provider/decider
//! allowlist, double-Esc kill switch, terminal typeahead flush, and terminal
//! danger checks integrating `freefall-gate` and `freefall-lines`.
//!
//! Port of `freefall/safety/acting.py`, `freefall/safety/egress.py`,
//! `freefall/safety/killswitch.py`, and `freefall/safety/terminal.py`.

use std::fs::{self, File, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use freefall_gate::{Platform, Rules, Verdict, deny_text, windows_deny_text};
use thiserror::Error;
use url::Url;

use crate::config::{Config, expand_tilde, is_loopback, split_spec};

// ------------------------------------------------------------------ acting.py

pub const ACTING_LOCK_FILE: &str = "acting.lock";
pub const ACTING_MESSAGE: &str =
    "Another Freefall agent is acting on this computer. Stop it first (Esc twice, or Stop in the app), then try again.";

#[derive(Debug, Error)]
pub enum ActingError {
    #[error("{0}")]
    AgentActing(String),
    #[error(
        "Freefall cannot create its acting lock ({0}), so it will not act. Check that your home folder is writable, then try again."
    )]
    LockUnavailable(String),
}

/// Fixed per-user acting lock path (`~/.freefall/acting.lock`).
pub fn acting_lock_path() -> PathBuf {
    expand_tilde("~/.freefall").join(ACTING_LOCK_FILE)
}

/// RAII guard holding the exclusive OS file lock so only one agent acts at a time.
#[derive(Debug)]
pub struct ActingGuard {
    file: File,
    pub path: PathBuf,
}

impl Drop for ActingGuard {
    fn drop(&mut self) {
        #[allow(clippy::incompatible_msrv)]
        let _ = self.file.unlock();
    }
}

/// Acquire the global acting lock at `~/.freefall/acting.lock`.
pub fn acquire_acting_lock() -> Result<ActingGuard, ActingError> {
    acquire_acting_lock_at(acting_lock_path())
}

/// Acquire an exclusive non-blocking acting lock at `path`.
pub fn acquire_acting_lock_at(path: impl AsRef<Path>) -> Result<ActingGuard, ActingError> {
    let path = path.as_ref().to_path_buf();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_private_dir(parent).map_err(|e| ActingError::LockUnavailable(e.to_string()))?;
    }
    let file = open_private_rw(&path).map_err(|e| ActingError::LockUnavailable(e.to_string()))?;
    #[allow(clippy::incompatible_msrv)]
    match file.try_lock() {
        Ok(()) => Ok(ActingGuard { file, path }),
        Err(std::fs::TryLockError::WouldBlock) => Err(ActingError::AgentActing(ACTING_MESSAGE.into())),
        Err(std::fs::TryLockError::Error(e)) => Err(ActingError::LockUnavailable(e.to_string())),
    }
}

fn create_private_dir(dir: &Path) -> io::Result<()> {
    if dir.exists() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
    }
}

fn open_private_rw(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

// ------------------------------------------------------------------ egress.py

pub const OFFLINE_DECIDERS: &[&str] = &["local", "heuristic", "none", "fake"];
pub const OFFLINE_PROVIDERS: &[&str] = &["fake"];
pub const SELF_HOSTED: &[&str] = &["openai-compatible", "ollama", "lmstudio", "vllm", "nemotron"];
pub const OFFLINE_STT: &[&str] = &["fake", "off"];
pub const LOCAL_STT_VENDOR: &str = "whisper-local";
pub const LOCAL_SPEECH_MODELS: &[&str] = &[
    "parakeet:v3",
    "canary:180m-flash",
    "whisper:small",
    "whisper:turbo",
];

#[derive(Debug, Error)]
#[error("{0}")]
pub struct EgressError(pub String);

fn loopback_server(cfg: &Config, vendor: &str) -> bool {
    let Ok(mut url) = cfg.base_url(vendor) else {
        return false;
    };
    if url.is_empty() && vendor == "nemotron" {
        url = "http://127.0.0.1:8000/v1".into();
    }
    let host = Url::parse(&url).ok().and_then(|u| u.host_str().map(str::to_string));
    is_loopback(host.as_deref())
}

/// True when `spec` keeps everything on this computer.
pub fn is_local(kind: &str, spec: &str, cfg: &Config) -> bool {
    let (vendor, rest) = split_spec(spec);
    if kind == "decider" {
        if OFFLINE_DECIDERS.contains(&vendor.as_str()) {
            return true;
        }
        if vendor == "structured" {
            return !rest.is_empty() && is_local("provider", &rest, cfg);
        }
        return SELF_HOSTED.contains(&vendor.as_str()) && loopback_server(cfg, &vendor);
    }
    if OFFLINE_PROVIDERS.contains(&vendor.as_str()) {
        return true;
    }
    SELF_HOSTED.contains(&vendor.as_str()) && loopback_server(cfg, &vendor)
}

/// True when speech-to-text `spec` keeps audio on this computer.
pub fn stt_is_local(spec: &str, cfg: &Config) -> bool {
    let (vendor, _) = split_spec(spec);
    if OFFLINE_STT.contains(&vendor.as_str())
        || vendor == LOCAL_STT_VENDOR
        || LOCAL_SPEECH_MODELS.contains(&spec.trim())
    {
        return true;
    }
    vendor == "openai-compatible" && loopback_server(cfg, &vendor)
}

/// Keep unnamed decider and STT jobs local whenever the planner itself is local.
pub fn keep_local(cfg: &mut Config) -> Vec<String> {
    if !is_local("provider", &cfg.provider, cfg) {
        return Vec::new();
    }
    let why = format!("your model {} runs on this computer", cfg.provider);
    keep_unnamed_local(cfg, &why, "Settings > Voice, or --stt parakeet:v3")
}

/// Force unnamed decider/STT settings to stay on this computer.
pub fn keep_unnamed_local(cfg: &mut Config, why: &str, voice_hint: &str) -> Vec<String> {
    let mut notes = Vec::new();
    if !cfg.named.contains("decider") && !is_local("decider", &cfg.decider, cfg) {
        notes.push(format!(
            "{why}, so the safety check uses the offline 'local' checker instead of {} (set decider to choose a hosted one)",
            cfg.decider
        ));
        cfg.decider = "local".into();
    }
    if !cfg.named.contains("stt") && !stt_is_local(&cfg.stt, cfg) {
        notes.push(format!(
            "{why}, so push to talk does not send your voice to {}: pick a speech model on this computer ({voice_hint}), or set stt to choose a hosted one",
            cfg.stt
        ));
        cfg.stt = "off".into();
    }
    notes
}

fn spec_matches(spec: &str, allowed: &str) -> bool {
    if allowed.trim() == "*" {
        return true;
    }
    let (vendor, rest) = split_spec(spec);
    let (a_vendor, a_rest) = split_spec(allowed);
    if a_vendor.is_empty() || vendor != a_vendor {
        return false;
    }
    a_rest.is_empty() || rest == a_rest
}

/// The specs the user configured for `kind` (`"provider"`, `"decider"`, `"live provider"`).
pub fn configured(kind: &str, cfg: &Config) -> Vec<String> {
    let mut out = Vec::new();
    if kind == "decider" {
        out.push(cfg.decider.clone());
        out.extend(cfg.allowed_deciders.iter().cloned());
    } else if kind == "live provider" {
        out.push(cfg.live_provider.clone());
        out.extend(cfg.allowed_providers.iter().cloned());
    } else {
        out.push(cfg.provider.clone());
        out.extend(cfg.allowed_providers.iter().cloned());
    }
    out
}

/// Verify that `spec` is allowed by the user's configuration or is local.
pub fn check_egress(kind: &str, spec: &str, cfg: &Config) -> Result<String, EgressError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 256 {
        return Err(EgressError(format!("invalid {kind}")));
    }
    let allowed: Vec<String> = configured(kind, cfg)
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect();
    if allowed.iter().any(|a| spec_matches(trimmed, a)) || is_local(kind, trimmed, cfg) {
        return Ok(trimmed.to_string());
    }
    let setting = if kind == "decider" {
        "allowed_deciders"
    } else {
        "allowed_providers"
    };
    let listed = allowed
        .iter()
        .map(|a| format!("'{a}'"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(EgressError(format!(
        "{kind} '{trimmed}' is not allowed: a caller can choose only {listed} (add others to {setting} in your config) or one that stays on this computer"
    )))
}

// ------------------------------------------------------------------ killswitch.py

/// Kill switch: Esc twice within `window_s` (default 1.0 s) stops everything.
#[derive(Debug)]
pub struct KillSwitch {
    pub window_s: f64,
    last_esc: Mutex<Option<f64>>,
    stopped: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl Default for KillSwitch {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl KillSwitch {
    pub fn new(window_s: f64) -> Self {
        Self {
            window_s,
            last_esc: Mutex::new(None),
            stopped: AtomicBool::new(false),
            reason: Mutex::new(None),
        }
    }

    /// Feed an Esc key-down at time `t` (seconds). Returns `true` if this triggers the stop.
    pub fn on_escape(&self, t: f64) -> bool {
        let mut last = self.last_esc.lock().unwrap();
        if let Some(prev) = *last {
            let dt = t - prev;
            if dt >= 0.0 && dt <= self.window_s {
                *last = None;
                drop(last);
                self.trigger("Esc pressed twice");
                return true;
            }
        }
        *last = Some(t);
        false
    }

    /// Trigger the kill switch with `reason` (first trigger wins).
    pub fn trigger(&self, reason: impl Into<String>) {
        if !self.stopped.swap(true, Ordering::SeqCst) {
            *self.reason.lock().unwrap() = Some(reason.into());
        }
    }

    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    pub fn reason(&self) -> Option<String> {
        self.reason.lock().unwrap().clone()
    }
}

// ------------------------------------------------------------------ terminal.py + gate/lines integration

/// Discard keys waiting in stdin's terminal input buffer so typeahead cannot
/// accidentally answer a confirmation prompt. Does nothing if stdin is not a TTY.
pub fn discard_typeahead() -> io::Result<()> {
    let stdin = io::stdin();
    if !stdin.is_terminal() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        #[cfg(target_os = "macos")]
        const TCIFLUSH: i32 = 1;
        #[cfg(not(target_os = "macos"))]
        const TCIFLUSH: i32 = 0;

        unsafe extern "C" {
            fn tcflush(fd: i32, queue_selector: i32) -> i32;
        }
        // SAFETY: `tcflush` is a standard POSIX call on a valid terminal fd.
        let rc = unsafe { tcflush(stdin.as_raw_fd(), TCIFLUSH) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Prompt on stdout and read one line from stdin after flushing terminal typeahead.
pub fn ask_line(prompt: &str) -> io::Result<String> {
    discard_typeahead()?;
    let mut stdout = io::stdout();
    stdout.write_all(prompt.as_bytes())?;
    stdout.flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line.trim_end_matches(['\r', '\n']).to_string())
}

/// Convert a parsed [`freefall_lines::Command`] into a [`freefall_gate::Command`].
pub fn to_gate_command(cmd: &freefall_lines::Command) -> freefall_gate::Command {
    let text = cmd
        .args
        .get("text")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let keys = cmd.args.get("keys").and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()
    });
    let key = cmd
        .args
        .get("key")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let modifier = cmd.args.get("modifier").and_then(|v| v.as_bool());
    freefall_gate::Command {
        verb: cmd.verb.clone(),
        text,
        keys,
        key,
        modifier,
    }
}

/// Run the `freefall-gate` rule layer against a parsed `freefall-lines` command.
pub fn check_command_rules(
    cmd: &freefall_lines::Command,
    rules: &Rules,
    held: &[String],
) -> Option<Verdict> {
    let gate_cmd = to_gate_command(cmd);
    rules.rule_check(&gate_cmd, held)
}

/// Check raw terminal text against `freefall-gate`'s hard deny rules
/// (destructive shell commands, PowerShell/Windows deny rules, etc.).
pub fn check_terminal_danger(text: &str, platform: Platform) -> Option<String> {
    if deny_text(text) {
        return Some("destructive or dangerous shell command".to_string());
    }
    if platform == Platform::Windows && windows_deny_text(text) {
        return Some("destructive or dangerous Windows command".to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_lines::commands::{Parsed, parse_line};
    use uuid::Uuid;

    #[test]
    fn acting_lock_is_exclusive_and_releases_on_drop() {
        let dir = std::env::temp_dir().join(format!("freefall-act-{}", Uuid::new_v4().simple()));
        let path = dir.join(ACTING_LOCK_FILE);

        let guard = acquire_acting_lock_at(&path).unwrap();
        // Second acquisition while held fails with AgentActing.
        let err = acquire_acting_lock_at(&path).unwrap_err();
        assert!(matches!(err, ActingError::AgentActing(_)));

        drop(guard);
        // After drop, acquisition succeeds again.
        let guard2 = acquire_acting_lock_at(&path).unwrap();
        drop(guard2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn egress_allows_configured_local_and_wildcard_and_rejects_others() {
        let mut cfg = Config::default();
        assert!(check_egress("provider", &cfg.provider, &cfg).is_ok());
        assert!(check_egress("provider", "ollama:qwen3-vl:8b", &cfg).is_ok());
        assert!(check_egress("decider", "local", &cfg).is_ok());
        assert!(check_egress("provider", "anthropic:claude-opus-4", &cfg).is_err());

        cfg.allowed_providers.push("anthropic".into());
        assert!(check_egress("provider", "anthropic:claude-opus-4", &cfg).is_ok());

        cfg.allowed_deciders.push("*".into());
        assert!(check_egress("decider", "gemini:gemini-2.5-flash", &cfg).is_ok());
    }

    #[test]
    fn kill_switch_double_escape_window() {
        let ks = KillSwitch::new(1.0);
        assert!(!ks.stopped());
        assert!(!ks.on_escape(1.0));
        assert!(!ks.stopped());
        // Outside window does not trigger.
        assert!(!ks.on_escape(2.5));
        assert!(!ks.stopped());
        // Within 1.0s triggers.
        assert!(ks.on_escape(3.2));
        assert!(ks.stopped());
        assert_eq!(ks.reason().as_deref(), Some("Esc pressed twice"));
    }

    #[test]
    fn terminal_danger_and_line_gate_integration() {
        assert!(check_terminal_danger("rm -rf /", Platform::Macos).is_some());
        assert!(check_terminal_danger("ls -la", Platform::Macos).is_none());

        let parsed = parse_line("press cmd+q", Some(1000), Some(800), 0, None, false);
        let Some(Parsed::Command(cmd)) = parsed else {
            panic!("expected command");
        };
        let rules = Rules::new(Platform::Macos);
        let verdict = check_command_rules(&cmd, &rules, &[]).unwrap();
        assert_eq!(verdict.action, freefall_gate::Action::Confirm);
    }
}
