//! Pure-Rust Freefall client for macOS.
//!
//! Implements `freefall-client-core`'s backend traits (`Capture`, `Accessibility`,
//! `Input`, `ProcessProbe`) using macOS `CoreGraphics`, `ApplicationServices`,
//! `CGEvent`, and Darwin `proc_pidinfo`, with pure-Rust platform-independent
//! logic and safe non-macOS fallbacks so the full test suite runs on any OS.

pub mod ax;
pub mod backend;
pub mod displays;
pub mod keys;
pub mod macos_ffi;
pub mod proc;

use freefall_client_core::consent::Gate;
use freefall_client_core::fakes;
use freefall_client_core::privacy::{CaptureScope, TargetBinding};
use freefall_client_core::runner::{self, Args, FAKE_TARGET, RunHooks};
use freefall_client_core::session::ClientConfig;

use crate::backend::{MacOsBackend, MacOsMonitor};

/// Wire `client` identifier reported in `session.create`.
pub const CLIENT_NAME: &str = concat!(
    "freefall-macos/",
    env!("CARGO_PKG_VERSION_MAJOR"),
    ".",
    env!("CARGO_PKG_VERSION_MINOR")
);

/// Wire `platform` identifier reported for macOS sessions.
pub const PLATFORM: &str = "macos";

/// Extra CLI help note for `--target-app`.
pub const TARGET_APP_USAGE: &str = "       [--target-app NAME]  alias for --private NAME (Private mode bound to one app)";

/// Normalize macOS CLI flags before handing off to `freefall_client_core::runner::parse_args`.
///
/// Accepts `--target-app NAME` as an alias for `--private NAME`, alongside all
/// standard flags (`--fake`, `--brain`, `--mode`, `--private`, `--text`,
/// `--seconds`, `--yes`, `--help`).
pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut normalized = Vec::with_capacity(args.len());
    for arg in args {
        if arg == "--target-app" {
            normalized.push("--private".to_string());
        } else if let Some(rest) = arg.strip_prefix("--target-app=") {
            normalized.push("--private".to_string());
            normalized.push(rest.to_string());
        } else {
            normalized.push(arg.clone());
        }
    }
    runner::parse_args(&normalized)
}

/// Build a `ClientConfig` for macOS with `platform = Some("macos")` explicitly set.
pub fn client_config(a: &Args, target: TargetBinding) -> ClientConfig {
    let mut cfg = ClientConfig::new(CLIENT_NAME);
    cfg.platform = Some(PLATFORM.to_string());
    cfg.mode = a.mode;
    if let Some(name) = &a.private {
        cfg.scope = CaptureScope::Private {
            display: 1,
            binding: target,
            name: name.clone(),
        };
    }
    cfg
}

/// Shown before the first frame: what is shared, with whom, and how to stop.
pub fn disclosure(a: &Args) -> String {
    let what = match &a.private {
        Some(name) => format!("only the windows of {name} (Private mode)"),
        None => "your full screen (display 1)".into(),
    };
    format!(
        "Freefall is sharing {what} with the brain at {} until this run ends. \
         Press Esc twice to stop everything.",
        a.brain
    )
}

/// Run against the brain with the real macOS backends.
pub fn run_real(a: &Args, output: impl FnMut(String)) -> Result<(), String> {
    let target = a.private.as_ref().map(|_| FAKE_TARGET);
    let backends = MacOsBackend::build(target)?;
    let monitor = MacOsMonitor::idle();
    let hooks = RunHooks {
        target: target.unwrap_or(FAKE_TARGET),
        user_events: monitor.into_user_monitor(),
        consent: Some(Gate::terminal(a.yes).sharing(disclosure(a))),
        owner_token: None,
    };
    runner::run_with_output(CLIENT_NAME, a, backends, hooks, output)
}

/// Execute the CLI with an explicit argument slice and output sink.
pub fn run_cli(args: &[String], output: impl FnMut(String)) -> i32 {
    let a = match parse_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            if e.starts_with("usage:") || e.contains("\nusage:") {
                eprintln!("{TARGET_APP_USAGE}");
            }
            return 2;
        }
    };
    let result = if a.fake || a.text.is_none() {
        let backends = fakes::backends(a.private.as_ref().map(|_| FAKE_TARGET)).0;
        runner::run_with_output(CLIENT_NAME, &a, backends, RunHooks::fake(), output)
    } else {
        run_real(&a, output)
    };
    runner::exit_code(result)
}

/// Binary entry point: `--fake` runs the fake backends on any OS; otherwise
/// builds the real macOS backends (macOS only).
pub fn main() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    run_cli(&args, |line| println!("{line}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_client_core::protocol::Mode;
    use freefall_client_core::safety::{self, Decision, InputArbiter};
    use freefall_client_core::session::Client;
    use freefall_client_core::transport::{Incoming, Transport};
    use serde_json::{Value, json};
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;
    use std::time::Duration;

    struct ScriptedTransport {
        sent: Rc<RefCell<Vec<Value>>>,
        inbox: VecDeque<Incoming>,
    }

    impl ScriptedTransport {
        fn new(messages: Vec<Value>) -> (Self, Rc<RefCell<Vec<Value>>>) {
            let sent = Rc::new(RefCell::new(Vec::new()));
            let t = Self {
                sent: Rc::clone(&sent),
                inbox: messages
                    .into_iter()
                    .map(|v| Incoming::Text(v.to_string()))
                    .collect(),
            };
            (t, sent)
        }
    }

    impl Transport for ScriptedTransport {
        fn send_text(&mut self, msg: String) -> Result<(), String> {
            let parsed: Value = serde_json::from_str(&msg).map_err(|e| e.to_string())?;
            self.sent.borrow_mut().push(parsed);
            Ok(())
        }
        fn send_binary(&mut self, _bytes: Vec<u8>) -> Result<(), String> {
            Ok(())
        }
        fn recv(&mut self, _timeout: Duration) -> Result<Option<Incoming>, String> {
            Ok(self.inbox.pop_front())
        }
    }

    #[test]
    fn client_name_and_platform_report_macos() {
        let release = CLIENT_NAME.strip_prefix("freefall-macos/").unwrap();
        assert!(release.split('.').eq(env!("CARGO_PKG_VERSION").split('.').take(2)));
        let args = parse_args(&[
            "--fake".into(),
            "--brain".into(),
            "ws://127.0.0.1:8765/v1/session".into(),
            "--mode".into(),
            "guide".into(),
            "--target-app".into(),
            "Safari".into(),
            "--text".into(),
            "show me settings".into(),
        ])
        .unwrap();
        assert!(args.fake);
        assert_eq!(args.mode, Mode::Guide);
        assert_eq!(args.private.as_deref(), Some("Safari"));
        assert_eq!(args.text.as_deref(), Some("show me settings"));

        let cfg = client_config(&args, FAKE_TARGET);
        assert_eq!(cfg.platform.as_deref(), Some("macos"));
        assert_eq!(cfg.client_name, CLIENT_NAME);
        assert_eq!(cfg.mode, Mode::Guide);
        assert!(matches!(cfg.scope, CaptureScope::Private { ref name, .. } if name == "Safari"));
    }

    #[test]
    fn disclosure_describes_scope_and_double_esc() {
        let full = parse_args(&["--fake".into()]).unwrap();
        assert!(disclosure(&full).contains("full screen"));
        assert!(disclosure(&full).contains("Esc twice"));

        let private = parse_args(&["--target-app".into(), "TextEdit".into()]).unwrap();
        assert!(disclosure(&private).contains("only the windows of TextEdit"));
    }

    #[test]
    fn fake_backend_session_reports_macos_platform_and_refuses_guide_acting() {
        let args = parse_args(&[
            "--fake".into(),
            "--mode".into(),
            "guide".into(),
            "--target-app".into(),
            "Safari".into(),
            "--text".into(),
            "help".into(),
        ])
        .unwrap();
        let cfg = client_config(&args, FAKE_TARGET);
        let (backends, handles) = fakes::backends(Some(FAKE_TARGET));

        let created_msg = json!({
            "type": "session.created",
            "session": "sess-macos-1",
            "ts": 1.0,
            "data": {
                "session": "sess-macos-1",
                "brain": "test-brain/0.1"
            }
        });
        let (transport, sent) = ScriptedTransport::new(vec![created_msg]);
        let mut client = Client::new(cfg, transport, backends);
        let created = client.start(Duration::from_secs(1)).unwrap();
        assert_eq!(created.session, "sess-macos-1");

        // Verify session.create payload reports platform = "macos" and client = CLIENT_NAME.
        let create_msg = &sent.borrow()[0];
        assert_eq!(create_msg["type"], "session.create");
        assert_eq!(create_msg["data"]["platform"], "macos");
        assert_eq!(create_msg["data"]["client"], CLIENT_NAME);

        // Verify Guide mode refuses acting commands at the core mode gate too.
        let gate_err = safety::check_mode(Mode::Guide, None, false, true).unwrap_err();
        assert!(gate_err.contains("guide mode never acts"));
        assert!(handles.posted.borrow().is_empty());
    }

    #[test]
    fn double_esc_monitor_integrates_with_session_user_monitor() {
        let (tx, monitor) = MacOsMonitor::pair();
        tx.send(backend::key_down_user_event(keys::vk::ESCAPE, 0, 10.0)).unwrap();
        tx.send(backend::key_down_user_event(keys::vk::ESCAPE, 0, 10.3)).unwrap();

        let mut user_mon = monitor.into_user_monitor();
        let events = user_mon();
        assert_eq!(events.len(), 2);

        let mut arbiter = InputArbiter::new();
        assert_eq!(arbiter.observe(events[0], false), Decision::Ignore);
        assert_eq!(arbiter.observe(events[1], false), Decision::KillAll);
        assert!(arbiter.kill.stopped());
    }
}
