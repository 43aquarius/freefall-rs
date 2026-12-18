//! Turn-by-turn `PlannerLoop`: instant command fast-path, streaming lines from
//! `PlannerProvider`, parallel safety gate (`freefall_gate` + `Decider` +
//! `ConfirmHandler`), `Executor` trait, six-clock telemetry (`SessionClock` +
//! `Telemetry`), `KillSwitch` stop-before-send, and fresh-frame replanning.
//!
//! Port of `freefall/brain/loop.py` and the safety gate orchestration.

use std::collections::{BTreeSet, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use freefall_brain_common::capture::FrameRing;
use freefall_brain_common::clock::{ActionTiming, SessionClock, Telemetry};
use freefall_brain_common::config::{FreefallConfig, local_platform, resolve_platform};
use freefall_brain_common::instant::{match_command, plan as plan_instant};
use freefall_brain_common::safety::{KillSwitch, to_gate_command};
use freefall_brain_common::types::{ActionResult, Frame, Mode};
use freefall_brain_providers::{
    CoordinateSpace, Decider, DecisionInput, DecisionQuestion, Frame as ProviderFrame,
    Message as ProviderMessage, PlanRequest, PlannerProvider,
};
use freefall_gate::{Action as GateAction, Platform as GatePlatform, Rules as GateRules, Verdict as GateVerdict};
use freefall_lines::commands::{Command, Elements, Parsed, parse_line};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::prompt::{SystemPromptOptions, TurnContext, build_context, system_prompt};
use crate::stream_guard::{
    GuardedLineStream, RepeatGuard, RepeatOutcome, StrokeLimitGuard, validate_before_dispatch,
};

pub const STOPPED_BEFORE_SEND: &str = "stopped_before_send";
pub const TARGET_NOT_IN_FRONT: &str = "target app is not in front; nothing was typed";

const MUTATING_VERBS: &[&str] = &[
    "click", "double", "drag", "scroll", "type", "press", "hold", "release", "el_press", "el_type",
    "el_focus", "open", "point", "copy",
];

/// Configuration for one [`PlannerLoop`] run.
#[derive(Debug, Clone)]
pub struct BrainConfig {
    pub max_turns: usize,
    pub max_seconds: f64,
    pub max_tokens: u32,
    pub frames_per_turn: usize,
    pub app_response_timeout_s: f64,
    pub dry_run: bool,
    pub verify_done: bool,
    pub done_threshold: f64,
    pub early_done_threshold: Option<f64>,
    pub replan_check: bool,
    pub coordinate_space: String,
    pub language: String,
    pub guide: bool,
    pub platform: Option<String>,
    pub draw: bool,
    pub draw_visible: bool,
    pub app_client: bool,
    pub background: bool,
    pub private_drive: bool,
    pub frames_held_max_s: f64,
    pub mode: Mode,
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            max_turns: 6,
            max_seconds: 120.0,
            max_tokens: 600,
            frames_per_turn: 1,
            app_response_timeout_s: 1.5,
            dry_run: true,
            verify_done: true,
            done_threshold: 0.5,
            early_done_threshold: Some(0.8),
            replan_check: false,
            coordinate_space: "auto".to_string(),
            language: String::new(),
            guide: false,
            platform: None,
            draw: true,
            draw_visible: false,
            app_client: false,
            background: false,
            private_drive: false,
            frames_held_max_s: 30.0,
            mode: Mode::DryRun,
        }
    }
}

impl BrainConfig {
    pub fn from_freefall_config(cfg: &FreefallConfig, mode: Mode) -> Self {
        let dry_run = mode == Mode::DryRun;
        Self {
            max_turns: cfg.turns_for(mode.as_str()),
            max_seconds: cfg.max_seconds,
            max_tokens: cfg.max_tokens as u32,
            frames_per_turn: cfg.frames_per_turn.max(1),
            app_response_timeout_s: cfg.app_response_timeout_s,
            dry_run,
            verify_done: !dry_run && mode != Mode::Guide,
            replan_check: !dry_run && mode != Mode::Guide,
            coordinate_space: cfg.coordinate_space.clone(),
            language: cfg.stt_language.clone(),
            guide: mode == Mode::Guide,
            background: mode == Mode::Background,
            mode,
            ..Self::default()
        }
    }
}

/// Final summary returned by [`PlannerLoop::run`] and [`crate::server::run_once`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    /// `done` | `asked` | `unverified` | `max_turns` | `timeout` | `stopped` | `stuck` | `error`
    pub status: String,
    pub summary: String,
    pub turns: usize,
    pub commands: usize,
    pub timings: Vec<ActionTiming>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_p: Option<f64>,
    #[serde(default)]
    pub failed_model: String,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub instant: bool,
}

impl RunSummary {
    pub fn new(status: impl Into<String>) -> Self {
        Self {
            status: status.into(),
            summary: String::new(),
            turns: 0,
            commands: 0,
            timings: Vec::new(),
            error: None,
            verified_p: None,
            failed_model: String::new(),
            dry_run: false,
            instant: false,
        }
    }
}

/// Alias matching Python's `RunResult`.
pub type RunResult = RunSummary;

/// Normalize chord keys: strip `right` prefix from modifiers, drop `fn` and `globe`.
pub fn chord_keys(keys: &[String]) -> BTreeSet<String> {
    keys.iter()
        .map(|k| {
            if k != "right" {
                k.strip_prefix("right").unwrap_or(k).to_string()
            } else {
                k.clone()
            }
        })
        .filter(|k| k != "fn" && k != "globe")
        .collect()
}

fn matches_combo(keys: &BTreeSet<String>, combo: &[&str]) -> bool {
    keys.len() == combo.len() && combo.iter().all(|k| keys.contains(*k))
}

/// True for a `press` of a system-wide shortcut on `platform`.
pub fn global_shortcut(cmd: &Command, platform: Option<&str>) -> bool {
    if cmd.verb != "press" {
        return false;
    }
    let Some(raw_keys) = cmd.args.get("keys").and_then(|v| v.as_array()) else {
        return false;
    };
    let keys_vec: Vec<String> = raw_keys
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    let keys = chord_keys(&keys_vec);
    let plat = resolve_platform(platform).unwrap_or_else(|_| local_platform());
    let combos: &[&[&str]] = match plat {
        "windows" => &[
            &["cmd"],
            &["cmd", "s"],
            &["cmd", "r"],
            &["cmd", "tab"],
            &["control", "escape"],
            &["option", "tab"],
            &["option", "shift", "tab"],
        ],
        "linux" => &[
            &["cmd"],
            &["cmd", "space"],
            &["cmd", "tab"],
            &["option", "tab"],
            &["option", "shift", "tab"],
            &["option", "f2"],
        ],
        _ => &[
            &["cmd", "space"],
            &["cmd", "option", "space"],
            &["cmd", "tab"],
            &["cmd", "shift", "tab"],
            &["control", "cmd", "q"],
            &["cmd", "shift", "q"],
            &["cmd", "option", "shift", "q"],
            &["cmd", "option", "escape"],
            &["cmd", "option", "shift", "escape"],
            &["cmd", "option", "d"],
            &["cmd", "f5"],
            &["cmd", "option", "f5"],
            &["control", "f2"],
            &["control", "f3"],
            &["control", "f8"],
        ],
    };
    combos.iter().any(|c| matches_combo(&keys, c))
}

/// True for a `press` refused in Private Drive mode (system shortcuts + macOS screenshots).
pub fn private_drive_shortcut(cmd: &Command, platform: Option<&str>) -> bool {
    if global_shortcut(cmd, platform) {
        return true;
    }
    let plat = resolve_platform(platform).unwrap_or_else(|_| local_platform());
    if cmd.verb != "press" || plat != "macos" {
        return false;
    }
    let Some(raw_keys) = cmd.args.get("keys").and_then(|v| v.as_array()) else {
        return false;
    };
    let keys_vec: Vec<String> = raw_keys
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    let keys = chord_keys(&keys_vec);
    let screenshots: &[&[&str]] = &[
        &["cmd", "shift", "3"],
        &["cmd", "shift", "4"],
        &["cmd", "shift", "5"],
        &["cmd", "shift", "control", "3"],
        &["cmd", "shift", "control", "4"],
        &["cmd", "shift", "control", "5"],
    ];
    screenshots.iter().any(|c| matches_combo(&keys, c))
}

/// Loose app-name match (`"Chrome"` matches `"Google Chrome"`).
pub fn same_app(opened: &str, front: &str) -> bool {
    let a = opened.trim().to_lowercase();
    let a = a.strip_suffix(".app").unwrap_or(&a).trim();
    let b = front.trim().to_lowercase();
    let b = b.strip_suffix(".app").unwrap_or(&b).trim();
    !a.is_empty() && !b.is_empty() && (a.contains(b) || b.contains(a) || b == "finder")
}

/// Execution backend for planned command lines (local dry-run, OS input, or WebSocket wire sink).
#[async_trait]
pub trait Executor: Send + Sync {
    async fn execute(&self, cmd: &Command, frame: Option<&Frame>) -> ActionResult;

    async fn release_all(&self) {}

    fn held_modifiers(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Built-in dry-run executor: records every command without posting OS input.
#[derive(Debug, Default)]
pub struct DryRunExecutor {
    clock: SessionClock,
    recorded: Mutex<Vec<String>>,
    held: Mutex<HashSet<String>>,
}

impl DryRunExecutor {
    pub fn new(clock: SessionClock) -> Self {
        Self {
            clock,
            recorded: Mutex::new(Vec::new()),
            held: Mutex::new(HashSet::new()),
        }
    }

    pub fn recorded(&self) -> Vec<String> {
        self.recorded.lock().unwrap().clone()
    }
}

#[async_trait]
impl Executor for DryRunExecutor {
    async fn execute(&self, cmd: &Command, _frame: Option<&Frame>) -> ActionResult {
        self.recorded.lock().unwrap().push(cmd.raw.clone());
        match cmd.verb.as_str() {
            "hold" => {
                if let Some(k) = cmd.args.get("key").and_then(|v| v.as_str()) {
                    self.held.lock().unwrap().insert(k.to_string());
                }
            }
            "release" => {
                if let Some(k) = cmd.args.get("key").and_then(|v| v.as_str()) {
                    let mut h = self.held.lock().unwrap();
                    if k == "all" {
                        h.clear();
                    } else {
                        h.remove(k);
                    }
                }
            }
            _ => {}
        }
        let mut res = ActionResult::ok(
            format!("dry_{}", cmd.index),
            cmd.raw.clone(),
            self.clock.now(),
        );
        res.dry_run = true;
        res
    }

    async fn release_all(&self) {
        self.held.lock().unwrap().clear();
    }

    fn held_modifiers(&self) -> Vec<String> {
        let mut out: Vec<String> = self.held.lock().unwrap().iter().cloned().collect();
        out.sort();
        out
    }
}

/// Interactive confirmation handler for `Confirm` safety verdicts.
#[async_trait]
pub trait ConfirmHandler: Send + Sync {
    async fn confirm(&self, cmd: &Command, reason: &str, risk: Option<f64>) -> bool;
}

/// Fixed-response confirmation handler for tests or headless runs.
#[derive(Debug, Clone, Copy)]
pub struct StaticConfirmHandler {
    pub approve: bool,
}

impl StaticConfirmHandler {
    pub const fn allow_all() -> Self {
        Self { approve: true }
    }

    pub const fn deny_all() -> Self {
        Self { approve: false }
    }
}

#[async_trait]
impl ConfirmHandler for StaticConfirmHandler {
    async fn confirm(&self, _cmd: &Command, _reason: &str, _risk: Option<f64>) -> bool {
        self.approve
    }
}

/// Assessed safety verdict combining rule checks and optional decider risk score.
#[derive(Debug, Clone)]
pub struct GateAssessment {
    pub action: GateAction,
    pub reason: String,
    pub risk: Option<f64>,
    pub needs_confirm: bool,
}

/// Parallel safety gate combining `freefall_gate::Rules`, a fast `Decider`, and a `ConfirmHandler`.
pub struct SafetyGate {
    pub rules: Mutex<GateRules>,
    pub decider: Option<Arc<dyn Decider>>,
    pub confirm: Arc<dyn ConfirmHandler>,
    pub live: bool,
    pub threshold: f64,
    pub timeout_s: f64,
    pub confirmations: bool,
}

impl SafetyGate {
    pub fn new(
        platform: GatePlatform,
        decider: Option<Arc<dyn Decider>>,
        confirm: Arc<dyn ConfirmHandler>,
        live: bool,
    ) -> Self {
        Self {
            rules: Mutex::new(GateRules::new(platform)),
            decider,
            confirm,
            live,
            threshold: 0.65,
            timeout_s: 3.0,
            confirmations: true,
        }
    }

    pub fn from_config(
        cfg: &FreefallConfig,
        platform: Option<&str>,
        decider: Option<Arc<dyn Decider>>,
        confirm: Arc<dyn ConfirmHandler>,
        live: bool,
    ) -> Self {
        let gp = platform
            .and_then(GatePlatform::parse)
            .unwrap_or_else(GatePlatform::host);
        let mut rules = GateRules::new(gp);
        rules.mode = if live {
            "mutating".to_string()
        } else {
            cfg.risk_check.clone()
        };
        Self {
            rules: Mutex::new(rules),
            decider,
            confirm,
            live,
            threshold: cfg.risk_threshold,
            timeout_s: cfg.risk_timeout_s,
            confirmations: cfg.confirmations,
        }
    }

    /// Run rule check + optional async risk score (safe to spawn in parallel while streaming).
    pub async fn assess(
        &self,
        cmd: &Command,
        frame: Option<&Frame>,
        reported_held: &[String],
    ) -> GateAssessment {
        let gate_cmd = to_gate_command(cmd);
        let (rule_verdict, needs_risk) = {
            let rules = self.rules.lock().unwrap();
            let v = rules.rule_check(&gate_cmd, reported_held);
            let nr = v.is_none() && rules.needs_risk_check(&gate_cmd, reported_held);
            (v, nr)
        };

        if let Some(v) = rule_verdict {
            return GateAssessment {
                needs_confirm: v.action == GateAction::Confirm,
                action: v.action,
                reason: v.reason,
                risk: None,
            };
        }

        if !needs_risk {
            return GateAssessment {
                action: GateAction::Allow,
                reason: "safe".to_string(),
                risk: Some(0.0),
                needs_confirm: false,
            };
        }

        let Some(decider) = &self.decider else {
            return GateAssessment {
                action: GateAction::Allow,
                reason: "no decider".to_string(),
                risk: None,
                needs_confirm: false,
            };
        };

        let mut input = DecisionInput::text(format!("Planned command: {}", cmd.raw));
        if let Some(f) = frame {
            input = input.with_images(vec![ProviderFrame::new(f.jpeg.clone(), f.width, f.height)]);
        }
        let q = DecisionQuestion::risk(5);
        let timeout = Duration::from_secs_f64(self.timeout_s.max(0.2));
        match tokio::time::timeout(timeout, decider.decide(&[q], &input)).await {
            Ok(Ok(answers)) => {
                let score = answers.first().and_then(|a| a.score).unwrap_or(0.0);
                if score >= self.threshold {
                    GateAssessment {
                        action: GateAction::Confirm,
                        reason: format!("risk {score:.2}"),
                        risk: Some(score),
                        needs_confirm: true,
                    }
                } else {
                    GateAssessment {
                        action: GateAction::Allow,
                        reason: format!("risk {score:.2}"),
                        risk: Some(score),
                        needs_confirm: false,
                    }
                }
            }
            Ok(Err(e)) => {
                if self.live {
                    GateAssessment {
                        action: GateAction::Confirm,
                        reason: format!("risk check failed ({e})"),
                        risk: Some(1.0),
                        needs_confirm: true,
                    }
                } else {
                    GateAssessment {
                        action: GateAction::Allow,
                        reason: format!("dry-run risk fallback ({e})"),
                        risk: None,
                        needs_confirm: false,
                    }
                }
            }
            Err(_) => {
                if self.live {
                    GateAssessment {
                        action: GateAction::Confirm,
                        reason: "risk check timed out".to_string(),
                        risk: Some(1.0),
                        needs_confirm: true,
                    }
                } else {
                    GateAssessment {
                        action: GateAction::Allow,
                        reason: "dry-run risk timeout".to_string(),
                        risk: None,
                        needs_confirm: false,
                    }
                }
            }
        }
    }

    /// Finalize an assessment in strict command order: applies confirmations-off
    /// override, invokes [`ConfirmHandler`] when live, and updates held key state.
    pub async fn finalize(
        &self,
        cmd: &Command,
        assessment: GateAssessment,
        reported_held: &[String],
    ) -> GateAssessment {
        let gate_cmd = to_gate_command(cmd);
        let mut final_verdict = GateVerdict {
            action: assessment.action,
            reason: assessment.reason.clone(),
        };

        if !self.confirmations {
            let rules = self.rules.lock().unwrap();
            final_verdict = rules.without_confirmations(&gate_cmd, final_verdict, reported_held);
        }

        let mut out = GateAssessment {
            action: final_verdict.action,
            reason: final_verdict.reason,
            risk: assessment.risk,
            needs_confirm: final_verdict.action == GateAction::Confirm,
        };

        if out.action == GateAction::Confirm && self.live {
            let approved = self.confirm.confirm(cmd, &out.reason, out.risk).await;
            if !approved {
                out.action = GateAction::Deny;
                out.reason = format!("{} (not confirmed)", out.reason);
                out.needs_confirm = false;
            }
        }

        if out.action != GateAction::Deny {
            self.rules.lock().unwrap().note_ran(&gate_cmd);
        }
        out
    }
}

/// Optional event hooks for observing `PlannerLoop` progress (e.g. WebSocket wire events).
#[async_trait]
pub trait LoopObserver: Send + Sync {
    async fn on_safety_started(&self, _cmd_id: &str, _cmd: &Command, _frame: &Frame) {}
    async fn on_safety_finished(&self, _cmd_id: &str, _assessment: &GateAssessment) {}
    async fn on_say(&self, _text: &str) {}
    async fn on_clock_report(&self, _cmd_id: &str, _timing: &ActionTiming) {}
}

#[derive(Debug, Default)]
pub struct NoopObserver;

#[async_trait]
impl LoopObserver for NoopObserver {}

/// Turn-by-turn streaming planner runtime.
pub struct PlannerLoop {
    pub provider: Arc<dyn PlannerProvider>,
    pub decider: Option<Arc<dyn Decider>>,
    pub ring: FrameRing,
    pub executor: Arc<dyn Executor>,
    pub gate: Arc<SafetyGate>,
    pub clock: SessionClock,
    pub killswitch: Arc<KillSwitch>,
    pub cfg: BrainConfig,
    pub telemetry: Option<Mutex<Telemetry>>,
    pub observer: Arc<dyn LoopObserver>,
    pub interrupted: Arc<Notify>,
    pub elements: Option<Elements>,
    pub element_lines: Vec<String>,
    pub elements_truncated: bool,
    pub app_notes: Option<(String, Vec<String>)>,
    pub hints: Vec<String>,
    pub frontmost_app: Option<String>,
    pub cursor_px: Option<(i64, i64)>,
    pub last_scroll: Option<(f64, i32, i32)>,
}

impl PlannerLoop {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider: Arc<dyn PlannerProvider>,
        decider: Option<Arc<dyn Decider>>,
        ring: FrameRing,
        executor: Arc<dyn Executor>,
        gate: Arc<SafetyGate>,
        clock: SessionClock,
        killswitch: Arc<KillSwitch>,
        cfg: BrainConfig,
    ) -> Self {
        Self {
            provider,
            decider,
            ring,
            executor,
            gate,
            clock,
            killswitch,
            cfg,
            telemetry: None,
            observer: Arc::new(NoopObserver),
            interrupted: Arc::new(Notify::new()),
            elements: None,
            element_lines: Vec::new(),
            elements_truncated: false,
            app_notes: None,
            hints: Vec::new(),
            frontmost_app: None,
            cursor_px: None,
            last_scroll: None,
        }
    }

    pub fn with_telemetry(mut self, telemetry: Telemetry) -> Self {
        self.telemetry = Some(Mutex::new(telemetry));
        self
    }

    pub fn with_observer(mut self, observer: Arc<dyn LoopObserver>) -> Self {
        self.observer = observer;
        self
    }

    fn log_event(&self, kind: &str, fields: Map<String, Value>) {
        if let Some(t) = &self.telemetry
            && let Ok(mut guard) = t.lock()
        {
            let _ = guard.event(kind, fields);
        }
    }

    fn resolved_space(&self) -> &'static str {
        match self.cfg.coordinate_space.as_str() {
            "pixels" => "pixels",
            "norm1000" => "norm1000",
            _ => match self.provider.coordinate_space() {
                CoordinateSpace::Norm1000 => "norm1000",
                CoordinateSpace::Pixels => "pixels",
            },
        }
    }

    /// Run a user task end-to-end: tries instant command fast-path first,
    /// otherwise streams turn-by-turn from `PlannerProvider` with parallel
    /// safety gating, six-clock telemetry, and fresh-frame replanning.
    pub async fn run(&mut self, task: &str) -> RunSummary {
        let mut summary = RunSummary::new("done");
        summary.dry_run = self.cfg.dry_run;
        let start_t = self.clock.now();

        let Some(first_frame) = self.ring.wait_first(Duration::from_secs(5)).await else {
            summary.status = "error".to_string();
            summary.error = Some("No screen frame available".to_string());
            return summary;
        };

        // 1. Instant command fast-path (skips LLM completely when matched)
        if !self.cfg.guide
            && let Some(intent) = match_command(
                task,
                self.last_scroll,
                Some(self.clock.now()),
                self.cfg.platform.as_deref(),
                self.frontmost_app.as_deref(),
            )
        {
            let ptr = self.cursor_px.map(|(x, y)| (x as i32, y as i32));
            if let Ok(lines) = plan_instant(
                &intent,
                first_frame.width as i32,
                first_frame.height as i32,
                ptr,
            ) {
                return self.run_instant_lines(task, &lines, &first_frame).await;
            }
        }

        // 2. Turn-by-turn planner loop
        let mut confirmed: Vec<String> = Vec::new();
        let mut feedback: Vec<String> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        let mut repeat_guard = RepeatGuard::new();
        let mut stroke_guard = StrokeLimitGuard::new();
        let mut cmd_serial: u64 = 0;

        for turn in 1..=self.cfg.max_turns {
            if self.killswitch.stopped() {
                summary.status = "stopped".to_string();
                summary.summary = self
                    .killswitch
                    .reason()
                    .unwrap_or_else(|| "stopped".to_string());
                self.executor.release_all().await;
                return summary;
            }
            if self.clock.now() - start_t >= self.cfg.max_seconds {
                summary.status = "timeout".to_string();
                summary.error = Some("Task exceeded max_seconds".to_string());
                self.executor.release_all().await;
                return summary;
            }

            summary.turns = turn;
            repeat_guard.begin_turn();
            stroke_guard.reset_turn();

            let frame = match self.ring.newest() {
                Some(f) => f,
                None => first_frame.clone(),
            };
            let changes_before = self.ring.changes();
            let space = self.resolved_space();

            let sys_prompt = system_prompt(&SystemPromptOptions {
                space: space.to_string(),
                pointer: false,
                elements: !self.element_lines.is_empty(),
                guide: self.cfg.guide,
                platform: self.cfg.platform.clone(),
                language: self.cfg.language.clone(),
                app_client: self.cfg.app_client,
                draw: self.cfg.draw,
                draw_visible: self.cfg.draw_visible,
            });

            let held_list = self.executor.held_modifiers();
            let held_str = if held_list.is_empty() {
                "none".to_string()
            } else {
                held_list.join("+")
            };

            let turn_ctx = TurnContext {
                task,
                frame: &frame,
                turn,
                max_turns: self.cfg.max_turns,
                held: &held_str,
                confirmed: &confirmed,
                feedback: &feedback,
                tasks_summary: "",
                notes: &notes,
                transcript: &[],
                cursor_px: self.cursor_px,
                hints: &self.hints,
                dry_run: self.cfg.dry_run,
                background: self.cfg.background,
                space,
                elements: &self.element_lines,
                elements_truncated: self.elements_truncated,
                guide: self.cfg.guide,
                app_notes: self
                    .app_notes
                    .as_ref()
                    .map(|(a, l)| (a.as_str(), l.as_slice())),
            };
            let user_msg = build_context(&turn_ctx);

            let images: Vec<ProviderFrame> = self
                .ring
                .latest(self.cfg.frames_per_turn)
                .into_iter()
                .map(|f| ProviderFrame::new(f.jpeg, f.width, f.height))
                .collect();

            let req = PlanRequest::new(vec![
                ProviderMessage::system(sys_prompt),
                ProviderMessage::user(user_msg),
            ])
            .with_images(images)
            .with_max_tokens(self.cfg.max_tokens);

            let request_t = self.clock.now();
            let stream_res = self.provider.stream(req).await;
            let mut stream = match stream_res {
                Ok(s) => s,
                Err(e) => {
                    summary.status = "error".to_string();
                    summary.error = Some(e.to_string());
                    summary.failed_model = self.provider.name().to_string();
                    self.executor.release_all().await;
                    return summary;
                }
            };

            let windows_keys = resolve_platform(self.cfg.platform.as_deref())
                .unwrap_or_else(|_| local_platform())
                != "macos";
            let mut guarded = match GuardedLineStream::new(
                Some(frame.width as i64),
                Some(frame.height as i64),
                space,
                self.elements.clone(),
                windows_keys,
            ) {
                Ok(g) => g,
                Err(e) => {
                    summary.status = "error".to_string();
                    summary.error = Some(e);
                    return summary;
                }
            };

            // Queue of (cmd, timing, parallel safety assessment handle)
            let mut pending_cmds: Vec<(Command, ActionTiming, Option<JoinHandle<GateAssessment>>)> =
                Vec::new();
            let mut first_token_t: Option<f64> = None;
            let mut stream_err: Option<String> = None;

            while let Some(item) = stream.next().await {
                if self.killswitch.stopped() {
                    break;
                }
                match item {
                    Ok(chunk) => {
                        let now = self.clock.now();
                        if first_token_t.is_none() {
                            first_token_t = Some(now);
                        }
                        let parsed_items = guarded.feed(&chunk);
                        if let Some(why) = guarded.guard.diverged.clone() {
                            feedback.push(format!("stream diverged: {why}; replanning"));
                            break;
                        }
                        self.enqueue_parsed(
                            parsed_items,
                            turn as u32,
                            &frame,
                            request_t,
                            first_token_t.unwrap_or(now),
                            now,
                            &held_list,
                            &mut pending_cmds,
                            &mut feedback,
                        );
                    }
                    Err(e) => {
                        stream_err = Some(e.to_string());
                        break;
                    }
                }
            }

            if stream_err.is_none() && !self.killswitch.stopped() {
                let now = self.clock.now();
                let tail = guarded.flush();
                self.enqueue_parsed(
                    tail,
                    turn as u32,
                    &frame,
                    request_t,
                    first_token_t.unwrap_or(now),
                    now,
                    &held_list,
                    &mut pending_cmds,
                    &mut feedback,
                );
            }

            if let Some(err) = stream_err
                && pending_cmds.is_empty()
            {
                summary.status = "error".to_string();
                summary.error = Some(err);
                summary.failed_model = self.provider.name().to_string();
                self.executor.release_all().await;
                return summary;
            }

            // Dispatch queued commands in strict order
            let mut turn_done: Option<String> = None;
            let mut turn_verbs: HashSet<String> = HashSet::new();
            let mut mutated = false;
            let mut last_dispatch_t: Option<f64> = None;
            let mut turn_aborted_shortcut = false;

            for (cmd, mut timing, handle) in pending_cmds {
                if self.killswitch.stopped() {
                    if let Some(h) = handle {
                        h.abort();
                    }
                    timing.extra.insert("skipped".into(), json!(STOPPED_BEFORE_SEND));
                    summary.timings.push(timing);
                    break;
                }
                if turn_aborted_shortcut {
                    if let Some(h) = handle {
                        h.abort();
                    }
                    continue;
                }

                // Pre-dispatch mode/capability/length validation
                if let Err(why) = validate_before_dispatch(
                    &cmd,
                    self.cfg.guide,
                    self.cfg.draw,
                    self.cfg.mode.as_str(),
                    self.cfg.platform.as_deref(),
                ) {
                    if let Some(h) = handle {
                        h.abort();
                    }
                    repeat_guard.note_refused();
                    feedback.push(format!("{} refused: {why}", cmd.as_written()));
                    timing.extra.insert("verdict".into(), json!("deny"));
                    timing.extra.insert("error".into(), json!(why));
                    summary.timings.push(timing);
                    continue;
                }

                // Background / Private Drive global shortcut check
                if (self.cfg.background && global_shortcut(&cmd, self.cfg.platform.as_deref()))
                    || (self.cfg.private_drive
                        && private_drive_shortcut(&cmd, self.cfg.platform.as_deref()))
                {
                    if let Some(h) = handle {
                        h.abort();
                    }
                    repeat_guard.note_refused();
                    let why = "system-wide shortcut refused in background/private mode";
                    feedback.push(format!("{} refused: {why}", cmd.as_written()));
                    timing.extra.insert("verdict".into(), json!("deny"));
                    timing.extra.insert("error".into(), json!(why));
                    summary.timings.push(timing);
                    turn_aborted_shortcut = true;
                    continue;
                }

                // Stroke limit guard
                let mouse_held = self.executor.held_modifiers().iter().any(|k| k == "mouse");
                if let Some(why) = stroke_guard.check(&cmd, mouse_held) {
                    if let Some(h) = handle {
                        h.abort();
                    }
                    feedback.push(format!("{} skipped: {why}", cmd.as_written()));
                    timing.extra.insert("stroke_limit".into(), json!(true));
                    summary.timings.push(timing);
                    continue;
                }

                // Control verbs handled inside the brain
                match cmd.verb.as_str() {
                    "done" => {
                        if let Some(h) = handle {
                            h.abort();
                        }
                        let msg = cmd
                            .args
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("done")
                            .to_string();
                        turn_verbs.insert("done".to_string());
                        turn_done = Some(msg);
                        timing.dispatched_t = Some(self.clock.now());
                        summary.timings.push(timing);
                        break;
                    }
                    "note" => {
                        if let Some(h) = handle {
                            h.abort();
                        }
                        if let Some(t) = cmd.args.get("text").and_then(|v| v.as_str()) {
                            notes.push(t.to_string());
                        }
                        turn_verbs.insert("note".to_string());
                        continue;
                    }
                    "say" => {
                        if let Some(h) = handle {
                            h.abort();
                        }
                        let text = cmd
                            .args
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        self.observer.on_say(&text).await;
                        let _ = self.executor.execute(&cmd, Some(&frame)).await;
                        turn_verbs.insert("say".to_string());
                        confirmed.push(cmd.as_written().to_string());
                        timing.dispatched_t = Some(self.clock.now());
                        summary.timings.push(timing);
                        summary.commands += 1;
                        continue;
                    }
                    "wait" => {
                        if let Some(h) = handle {
                            h.abort();
                        }
                        let ms = cmd.args.get("ms").and_then(|v| v.as_u64()).unwrap_or(100);
                        if !self.cfg.dry_run {
                            tokio::time::sleep(Duration::from_millis(ms.min(10_000))).await;
                        }
                        turn_verbs.insert("wait".to_string());
                        confirmed.push(cmd.as_written().to_string());
                        timing.dispatched_t = Some(self.clock.now());
                        summary.timings.push(timing);
                        summary.commands += 1;
                        continue;
                    }
                    _ => {}
                }

                // Repeat detector on action verbs
                if MUTATING_VERBS.contains(&cmd.verb.as_str()) && repeat_guard.record_action(&cmd) {
                    if let Some(h) = handle {
                        h.abort();
                    }
                    timing.extra.insert("repeat_skipped".into(), json!(true));
                    summary.timings.push(timing);
                    continue;
                }

                cmd_serial += 1;
                let cmd_id = format!("cmd_{cmd_serial}");
                self.observer.on_safety_started(&cmd_id, &cmd, &frame).await;

                // Await parallel safety assessment and finalize in command order
                let raw_assess = match handle {
                    Some(h) => match h.await {
                        Ok(a) => a,
                        Err(_) => GateAssessment {
                            action: GateAction::Deny,
                            reason: "safety task cancelled".to_string(),
                            risk: Some(1.0),
                            needs_confirm: false,
                        },
                    },
                    None => self.gate.assess(&cmd, Some(&frame), &held_list).await,
                };
                let verdict = self.gate.finalize(&cmd, raw_assess, &held_list).await;
                self.observer.on_safety_finished(&cmd_id, &verdict).await;

                if verdict.action == GateAction::Deny {
                    repeat_guard.note_refused();
                    feedback.push(format!(
                        "{} denied: {}",
                        cmd.as_written(),
                        verdict.reason
                    ));
                    confirmed.push(format!("{} (denied: {})", cmd.as_written(), verdict.reason));
                    timing.extra.insert("verdict".into(), json!("deny"));
                    timing.extra.insert("reason".into(), json!(verdict.reason));
                    summary.timings.push(timing);
                    if !self.cfg.dry_run {
                        break;
                    }
                    continue;
                }

                // Final kill-switch check right before sending
                if self.killswitch.stopped() {
                    timing.extra.insert("skipped".into(), json!(STOPPED_BEFORE_SEND));
                    summary.timings.push(timing);
                    break;
                }

                let res = self.executor.execute(&cmd, Some(&frame)).await;
                let dispatched = self.clock.now();
                timing.dispatched_t = Some(dispatched);
                timing.extra.insert("verdict".into(), json!(verdict.action.as_str()));
                if let Some(r) = verdict.risk {
                    timing.extra.insert("risk".into(), json!(r));
                }
                turn_verbs.insert(cmd.verb.clone());

                if res.ok {
                    confirmed.push(cmd.as_written().to_string());
                    summary.commands += 1;
                    if MUTATING_VERBS.contains(&cmd.verb.as_str()) {
                        mutated = true;
                        last_dispatch_t = Some(dispatched);
                    }
                } else {
                    let err = res.error.clone().unwrap_or_else(|| "execution error".into());
                    feedback.push(format!("{} failed: {err}", cmd.as_written()));
                    confirmed.push(format!("{} (error: {err})", cmd.as_written()));
                    timing.extra.insert("error".into(), json!(err));
                }

                self.observer.on_clock_report(&cmd_id, &timing).await;
                self.log_event("action", timing.to_json().as_object().cloned().unwrap_or_default());
                summary.timings.push(timing);
            }

            if self.killswitch.stopped() {
                summary.status = "stopped".to_string();
                summary.summary = self
                    .killswitch
                    .reason()
                    .unwrap_or_else(|| "stopped".to_string());
                self.executor.release_all().await;
                return summary;
            }

            // Guide mode stops after one answering turn (unless it asked to inspect)
            if self.cfg.guide && !turn_verbs.contains("inspect") {
                summary.status = "done".to_string();
                summary.summary = turn_done.unwrap_or_else(|| "Guided".to_string());
                return summary;
            }

            // Wait for fresh frame if mutated in live mode
            if mutated && !self.cfg.dry_run
                && let Some(dt) = last_dispatch_t
            {
                let timeout = Duration::from_secs_f64(self.cfg.app_response_timeout_s.max(0.1));
                if let Some(new_frame) = self.ring.wait_change_after(dt, timeout, None).await
                    && let Some(last) = summary.timings.last_mut()
                {
                    last.app_response_t = Some(new_frame.t);
                    last.feedback_t = Some(self.clock.now());
                }
            }

            // Handle `done` with optional decider verification
            if let Some(done_summary) = turn_done {
                if self.cfg.verify_done && !self.cfg.dry_run
                    && let Some(p) = self.verify_done(task, &done_summary).await
                {
                    summary.verified_p = Some(p);
                    if p < self.cfg.done_threshold {
                        feedback.push(format!(
                            "You wrote done, but the screen does not look finished yet (p={p:.2}). Continue."
                        ));
                        continue;
                    }
                }
                summary.status = "done".to_string();
                summary.summary = done_summary;
                self.log_done(&summary);
                return summary;
            }

            // Did the model only ask the user something?
            if turn_verbs.contains("say")
                && turn_verbs
                    .iter()
                    .all(|v| matches!(v.as_str(), "say" | "note" | "task"))
            {
                summary.status = "asked".to_string();
                summary.summary = confirmed.last().cloned().unwrap_or_default();
                self.log_done(&summary);
                return summary;
            }

            // Repeat / stuck check
            let screen_moved = self.ring.changes() > changes_before;
            match repeat_guard.after_turn(screen_moved, self.cfg.guide) {
                RepeatOutcome::Ok => {}
                RepeatOutcome::Warn(msg) => feedback.push(msg),
                RepeatOutcome::Stuck(err) => {
                    summary.status = "stuck".to_string();
                    summary.error = Some(err);
                    self.executor.release_all().await;
                    self.log_done(&summary);
                    return summary;
                }
            }
        }

        summary.status = "max_turns".to_string();
        summary.summary = format!("Reached {} turns without done", self.cfg.max_turns);
        self.executor.release_all().await;
        self.log_done(&summary);
        summary
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_parsed(
        &self,
        items: Vec<Parsed>,
        turn: u32,
        frame: &Frame,
        request_t: f64,
        line_start_t: f64,
        line_done_t: f64,
        held_list: &[String],
        pending_cmds: &mut Vec<(Command, ActionTiming, Option<JoinHandle<GateAssessment>>)>,
        feedback: &mut Vec<String>,
    ) {
        for item in items {
            match item {
                Parsed::Rejected(r) => {
                    feedback.push(format!("rejected {:?}: {}", r.raw, r.reason));
                }
                Parsed::Command(cmd) => {
                    let mut timing = ActionTiming::new(turn, cmd.index.max(0) as u32, cmd.raw.clone());
                    timing.frame_t = Some(frame.t);
                    timing.request_t = Some(request_t);
                    timing.headers_t = Some(line_start_t);
                    timing.line_start_t = Some(line_start_t);
                    timing.line_done_t = Some(line_done_t);

                    // Spawn parallel safety assessment immediately for non-control commands
                    let handle = if matches!(cmd.verb.as_str(), "done" | "note" | "say" | "wait") {
                        None
                    } else {
                        let gate = Arc::clone(&self.gate);
                        let cmd_clone = cmd.clone();
                        let frame_clone = frame.clone();
                        let held_clone = held_list.to_vec();
                        Some(tokio::spawn(async move {
                            gate.assess(&cmd_clone, Some(&frame_clone), &held_clone).await
                        }))
                    };
                    pending_cmds.push((cmd, timing, handle));
                }
            }
        }
    }

    async fn run_instant_lines(&mut self, task: &str, lines: &[String], frame: &Frame) -> RunSummary {
        let mut summary = RunSummary::new("done");
        summary.dry_run = self.cfg.dry_run;
        summary.instant = true;
        summary.turns = 0;

        let windows_keys = resolve_platform(self.cfg.platform.as_deref())
            .unwrap_or_else(|_| local_platform())
            != "macos";
        let held_list = self.executor.held_modifiers();

        for (idx, raw) in lines.iter().enumerate() {
            if self.killswitch.stopped() {
                summary.status = "stopped".to_string();
                summary.summary = self
                    .killswitch
                    .reason()
                    .unwrap_or_else(|| "stopped".to_string());
                return summary;
            }
            let parsed = parse_line(
                raw,
                Some(frame.width as i64),
                Some(frame.height as i64),
                idx as i64,
                self.elements.as_ref(),
                windows_keys,
            );
            let Some(Parsed::Command(cmd)) = parsed else {
                summary.status = "error".to_string();
                summary.error = Some(format!("instant line rejected: {raw}"));
                return summary;
            };

            let now = self.clock.now();
            let mut timing = ActionTiming::new(0, idx as u32, cmd.raw.clone());
            timing.frame_t = Some(frame.t);
            timing.request_t = Some(now);
            timing.headers_t = Some(now);
            timing.line_start_t = Some(now);
            timing.line_done_t = Some(now);

            let cmd_id = format!("instant_{idx}");
            self.observer.on_safety_started(&cmd_id, &cmd, frame).await;
            let assessed = self.gate.assess(&cmd, Some(frame), &held_list).await;
            let verdict = self.gate.finalize(&cmd, assessed, &held_list).await;
            self.observer.on_safety_finished(&cmd_id, &verdict).await;

            if verdict.action == GateAction::Deny {
                summary.status = "stopped".to_string();
                summary.error = Some(format!("denied: {}", verdict.reason));
                timing.extra.insert("verdict".into(), json!("deny"));
                summary.timings.push(timing);
                return summary;
            }

            let res = self.executor.execute(&cmd, Some(frame)).await;
            timing.dispatched_t = Some(self.clock.now());
            if !res.ok {
                summary.status = "error".to_string();
                summary.error = res.error;
                summary.timings.push(timing);
                return summary;
            }
            if cmd.verb == "scroll" {
                let dx = cmd.int("dx") as i32;
                let dy = cmd.int("dy") as i32;
                self.last_scroll = Some((self.clock.now(), dx, dy));
            }
            summary.commands += 1;
            self.observer.on_clock_report(&cmd_id, &timing).await;
            summary.timings.push(timing);
        }

        summary.summary = format!("Instant: {task}");
        self.log_done(&summary);
        summary
    }

    async fn verify_done(&self, task: &str, claim: &str) -> Option<f64> {
        let decider = self.decider.as_ref()?;
        let frame = self.ring.newest()?;
        let q = DecisionQuestion::step_done();
        let input = DecisionInput::text(format!("Task: {task}\nClaimed done: {claim}"))
            .with_images(vec![ProviderFrame::new(frame.jpeg, frame.width, frame.height)]);
        match tokio::time::timeout(Duration::from_secs(6), decider.decide(&[q], &input)).await {
            Ok(Ok(answers)) => answers.first().and_then(|a| a.probability),
            Ok(Err(e)) => {
                debug!("verify_done error: {e}");
                None
            }
            Err(_) => {
                warn!("verify_done timed out");
                None
            }
        }
    }

    fn log_done(&self, summary: &RunSummary) {
        let mut fields = Map::new();
        fields.insert("status".into(), json!(summary.status));
        fields.insert("summary".into(), json!(summary.summary));
        fields.insert("turns".into(), json!(summary.turns));
        fields.insert("commands".into(), json!(summary.commands));
        fields.insert("instant".into(), json!(summary.instant));
        self.log_event("run_done", fields);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_brain_providers::providers::fake::FakeProvider;

    fn test_frame() -> Frame {
        Frame::new(vec![0xff, 0xd8, 0xff, 0xd9], 1280, 720, 0.1)
    }

    #[tokio::test]
    async fn planner_loop_streams_and_completes_dry_run() {
        let provider = Arc::new(FakeProvider::new("fake", vec![
            "click 100 200\ntype \"hello\"\ndone \"Typed hello\"\n".to_string(),
        ]));
        let clock = SessionClock::new();
        let ring = FrameRing::new(4);
        ring.push(test_frame(), Some(1));

        let exec = Arc::new(DryRunExecutor::new(clock.clone()));
        let gate = Arc::new(SafetyGate::new(
            GatePlatform::Macos,
            None,
            Arc::new(StaticConfirmHandler::allow_all()),
            false,
        ));
        let ks = Arc::new(KillSwitch::default());
        let cfg = BrainConfig {
            dry_run: true,
            verify_done: false,
            ..Default::default()
        };

        let mut loop_runner = PlannerLoop::new(
            provider,
            None,
            ring,
            exec.clone(),
            gate,
            clock,
            ks,
            cfg,
        );

        let res = loop_runner.run("Click the input and type hello").await;
        assert_eq!(res.status, "done");
        assert_eq!(res.summary, "Typed hello");
        assert_eq!(res.turns, 1);
        assert_eq!(res.commands, 2);
        assert_eq!(exec.recorded(), vec!["click 100 200", "type \"hello\""]);
    }

    #[tokio::test]
    async fn planner_loop_uses_instant_fast_path() {
        // Provider would fail if called, proving instant fast-path skipped it
        let provider = Arc::new(FakeProvider::new("fake", vec![]));
        let clock = SessionClock::new();
        let ring = FrameRing::new(4);
        ring.push(test_frame(), Some(1));

        let exec = Arc::new(DryRunExecutor::new(clock.clone()));
        let gate = Arc::new(SafetyGate::new(
            GatePlatform::Macos,
            None,
            Arc::new(StaticConfirmHandler::allow_all()),
            false,
        ));
        let ks = Arc::new(KillSwitch::default());
        let mut loop_runner = PlannerLoop::new(
            provider,
            None,
            ring,
            exec.clone(),
            gate,
            clock,
            ks,
            BrainConfig::default(),
        );

        let res = loop_runner.run("scroll down").await;
        assert_eq!(res.status, "done");
        assert!(res.instant);
        assert_eq!(res.turns, 0);
        assert_eq!(res.commands, 1);
        assert!(exec.recorded()[0].starts_with("scroll "));
    }

    #[tokio::test]
    async fn planner_loop_honors_killswitch_before_send() {
        let provider = Arc::new(FakeProvider::new("fake", vec![
            "click 10 20\ndone \"never\"\n".to_string(),
        ]));
        let clock = SessionClock::new();
        let ring = FrameRing::new(4);
        ring.push(test_frame(), Some(1));

        let exec = Arc::new(DryRunExecutor::new(clock.clone()));
        let gate = Arc::new(SafetyGate::new(
            GatePlatform::Macos,
            None,
            Arc::new(StaticConfirmHandler::allow_all()),
            false,
        ));
        let ks = Arc::new(KillSwitch::default());
        ks.trigger("Esc pressed twice");

        let mut loop_runner = PlannerLoop::new(
            provider,
            None,
            ring,
            exec.clone(),
            gate,
            clock,
            ks,
            BrainConfig::default(),
        );

        let res = loop_runner.run("Do something").await;
        assert_eq!(res.status, "stopped");
        assert!(exec.recorded().is_empty());
    }

    #[tokio::test]
    async fn planner_loop_blocks_dangerous_shell_text_via_gate() {
        let provider = Arc::new(FakeProvider::new("fake", vec![
            "type \"rm -rf /\"\ndone \"attempted\"\n".to_string(),
        ]));
        let clock = SessionClock::new();
        let ring = FrameRing::new(4);
        ring.push(test_frame(), Some(1));

        let exec = Arc::new(DryRunExecutor::new(clock.clone()));
        let gate = Arc::new(SafetyGate::new(
            GatePlatform::Macos,
            None,
            Arc::new(StaticConfirmHandler::allow_all()),
            false,
        ));
        let ks = Arc::new(KillSwitch::default());

        let mut loop_runner = PlannerLoop::new(
            provider,
            None,
            ring,
            exec.clone(),
            gate,
            clock,
            ks,
            BrainConfig::default(),
        );

        let res = loop_runner.run("Clean up everything").await;
        assert_eq!(res.status, "done");
        // Dangerous command was denied by gate and never reached executor
        assert!(exec.recorded().is_empty());
    }
}
