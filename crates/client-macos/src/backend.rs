//! `MacOsBackend` wiring `Capture`, `Accessibility`, `Input`, `ProcessProbe`,
//! and the double-Esc kill switch monitor into `freefall_client_core`.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use freefall_client_core::backend::{Accessibility, AxAction, Backends, Capture, Frame, Input};
use freefall_client_core::lines::Button;
use freefall_client_core::plan::{Held, PlannedEvent};
use freefall_client_core::privacy::{CapturePlan, ProcessProbe, TargetBinding, WindowInfo};
use freefall_client_core::protocol::{AxElement, DisplayInfo, Mode};
use freefall_client_core::safety::{Decision, InputArbiter, UserEvent, UserEventKind};
use freefall_client_core::session::UserMonitor;

use crate::ax::{AxSource, MacOsAccessibility, RawAxNode};
use crate::displays::DisplayGeometry;
use crate::keys::{self, flags};
use crate::macos_ffi::{self, DEFAULT_JPEG_QUALITY, MouseEventKind};
use crate::proc::DarwinProcessProbe;

/// Native macOS screen capture implementing `freefall_client_core::backend::Capture`.
pub struct MacOsCapture {
    displays: Vec<DisplayGeometry>,
    owner: Option<TargetBinding>,
    jpeg_quality: u8,
    probe: DarwinProcessProbe,
}

impl MacOsCapture {
    pub fn new(owner: Option<TargetBinding>) -> Self {
        let displays = macos_ffi::list_displays().unwrap_or_default();
        Self {
            displays,
            owner,
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            probe: DarwinProcessProbe,
        }
    }
}

impl Capture for MacOsCapture {
    fn refresh(&mut self) {
        if let Ok(list) = macos_ffi::list_displays() {
            self.displays = list;
        }
    }

    fn displays(&self) -> Vec<DisplayInfo> {
        self.displays.iter().map(DisplayGeometry::to_info).collect()
    }

    fn display_bounds(&self, display: u32) -> Option<[f64; 4]> {
        self.displays
            .iter()
            .find(|d| d.id == display)
            .map(DisplayGeometry::bounds_pt)
    }

    fn windows(&self) -> Vec<WindowInfo> {
        macos_ffi::list_windows(&self.probe).unwrap_or_default()
    }

    fn grab(&mut self, display: u32, plan: &CapturePlan) -> Result<Frame, String> {
        macos_ffi::capture_display_image(display, plan, self.owner, self.jpeg_quality).map_err(String::from)
    }
}

/// Native macOS Accessibility source backed by `macos_ffi`.
pub struct NativeAxSource;

impl AxSource for NativeAxSource {
    fn snapshot(&mut self, pid: u32) -> Result<Vec<RawAxNode>, String> {
        macos_ffi::ax_snapshot(pid).map_err(String::from)
    }

    fn perform_action(&mut self, pid: u32, element: &AxElement, action: &AxAction) -> Result<&'static str, String> {
        macos_ffi::ax_perform_action(pid, element, action).map_err(String::from)
    }
}

/// Native macOS `CGEvent` input backend implementing `freefall_client_core::backend::Input`.
///
/// Enforces:
/// - Guide and DryRun modes are ALWAYS refused before touching `CGEvent`.
/// - Tracks held keys and mouse buttons via `freefall_client_core::plan::Held`
///   and releases them on `release_all`, `let_go`, or partial post failure.
pub struct MacOsInput {
    held: Held,
    pointer: (f64, f64),
    active_flags: u64,
}

impl MacOsInput {
    pub fn new() -> Self {
        Self {
            held: Held::default(),
            pointer: (0.0, 0.0),
            active_flags: flags::NONE,
        }
    }

    fn dispatch_one(&mut self, event: &PlannedEvent, target_pid: Option<u32>) -> Result<(), String> {
        match event {
            PlannedEvent::MouseMove { x, y } => {
                self.pointer = (*x, *y);
                macos_ffi::post_mouse_event(*x, *y, Button::Left, MouseEventKind::Move, target_pid)?;
            }
            PlannedEvent::MouseDown { button } => {
                let (x, y) = self.pointer;
                macos_ffi::post_mouse_event(x, y, *button, MouseEventKind::Down, target_pid)?;
            }
            PlannedEvent::MouseUp { button } => {
                let (x, y) = self.pointer;
                macos_ffi::post_mouse_event(x, y, *button, MouseEventKind::Up, target_pid)?;
            }
            PlannedEvent::Scroll { dx, dy } => {
                macos_ffi::post_scroll_event(*dx, *dy, target_pid)?;
            }
            PlannedEvent::KeyDown { key } => {
                let code = keys::keycode(key)?;
                self.active_flags |= keys::modifier_flag_for_code(code);
                macos_ffi::post_key_event(code, true, self.active_flags, target_pid)?;
            }
            PlannedEvent::KeyUp { key } => {
                let code = keys::keycode(key)?;
                self.active_flags &= !keys::modifier_flag_for_code(code);
                macos_ffi::post_key_event(code, false, self.active_flags, target_pid)?;
            }
            PlannedEvent::Unicode { text } => {
                macos_ffi::post_unicode_text(text, target_pid)?;
            }
            PlannedEvent::Sleep { ms } => {
                std::thread::sleep(Duration::from_millis(*ms));
            }
        }
        self.held.apply(event);
        Ok(())
    }

    fn release_events(&mut self, events: Vec<PlannedEvent>) -> Result<Vec<String>, String> {
        let names = self.held.names();
        for ev in &events {
            let _ = self.dispatch_one(ev, None);
        }
        self.held.clear();
        self.active_flags = flags::NONE;
        Ok(names)
    }
}

impl Default for MacOsInput {
    fn default() -> Self {
        Self::new()
    }
}

impl Input for MacOsInput {
    fn name(&self) -> &'static str {
        "cgevent"
    }

    fn post(
        &mut self,
        events: &[PlannedEvent],
        mode: Mode,
        target: Option<TargetBinding>,
    ) -> Result<&'static str, String> {
        if mode == Mode::Guide {
            return Err("bad_command: guide mode never acts".into());
        }
        if mode.posts_nothing() {
            return Err(format!("bad_command: {} mode never posts input", mode.as_str()));
        }
        let target_pid = if mode == Mode::Background {
            let binding = target.ok_or_else(|| "no_target_app".to_string())?;
            Some(binding.pid)
        } else {
            None
        };
        for ev in events {
            if let Err(err) = self.dispatch_one(ev, target_pid) {
                let _ = self.let_go();
                return Err(err);
            }
        }
        Ok(if target_pid.is_some() {
            "pid-events"
        } else {
            "hid-events"
        })
    }

    fn held(&self) -> Vec<String> {
        self.held.names()
    }

    fn release_all(&mut self) -> Result<Vec<String>, String> {
        let ups = self.held.release_events();
        self.release_events(ups)
    }

    fn let_go(&mut self) -> Result<Vec<String>, String> {
        let ups = self.held.let_go_events();
        self.release_events(ups)
    }
}

/// Top-level macOS backend factory that builds `freefall_client_core::backend::Backends`.
pub struct MacOsBackend;

impl MacOsBackend {
    /// Construct the native macOS `Backends` bundle (requires macOS at runtime).
    pub fn build(target: Option<TargetBinding>) -> Result<Backends, String> {
        #[cfg(target_os = "macos")]
        {
            let capture = MacOsCapture::new(target);
            let ax = MacOsAccessibility::new(NativeAxSource, Box::new(DarwinProcessProbe));
            let input = MacOsInput::new();
            let probe = DarwinProcessProbe;
            Ok(Backends {
                capture: Box::new(capture),
                ax: Box::new(ax),
                input: Box::new(input),
                probe: Box::new(probe),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = target;
            Err("the real macOS backends run on macOS only; use --fake here".into())
        }
    }

    /// Construct the boxed `Accessibility` backend directly from any `AxSource`.
    pub fn accessibility<S: AxSource + 'static>(source: S, probe: Box<dyn ProcessProbe>) -> Box<dyn Accessibility> {
        Box::new(MacOsAccessibility::new(source, probe))
    }
}

/// Channel-backed user-input and double-Esc kill switch monitor for macOS.
///
/// Feeds `UserEvent`s from a `CGEventTap` (or tests) into
/// `freefall_client_core::session::UserMonitor`.
pub struct MacOsMonitor {
    rx: Receiver<UserEvent>,
}

impl MacOsMonitor {
    /// Create a `(Sender<UserEvent>, MacOsMonitor)` pair.
    pub fn pair() -> (Sender<UserEvent>, Self) {
        let (tx, rx) = channel();
        (tx, Self { rx })
    }

    /// Create a monitor that emits no events (used in non-acting modes or `--fake`).
    pub fn idle() -> Self {
        let (_tx, rx) = channel();
        Self { rx }
    }

    /// Drain all queued user events without blocking.
    pub fn drain(&mut self) -> Vec<UserEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    /// Convert into the `UserMonitor` closure expected by `RunHooks`.
    pub fn into_user_monitor(mut self) -> UserMonitor {
        Box::new(move || self.drain())
    }
}

/// Convert a macOS virtual keycode key-down event into a core `UserEvent`
/// (marking `kVK_Escape` so `KillSwitch` / `InputArbiter` detects double-Esc).
pub fn key_down_user_event(keycode: u16, tag: i64, t: f64) -> UserEvent {
    UserEvent {
        kind: UserEventKind::KeyDown {
            escape: keys::is_escape(keycode),
        },
        tag,
        t,
    }
}

/// Evaluate a slice of `UserEvent`s through `InputArbiter` to check whether a
/// double-Esc kill switch was triggered.
pub fn evaluate_kill_switch(events: &[UserEvent], agent_busy: bool) -> (InputArbiter, Option<Decision>) {
    let mut arbiter = InputArbiter::new();
    let mut last_decision = None;
    for &ev in events {
        let d = arbiter.observe(ev, agent_busy);
        last_decision = Some(d);
        if d == Decision::KillAll {
            break;
        }
    }
    (arbiter, last_decision)
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_client_core::safety::EVENT_TAG;

    #[test]
    fn guide_mode_refuses_acting_commands_on_macos_input() {
        let mut input = MacOsInput::new();
        let evs = [PlannedEvent::KeyDown { key: "a".into() }];
        let err = input.post(&evs, Mode::Guide, None).unwrap_err();
        assert!(err.contains("guide mode never acts"), "unexpected error: {err}");
        assert!(input.held().is_empty());

        let dry_err = input.post(&evs, Mode::DryRun, None).unwrap_err();
        assert!(dry_err.contains("never posts input"), "unexpected error: {dry_err}");
    }

    #[test]
    fn background_mode_requires_target_binding() {
        let mut input = MacOsInput::new();
        let evs = [PlannedEvent::KeyDown { key: "a".into() }];
        let err = input.post(&evs, Mode::Background, None).unwrap_err();
        assert_eq!(err, "no_target_app");
    }

    #[test]
    fn double_esc_kill_switch_triggers_and_ignores_agent_tagged_events() {
        let (tx, mut monitor) = MacOsMonitor::pair();
        // Agent-tagged Escape must be ignored
        tx.send(key_down_user_event(keys::vk::ESCAPE, EVENT_TAG, 0.1)).unwrap();
        // User presses Escape twice within 1 second -> KillAll
        tx.send(key_down_user_event(keys::vk::ESCAPE, 0, 1.0)).unwrap();
        tx.send(key_down_user_event(keys::vk::ESCAPE, 0, 1.4)).unwrap();

        let drained = monitor.drain();
        assert_eq!(drained.len(), 3);
        let (arbiter, decision) = evaluate_kill_switch(&drained, true);
        assert_eq!(decision, Some(Decision::KillAll));
        assert!(arbiter.kill.stopped());
        assert_eq!(arbiter.kill.reason(), Some("Esc pressed twice"));
    }

    #[test]
    fn real_macos_backend_reports_platform_requirement_off_macos() {
        #[cfg(not(target_os = "macos"))]
        {
            let err = MacOsBackend::build(None).err().unwrap();
            assert!(err.contains("macOS only"), "{err}");
        }
    }
}
