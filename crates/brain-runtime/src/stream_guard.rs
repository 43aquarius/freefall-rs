//! Streaming line parser, offset deduplication, repeat/loop detector,
//! draw-stroke limit guard, and pre-dispatch command validation.
//!
//! Port of `freefall/brain/stream_guard.py` plus the streaming validation,
//! stroke-limit, and repeat-detection guards from `freefall/brain/loop.py`.

use std::collections::BTreeMap;

use freefall_brain_common::config::{local_platform, resolve_platform};
use freefall_brain_providers::PlanChunk;
use freefall_lines::commands::{Command, Elements, LineParser, Parsed};
use freefall_lines::draw;

use crate::prompt::{MAX_STROKE_POINTS, MAX_STROKES_PER_TURN};

/// Maximum out-of-order chunks waiting for a gap before the stream is considered broken.
pub const MAX_PENDING: usize = 256;

/// Consecutive turns where every line was refused before stopping as stuck.
pub const REFUSED_TURNS_LIMIT: usize = 3;
pub const REFUSED_STUCK: &str = "every line was refused";

/// Maximum characters in one `type` line in Windows Drive mode.
pub const WINDOWS_DRIVE_TYPE_CHARS: usize = 1_000;

/// Deduplicate and reorder streamed planner chunks (`PlanChunk`), ensuring
/// each line runs at most once even across reconnects or retries.
#[derive(Debug, Default, Clone)]
pub struct StreamGuard {
    /// Text already emitted downstream to the line parser.
    pub text: String,
    pub attempt: u32,
    got: String,
    pending: BTreeMap<usize, String>,
    pub repeats: usize,
    pub reordered: usize,
    pub restarts: usize,
    pub diverged: Option<String>,
}

impl StreamGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of chunks still waiting for an earlier gap.
    pub fn missing(&self) -> usize {
        self.pending.len()
    }

    /// Feed a plain (unpositioned) text chunk.
    pub fn feed_plain(&mut self, chunk: &str) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        self.got.push_str(chunk);
        self.emit()
    }

    /// Feed a [`PlanChunk`] (either plain or offset+attempt positioned).
    pub fn feed(&mut self, chunk: &PlanChunk) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        let Some(offset) = chunk.offset else {
            return self.feed_plain(&chunk.text);
        };
        if chunk.attempt < self.attempt {
            self.repeats += 1;
            return String::new();
        }
        if chunk.attempt > self.attempt {
            self.attempt = chunk.attempt;
            self.restarts += 1;
            self.got.clear();
            self.pending.clear();
        }

        let s = chunk.text.as_str();
        let end = offset.saturating_add(s.len());
        let have = self.got.len();

        if end <= have {
            if self.got.get(offset..end) != Some(s) {
                return self.stop("the same part of the reply arrived with different text");
            }
            self.repeats += 1;
            return String::new();
        }

        if offset > have {
            if let Some(existing) = self.pending.get(&offset) {
                if existing != s {
                    return self.stop("the same part of the reply arrived with different text");
                }
                self.repeats += 1;
                return String::new();
            }
            if self.pending.len() >= MAX_PENDING {
                return self.stop("too many chunks out of order");
            }
            self.pending.insert(offset, s.to_string());
            self.reordered += 1;
            return String::new();
        }

        let overlap = have - offset;
        if self.got.get(offset..) != s.get(..overlap) {
            return self.stop("the same part of the reply arrived with different text");
        }
        if let Some(tail) = s.get(overlap..) {
            self.got.push_str(tail);
        } else {
            return self.stop("the same part of the reply arrived with different text");
        }

        self.drain();
        self.emit()
    }

    fn drain(&mut self) {
        while !self.pending.is_empty() {
            let have = self.got.len();
            let ready: Vec<usize> = self
                .pending
                .keys()
                .copied()
                .take_while(|&o| o <= have)
                .collect();
            if ready.is_empty() {
                return;
            }
            for o in ready {
                let Some(s) = self.pending.remove(&o) else {
                    continue;
                };
                let cur_have = self.got.len();
                let end = o.saturating_add(s.len());
                if end <= cur_have {
                    if self.got.get(o..end) != Some(s.as_str()) {
                        self.stop("the same part of the reply arrived with different text");
                        return;
                    }
                    continue;
                }
                let overlap = cur_have - o;
                if self.got.get(o..) != s.get(..overlap) {
                    self.stop("the same part of the reply arrived with different text");
                    return;
                }
                if let Some(tail) = s.get(overlap..) {
                    self.got.push_str(tail);
                } else {
                    self.stop("the same part of the reply arrived with different text");
                    return;
                }
            }
        }
    }

    fn emit(&mut self) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        let n = self.text.len();
        if self.got.len() <= n {
            if self.text.get(..self.got.len()) != Some(self.got.as_str()) {
                return self.stop("the model started its reply over with different lines");
            }
            return String::new();
        }
        if self.got.get(..n) != Some(self.text.as_str()) {
            return self.stop("the model started its reply over with different lines");
        }
        let new = self.got[n..].to_string();
        self.text = self.got.clone();
        new
    }

    fn stop(&mut self, why: &str) -> String {
        self.diverged = Some(why.to_string());
        self.pending.clear();
        String::new()
    }
}

/// Enforces `MAX_STROKES_PER_TURN` and `MAX_STROKE_POINTS` for mouse drawing in one turn.
#[derive(Debug, Default, Clone)]
pub struct StrokeLimitGuard {
    pub strokes: usize,
    pub stroke_points: usize,
    pub capped: bool,
}

impl StrokeLimitGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_turn(&mut self) {
        self.strokes = 0;
        self.stroke_points = 0;
        self.capped = false;
    }

    /// Returns `Some(reason)` if `cmd` exceeds the turn's mouse-drawing limit
    /// and should be skipped; `release` always runs to avoid stuck buttons.
    pub fn check(&mut self, cmd: &Command, mouse_held: bool) -> Option<String> {
        let key = cmd.args.get("key").and_then(|v| v.as_str());
        if self.capped {
            if cmd.verb == "release" && (key != Some("mouse") || mouse_held) {
                return None;
            }
            return Some("an earlier line went past the drawing limit".to_string());
        }
        if cmd.verb == "drag" || (cmd.verb == "hold" && key == Some("mouse")) {
            if self.strokes >= MAX_STROKES_PER_TURN {
                self.capped = true;
                return Some(format!("more than {MAX_STROKES_PER_TURN} strokes in one turn"));
            }
            self.strokes += 1;
            if cmd.verb == "hold" {
                self.stroke_points = 0;
            }
        } else if cmd.verb == "move" && mouse_held {
            if self.stroke_points >= MAX_STROKE_POINTS {
                self.capped = true;
                return Some(format!(
                    "more than {MAX_STROKE_POINTS} move points in one stroke"
                ));
            }
            self.stroke_points += 1;
        }
        None
    }
}

/// Outcome of evaluating a turn in [`RepeatGuard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepeatOutcome {
    Ok,
    Warn(String),
    Stuck(String),
}

/// Detects repeated identical action sequences across turns when the screen
/// does not change, as well as repeated all-refused turns.
#[derive(Debug, Default, Clone)]
pub struct RepeatGuard {
    prev_actions: Vec<String>,
    turn_actions: Vec<String>,
    repeat_blocked: Vec<String>,
    repeat_streak: usize,
    refused_streak: usize,
    refused_turn: bool,
}

impl RepeatGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin_turn(&mut self) {
        self.turn_actions.clear();
        self.repeat_blocked.clear();
        self.refused_turn = false;
    }

    pub fn note_refused(&mut self) {
        self.refused_turn = true;
    }

    /// Record an action line; returns `true` when it should be skipped because
    /// the last two turns ran the exact same actions without screen change.
    pub fn record_action(&mut self, cmd: &Command) -> bool {
        let i = self.turn_actions.len();
        let written = cmd.as_written().to_string();
        self.turn_actions.push(written.clone());
        let blocked = self.repeat_streak >= 1
            && self.prev_actions.len() >= i + 1
            && self.turn_actions[..=i] == self.prev_actions[..=i];
        if blocked {
            self.repeat_blocked.push(written);
        }
        blocked
    }

    /// Finalize the turn after all commands ran.
    pub fn after_turn(&mut self, screen_moved: bool, guide: bool) -> RepeatOutcome {
        if self.turn_actions.is_empty() {
            if self.refused_turn && !guide {
                self.refused_streak += 1;
                if self.refused_streak >= REFUSED_TURNS_LIMIT {
                    return RepeatOutcome::Stuck(format!(
                        "{REFUSED_STUCK} in {} turns in a row, so nothing ran",
                        self.refused_streak
                    ));
                }
            }
            return RepeatOutcome::Ok;
        }
        self.refused_streak = 0;

        if self.turn_actions == self.prev_actions && !screen_moved {
            self.repeat_streak += 1;
        } else {
            self.repeat_streak = 0;
        }
        self.prev_actions = self.turn_actions.clone();

        if self.repeat_blocked.len() == self.turn_actions.len() {
            let mut msg = format!(
                "skipped a third attempt at the same actions: {}",
                self.repeat_blocked.join("; ")
            );
            msg.truncate(300);
            return RepeatOutcome::Stuck(msg);
        }

        if self.repeat_streak == 1 {
            return RepeatOutcome::Warn(format!(
                "You wrote exactly the same actions as last turn: {}. They did not finish \
                 the task. Do something different, or say what is blocking you. The same actions again will be skipped.",
                self.turn_actions.join("; ")
            ));
        }

        RepeatOutcome::Ok
    }
}

/// Guide-mode allowed verbs (never operates the computer).
pub const GUIDE_VERBS: &[&str] = &[
    "say",
    "point_at",
    "circle",
    "arrow",
    "highlight",
    "clear",
    "inspect",
    "note",
    "done",
    "box",
    "ellipse",
    "line",
    "stroke",
    "step",
    "label",
    "card",
    "text",
    "pen",
    "marker",
    "erase",
    "answer",
];

/// Validate a parsed command against mode/platform/capability rules before dispatch.
pub fn validate_before_dispatch(
    cmd: &Command,
    guide: bool,
    draw_enabled: bool,
    mode: &str,
    platform: Option<&str>,
) -> Result<(), String> {
    if guide && !GUIDE_VERBS.contains(&cmd.verb.as_str()) {
        return Err("guide_mode: Guide never acts".to_string());
    }
    if !draw_enabled && draw::is_any_draw_verb(&cmd.verb) {
        let legacy = matches!(cmd.verb.as_str(), "circle" | "arrow" | "highlight" | "clear")
            && cmd.args.get("label").is_none()
            && cmd.args.get("id").is_none();
        if !legacy {
            return Err(
                "this client cannot draw that; use say, point, or plain circle, arrow and highlight \
                 lines without labels, ids or options"
                    .to_string(),
            );
        }
    }
    if let Some(err) = type_too_long(cmd, mode, platform) {
        return Err(err);
    }
    Ok(())
}

/// Windows Drive `type` length cap (`WINDOWS_DRIVE_TYPE_CHARS`).
pub fn type_too_long(cmd: &Command, mode: &str, platform: Option<&str>) -> Option<String> {
    let plat = resolve_platform(platform).unwrap_or_else(|_| local_platform());
    if cmd.verb != "type" || mode != "drive" || plat != "windows" {
        return None;
    }
    let n = cmd
        .args
        .get("text")
        .and_then(|v| v.as_str())
        .map(|s| s.chars().count())
        .unwrap_or(0);
    if n <= WINDOWS_DRIVE_TYPE_CHARS {
        return None;
    }
    Some(format!(
        "type of {n} characters refused: Windows Drive types at most {WINDOWS_DRIVE_TYPE_CHARS} \
         characters in one type line. Nothing was typed. Split the text into type lines of at most \
         {WINDOWS_DRIVE_TYPE_CHARS} characters each."
    ))
}

/// Combined streaming pipeline: [`StreamGuard`] -> [`LineParser`].
#[derive(Debug, Clone)]
pub struct GuardedLineStream {
    pub guard: StreamGuard,
    pub parser: LineParser,
}

impl GuardedLineStream {
    pub fn new(
        width: Option<i64>,
        height: Option<i64>,
        space: &str,
        elements: Option<Elements>,
        windows_keys: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            guard: StreamGuard::new(),
            parser: LineParser::new(width, height, space, elements, windows_keys)?,
        })
    }

    pub fn feed(&mut self, chunk: &PlanChunk) -> Vec<Parsed> {
        let delta = self.guard.feed(chunk);
        if delta.is_empty() {
            return Vec::new();
        }
        self.parser.feed(&delta)
    }

    pub fn flush(&mut self) -> Vec<Parsed> {
        if self.guard.diverged.is_some() {
            return Vec::new();
        }
        self.parser.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_lines::parse_line;

    #[test]
    fn stream_guard_deduplicates_reorders_and_detects_divergence() {
        let mut g = StreamGuard::new();
        // Out of order chunk arrives first
        assert_eq!(g.feed(&PlanChunk::delta("20\n", 9, 0)), "");
        assert_eq!(g.missing(), 1);
        assert_eq!(g.reordered, 1);

        // First chunk fills the gap
        assert_eq!(g.feed(&PlanChunk::delta("click 10 ", 0, 0)), "click 10 20\n");
        assert_eq!(g.missing(), 0);

        // Duplicate chunk is dropped
        assert_eq!(g.feed(&PlanChunk::delta("click 10 ", 0, 0)), "");
        assert_eq!(g.repeats, 1);

        // Retry (attempt 1) with matching prefix emits only new suffix
        assert_eq!(g.feed(&PlanChunk::delta("click 10 20\nwait 100\n", 0, 1)), "wait 100\n");
        assert_eq!(g.restarts, 1);

        // Attempt 2 diverges from already-emitted text
        assert_eq!(g.feed(&PlanChunk::delta("click 99 99\n", 0, 2)), "");
        assert!(g.diverged.is_some());
    }

    #[test]
    fn stroke_limit_guard_caps_strokes_and_allows_release() {
        let mut sg = StrokeLimitGuard::new();
        let drag = match parse_line("drag 10 10 20 20", Some(200), Some(200), 0, None, false).unwrap() {
            Parsed::Command(c) => c,
            _ => panic!("expected command"),
        };
        for _ in 0..MAX_STROKES_PER_TURN {
            assert!(sg.check(&drag, false).is_none());
        }
        assert!(sg.check(&drag, false).is_some());
        assert!(sg.capped);

        let rel = match parse_line("release mouse", Some(200), Some(200), 0, None, false).unwrap() {
            Parsed::Command(c) => c,
            _ => panic!("expected command"),
        };
        assert!(sg.check(&rel, true).is_none());
    }

    #[test]
    fn repeat_guard_warns_then_stops_on_third_attempt() {
        let mut rg = RepeatGuard::new();
        let cmd = match parse_line("click 10 20", Some(200), Some(200), 0, None, false).unwrap() {
            Parsed::Command(c) => c,
            _ => panic!("expected command"),
        };

        // Turn 1
        rg.begin_turn();
        assert!(!rg.record_action(&cmd));
        assert_eq!(rg.after_turn(false, false), RepeatOutcome::Ok);

        // Turn 2: identical without screen move -> warn
        rg.begin_turn();
        assert!(!rg.record_action(&cmd));
        assert!(matches!(rg.after_turn(false, false), RepeatOutcome::Warn(_)));

        // Turn 3: identical again -> blocked & stuck
        rg.begin_turn();
        assert!(rg.record_action(&cmd));
        assert!(matches!(rg.after_turn(false, false), RepeatOutcome::Stuck(_)));
    }
}
