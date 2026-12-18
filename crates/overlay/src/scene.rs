//! Overlay scene state machine: timed annotations, fade lifecycle,
//! companion pill states, virtual cursor, and click-through hit-testing.

use serde::{Deserialize, Serialize};

use crate::color::{Color, ThemeMode, ThemePalette};
use crate::primitives::measure_text;

/// Maximum number of concurrent annotations/strokes retained on screen.
pub const MAX_STROKES: usize = 6;

/// Axis-aligned integer rectangle in overlay pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    #[inline]
    pub const fn new(x: i32, y: i32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    /// Returns `true` if `(px, py)` lies inside `[x, x + w) x [y, y + h)`.
    #[inline]
    pub const fn contains(&self, px: i32, py: i32) -> bool {
        px >= self.x
            && py >= self.y
            && (px as i64) < (self.x as i64) + (self.w as i64)
            && (py as i64) < (self.y as i64) + (self.h as i64)
    }

    /// Returns `true` if `self` overlaps `other`.
    #[inline]
    pub const fn intersects(&self, other: &Self) -> bool {
        let ax2 = (self.x as i64) + (self.w as i64);
        let ay2 = (self.y as i64) + (self.h as i64);
        let bx2 = (other.x as i64) + (other.w as i64);
        let by2 = (other.y as i64) + (other.h as i64);
        (self.x as i64) < bx2 && ax2 > (other.x as i64) && (self.y as i64) < by2 && ay2 > (other.y as i64)
    }
}

/// Fade-in, dwell, and fade-out timing parameters (in milliseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimingConfig {
    pub fade_in_ms: u64,
    pub dwell_ms: u64,
    pub fade_out_ms: u64,
}

impl Default for TimingConfig {
    fn default() -> Self {
        Self {
            fade_in_ms: 180,
            dwell_ms: 4_000,
            fade_out_ms: 450,
        }
    }
}

impl TimingConfig {
    /// Total lifetime in milliseconds (`fade_in + dwell + fade_out`).
    #[inline]
    pub const fn total_ms(&self) -> u64 {
        self.fade_in_ms
            .saturating_add(self.dwell_ms)
            .saturating_add(self.fade_out_ms)
    }
}

/// Current lifecycle phase of a timed annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LifecyclePhase {
    FadeIn,
    Dwell,
    FadeOut,
    Expired,
}

/// Companion status pill state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompanionState {
    #[default]
    Idle,
    Listening,
    Thinking,
    Acting,
    Confirming,
    Guide,
}

impl CompanionState {
    /// Default short label displayed inside the companion pill.
    pub const fn default_label(self) -> &'static str {
        match self {
            Self::Idle => "Ready",
            Self::Listening => "Listening",
            Self::Thinking => "Thinking...",
            Self::Acting => "Acting",
            Self::Confirming => "Confirm?",
            Self::Guide => "Guide Mode",
        }
    }

    /// Semantic accent color for this state from the active theme palette.
    pub const fn accent_color(self, palette: &ThemePalette) -> Color {
        match self {
            Self::Idle => palette.gray,
            Self::Listening => palette.emerald,
            Self::Thinking => palette.electric_blue,
            Self::Acting => palette.accent_amber,
            Self::Confirming => palette.crimson,
            Self::Guide => palette.accent_yellow,
        }
    }
}

/// Screen anchor for the companion status pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PillPosition {
    #[default]
    TopCenter,
    TopRight,
    BottomCenter,
    BottomRight,
    Custom(i32, i32),
}

/// Companion pill configuration and state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionPill {
    pub state: CompanionState,
    pub status_text: Option<String>,
    pub position: PillPosition,
    pub visible: bool,
}

impl Default for CompanionPill {
    fn default() -> Self {
        Self {
            state: CompanionState::Idle,
            status_text: None,
            position: PillPosition::TopCenter,
            visible: true,
        }
    }
}

impl CompanionPill {
    /// Text shown inside the pill (custom `status_text` or the state's default label).
    pub fn display_text(&self) -> &str {
        self.status_text
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| self.state.default_label())
    }

    /// Compute the exact screen rectangle of the companion pill for a canvas `(width, height)`.
    pub fn compute_rect(&self, canvas_w: u32, canvas_h: u32) -> Rect {
        let text = self.display_text();
        let (text_w, text_h) = measure_text(text, 2);
        let dot_space = 24u32;
        let pad_x = 16u32;
        let pad_y = 10u32;
        let w = (pad_x * 2 + dot_space + text_w).clamp(112, canvas_w.saturating_sub(16).max(112));
        let h = (pad_y * 2 + text_h).max(34);
        let margin = 16i32;

        let (x, y) = match self.position {
            PillPosition::TopCenter => (((canvas_w as i32) - (w as i32)) / 2, margin),
            PillPosition::TopRight => ((canvas_w as i32) - (w as i32) - margin, margin),
            PillPosition::BottomCenter => (
                ((canvas_w as i32) - (w as i32)) / 2,
                (canvas_h as i32) - (h as i32) - margin,
            ),
            PillPosition::BottomRight => (
                (canvas_w as i32) - (w as i32) - margin,
                (canvas_h as i32) - (h as i32) - margin,
            ),
            PillPosition::Custom(cx, cy) => (cx, cy),
        };

        Rect::new(x.max(0), y.max(0), w, h)
    }
}

/// Virtual pointer cursor rendered during Guide or Acting mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirtualCursor {
    pub x: f32,
    pub y: f32,
    pub clicking: bool,
    pub visible: bool,
    pub label: Option<String>,
}

impl VirtualCursor {
    pub fn new(x: f32, y: f32) -> Self {
        Self {
            x,
            y,
            clicking: false,
            visible: true,
            label: None,
        }
    }
}

/// Geometry and payload for an overlay annotation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnnotationKind {
    Arrow {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        label: Option<String>,
        straight: bool,
    },
    Box {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        label: Option<String>,
    },
    Highlight {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        label: Option<String>,
    },
    Circle {
        x: f32,
        y: f32,
        r: f32,
        label: Option<String>,
    },
    Ellipse {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        label: Option<String>,
    },
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
    },
    Underline {
        x: f32,
        y: f32,
        w: f32,
        wavy: bool,
    },
    Stroke {
        points: Vec<(f32, f32)>,
        translucent: bool,
    },
    Label {
        x: f32,
        y: f32,
        text: String,
    },
    Card {
        x: f32,
        y: f32,
        text: String,
        title: Option<String>,
        interactive: bool,
    },
    Step {
        n: u32,
        x: f32,
        y: f32,
        label: Option<String>,
    },
    Halo {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        spread: f32,
    },
}

/// A timed, styled annotation placed on the overlay canvas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Annotation {
    pub id: Option<String>,
    pub kind: AnnotationKind,
    pub color: Option<Color>,
    pub stroke_width: f32,
    pub created_at_ms: u64,
    pub timing: TimingConfig,
    /// When `true`, the annotation remains in `Dwell` indefinitely until cleared or erased.
    pub keep: bool,
}

impl Annotation {
    /// Construct a new annotation with default stroke width and timing.
    pub fn new(kind: AnnotationKind, created_at_ms: u64) -> Self {
        Self {
            id: None,
            kind,
            color: None,
            stroke_width: 3.5,
            created_at_ms,
            timing: TimingConfig::default(),
            keep: false,
        }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    pub fn with_stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(1.0);
        self
    }

    pub fn with_timing(mut self, timing: TimingConfig) -> Self {
        self.timing = timing;
        self
    }

    pub fn with_keep(mut self, keep: bool) -> Self {
        self.keep = keep;
        self
    }

    /// Compute the lifecycle phase at timestamp `now_ms`.
    pub fn phase_at(&self, now_ms: u64) -> LifecyclePhase {
        let elapsed = now_ms.saturating_sub(self.created_at_ms);
        if self.timing.fade_in_ms > 0 && elapsed < self.timing.fade_in_ms {
            return LifecyclePhase::FadeIn;
        }
        if self.keep {
            return LifecyclePhase::Dwell;
        }
        let dwell_end = self.timing.fade_in_ms.saturating_add(self.timing.dwell_ms);
        if elapsed < dwell_end {
            return LifecyclePhase::Dwell;
        }
        let total = self.timing.total_ms();
        if elapsed < total {
            LifecyclePhase::FadeOut
        } else {
            LifecyclePhase::Expired
        }
    }

    /// Compute normalized opacity in `[0.0, 1.0]` at `now_ms`.
    pub fn opacity_at(&self, now_ms: u64) -> f32 {
        let elapsed = now_ms.saturating_sub(self.created_at_ms);
        match self.phase_at(now_ms) {
            LifecyclePhase::FadeIn => {
                if self.timing.fade_in_ms == 0 {
                    1.0
                } else {
                    (elapsed as f32 / self.timing.fade_in_ms as f32).clamp(0.0, 1.0)
                }
            }
            LifecyclePhase::Dwell => 1.0,
            LifecyclePhase::FadeOut => {
                if self.timing.fade_out_ms == 0 {
                    0.0
                } else {
                    let dwell_end = self.timing.fade_in_ms.saturating_add(self.timing.dwell_ms);
                    let fade_elapsed = elapsed.saturating_sub(dwell_end);
                    (1.0 - (fade_elapsed as f32 / self.timing.fade_out_ms as f32)).clamp(0.0, 1.0)
                }
            }
            LifecyclePhase::Expired => 0.0,
        }
    }

    /// Returns `true` if this annotation has completely expired at `now_ms`.
    pub fn is_expired(&self, now_ms: u64) -> bool {
        self.phase_at(now_ms) == LifecyclePhase::Expired
    }

    /// Approximate bounding box of this annotation for hit-testing and rectangular erase.
    pub fn bounding_rect(&self) -> Rect {
        match &self.kind {
            AnnotationKind::Arrow { x1, y1, x2, y2, .. } | AnnotationKind::Line { x1, y1, x2, y2 } => {
                let min_x = x1.min(*x2).floor() as i32;
                let min_y = y1.min(*y2).floor() as i32;
                let max_x = x1.max(*x2).ceil() as i32;
                let max_y = y1.max(*y2).ceil() as i32;
                Rect::new(min_x, min_y, (max_x - min_x).max(1) as u32, (max_y - min_y).max(1) as u32)
            }
            AnnotationKind::Box { x, y, w, h, .. }
            | AnnotationKind::Highlight { x, y, w, h, .. }
            | AnnotationKind::Ellipse { x, y, w, h, .. } => {
                Rect::new(x.floor() as i32, y.floor() as i32, w.ceil().max(1.0) as u32, h.ceil().max(1.0) as u32)
            }
            AnnotationKind::Halo { x, y, w, h, spread } => Rect::new(
                (x - spread).floor() as i32,
                (y - spread).floor() as i32,
                (w + spread * 2.0).ceil().max(1.0) as u32,
                (h + spread * 2.0).ceil().max(1.0) as u32,
            ),
            AnnotationKind::Circle { x, y, r, .. } => Rect::new(
                (x - r).floor() as i32,
                (y - r).floor() as i32,
                (r * 2.0).ceil().max(1.0) as u32,
                (r * 2.0).ceil().max(1.0) as u32,
            ),
            AnnotationKind::Underline { x, y, w, .. } => {
                Rect::new(x.floor() as i32, (y - 4.0).floor() as i32, w.ceil().max(1.0) as u32, 8)
            }
            AnnotationKind::Stroke { points, .. } => {
                if points.is_empty() {
                    return Rect::default();
                }
                let mut min_x = f32::INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for &(px, py) in points {
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                }
                Rect::new(
                    min_x.floor() as i32,
                    min_y.floor() as i32,
                    (max_x - min_x).ceil().max(1.0) as u32,
                    (max_y - min_y).ceil().max(1.0) as u32,
                )
            }
            AnnotationKind::Label { x, y, text } => {
                let (tw, th) = measure_text(text, 2);
                Rect::new(x.floor() as i32, y.floor() as i32, tw + 16, th + 12)
            }
            AnnotationKind::Card { x, y, text, .. } => {
                let (tw, th) = measure_text(text, 2);
                let w = (tw + 24).clamp(140, 360);
                let h = (th + 24).max(44);
                Rect::new(x.floor() as i32, y.floor() as i32, w, h)
            }
            AnnotationKind::Step { x, y, .. } => Rect::new((x - 14.0).floor() as i32, (y - 14.0).floor() as i32, 28, 28),
        }
    }
}

/// Classification of an interactive region on the otherwise click-through overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HitRegionKind {
    CompanionPill,
    AnswerCard(Option<String>),
}

/// A screen region reported to the platform window layer for click-through hit-testing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitTestRegion {
    pub kind: HitRegionKind,
    pub rect: Rect,
    pub interactive: bool,
}

/// Stateful overlay scene combining timed ink annotations, companion pill, and virtual cursor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayScene {
    pub width: u32,
    pub height: u32,
    pub theme: ThemeMode,
    pub annotations: Vec<Annotation>,
    pub max_strokes: usize,
    pub pill: CompanionPill,
    pub cursor: Option<VirtualCursor>,
    pub default_timing: TimingConfig,
}

impl OverlayScene {
    /// Create a new overlay scene with dimensions `(width, height)`.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            theme: ThemeMode::Dark,
            annotations: Vec::new(),
            max_strokes: MAX_STROKES,
            pill: CompanionPill::default(),
            cursor: None,
            default_timing: TimingConfig::default(),
        }
    }

    /// Set the active Light/Dark theme mode.
    pub fn set_theme(&mut self, theme: ThemeMode) {
        self.theme = theme;
    }

    /// Return the active `ThemePalette`.
    pub const fn palette(&self) -> ThemePalette {
        ThemePalette::for_mode(self.theme)
    }

    /// Add an annotation. If an existing annotation has the same non-empty `id`,
    /// it is replaced in place. Enforces `self.max_strokes` (default 6).
    pub fn add(&mut self, annotation: Annotation) {
        if let Some(ref id) = annotation.id
            && let Some(pos) = self
                .annotations
                .iter()
                .position(|a| a.id.as_deref() == Some(id.as_str()))
        {
            self.annotations[pos] = annotation;
            return;
        }
        self.annotations.push(annotation);
        self.enforce_cap();
    }

    /// Replace all current annotations with `annotations` (enforcing `max_strokes`).
    pub fn replace(&mut self, annotations: Vec<Annotation>) {
        self.annotations = annotations;
        self.enforce_cap();
    }

    /// Remove all annotations from the scene.
    pub fn clear(&mut self) {
        self.annotations.clear();
    }

    /// Erase an annotation by its `@id`. Returns `true` if one was removed.
    pub fn erase_by_id(&mut self, id: &str) -> bool {
        let before = self.annotations.len();
        self.annotations.retain(|a| a.id.as_deref() != Some(id));
        self.annotations.len() < before
    }

    /// Erase all annotations whose bounding rect intersects `rect`. Returns count removed.
    pub fn erase_in_rect(&mut self, rect: Rect) -> usize {
        let before = self.annotations.len();
        self.annotations.retain(|a| !a.bounding_rect().intersects(&rect));
        before - self.annotations.len()
    }

    /// Advance scene clock to `now_ms`, pruning expired annotations.
    pub fn tick(&mut self, now_ms: u64) {
        self.annotations.retain(|a| !a.is_expired(now_ms));
    }

    /// Update the companion pill state and optional status text.
    pub fn set_companion_state(&mut self, state: CompanionState, status_text: Option<String>) {
        self.pill.state = state;
        self.pill.status_text = status_text;
    }

    /// Set or hide the virtual cursor.
    pub fn set_cursor(&mut self, cursor: Option<VirtualCursor>) {
        self.cursor = cursor;
    }

    /// Report all interactive (non-click-through) regions at `now_ms`.
    /// All ink strokes, arrows, boxes, circles, underlines, labels, and halos
    /// remain completely click-through.
    pub fn hit_test_regions(&self, now_ms: u64) -> Vec<HitTestRegion> {
        let mut regions = Vec::new();
        if self.pill.visible {
            regions.push(HitTestRegion {
                kind: HitRegionKind::CompanionPill,
                rect: self.pill.compute_rect(self.width, self.height),
                interactive: true,
            });
        }
        for ann in &self.annotations {
            if ann.is_expired(now_ms) {
                continue;
            }
            if let AnnotationKind::Card { interactive: true, .. } = &ann.kind {
                regions.push(HitTestRegion {
                    kind: HitRegionKind::AnswerCard(ann.id.clone()),
                    rect: ann.bounding_rect(),
                    interactive: true,
                });
            }
        }
        regions
    }

    /// Returns `true` if a pointer event at `(x, y)` should pass through to the underlying desktop.
    pub fn is_click_through(&self, x: i32, y: i32, now_ms: u64) -> bool {
        !self
            .hit_test_regions(now_ms)
            .iter()
            .any(|r| r.interactive && r.rect.contains(x, y))
    }

    fn enforce_cap(&mut self) {
        let cap = self.max_strokes.max(1);
        while self.annotations.len() > cap {
            // Prefer evicting the oldest non-kept annotation first
            if let Some(idx) = self.annotations.iter().position(|a| !a.keep) {
                self.annotations.remove(idx);
            } else {
                self.annotations.remove(0);
            }
        }
    }
}
