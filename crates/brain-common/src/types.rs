//! Shared value types used across providers, deciders, capture and the brain.
//!
//! Port of `freefall/types.py`, plus core brain value types (`Rect`, `Element`,
//! `ActionResult`, `PlanTurn`, `DecisionKind`) and re-export of
//! [`freefall_protocol::Mode`].

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use freefall_protocol::Mode;

/// Role of a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One chat message. `content` is plain text; images travel separately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
}

/// Axis-aligned rectangle in integer pixel coordinates `(x, y, w, h)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Rect {
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

impl Rect {
    pub const fn new(x: i64, y: i64, w: i64, h: i64) -> Self {
        Self { x, y, w, h }
    }

    pub const fn is_valid(self) -> bool {
        self.w > 0 && self.h > 0
    }

    pub const fn right(self) -> i64 {
        self.x + self.w
    }

    pub const fn bottom(self) -> i64 {
        self.y + self.h
    }

    pub const fn center(self) -> (i64, i64) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }

    pub const fn contains(self, px: i64, py: i64) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    pub const fn padded(self, pad: i64) -> Self {
        Self {
            x: self.x - pad,
            y: self.y - pad,
            w: self.w + 2 * pad,
            h: self.h + 2 * pad,
        }
    }

    pub const fn as_array(self) -> [i64; 4] {
        [self.x, self.y, self.w, self.h]
    }
}

/// One UI accessibility element from `ax.elements`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Element {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ancestor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    pub rect: Rect,
}

impl Element {
    /// Best human-readable name for the element (matches `commands.element_name`).
    pub fn name(&self) -> &str {
        for candidate in [
            self.title.as_deref(),
            self.label.as_deref(),
            self.placeholder.as_deref(),
            self.help.as_deref(),
            self.id.as_deref(),
        ] {
            if let Some(s) = candidate
                && !s.is_empty()
            {
                return s;
            }
        }
        ""
    }

    /// True unless `enabled` is explicitly `Some(false)`.
    pub fn is_enabled(&self) -> bool {
        self.enabled != Some(false)
    }

    /// Convert to a JSON object compatible with `freefall_lines::elements::ElementTable`.
    pub fn to_json_map(&self) -> Map<String, Value> {
        let mut m = Map::new();
        if let Some(n) = self.n {
            m.insert("n".into(), Value::from(n));
        }
        m.insert("role".into(), Value::String(self.role.clone()));
        m.insert("x".into(), Value::from(self.rect.x));
        m.insert("y".into(), Value::from(self.rect.y));
        m.insert("w".into(), Value::from(self.rect.w));
        m.insert("h".into(), Value::from(self.rect.h));
        for (k, v) in [
            ("title", &self.title),
            ("label", &self.label),
            ("placeholder", &self.placeholder),
            ("id", &self.id),
            ("value", &self.value),
            ("help", &self.help),
            ("ancestor", &self.ancestor),
            ("dialog", &self.dialog),
            ("layer", &self.layer),
        ] {
            if let Some(s) = v {
                m.insert(k.into(), Value::String(s.clone()));
            }
        }
        if let Some(enabled) = self.enabled {
            m.insert("enabled".into(), Value::Bool(enabled));
        }
        m
    }
}

impl From<&freefall_protocol::AxElement> for Element {
    fn from(ax: &freefall_protocol::AxElement) -> Self {
        Self {
            n: ax.n,
            role: ax.role.clone(),
            title: ax.title.clone(),
            label: ax.label.clone(),
            placeholder: ax.placeholder.clone(),
            id: ax.id.clone(),
            value: ax.value.clone(),
            help: None,
            ancestor: None,
            dialog: ax.dialog.clone(),
            layer: None,
            enabled: ax.enabled,
            rect: Rect::new(ax.x, ax.y, ax.w, ax.h),
        }
    }
}

/// Where a captured display sits in global screen space.
///
/// The main display starts at `(0, 0)` and Y grows downward. Geometry is in
/// Quartz points on macOS and physical pixels on Windows (scale 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    pub display_id: u32,
    pub x: f64,
    pub y: f64,
    pub width_pt: f64,
    pub height_pt: f64,
    #[serde(default = "default_scale")]
    pub scale: f64,
    #[serde(default = "default_is_main")]
    pub is_main: bool,
}

fn default_scale() -> f64 {
    2.0
}

fn default_is_main() -> bool {
    true
}

impl DisplayGeometry {
    pub fn new(display_id: u32, x: f64, y: f64, width_pt: f64, height_pt: f64) -> Self {
        Self {
            display_id,
            x,
            y,
            width_pt,
            height_pt,
            scale: 2.0,
            is_main: true,
        }
    }
}

impl From<&freefall_protocol::DisplayInfo> for DisplayGeometry {
    fn from(info: &freefall_protocol::DisplayInfo) -> Self {
        Self {
            display_id: info.id,
            x: info.origin[0],
            y: info.origin[1],
            width_pt: info.width_pt,
            height_pt: info.height_pt,
            scale: info.scale,
            is_main: info.origin[0] == 0.0 && info.origin[1] == 0.0,
        }
    }
}

/// One captured, downscaled, JPEG-encoded screen frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub jpeg: Vec<u8>,
    /// Screenshot pixel width the model sees (`<= 1280` long edge).
    pub width: u32,
    pub height: u32,
    /// Session clock seconds at capture.
    pub t: f64,
    #[serde(default)]
    pub seq: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<DisplayGeometry>,
    #[serde(default = "default_changed")]
    pub changed: bool,
    /// Change score vs previous kept frame (`0..255`).
    #[serde(default)]
    pub diff: f64,
    /// Optional human-readable label (e.g. `"screen 1 of 2 (cursor here)"`).
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub meta: Map<String, Value>,
}

fn default_changed() -> bool {
    true
}

impl Frame {
    pub fn new(jpeg: Vec<u8>, width: u32, height: u32, t: f64) -> Self {
        Self {
            jpeg,
            width,
            height,
            t,
            seq: 0,
            display: None,
            changed: true,
            diff: 0.0,
            label: String::new(),
            meta: Map::new(),
        }
    }

    pub fn mime(&self) -> &'static str {
        "image/jpeg"
    }

    pub fn b64(&self) -> String {
        BASE64.encode(&self.jpeg)
    }

    pub fn data_url(&self) -> String {
        format!("data:image/jpeg;base64,{}", self.b64())
    }
}

/// Optional function/tool description. The MVP drives models with the
/// line-command grammar, so most adapters ignore tools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub parameters: Map<String, Value>,
}

/// Decision outcome from the safety gate or a decider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecisionKind {
    Allow,
    Confirm,
    Deny,
}

impl DecisionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DecisionKind::Allow => "allow",
            DecisionKind::Confirm => "confirm",
            DecisionKind::Deny => "deny",
        }
    }
}

impl From<freefall_gate::Action> for DecisionKind {
    fn from(action: freefall_gate::Action) -> Self {
        match action {
            freefall_gate::Action::Allow => DecisionKind::Allow,
            freefall_gate::Action::Confirm => DecisionKind::Confirm,
            freefall_gate::Action::Deny => DecisionKind::Deny,
        }
    }
}

impl From<DecisionKind> for freefall_gate::Action {
    fn from(kind: DecisionKind) -> Self {
        match kind {
            DecisionKind::Allow => freefall_gate::Action::Allow,
            DecisionKind::Confirm => freefall_gate::Action::Confirm,
            DecisionKind::Deny => freefall_gate::Action::Deny,
        }
    }
}

/// Result of dispatching one planned command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionResult {
    pub cmd_id: String,
    pub line: String,
    pub ok: bool,
    pub at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<Value>,
    #[serde(default)]
    pub dry_run: bool,
}

impl ActionResult {
    pub fn ok(cmd_id: impl Into<String>, line: impl Into<String>, at: f64) -> Self {
        Self {
            cmd_id: cmd_id.into(),
            line: line.into(),
            ok: true,
            at,
            error: None,
            observed: None,
            dry_run: false,
        }
    }

    pub fn err(cmd_id: impl Into<String>, line: impl Into<String>, at: f64, error: impl Into<String>) -> Self {
        Self {
            cmd_id: cmd_id.into(),
            line: line.into(),
            ok: false,
            at,
            error: Some(error.into()),
            observed: None,
            dry_run: false,
        }
    }
}

/// Summary of one planner turn.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PlanTurn {
    pub turn: u32,
    #[serde(default)]
    pub frame_seq: u32,
    #[serde(default)]
    pub lines: Vec<String>,
    #[serde(default)]
    pub results: Vec<ActionResult>,
    #[serde(default)]
    pub raw_text: String,
    #[serde(default)]
    pub elapsed_ms: f64,
    #[serde(default)]
    pub done: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub say: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_base64_and_data_url() {
        let f = Frame::new(b"\xff\xd8\xff\xd9".to_vec(), 640, 480, 1.25);
        assert_eq!(f.mime(), "image/jpeg");
        assert_eq!(f.b64(), "/9j/2Q==");
        assert_eq!(f.data_url(), "data:image/jpeg;base64,/9j/2Q==");
        assert!(f.changed);
        assert_eq!(f.seq, 0);
    }

    #[test]
    fn rect_geometry_helpers() {
        let r = Rect::new(10, 20, 100, 40);
        assert!(r.is_valid());
        assert_eq!(r.center(), (60, 40));
        assert!(r.contains(10, 20));
        assert!(r.contains(109, 59));
        assert!(!r.contains(110, 20));
        assert_eq!(r.padded(6), Rect::new(4, 14, 112, 52));
        assert!(!Rect::new(0, 0, 0, 10).is_valid());
    }

    #[test]
    fn element_name_priority_and_json_map() {
        let mut el = Element {
            n: Some(3),
            role: "AXButton".into(),
            label: Some("Submit".into()),
            id: Some("btn-submit".into()),
            rect: Rect::new(5, 10, 50, 20),
            ..Default::default()
        };
        assert_eq!(el.name(), "Submit");
        assert!(el.is_enabled());
        el.title = Some("Send".into());
        el.enabled = Some(false);
        assert_eq!(el.name(), "Send");
        assert!(!el.is_enabled());
        let map = el.to_json_map();
        assert_eq!(map["role"], "AXButton");
        assert_eq!(map["title"], "Send");
        assert_eq!(map["enabled"], false);
    }

    #[test]
    fn decision_kind_converts_with_gate_action() {
        assert_eq!(DecisionKind::from(freefall_gate::Action::Allow), DecisionKind::Allow);
        assert_eq!(DecisionKind::from(freefall_gate::Action::Confirm), DecisionKind::Confirm);
        assert_eq!(DecisionKind::from(freefall_gate::Action::Deny), DecisionKind::Deny);
        assert_eq!(freefall_gate::Action::from(DecisionKind::Deny), freefall_gate::Action::Deny);
        assert_eq!(DecisionKind::Confirm.as_str(), "confirm");
    }

    #[test]
    fn mode_reexport_works() {
        assert_eq!(Mode::default(), Mode::DryRun);
        assert_eq!(Mode::Drive.as_str(), "drive");
    }
}
