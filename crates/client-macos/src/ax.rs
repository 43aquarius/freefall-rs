//! macOS Accessibility (`AXUIElement`) tree normalization and fail-closed
//! redaction into `freefall_client_core` accessibility nodes and element lists.
//!
//! Security & privacy invariants:
//! - `AXSecureTextField` (by role or subrole) is NEVER exposed — neither the
//!   field itself, nor its value, nor any of its descendants ever appear in
//!   the normalized `AxNode` tree or `AxElement` table.
//! - Every node is checked against the bound `TargetBinding` (`pid` + process
//!   start time); nodes owned by another process are dropped fail-closed.

use freefall_client_core::backend::{Accessibility, AxAction};
use freefall_client_core::privacy::{AxNode, ProcessProbe, TargetBinding, element_table};
use freefall_client_core::protocol::AxElement;
use serde::{Deserialize, Serialize};

use crate::displays::rect_pt_to_frame_px;

/// Raw accessibility node extracted from macOS `AXUIElement` attributes.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RawAxNode {
    /// Native macOS role string, e.g. `"AXButton"`, `"AXTextField"`, `"AXSecureTextField"`.
    pub role: String,
    /// Optional native macOS subrole string, e.g. `"AXSecureTextField"`, `"AXDialog"`, `"AXSheet"`.
    pub subrole: Option<String>,
    pub title: Option<String>,
    /// `AXDescription` (accessibility label).
    pub description: Option<String>,
    /// `AXPlaceholderValue`.
    pub placeholder: Option<String>,
    /// `AXIdentifier`.
    pub identifier: Option<String>,
    /// `AXValue` as text (never read for secure fields).
    pub value: Option<String>,
    pub enabled: bool,
    /// Bounding rectangle `[x, y, w, h]` in global logical points.
    pub frame_pt: [f64; 4],
    /// Owning process PID reported by `AXUIElementGetPid`.
    pub pid: u32,
    pub children: Vec<RawAxNode>,
}

/// True if a macOS AX role or subrole represents a password / secure text field.
/// Fail-closed: any secure role or subrole excludes the entire subtree.
pub fn is_secure_field(role: &str, subrole: Option<&str>) -> bool {
    role == "AXSecureTextField"
        || subrole == Some("AXSecureTextField")
        || role.eq_ignore_ascii_case("axsecuretextfield")
        || subrole.is_some_and(|s| s.eq_ignore_ascii_case("axsecuretextfield"))
}

/// True if a macOS AX role or subrole represents a dialog, sheet, or alert.
pub fn is_dialog(role: &str, subrole: Option<&str>) -> bool {
    matches!(role, "AXSheet" | "AXDialog")
        || matches!(
            subrole,
            Some("AXDialog" | "AXSystemDialog" | "AXSheet" | "AXFloatingWindow")
        )
}

/// Map a macOS `AX*` role (and optional subrole) to a normalized
/// `freefall_client_core` role string. Returns `None` for secure fields
/// (which must be redacted).
pub fn normalize_role(role: &str, subrole: Option<&str>) -> Option<&'static str> {
    if is_secure_field(role, subrole) {
        return None;
    }
    Some(match role {
        "AXButton" | "AXPopUpButton" | "AXMenuButton" | "AXDisclosureTriangle" => "button",
        "AXTextField" | "AXTextArea" | "AXSearchField" => "field",
        "AXStaticText" => "text",
        "AXLink" => "link",
        "AXMenuItem" | "AXMenuBarItem" => "menuitem",
        "AXTab" => "tab",
        "AXCheckBox" => "checkbox",
        "AXRadioButton" => "radio",
        "AXComboBox" => "combobox",
        "AXSlider" => "slider",
        "AXRow" => "row",
        "AXCell" => "cell",
        "AXImage" => "image",
        "AXWebArea" => "document",
        "AXWindow" | "AXSheet" | "AXDialog" => "window",
        _ => "group",
    })
}

fn clean_opt(s: Option<&str>) -> Option<String> {
    s.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Normalize a single `RawAxNode` subtree into a core `AxNode`, redacting
/// `AXSecureTextField` (and all descendants) and rejecting nodes from other PIDs.
pub fn normalize_node(
    raw: &RawAxNode,
    target: TargetBinding,
    probe: &dyn ProcessProbe,
    region_pt: [f64; 4],
    frame_px: [u32; 2],
) -> Option<AxNode> {
    // Fail-closed: never expose password fields or any of their children.
    if is_secure_field(&raw.role, raw.subrole.as_deref()) {
        return None;
    }
    // Fail-closed: never expose elements owned by a different process or recycled PID.
    if raw.pid != target.pid || probe.start_time(raw.pid) != Some(target.start_time) {
        return None;
    }

    let role = normalize_role(&raw.role, raw.subrole.as_deref())?;
    let rect = rect_pt_to_frame_px(region_pt, frame_px, raw.frame_pt);
    let children = raw
        .children
        .iter()
        .filter_map(|child| normalize_node(child, target, probe, region_pt, frame_px))
        .collect();

    Some(AxNode {
        role: role.to_string(),
        title: clean_opt(raw.title.as_deref()),
        label: clean_opt(raw.description.as_deref()),
        placeholder: clean_opt(raw.placeholder.as_deref()),
        id: clean_opt(raw.identifier.as_deref()),
        value: clean_opt(raw.value.as_deref()),
        enabled: raw.enabled,
        secure: false,
        owner: Some(target),
        rect,
        dialog: is_dialog(&raw.role, raw.subrole.as_deref()),
        children,
    })
}

/// Normalize a list of macOS root `RawAxNode`s into `freefall_client_core::privacy::AxNode`s.
pub fn normalize_tree(
    roots: &[RawAxNode],
    target: TargetBinding,
    probe: &dyn ProcessProbe,
    region_pt: [f64; 4],
    frame_px: [u32; 2],
) -> Vec<AxNode> {
    roots
        .iter()
        .filter_map(|root| normalize_node(root, target, probe, region_pt, frame_px))
        .collect()
}

/// Normalize macOS raw AX roots directly into `freefall_client_core`'s numbered
/// `AxElement` list (plus truncation flag).
pub fn to_elements(
    roots: &[RawAxNode],
    target: TargetBinding,
    probe: &dyn ProcessProbe,
    region_pt: [f64; 4],
    frame_px: [u32; 2],
) -> (Vec<AxElement>, bool) {
    let nodes = normalize_tree(roots, target, probe, region_pt, frame_px);
    element_table(&nodes, target, frame_px)
}

/// Seam for reading and acting on macOS Accessibility elements (backed by
/// `macos_ffi` on macOS, or an in-memory mock in tests).
pub trait AxSource {
    fn snapshot(&mut self, pid: u32) -> Result<Vec<RawAxNode>, String>;
    fn perform_action(&mut self, pid: u32, element: &AxElement, action: &AxAction) -> Result<&'static str, String>;
}

/// `freefall_client_core::backend::Accessibility` implementation for macOS.
pub struct MacOsAccessibility<S: AxSource> {
    pub source: S,
    probe: Box<dyn ProcessProbe>,
    last_target: Option<TargetBinding>,
    last_elements: Vec<AxElement>,
}

impl<S: AxSource> MacOsAccessibility<S> {
    pub fn new(source: S, probe: Box<dyn ProcessProbe>) -> Self {
        Self {
            source,
            probe,
            last_target: None,
            last_elements: Vec::new(),
        }
    }
}

fn matches_listed(listed: &AxElement, requested: &AxElement) -> bool {
    listed.role == requested.role
        && listed.title == requested.title
        && listed.label == requested.label
        && listed.x == requested.x
        && listed.y == requested.y
        && listed.w == requested.w
        && listed.h == requested.h
}

impl<S: AxSource> Accessibility for MacOsAccessibility<S> {
    fn tree(&mut self, target: TargetBinding, region: [f64; 4], frame: [u32; 2]) -> Result<Vec<AxNode>, String> {
        if self.probe.start_time(target.pid) != Some(target.start_time) {
            return Err("stale_target".into());
        }
        let raw = self.source.snapshot(target.pid)?;
        let nodes = normalize_tree(&raw, target, self.probe.as_ref(), region, frame);
        let (table, _) = element_table(&nodes, target, frame);
        self.last_target = Some(target);
        self.last_elements = table;
        Ok(nodes)
    }

    fn act(&mut self, target: TargetBinding, element: &AxElement, action: &AxAction) -> Result<&'static str, String> {
        if self.last_target != Some(target) || self.probe.start_time(target.pid) != Some(target.start_time) {
            return Err("stale_target".into());
        }
        if !self.last_elements.iter().any(|e| matches_listed(e, element)) {
            return Err("stale_target".into());
        }
        self.source.perform_action(target.pid, element, action)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct StaticProbe(HashMap<u32, u64>);
    impl ProcessProbe for StaticProbe {
        fn start_time(&self, pid: u32) -> Option<u64> {
            self.0.get(&pid).copied()
        }
    }

    struct MockAxSource {
        roots: Vec<RawAxNode>,
        acted: Vec<(String, AxAction)>,
    }

    impl AxSource for MockAxSource {
        fn snapshot(&mut self, _pid: u32) -> Result<Vec<RawAxNode>, String> {
            Ok(self.roots.clone())
        }

        fn perform_action(
            &mut self,
            _pid: u32,
            element: &AxElement,
            action: &AxAction,
        ) -> Result<&'static str, String> {
            let name = element.title.clone().or(element.label.clone()).unwrap_or_default();
            self.acted.push((name, action.clone()));
            Ok(match action {
                AxAction::Press => "ax-press",
                AxAction::Focus => "ax-focus",
                AxAction::Insert(_) => "ax-insert",
            })
        }
    }

    fn sample_tree(pid: u32, other_pid: u32) -> Vec<RawAxNode> {
        vec![RawAxNode {
            role: "AXWindow".into(),
            title: Some("Sign In".into()),
            enabled: true,
            frame_pt: [0.0, 0.0, 400.0, 300.0],
            pid,
            children: vec![
                RawAxNode {
                    role: "AXStaticText".into(),
                    title: Some("Welcome".into()),
                    enabled: true,
                    frame_pt: [20.0, 20.0, 100.0, 20.0],
                    pid,
                    ..Default::default()
                },
                RawAxNode {
                    role: "AXTextField".into(),
                    title: Some("Username".into()),
                    placeholder: Some("you@example.com".into()),
                    enabled: true,
                    frame_pt: [20.0, 50.0, 200.0, 24.0],
                    pid,
                    ..Default::default()
                },
                // Secure password field with a nested child: BOTH must be redacted!
                RawAxNode {
                    role: "AXSecureTextField".into(),
                    title: Some("Password".into()),
                    value: Some("super-secret-password".into()),
                    enabled: true,
                    frame_pt: [20.0, 90.0, 200.0, 24.0],
                    pid,
                    children: vec![RawAxNode {
                        role: "AXStaticText".into(),
                        title: Some("leaked-child-text".into()),
                        enabled: true,
                        frame_pt: [25.0, 92.0, 100.0, 18.0],
                        pid,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                // TextField with AXSecureTextField subrole: ALSO must be redacted!
                RawAxNode {
                    role: "AXTextField".into(),
                    subrole: Some("AXSecureTextField".into()),
                    title: Some("PIN".into()),
                    value: Some("1234".into()),
                    enabled: true,
                    frame_pt: [20.0, 125.0, 200.0, 24.0],
                    pid,
                    ..Default::default()
                },
                RawAxNode {
                    role: "AXButton".into(),
                    title: Some("Continue".into()),
                    enabled: true,
                    frame_pt: [20.0, 160.0, 100.0, 30.0],
                    pid,
                    ..Default::default()
                },
                RawAxNode {
                    role: "AXLink".into(),
                    title: Some("Forgot password?".into()),
                    enabled: true,
                    frame_pt: [20.0, 200.0, 140.0, 20.0],
                    pid,
                    ..Default::default()
                },
                RawAxNode {
                    role: "AXMenuItem".into(),
                    title: Some("Quit".into()),
                    enabled: true,
                    frame_pt: [20.0, 230.0, 80.0, 20.0],
                    pid,
                    ..Default::default()
                },
                // Node from another process: must be dropped fail-closed!
                RawAxNode {
                    role: "AXButton".into(),
                    title: Some("OtherAppButton".into()),
                    enabled: true,
                    frame_pt: [200.0, 200.0, 100.0, 30.0],
                    pid: other_pid,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }]
    }

    #[test]
    fn normalizes_roles_and_redacts_secure_fields_and_other_processes() {
        let target = TargetBinding {
            pid: 500,
            start_time: 12345,
        };
        let probe = StaticProbe(HashMap::from([(500, 12345), (999, 777)]));
        let raw = sample_tree(500, 999);
        // 2x Retina frame: 400x300 pt -> 800x600 px
        let (elements, truncated) = to_elements(&raw, target, &probe, [0.0, 0.0, 400.0, 300.0], [800, 600]);
        assert!(!truncated);

        let titles: Vec<Option<&str>> = elements.iter().map(|e| e.title.as_deref()).collect();
        assert!(titles.contains(&Some("Username")));
        assert!(titles.contains(&Some("Continue")));
        assert!(titles.contains(&Some("Forgot password?")));
        assert!(titles.contains(&Some("Quit")));
        assert!(titles.contains(&Some("Welcome")));

        // Secure password fields, their values, and their children MUST NOT appear.
        assert!(!titles.contains(&Some("Password")));
        assert!(!titles.contains(&Some("leaked-child-text")));
        assert!(!titles.contains(&Some("PIN")));
        assert!(elements.iter().all(|e| e.value.as_deref() != Some("super-secret-password")));
        assert!(elements.iter().all(|e| e.value.as_deref() != Some("1234")));

        // Other process's elements MUST NOT appear.
        assert!(!titles.contains(&Some("OtherAppButton")));

        // Verify role normalization and 2x Retina pixel scaling on Continue button.
        let btn = elements.iter().find(|e| e.title.as_deref() == Some("Continue")).unwrap();
        assert_eq!(btn.role, "button");
        assert_eq!([btn.x, btn.y, btn.w, btn.h], [40, 320, 200, 60]);

        let link = elements
            .iter()
            .find(|e| e.title.as_deref() == Some("Forgot password?"))
            .unwrap();
        assert_eq!(link.role, "link");

        let menu = elements.iter().find(|e| e.title.as_deref() == Some("Quit")).unwrap();
        assert_eq!(menu.role, "menuitem");

        let field = elements.iter().find(|e| e.title.as_deref() == Some("Username")).unwrap();
        assert_eq!(field.role, "field");

        let text = elements.iter().find(|e| e.title.as_deref() == Some("Welcome")).unwrap();
        assert_eq!(text.role, "text");
    }

    #[test]
    fn accessibility_backend_acts_on_listed_elements_and_refuses_secure_or_stale() {
        let target = TargetBinding {
            pid: 500,
            start_time: 12345,
        };
        let probe = StaticProbe(HashMap::from([(500, 12345)]));
        let src = MockAxSource {
            roots: sample_tree(500, 999),
            acted: Vec::new(),
        };
        let mut ax = MacOsAccessibility::new(src, Box::new(probe));

        let nodes = ax.tree(target, [0.0, 0.0, 400.0, 300.0], [400, 300]).unwrap();
        let (table, _) = element_table(&nodes, target, [400, 300]);

        let btn = table.iter().find(|e| e.title.as_deref() == Some("Continue")).unwrap().clone();
        let field = table.iter().find(|e| e.title.as_deref() == Some("Username")).unwrap().clone();

        assert_eq!(ax.act(target, &btn, &AxAction::Press), Ok("ax-press"));
        assert_eq!(ax.act(target, &field, &AxAction::Focus), Ok("ax-focus"));
        assert_eq!(ax.act(target, &field, &AxAction::Insert("alice".into())), Ok("ax-insert"));

        // Fabricated password element is never listed, so acting on it fails closed.
        let fake_pw = AxElement {
            role: "field".into(),
            title: Some("Password".into()),
            x: 20,
            y: 90,
            w: 200,
            h: 24,
            ..Default::default()
        };
        assert_eq!(
            ax.act(target, &fake_pw, &AxAction::Insert("secret".into())),
            Err("stale_target".into())
        );
    }
}
