//! Per-app notes CLI (`freefall notes [list|add|remove|clear]`) backed by
//! [`freefall_brain_common::privacy::AppNotes`].

use std::collections::BTreeMap;

use freefall_brain_common::config::Config;
use freefall_brain_common::privacy::{
    AppNotes, AppNotesError, MAX_APPS, MAX_CHARS, MAX_LINES, shown_name_hint,
};
use serde::Serialize;

/// Sub-operation for `freefall notes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotesAction {
    List,
    Add { app: String, text: String },
    Remove { app: String },
    Clear,
}

/// Captured result of running a `notes` command (stdout, stderr, exit code).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotesOutcome {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
}

#[derive(Debug, Serialize)]
struct NotesJson {
    ok: bool,
    error: Option<String>,
    app: Option<String>,
    apps: BTreeMap<String, Vec<String>>,
    enabled: bool,
}

/// Escape non-ASCII characters as `\uXXXX` so `--json` output is strictly ASCII
/// (matching Python's `json.dumps(..., ensure_ascii=True)`).
pub fn to_ascii_json<T: Serialize>(value: &T) -> String {
    let raw = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "\\u{unit:04x}");
            }
        }
    }
    out
}

/// Format a config error as the JSON object Freefall.app expects when `--json` is set.
pub fn config_error_json(err: &str) -> String {
    let message = format!(
        "The brain's config file has an error, so notes cannot be read or changed until it is fixed: {err}"
    );
    to_ascii_json(&NotesJson {
        ok: false,
        error: Some(message),
        app: None,
        apps: BTreeMap::new(),
        enabled: true,
    })
}

/// Execute `freefall notes` against `cfg.data_dir`.
///
/// `running_apps` is an optional list of `(bundle_name, shown_name)` pairs used
/// to emit a localized-name hint on `add` (e.g. macOS localized app names).
pub fn execute_notes(
    cfg: &Config,
    action: NotesAction,
    as_json: bool,
    running_apps: &[(&str, &str)],
) -> NotesOutcome {
    let store = AppNotes::in_data_dir(&cfg.data_dir);
    if as_json {
        return execute_notes_json(cfg, &store, action);
    }

    let mut stdout = Vec::<String>::new();
    let mut stderr = Vec::<String>::new();
    let res: Result<i32, AppNotesError> = (|| match action {
        NotesAction::Add { app, text } => {
            let (stored, lines) = store.add(&app, &text)?;
            stdout.push(format!("{stored}: {} of {MAX_LINES} notes", lines.len()));
            if let Some(shown) = shown_name_hint(&stored, running_apps) {
                stderr.push(format!(
                    "note: macOS shows this app as \"{shown}\" here, and notes are matched by that name, \
                     so these will not be used. Add them under it: freefall notes add \"{shown}\" \"...\""
                ));
            }
            Ok(0)
        }
        NotesAction::Remove { app } => match store.remove(&app)? {
            None => {
                stdout.push(format!("no notes for {}", app.trim()));
                Ok(1)
            }
            Some(stored) => {
                stdout.push(format!("removed the notes for {stored}"));
                Ok(0)
            }
        },
        NotesAction::Clear => {
            store.clear()?;
            stdout.push("removed all app notes".to_string());
            Ok(0)
        }
        NotesAction::List => {
            let notes = store.all()?;
            if notes.is_empty() {
                stdout.push("no app notes yet: freefall notes add <App> \"<note>\"".to_string());
            }
            for (app, lines) in &notes {
                stdout.push(format!("{app}:"));
                for line in lines {
                    stdout.push(format!("  - {line}"));
                }
            }
            stdout.push(format!(
                "(up to {MAX_APPS} apps, {MAX_LINES} notes each, {MAX_CHARS} characters per note; stored in {})",
                store.path.display()
            ));
            if !cfg.app_notes {
                stdout.push(
                    "note: app_notes is off in the config, so these are not sent to the model"
                        .to_string(),
                );
            }
            Ok(0)
        }
    })();

    match res {
        Ok(code) => NotesOutcome {
            stdout: stdout.join("\n"),
            stderr: stderr.join("\n"),
            exit_code: code,
        },
        Err(err) => {
            stderr.push(format!("error: {err}"));
            NotesOutcome {
                stdout: stdout.join("\n"),
                stderr: stderr.join("\n"),
                exit_code: 2,
            }
        }
    }
}

fn execute_notes_json(cfg: &Config, store: &AppNotes, action: NotesAction) -> NotesOutcome {
    let mut out = NotesJson {
        ok: true,
        error: None,
        app: None,
        apps: BTreeMap::new(),
        enabled: cfg.app_notes,
    };

    let op_res: Result<(), AppNotesError> = match action {
        NotesAction::List => Ok(()),
        NotesAction::Add { app, text } => {
            let (stored, _) = match store.add(&app, &text) {
                Ok(v) => v,
                Err(e) => {
                    out.ok = false;
                    out.error = Some(e.to_string());
                    (String::new(), Vec::new())
                }
            };
            if out.ok {
                out.app = Some(stored);
            }
            Ok(())
        }
        NotesAction::Remove { app } => match store.remove(&app) {
            Ok(Some(stored)) => {
                out.app = Some(stored);
                Ok(())
            }
            Ok(None) => {
                out.ok = false;
                out.error = Some(format!("no notes for {}", app.trim()));
                Ok(())
            }
            Err(e) => Err(e),
        },
        NotesAction::Clear => store.clear(),
    };

    if let Err(err) = op_res {
        out.ok = false;
        out.error = Some(err.to_string());
    }

    match store.all() {
        Ok(apps) => out.apps = apps,
        Err(err) => {
            out.ok = false;
            if out.error.is_none() {
                out.error = Some(err.to_string());
            }
        }
    }

    let exit_code = if out.ok { 0 } else { 1 };
    NotesOutcome {
        stdout: to_ascii_json(&out),
        stderr: String::new(),
        exit_code,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn temp_cfg() -> (Config, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("freefall-cli-notes-{}", Uuid::new_v4().simple()));
        let cfg = Config {
            data_dir: dir.to_string_lossy().into_owned(),
            ..Default::default()
        };
        (cfg, dir)
    }

    #[test]
    fn notes_add_list_remove_clear_text() {
        let (cfg, dir) = temp_cfg();

        let empty = execute_notes(&cfg, NotesAction::List, false, &[]);
        assert_eq!(empty.exit_code, 0);
        assert!(empty.stdout.contains("no app notes yet"));

        let added = execute_notes(
            &cfg,
            NotesAction::Add {
                app: "Mail".into(),
                text: "Sign emails with Best, Sam".into(),
            },
            false,
            &[("Mail.app", "Courrier")],
        );
        assert_eq!(added.exit_code, 0);
        assert!(added.stdout.contains("Mail: 1 of 5 notes"));
        assert!(added.stderr.contains("Courrier"));

        let listed = execute_notes(&cfg, NotesAction::List, false, &[]);
        assert_eq!(listed.exit_code, 0);
        assert!(listed.stdout.contains("Mail:"));
        assert!(listed.stdout.contains("Sign emails with Best, Sam"));

        let removed = execute_notes(
            &cfg,
            NotesAction::Remove { app: "mail.app".into() },
            false,
            &[],
        );
        assert_eq!(removed.exit_code, 0);
        assert!(removed.stdout.contains("removed the notes for Mail"));

        let missing = execute_notes(
            &cfg,
            NotesAction::Remove { app: "Mail".into() },
            false,
            &[],
        );
        assert_eq!(missing.exit_code, 1);
        assert!(missing.stdout.contains("no notes for Mail"));

        let _ = execute_notes(
            &cfg,
            NotesAction::Add {
                app: "Notes".into(),
                text: "Use bullets".into(),
            },
            false,
            &[],
        );
        let cleared = execute_notes(&cfg, NotesAction::Clear, false, &[]);
        assert_eq!(cleared.exit_code, 0);
        assert!(cleared.stdout.contains("removed all app notes"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn notes_json_ascii_output() {
        let (cfg, dir) = temp_cfg();
        let added = execute_notes(
            &cfg,
            NotesAction::Add {
                app: "Mail".into(),
                text: "Café résumé".into(),
            },
            true,
            &[],
        );
        assert_eq!(added.exit_code, 0);
        assert!(added.stdout.is_ascii());
        let parsed: serde_json::Value = serde_json::from_str(&added.stdout).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["app"], "Mail");
        assert_eq!(parsed["apps"]["Mail"][0], "Café résumé");
        assert_eq!(parsed["enabled"], true);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
