//! Frame privacy guard for Private mode and per-app notes storage.
//!
//! Port of `freefall/privacy.py` (`FrameGuard`, `lit_outside`, `lit_outside_rects`,
//! `box_around`, `check`) and `freefall/app_notes.py` (`AppNotes`, `app_key`,
//! `shown_name_hint`).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use freefall_pycompat::text::is_printable;
use image::GrayImage;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

// ------------------------------------------------------------------ privacy.py

/// Gray level above which a pixel counts as visible content.
pub const LIT: u8 = 24;

/// Default maximum share of lit pixels allowed outside the target box.
pub const MAX_LIT_OUTSIDE: f64 = 0.02;

#[derive(Debug, Error)]
pub enum PrivacyError {
    #[error("failed to decode frame image: {0}")]
    Image(#[from] image::ImageError),
    #[error("{0}")]
    Leaked(String),
}

fn decode_luma(jpeg: &[u8]) -> Result<GrayImage, PrivacyError> {
    Ok(image::load_from_memory(jpeg)?.to_luma8())
}

/// Share of lit pixels (`> LIT`) outside `box_` `(x0, y0, x1, y1)` (inclusive)
/// in frame pixels.
pub fn lit_outside(jpeg: &[u8], box_: (i32, i32, i32, i32)) -> Result<f64, PrivacyError> {
    let g = decode_luma(jpeg)?;
    let (w, h) = (g.width() as i32, g.height() as i32);
    let (x0, y0, x1, y1) = box_;
    let mut lit_out = 0u64;
    let mut total_out = 0u64;
    for y in 0..h {
        for x in 0..w {
            let inside = x >= x0 && x <= x1 && y >= y0 && y <= y1;
            if !inside {
                total_out += 1;
                if g.get_pixel(x as u32, y as u32).0[0] > LIT {
                    lit_out += 1;
                }
            }
        }
    }
    Ok(lit_out as f64 / total_out.max(1) as f64)
}

/// Bounding box `(x0, y0, x1, y1)` around element rects `(x, y, w, h)` plus margins.
pub fn box_around(points: &[(i32, i32, i32, i32)], margin_x: i32, margin_y: i32) -> (i32, i32, i32, i32) {
    assert!(!points.is_empty(), "box_around requires at least one rect");
    let min_x = points.iter().map(|p| p.0).min().unwrap() - margin_x;
    let min_y = points.iter().map(|p| p.1).min().unwrap() - margin_y;
    let max_x = points.iter().map(|p| p.0 + p.2).max().unwrap() + margin_x;
    let max_y = points.iter().map(|p| p.1 + p.3).max().unwrap() + margin_y;
    (min_x, min_y, max_x, max_y)
}

fn lit_outside_rects_luma(g: &GrayImage, rects: &[[i32; 4]], pad: i32) -> f64 {
    let (w, h) = (g.width() as i32, g.height() as i32);
    let mut lit_out = 0u64;
    let mut outside = 0u64;
    for y in 0..h {
        for x in 0..w {
            let inside = rects
                .iter()
                .any(|&[rx, ry, rw, rh]| x >= rx - pad && x <= rx + rw + pad && y >= ry - pad && y <= ry + rh + pad);
            if !inside {
                outside += 1;
                if g.get_pixel(x as u32, y as u32).0[0] > LIT {
                    lit_out += 1;
                }
            }
        }
    }
    lit_out as f64 / outside.max(1) as f64
}

/// Share of lit pixels outside the union of window rects `[x, y, w, h]`
/// (each grown by `pad` px for JPEG bleed at the mask edge).
pub fn lit_outside_rects(jpeg: &[u8], rects: &[[i32; 4]], pad: i32) -> Result<f64, PrivacyError> {
    let g = decode_luma(jpeg)?;
    Ok(lit_outside_rects_luma(&g, rects, pad))
}

fn valid_rects(rects: &[[i32; 4]]) -> Vec<[i32; 4]> {
    rects.iter().copied().filter(|r| r[2] > 0 && r[3] > 0).collect()
}

/// Fail-closed per-frame privacy guard for Private mode.
#[derive(Debug, Clone)]
pub struct FrameGuard {
    pub by_size: HashMap<(u32, u32), Vec<[i32; 4]>>,
    pub unknown: Option<(u32, u32)>,
    pub any_size: Vec<[i32; 4]>,
    pub limit: f64,
    pub passed: u64,
    pub blocked: u64,
    pub held: u64,
    pub held_since: Option<Instant>,
    pub max_held_s: f64,
    pub tripped: Option<String>,
    pub worst: f64,
    /// `(width, height, lit_outside, passed)` for the first 64 frames.
    pub log: Vec<(u32, u32, f64, bool)>,
}

impl FrameGuard {
    pub fn new(rects: Option<&[[i32; 4]]>, size: Option<(u32, u32)>, limit: f64) -> Self {
        let mut guard = Self {
            by_size: HashMap::new(),
            unknown: None,
            any_size: if size.is_none() {
                rects.map(valid_rects).unwrap_or_default()
            } else {
                Vec::new()
            },
            limit,
            passed: 0,
            blocked: 0,
            held: 0,
            held_since: None,
            max_held_s: 2.0,
            tripped: None,
            worst: 0.0,
            log: Vec::new(),
        };
        if let (Some(sz), Some(r)) = (size, rects) {
            guard.learn(sz, r);
        }
        guard
    }

    /// Trip if the current run of held frames has lasted longer than `max_held_s`.
    pub fn held_too_long(&mut self) -> bool {
        if self.tripped.is_none()
            && let Some(since) = self.held_since
            && since.elapsed().as_secs_f64() > self.max_held_s
        {
            self.tripped = Some(format!("frames held (unknown size) for over {} s", self.max_held_s));
        }
        self.tripped.is_some()
    }

    /// Register valid window rects for a specific frame size.
    pub fn learn(&mut self, size: (u32, u32), rects: &[[i32; 4]]) {
        let r = valid_rects(rects);
        if !r.is_empty() {
            self.by_size.insert(size, r);
            if self.unknown == Some(size) {
                self.unknown = None;
            }
        }
    }

    /// Evaluate one JPEG frame. Fails closed on decode errors, unknown sizes,
    /// or after the guard has tripped.
    pub fn check_frame(&mut self, jpeg: &[u8]) -> bool {
        if self.tripped.is_some() {
            self.blocked += 1;
            return false;
        }
        let Ok(g) = decode_luma(jpeg) else {
            self.blocked += 1;
            self.tripped = Some("unreadable frame image".into());
            return false;
        };
        let size = (g.width(), g.height());
        let rects = self
            .by_size
            .get(&size)
            .filter(|r| !r.is_empty())
            .or_else(|| (!self.any_size.is_empty()).then_some(&self.any_size));

        let frac = match rects {
            Some(r) => lit_outside_rects_luma(&g, r, 6),
            None => 1.0,
        };
        let ok = rects.is_some() && frac <= self.limit;
        if self.log.len() < 64 {
            let rounded = (frac * 10_000.0).round() / 10_000.0;
            self.log.push((size.0, size.1, rounded, ok));
        }

        if rects.is_none() {
            self.unknown = Some(size);
            self.held += 1;
            let now = Instant::now();
            match self.held_since {
                None => self.held_since = Some(now),
                Some(since) if now.duration_since(since).as_secs_f64() > self.max_held_s => {
                    self.tripped = Some(format!(
                        "frames held (unknown size {}x{}) for over {} s",
                        size.0, size.1, self.max_held_s
                    ));
                }
                _ => {}
            }
            return false;
        }

        self.held_since = None;
        if frac > self.worst {
            self.worst = frac;
        }
        if ok {
            self.passed += 1;
        } else {
            self.blocked += 1;
            self.tripped = Some(format!(
                "{}x{} frame {:.2}% lit outside the target's windows",
                size.0,
                size.1,
                frac * 100.0
            ));
        }
        ok
    }
}

/// Refuse a frame if more than `limit` of pixels outside `box_` are lit.
pub fn check(jpeg: &[u8], box_: (i32, i32, i32, i32), limit: f64) -> Result<(), PrivacyError> {
    let frac = lit_outside(jpeg, box_)?;
    if frac > limit {
        return Err(PrivacyError::Leaked(format!(
            "frame shows content outside the target app ({:.1}% lit); refusing to continue",
            frac * 100.0
        )));
    }
    Ok(())
}

// ------------------------------------------------------------------ app_notes.py

pub const NOTES_FILE_NAME: &str = "app-notes.json";
pub const MAX_APPS: usize = 10;
pub const MAX_LINES: usize = 5;
pub const MAX_CHARS: usize = 200;
pub const MAX_APP_NAME: usize = 256;

#[derive(Debug, Error)]
#[error("{0}")]
pub struct AppNotesError(pub String);

impl AppNotesError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

/// Normalize an app name for comparison: lowercase, trimmed, without `.app` or `.exe`.
pub fn app_key(name: &str) -> String {
    let mut key = name.trim().to_lowercase();
    for suffix in [".app", ".exe"] {
        if let Some(stripped) = key.strip_suffix(suffix) {
            key = stripped.to_string();
        }
    }
    key.trim().to_string()
}

/// Return the localized/shown name of a running app if `app` matches its bundle
/// name but differs from the shown name.
pub fn shown_name_hint(app: &str, running: &[(&str, &str)]) -> Option<String> {
    let key = app_key(app);
    if key.is_empty() {
        return None;
    }
    for &(bundle, shown) in running {
        if app_key(bundle) == key && app_key(shown) != key {
            return Some(shown.to_string());
        }
    }
    None
}

fn check_app(name: &str) -> Result<String, AppNotesError> {
    if app_key(name).is_empty() {
        return Err(AppNotesError::new("app name is empty"));
    }
    let trimmed = name.trim();
    if trimmed.chars().count() > MAX_APP_NAME || !is_printable(trimmed) {
        return Err(AppNotesError::new(format!(
            "app name must be printable and at most {MAX_APP_NAME} characters"
        )));
    }
    Ok(trimmed.to_string())
}

fn check_line(line: &str) -> Result<String, AppNotesError> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err(AppNotesError::new("note is empty"));
    }
    if !is_printable(trimmed) {
        return Err(AppNotesError::new("a note is one line of plain text"));
    }
    if trimmed.chars().count() > MAX_CHARS {
        return Err(AppNotesError::new(format!(
            "a note is at most {MAX_CHARS} characters"
        )));
    }
    Ok(trimmed.to_string())
}

#[derive(Debug, Serialize, Deserialize)]
struct NotesDisk {
    version: u32,
    apps: BTreeMap<String, Vec<String>>,
}

/// Owner-only per-app notes store (`~/.freefall/app-notes.json`), capped at
/// [`MAX_APPS`] apps × [`MAX_LINES`] notes with atomic locked writes.
#[derive(Debug, Clone)]
pub struct AppNotes {
    pub path: PathBuf,
}

impl AppNotes {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }

    pub fn in_data_dir(data_dir: impl AsRef<Path>) -> Self {
        Self::new(data_dir.as_ref().join(NOTES_FILE_NAME))
    }

    fn read_map(&self) -> Result<BTreeMap<String, Vec<String>>, AppNotesError> {
        let text = match fs::read_to_string(&self.path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(e) => return Err(AppNotesError::new(format!("cannot read {}: {e}", self.path.display()))),
        };
        let raw: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| AppNotesError::new(format!("cannot read {}: {e}", self.path.display())))?;
        let Some(obj) = raw.as_object() else {
            return Err(AppNotesError::new(format!(
                "cannot read {}: no apps table",
                self.path.display()
            )));
        };
        let Some(apps) = obj.get("apps").and_then(|v| v.as_object()) else {
            return Err(AppNotesError::new(format!(
                "cannot read {}: no apps table",
                self.path.display()
            )));
        };
        if let Some(v) = obj.get("version")
            && v.as_i64() != Some(1)
        {
            return Err(AppNotesError::new(format!(
                "cannot read {}: unsupported app-notes version",
                self.path.display()
            )));
        }
        let mut out = BTreeMap::new();
        for (name, val) in apps {
            if out.len() >= MAX_APPS {
                break;
            }
            let Some(lines) = val.as_array() else {
                continue;
            };
            let Ok(clean_name) = check_app(name) else {
                continue;
            };
            let mut kept = Vec::new();
            for item in lines {
                if kept.len() >= MAX_LINES {
                    break;
                }
                if let Some(s) = item.as_str()
                    && let Ok(clean) = check_line(s)
                {
                    kept.push(clean);
                }
            }
            if !kept.is_empty() {
                out.insert(clean_name, kept);
            }
        }
        Ok(out)
    }

    pub fn all(&self) -> Result<BTreeMap<String, Vec<String>>, AppNotesError> {
        self.read_map()
    }

    /// `(stored app name, its notes)` for `name`, or `None`. Never errors on a
    /// corrupt file so a task is not blocked by broken notes.
    pub fn for_app(&self, name: Option<&str>) -> Option<(String, Vec<String>)> {
        let name = name?;
        let key = app_key(name);
        if key.is_empty() {
            return None;
        }
        let notes = self.read_map().ok()?;
        for (app, lines) in notes {
            if app_key(&app) == key {
                return Some((app, lines));
            }
        }
        None
    }

    fn with_lock<T>(&self, f: impl FnOnce() -> Result<T, AppNotesError>) -> Result<T, AppNotesError> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            create_private_dir(parent)
                .map_err(|e| AppNotesError::new(format!("cannot create notes dir {}: {e}", parent.display())))?;
        }
        let lock_name = format!(
            "{}.lock",
            self.path.file_name().and_then(|n| n.to_str()).unwrap_or(NOTES_FILE_NAME)
        );
        let lock_path = self.path.with_file_name(lock_name);
        let lock_file = open_private_rw(&lock_path)
            .map_err(|e| AppNotesError::new(format!("cannot open lock file {}: {e}", lock_path.display())))?;
        #[allow(clippy::incompatible_msrv)]
        lock_file
            .lock()
            .map_err(|e| AppNotesError::new(format!("cannot lock per-app notes: {e}")))?;
        let res = f();
        #[allow(clippy::incompatible_msrv)]
        let _ = lock_file.unlock();
        res
    }

    fn write_atomic(&self, notes: &BTreeMap<String, Vec<String>>) -> Result<(), AppNotesError> {
        if notes.is_empty() {
            return self.unlink();
        }
        let parent = self.path.parent().unwrap_or_else(|| Path::new("."));
        let base = self.path.file_name().and_then(|n| n.to_str()).unwrap_or(NOTES_FILE_NAME);
        let tmp_path = parent.join(format!("{base}.{}.tmp", Uuid::new_v4().simple()));
        let payload = NotesDisk {
            version: 1,
            apps: notes.clone(),
        };
        let body = serde_json::to_string_pretty(&payload)
            .map_err(|e| AppNotesError::new(format!("failed to serialize notes: {e}")))?;
        let write_res = (|| -> std::io::Result<()> {
            let mut fh = open_private_new(&tmp_path)?;
            fh.write_all(body.as_bytes())?;
            fh.sync_all()?;
            drop(fh);
            fs::rename(&tmp_path, &self.path)?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(AppNotesError::new(format!("cannot write {}: {e}", self.path.display())));
        }
        Ok(())
    }

    fn unlink(&self) -> Result<(), AppNotesError> {
        match fs::remove_file(&self.path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(AppNotesError::new(format!("cannot remove {}: {e}", self.path.display()))),
        }
    }

    /// Append one note for `app`; returns `(stored_app_name, notes)`.
    pub fn add(&self, app: &str, line: &str) -> Result<(String, Vec<String>), AppNotesError> {
        let app = check_app(app)?;
        let line = check_line(line)?;
        self.with_lock(|| {
            let mut notes = self.read_map()?;
            let target_key = app_key(&app);
            let stored = notes.keys().find(|k| app_key(k) == target_key).cloned();
            let stored_name = match stored {
                Some(name) => name,
                None => {
                    if notes.len() >= MAX_APPS {
                        return Err(AppNotesError::new(format!(
                            "notes are kept for at most {MAX_APPS} apps; remove one first"
                        )));
                    }
                    notes.insert(app.clone(), Vec::new());
                    app.clone()
                }
            };
            let entry = notes.get_mut(&stored_name).unwrap();
            if entry.contains(&line) {
                return Err(AppNotesError::new(format!("{stored_name} already has that note")));
            }
            if entry.len() >= MAX_LINES {
                return Err(AppNotesError::new(format!(
                    "{stored_name} already has {MAX_LINES} notes; remove some first"
                )));
            }
            entry.push(line);
            let result_lines = entry.clone();
            self.write_atomic(&notes)?;
            Ok((stored_name, result_lines))
        })
    }

    /// Forget every note for `app`; returns its stored name, or `None` if absent.
    pub fn remove(&self, app: &str) -> Result<Option<String>, AppNotesError> {
        let key = app_key(app);
        if key.is_empty() {
            return Ok(None);
        }
        self.with_lock(|| {
            let mut notes = self.read_map()?;
            let stored = notes.keys().find(|k| app_key(k) == key).cloned();
            let Some(name) = stored else {
                return Ok(None);
            };
            notes.remove(&name);
            self.write_atomic(&notes)?;
            Ok(Some(name))
        })
    }

    /// Delete the notes file (all apps).
    pub fn clear(&self) -> Result<(), AppNotesError> {
        self.with_lock(|| self.unlink())
    }
}

fn create_private_dir(dir: &Path) -> std::io::Result<()> {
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

fn open_private_rw(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn open_private_new(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, Rgb, RgbImage};
    use std::io::Cursor;

    fn make_jpeg(w: u32, h: u32, lit_rect: Option<(u32, u32, u32, u32)>) -> Vec<u8> {
        let mut img = RgbImage::from_pixel(w, h, Rgb([0, 0, 0]));
        if let Some((rx, ry, rw, rh)) = lit_rect {
            for y in ry..(ry + rh).min(h) {
                for x in rx..(rx + rw).min(w) {
                    img.put_pixel(x, y, Rgb([220, 220, 220]));
                }
            }
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Jpeg)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn frame_guard_fails_closed_and_trips_on_leak() {
        let clean = make_jpeg(100, 100, Some((20, 20, 40, 40)));
        let leak = make_jpeg(100, 100, Some((0, 0, 100, 100)));

        let mut guard = FrameGuard::new(None, None, 0.005);
        assert!(!guard.check_frame(&clean));
        assert_eq!(guard.held, 1);
        assert_eq!(guard.unknown, Some((100, 100)));

        guard.learn((100, 100), &[[20, 20, 40, 40]]);
        assert_eq!(guard.unknown, None);
        assert!(guard.check_frame(&clean));
        assert_eq!(guard.passed, 1);

        assert!(!guard.check_frame(&leak));
        assert!(guard.tripped.is_some());
        assert!(!guard.check_frame(&clean));
        assert_eq!(guard.blocked, 2);
    }

    #[test]
    fn box_around_and_check_work() {
        let b = box_around(&[(10, 20, 30, 40), (50, 10, 20, 20)], 5, 10);
        assert_eq!(b, (5, 0, 75, 70));
        let clean = make_jpeg(100, 100, Some((20, 20, 30, 30)));
        assert!(check(&clean, (10, 10, 60, 60), MAX_LIT_OUTSIDE).is_ok());
        assert!(check(&clean, (70, 70, 90, 90), MAX_LIT_OUTSIDE).is_err());
    }

    #[test]
    fn app_notes_crud_caps_and_atomic_persistence() {
        let dir = std::env::temp_dir().join(format!("freefall-notes-{}", Uuid::new_v4().simple()));
        let store = AppNotes::in_data_dir(&dir);

        let (name, lines) = store.add("Mail", "Sign with Best, Sam").unwrap();
        assert_eq!(name, "Mail");
        assert_eq!(lines, vec!["Sign with Best, Sam"]);

        let (name2, lines2) = store.add("mail.app", "Use formal tone").unwrap();
        assert_eq!(name2, "Mail");
        assert_eq!(lines2.len(), 2);

        assert!(store.add("Mail", "Use formal tone").is_err());

        for i in 3..=MAX_LINES {
            store.add("Mail", &format!("Note {i}")).unwrap();
        }
        assert!(store.add("Mail", "Note 6").is_err());

        for i in 2..=MAX_APPS {
            store.add(&format!("App{i}"), "Hello").unwrap();
        }
        assert!(store.add("App11", "Hello").is_err());

        assert_eq!(store.for_app(Some("MAIL.APP")).unwrap().0, "Mail");
        assert_eq!(store.remove("mail").unwrap(), Some("Mail".into()));
        assert!(store.for_app(Some("Mail")).is_none());

        store.clear().unwrap();
        assert!(store.all().unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shown_name_hint_detects_localized_bundle() {
        let running = [("Mail.app", "Courrier"), ("Safari.app", "Safari")];
        assert_eq!(shown_name_hint("Mail", &running), Some("Courrier".into()));
        assert_eq!(shown_name_hint("Safari", &running), None);
    }
}
