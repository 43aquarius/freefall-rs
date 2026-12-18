//! Monotonic session clock, the six per-action clocks, timing table, and
//! local-only JSONL telemetry writer/reader.
//!
//! Port of `freefall/clock.py`, `freefall/telemetry.py`, and
//! `freefall/brain/loop.py::timing_table`.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;
use uuid::Uuid;

/// Names of the six per-action clocks (all in milliseconds).
pub const CLOCKS: [&str; 6] = [
    "observation",
    "transport",
    "inference",
    "dispatch",
    "app_response",
    "feedback",
];

/// Seconds since session start on the monotonic clock.
#[derive(Debug, Clone)]
pub struct SessionClock {
    t0_mono: Instant,
    t0_wall: f64,
}

impl Default for SessionClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionClock {
    pub fn new() -> Self {
        let t0_mono = Instant::now();
        let t0_wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        Self { t0_mono, t0_wall }
    }

    /// Seconds elapsed since session start.
    pub fn now(&self) -> f64 {
        self.t0_mono.elapsed().as_secs_f64()
    }

    /// Convert an `Instant` into session seconds (may be negative if before `t0_mono`).
    pub fn from_instant(&self, instant: Instant) -> f64 {
        if instant >= self.t0_mono {
            instant.duration_since(self.t0_mono).as_secs_f64()
        } else {
            -self.t0_mono.duration_since(instant).as_secs_f64()
        }
    }

    /// Convert a session-clock timestamp `t` into Unix wall-clock seconds.
    pub fn wall(&self, t: f64) -> f64 {
        self.t0_wall + t
    }

    pub fn t0_wall(&self) -> f64 {
        self.t0_wall
    }
}

/// Difference `(b - a)` in milliseconds, rounded to 1 decimal place.
pub fn ms(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    let (a, b) = (a?, b?);
    Some(((b - a) * 1000.0 * 10.0).round() / 10.0)
}

/// Session-clock marks (seconds) for one command. Derived ms via [`ActionTiming::clocks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionTiming {
    pub turn: u32,
    pub index: u32,
    pub command: String,
    #[serde(default)]
    pub frame_t: Option<f64>,
    #[serde(default)]
    pub request_t: Option<f64>,
    #[serde(default)]
    pub headers_t: Option<f64>,
    #[serde(default)]
    pub line_start_t: Option<f64>,
    #[serde(default)]
    pub line_done_t: Option<f64>,
    #[serde(default)]
    pub dispatched_t: Option<f64>,
    #[serde(default)]
    pub app_response_t: Option<f64>,
    #[serde(default)]
    pub feedback_t: Option<f64>,
    #[serde(default)]
    pub extra: Map<String, Value>,
}

impl ActionTiming {
    pub fn new(turn: u32, index: u32, command: impl Into<String>) -> Self {
        Self {
            turn,
            index,
            command: command.into(),
            frame_t: None,
            request_t: None,
            headers_t: None,
            line_start_t: None,
            line_done_t: None,
            dispatched_t: None,
            app_response_t: None,
            feedback_t: None,
            extra: Map::new(),
        }
    }

    /// Compute the six clocks plus `line` and `total` (all in ms).
    pub fn clocks(&self) -> BTreeMap<&'static str, Option<f64>> {
        let headers = self.headers_t.or(self.request_t);
        let mut out = BTreeMap::new();
        out.insert("observation", ms(self.frame_t, self.request_t));
        out.insert("transport", ms(self.request_t, self.headers_t));
        out.insert("inference", ms(headers, self.line_start_t));
        out.insert("dispatch", ms(self.line_done_t, self.dispatched_t));
        out.insert("app_response", ms(self.dispatched_t, self.app_response_t));
        out.insert("feedback", ms(self.app_response_t, self.feedback_t));
        out.insert("line", ms(self.line_start_t, self.line_done_t));
        out.insert("total", ms(self.frame_t, self.dispatched_t));
        out
    }

    /// Single-line compact clock summary: `obs=... net=... ... total=... ms`.
    pub fn format(&self) -> String {
        let c = self.clocks();
        let fmt = |name: &str, short: &str| match c.get(name).copied().flatten() {
            Some(v) => format!("{short}={v:.0}"),
            None => format!("{short}=-"),
        };
        let parts = [
            fmt("observation", "obs"),
            fmt("transport", "net"),
            fmt("inference", "inf"),
            fmt("line", "line"),
            fmt("dispatch", "disp"),
            fmt("app_response", "app"),
            fmt("feedback", "fb"),
            fmt("total", "total"),
        ];
        format!("{} ms", parts.join(" "))
    }

    /// Serialize fields plus computed `clocks` map to a JSON object.
    pub fn to_json(&self) -> Value {
        let mut val = serde_json::to_value(self).unwrap_or_else(|_| json!({}));
        if let Value::Object(ref mut obj) = val {
            let clocks_obj: Map<String, Value> = self
                .clocks()
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.map(Value::from).unwrap_or(Value::Null)))
                .collect();
            obj.insert("clocks".into(), Value::Object(clocks_obj));
        }
        val
    }
}

fn char_display_width(c: char) -> usize {
    let cp = c as u32;
    // Wide East Asian / CJK ranges so CJK commands align in timing_table.
    if (0x1100..=0x115F).contains(&cp)
        || (0x2E80..=0xA4CF).contains(&cp)
        || (0xAC00..=0xD7A3).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFE10..=0xFE19).contains(&cp)
        || (0xFE30..=0xFE6F).contains(&cp)
        || (0xFF00..=0xFF60).contains(&cp)
        || (0xFFE0..=0xFFE6).contains(&cp)
        || (0x20000..=0x2FFFD).contains(&cp)
        || (0x30000..=0x3FFFD).contains(&cp)
    {
        2
    } else {
        1
    }
}

fn display_width(s: &str) -> usize {
    s.chars().map(char_display_width).sum()
}

fn truncate_cols(s: &str, max_cols: usize) -> String {
    if display_width(s) <= max_cols {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    let budget = max_cols.saturating_sub(1); // reserve 1 col for ellipsis
    for c in s.chars() {
        let w = char_display_width(c);
        if used + w > budget {
            break;
        }
        out.push(c);
        used += w;
    }
    if max_cols >= 1 {
        out.push('…');
    }
    out
}

fn pad_cols(s: &str, width: usize, right_align: bool) -> String {
    let w = display_width(s);
    if w >= width {
        return s.to_string();
    }
    let spaces = " ".repeat(width - w);
    if right_align {
        format!("{spaces}{s}")
    } else {
        format!("{s}{spaces}")
    }
}

/// Format a list of [`ActionTiming`] entries into a fixed-column table.
pub fn timing_table(timings: &[ActionTiming]) -> String {
    let cols = [
        "observation",
        "transport",
        "inference",
        "line",
        "dispatch",
        "app_response",
        "feedback",
        "total",
    ];
    let short = ["obs", "net", "inf", "line", "disp", "app", "fb", "total"];
    let mut head = format!("{}  {}", pad_cols("#", 5, true), pad_cols("command", 34, false));
    for s in short {
        head.push_str(&pad_cols(s, 7, true));
    }
    let sep = "-".repeat(head.len());
    let mut rows = Vec::with_capacity(timings.len() + 2);
    rows.push(head);
    rows.push(sep);
    for t in timings {
        let c = t.clocks();
        let mut cells = String::new();
        for k in cols {
            let cell = match c.get(k).copied().flatten() {
                Some(v) => format!("{v:.0}"),
                None => "-".to_string(),
            };
            cells.push_str(&pad_cols(&cell, 7, true));
        }
        let cmd = pad_cols(&truncate_cols(&t.command, 34), 34, false);
        let id = pad_cols(&format!("{}.{}", t.turn, t.index), 5, false);
        rows.push(format!("{id}  {cmd}{cells}"));
    }
    rows.join("\n")
}

/// Local-only JSONL log of timings and events.
pub struct Telemetry {
    pub clock: SessionClock,
    pub session_id: String,
    pub enabled: bool,
    pub path: Option<PathBuf>,
    file: Option<File>,
}

impl Telemetry {
    pub fn new(
        runs_dir: impl AsRef<Path>,
        clock: SessionClock,
        session_id: Option<String>,
        enabled: bool,
    ) -> std::io::Result<Self> {
        let session_id = session_id.unwrap_or_else(|| {
            let ts = Local::now().format("%Y%m%d-%H%M%S");
            let hex = Uuid::new_v4().simple().to_string();
            format!("{ts}-{}", &hex[..6])
        });
        let mut path = None;
        let mut file = None;
        if enabled {
            let dir = runs_dir.as_ref();
            create_private_dir(dir)?;
            let log_path = dir.join(format!("{session_id}.jsonl"));
            let fh = open_private_append(&log_path)?;
            path = Some(log_path);
            file = Some(fh);
        }
        Ok(Self {
            clock,
            session_id,
            enabled,
            path,
            file,
        })
    }

    /// Write one JSONL event with `t` (session seconds rounded to 4 decimals), `type`, and `fields`.
    pub fn event(&mut self, type_name: &str, fields: Map<String, Value>) -> std::io::Result<()> {
        let Some(fh) = self.file.as_mut() else {
            return Ok(());
        };
        let t = (self.clock.now() * 10_000.0).round() / 10_000.0;
        let mut rec = Map::new();
        rec.insert("t".into(), Value::from(t));
        rec.insert("type".into(), Value::String(type_name.to_string()));
        for (k, v) in fields {
            rec.insert(k, v);
        }
        let line = serde_json::to_string(&Value::Object(rec))
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        writeln!(fh, "{line}")?;
        fh.flush()
    }

    pub fn close(&mut self) {
        if let Some(mut fh) = self.file.take() {
            let _ = fh.flush();
        }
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

fn open_private_append(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

/// Error returned when a run JSONL log contains an unreadable or malformed record.
#[derive(Debug, Error)]
#[error("line {line}: {message}")]
pub struct RunRecordError {
    pub line: usize,
    pub message: String,
    pub unterminated: bool,
}

impl RunRecordError {
    pub fn new(line: usize, message: impl Into<String>, unterminated: bool) -> Self {
        Self {
            line,
            message: message.into(),
            unterminated,
        }
    }
}

/// Read all events in order from a JSONL telemetry run file.
pub fn read_run(path: impl AsRef<Path>) -> Result<Vec<Value>, RunRecordError> {
    let path = path.as_ref();
    if path.exists() && !path.is_file() {
        return Err(RunRecordError::new(0, "not a regular file", false));
    }
    let fh = File::open(path).map_err(|e| RunRecordError::new(0, e.to_string(), false))?;
    let mut reader = BufReader::new(fh);
    let mut records = Vec::new();
    let mut buf = Vec::new();
    let mut lineno = 0usize;

    loop {
        buf.clear();
        let n = reader
            .read_until(b'\n', &mut buf)
            .map_err(|e| RunRecordError::new(lineno + 1, e.to_string(), false))?;
        if n == 0 {
            break;
        }
        lineno += 1;
        let mut slice: &[u8] = &buf;
        if lineno == 1
            && let Some(stripped) = slice.strip_prefix(&[0xEF, 0xBB, 0xBF])
        {
            slice = stripped;
        }
        if slice.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        let unterminated = !slice.ends_with(b"\n");
        let line = match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(e) => {
                // `error_len() == None` indicates unexpected end of UTF-8 sequence.
                let truncated_utf8 = unterminated && e.error_len().is_none();
                return Err(RunRecordError::new(lineno, "invalid UTF-8", truncated_utf8));
            }
        };
        let record: Value = serde_json::from_str(line)
            .map_err(|_| RunRecordError::new(lineno, "invalid JSON record", unterminated))?;
        let valid = record
            .as_object()
            .and_then(|o| o.get("type"))
            .and_then(Value::as_str)
            .is_some();
        if !valid {
            return Err(RunRecordError::new(
                lineno,
                "expected an event object with a string type",
                false,
            ));
        }
        records.push(record);
    }

    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("freefall-clock-{tag}-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn ms_and_action_timing_clocks() {
        assert_eq!(ms(Some(1.0), Some(1.12345)), Some(123.5));
        assert_eq!(ms(None, Some(1.0)), None);

        let mut at = ActionTiming::new(1, 0, "click 100 200");
        at.frame_t = Some(1.000);
        at.request_t = Some(1.020);
        at.headers_t = Some(1.120);
        at.line_start_t = Some(1.300);
        at.line_done_t = Some(1.350);
        at.dispatched_t = Some(1.360);
        at.app_response_t = Some(1.500);
        at.feedback_t = Some(1.550);

        let c = at.clocks();
        assert_eq!(c["observation"], Some(20.0));
        assert_eq!(c["transport"], Some(100.0));
        assert_eq!(c["inference"], Some(180.0));
        assert_eq!(c["line"], Some(50.0));
        assert_eq!(c["dispatch"], Some(10.0));
        assert_eq!(c["app_response"], Some(140.0));
        assert_eq!(c["feedback"], Some(50.0));
        assert_eq!(c["total"], Some(360.0));

        assert_eq!(
            at.format(),
            "obs=20 net=100 inf=180 line=50 disp=10 app=140 fb=50 total=360 ms"
        );
        let j = at.to_json();
        assert_eq!(j["clocks"]["total"], 360.0);

        let table = timing_table(&[at]);
        assert!(table.contains("click 100 200"));
        assert!(table.contains("360"));
        assert!(table.contains("1.0"));
    }

    #[test]
    fn inference_falls_back_to_request_t_when_headers_missing() {
        let mut at = ActionTiming::new(1, 1, "press cmd+t");
        at.request_t = Some(2.0);
        at.line_start_t = Some(2.25);
        let c = at.clocks();
        assert_eq!(c["transport"], None);
        assert_eq!(c["inference"], Some(250.0));
    }

    #[test]
    fn telemetry_writes_and_read_run_reads_back() {
        let dir = temp_dir("rw");
        let clock = SessionClock::new();
        let mut tel = Telemetry::new(&dir, clock, Some("20261218-010203-abcdef".into()), true).unwrap();
        let mut fields = Map::new();
        fields.insert("cmd".into(), Value::String("click 10 20".into()));
        tel.event("action", fields).unwrap();
        let path = tel.path.clone().unwrap();
        tel.close();

        let events = read_run(&path).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["type"], "action");
        assert_eq!(events[0]["cmd"], "click 10 20");
        assert!(events[0]["t"].as_f64().is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_run_handles_bom_and_detects_unterminated_eof() {
        let dir = temp_dir("bom");
        let p = dir.join("run.jsonl");
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(b"{\"t\":0.1,\"type\":\"start\"}\n\n{\"t\":0.2,\"type\":\"broken");
        fs::write(&p, bytes).unwrap();

        let err = read_run(&p).unwrap_err();
        assert_eq!(err.line, 3);
        assert!(err.unterminated);

        // Non-regular file (directory) is rejected.
        let dir_err = read_run(&dir).unwrap_err();
        assert_eq!(dir_err.line, 0);
        assert!(dir_err.message.contains("not a regular file"));

        let _ = fs::remove_dir_all(&dir);
    }
}
