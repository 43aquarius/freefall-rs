//! JSONL run log reader, six-clock timing table, median/p95 statistics, and live tailing.
//!
//! Port of `freefall replay` from `freefall/cli.py`, extended with per-clock
//! median/p95 summary statistics and optional `--follow` tailing.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use freefall_brain_common::clock::{ActionTiming, RunRecordError, timing_table};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::console::{Align, pad};

/// All clock columns tracked in [`timing_table`] and [`compute_clock_stats`].
pub const STAT_CLOCKS: [(&str, &str); 8] = [
    ("observation", "obs"),
    ("transport", "net"),
    ("inference", "inf"),
    ("line", "line"),
    ("dispatch", "disp"),
    ("app_response", "app"),
    ("feedback", "fb"),
    ("total", "total"),
];

#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("cannot replay {path}: not a regular file")]
    NotRegularFile { path: String },
    #[error("no runs in {path}")]
    NoRunsInDir { path: String },
    #[error("cannot replay {path}: {detail}")]
    Io { path: String, detail: String },
    #[error("cannot replay {path}: {err}")]
    Record {
        path: String,
        #[source]
        err: RunRecordError,
    },
}

/// Summary statistics (in milliseconds) for a single clock across actions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClockStats {
    pub count: usize,
    pub min_ms: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

/// Result of reading a JSONL run file (including any trailing unterminated record).
#[derive(Debug, Clone)]
pub struct LoadedRun {
    pub path: PathBuf,
    pub events: Vec<Value>,
    pub timings: Vec<ActionTiming>,
    pub trailing_warning: Option<String>,
}

/// Resolve `input` to a `.jsonl` run file: if `input` is a directory, pick the
/// newest `*.jsonl` file (by mtime, tie-broken by filename).
pub fn resolve_run_path(input: &Path) -> Result<PathBuf, ReplayError> {
    if input.exists() && !input.is_dir() && !input.is_file() {
        return Err(ReplayError::NotRegularFile {
            path: input.display().to_string(),
        });
    }
    if input.is_dir() {
        let entries = fs::read_dir(input).map_err(|e| ReplayError::Io {
            path: input.display().to_string(),
            detail: e.to_string(),
        })?;
        let mut best: Option<(SystemTime, String, PathBuf)> = None;
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let replace = match &best {
                None => true,
                Some((best_t, best_name, _)) => (mtime, &name) > (*best_t, best_name),
            };
            if replace {
                best = Some((mtime, name, p));
            }
        }
        return match best {
            Some((_, _, p)) => Ok(p),
            None => Err(ReplayError::NoRunsInDir {
                path: input.display().to_string(),
            }),
        };
    }
    Ok(input.to_path_buf())
}

/// Read complete JSONL event records from `path`.
///
/// If the final line is unterminated (e.g. a crash mid-write) and at least one
/// earlier complete record was read, returns the complete records together with
/// a `trailing_warning` rather than discarding the run.
pub fn load_run(input: &Path) -> Result<LoadedRun, ReplayError> {
    let path = resolve_run_path(input)?;
    let fh = File::open(&path).map_err(|e| ReplayError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut reader = BufReader::new(fh);
    let mut events = Vec::new();
    let mut timings = Vec::new();
    let mut buf = Vec::new();
    let mut lineno = 0usize;
    let mut trailing_warning = None;

    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf).map_err(|e| ReplayError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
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
        let parsed = parse_event_line(slice, lineno, unterminated);
        match parsed {
            Ok(ev) => {
                if ev.get("type").and_then(Value::as_str) == Some("timing")
                    && let Some(at) = extract_timing(&ev)
                {
                    timings.push(at);
                }
                events.push(ev);
            }
            Err(err) => {
                if err.unterminated && !events.is_empty() {
                    trailing_warning = Some(format!(
                        "warning: {}: {err} at the end of the log; showing complete records only",
                        path.display()
                    ));
                    break;
                }
                return Err(ReplayError::Record {
                    path: path.display().to_string(),
                    err,
                });
            }
        }
    }

    Ok(LoadedRun {
        path,
        events,
        timings,
        trailing_warning,
    })
}

fn parse_event_line(
    slice: &[u8],
    lineno: usize,
    unterminated: bool,
) -> Result<Value, RunRecordError> {
    let line = match std::str::from_utf8(slice) {
        Ok(s) => s,
        Err(e) => {
            let truncated = unterminated && e.error_len().is_none();
            return Err(RunRecordError::new(lineno, "invalid UTF-8", truncated));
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
    Ok(record)
}

/// Convert a `"timing"` JSONL event object into an [`ActionTiming`].
pub fn extract_timing(ev: &Value) -> Option<ActionTiming> {
    let obj = ev.as_object()?;
    let turn = obj.get("turn").and_then(Value::as_u64).unwrap_or(0) as u32;
    let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
    let command = obj
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut at = ActionTiming::new(turn, index, command);
    at.frame_t = obj.get("frame_t").and_then(Value::as_f64);
    at.request_t = obj.get("request_t").and_then(Value::as_f64);
    at.headers_t = obj.get("headers_t").and_then(Value::as_f64);
    at.line_start_t = obj.get("line_start_t").and_then(Value::as_f64);
    at.line_done_t = obj.get("line_done_t").and_then(Value::as_f64);
    at.dispatched_t = obj.get("dispatched_t").and_then(Value::as_f64);
    at.app_response_t = obj.get("app_response_t").and_then(Value::as_f64);
    at.feedback_t = obj.get("feedback_t").and_then(Value::as_f64);
    if let Some(extra) = obj.get("extra").and_then(Value::as_object) {
        at.extra = extra.clone();
    }
    Some(at)
}

/// Compute a nearest-rank percentile on a non-empty sorted slice.
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    assert!(!sorted.is_empty(), "percentile requires non-empty input");
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0);
    if (clamped - 50.0).abs() < f64::EPSILON {
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            return sorted[mid];
        }
        return (sorted[mid - 1] + sorted[mid]) / 2.0;
    }
    let rank = ((clamped / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

/// Compute median, p95, min, and max (ms) for each clock across `timings`.
pub fn compute_clock_stats(timings: &[ActionTiming]) -> BTreeMap<&'static str, ClockStats> {
    let mut by_clock: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    for t in timings {
        let c = t.clocks();
        for &(key, _) in &STAT_CLOCKS {
            if let Some(v) = c.get(key).copied().flatten() {
                by_clock.entry(key).or_default().push(v);
            }
        }
    }

    let mut out = BTreeMap::new();
    for (key, mut vals) in by_clock {
        if vals.is_empty() {
            continue;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        out.insert(
            key,
            ClockStats {
                count: vals.len(),
                min_ms: vals[0],
                median_ms: percentile(&vals, 50.0),
                p95_ms: percentile(&vals, 95.0),
                max_ms: *vals.last().unwrap(),
            },
        );
    }
    out
}

/// Format a single JSONL event line for display (returns `None` for non-display events).
pub fn format_event(ev: &Value) -> Vec<String> {
    let Some(kind) = ev.get("type").and_then(Value::as_str) else {
        return Vec::new();
    };
    match kind {
        "session" => {
            let provider = ev
                .get("provider")
                .and_then(Value::as_str)
                .unwrap_or("None");
            let decider = ev
                .get("decider")
                .and_then(Value::as_str)
                .unwrap_or("None");
            let live = ev
                .get("live")
                .and_then(Value::as_bool)
                .map(|b| b.to_string())
                .unwrap_or_else(|| "None".to_string());
            vec![format!(
                "session: provider={provider} decider={decider} live={live}"
            )]
        }
        "turn" => {
            let t = ev.get("t").and_then(Value::as_f64).unwrap_or(0.0);
            let turn = ev.get("turn").and_then(Value::as_u64).unwrap_or(0);
            let seq = ev.get("frame_seq").and_then(Value::as_u64).unwrap_or(0);
            vec![format!("[{t:7.3}] turn {turn} frame #{seq}")]
        }
        "turn_done" => {
            let text = ev.get("text").and_then(Value::as_str).unwrap_or("");
            text.lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| format!("           | {l}"))
                .collect()
        }
        "run_done" => {
            let t = ev.get("t").and_then(Value::as_f64).unwrap_or(0.0);
            let status = ev.get("status").and_then(Value::as_str).unwrap_or("");
            let summary = ev.get("summary").and_then(Value::as_str).unwrap_or("");
            vec![format!("[{t:7.3}] {status}: {summary}")]
        }
        _ => Vec::new(),
    }
}

/// Render the median/p95 summary table across all clocks.
pub fn format_stats_table(timings: &[ActionTiming]) -> String {
    let stats = compute_clock_stats(timings);
    if stats.is_empty() {
        return String::new();
    }
    let mut header = pad("stat", 10, Align::Left);
    for &(_, short) in &STAT_CLOCKS {
        header.push_str(&pad(short, 7, Align::Right));
    }
    let sep = "-".repeat(header.len());
    let mut med_row = pad("median ms", 10, Align::Left);
    let mut p95_row = pad("p95 ms", 10, Align::Left);
    for &(key, _) in &STAT_CLOCKS {
        match stats.get(key) {
            Some(s) => {
                med_row.push_str(&pad(&format!("{:.0}", s.median_ms), 7, Align::Right));
                p95_row.push_str(&pad(&format!("{:.0}", s.p95_ms), 7, Align::Right));
            }
            None => {
                med_row.push_str(&pad("-", 7, Align::Right));
                p95_row.push_str(&pad("-", 7, Align::Right));
            }
        }
    }
    [header, sep, med_row, p95_row].join("\n")
}

/// Render a complete loaded run (header, event stream, timing table, median/p95 stats).
pub fn render_replay(run: &LoadedRun) -> String {
    let mut lines = vec![format!("replay {}", run.path.display())];
    for ev in &run.events {
        lines.extend(format_event(ev));
    }
    if !run.timings.is_empty() {
        lines.push(String::new());
        lines.push(timing_table(&run.timings));
        let stats = format_stats_table(&run.timings);
        if !stats.is_empty() {
            lines.push(String::new());
            lines.push(stats);
        }
    }
    lines.join("\n")
}

/// Tail a JSONL run file, invoking `on_event` for each newly appended complete JSON record.
///
/// Stops after `max_polls` idle polls when `Some(n)` (useful for bounded tests),
/// or runs until `run_done` / cancellation when `None`.
pub async fn tail_run<F>(
    path: &Path,
    start_offset: u64,
    poll_interval: Duration,
    max_polls: Option<usize>,
    mut on_event: F,
) -> Result<u64, ReplayError>
where
    F: FnMut(&Value),
{
    let mut offset = start_offset;
    let mut polls = 0usize;
    let mut partial = Vec::<u8>::new();

    loop {
        let mut fh = File::open(path).map_err(|e| ReplayError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        fh.seek(SeekFrom::Start(offset)).map_err(|e| ReplayError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let mut reader = BufReader::new(fh);
        let mut saw_any = false;
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf).map_err(|e| ReplayError::Io {
                path: path.display().to_string(),
                detail: e.to_string(),
            })?;
            if n == 0 {
                break;
            }
            offset += n as u64;
            partial.extend_from_slice(&buf);
            if !partial.ends_with(b"\n") {
                continue;
            }
            let line = std::mem::take(&mut partial);
            if line.iter().all(|b| b.is_ascii_whitespace()) {
                continue;
            }
            if let Ok(ev) = parse_event_line(&line, 0, false) {
                saw_any = true;
                let done = ev.get("type").and_then(Value::as_str) == Some("run_done");
                on_event(&ev);
                if done {
                    return Ok(offset);
                }
            }
        }
        if !saw_any {
            polls += 1;
            if let Some(limit) = max_polls
                && polls >= limit
            {
                return Ok(offset);
            }
            tokio::time::sleep(poll_interval).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use uuid::Uuid;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("freefall-replay-{tag}-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn load_and_render_run_with_stats() {
        let dir = temp_dir("render");
        let p = dir.join("20261218-100000-abcdef.jsonl");
        let content = concat!(
            "{\"t\":0.0,\"type\":\"session\",\"provider\":\"fake:demo\",\"decider\":\"local\",\"live\":false}\n",
            "{\"t\":0.1,\"type\":\"turn\",\"turn\":1,\"frame_seq\":3}\n",
            "{\"t\":0.5,\"type\":\"turn_done\",\"text\":\"click 100 200\\ndone ok\"}\n",
            "{\"t\":0.51,\"type\":\"timing\",\"turn\":1,\"index\":0,\"command\":\"click 100 200\",\"frame_t\":0.0,\"request_t\":0.02,\"headers_t\":0.12,\"line_start_t\":0.30,\"line_done_t\":0.35,\"dispatched_t\":0.36,\"app_response_t\":0.50,\"feedback_t\":0.55}\n",
            "{\"t\":0.91,\"type\":\"timing\",\"turn\":1,\"index\":1,\"command\":\"type hi\",\"frame_t\":0.5,\"request_t\":0.54,\"headers_t\":0.64,\"line_start_t\":0.84,\"line_done_t\":0.90,\"dispatched_t\":0.92,\"app_response_t\":1.12,\"feedback_t\":1.22}\n",
            "{\"t\":1.3,\"type\":\"run_done\",\"status\":\"done\",\"summary\":\"finished\"}\n"
        );
        fs::write(&p, content).unwrap();

        let loaded = load_run(&dir).unwrap();
        assert_eq!(loaded.path, p);
        assert!(loaded.trailing_warning.is_none());
        assert_eq!(loaded.timings.len(), 2);

        let stats = compute_clock_stats(&loaded.timings);
        assert_eq!(stats["observation"].median_ms, 30.0);
        assert_eq!(stats["observation"].p95_ms, 40.0);
        assert_eq!(stats["total"].median_ms, 390.0);
        assert_eq!(stats["total"].p95_ms, 420.0);

        let rendered = render_replay(&loaded);
        assert!(rendered.contains("session: provider=fake:demo"));
        assert!(rendered.contains("turn 1 frame #3"));
        assert!(rendered.contains("| click 100 200"));
        assert!(rendered.contains("median ms"));
        assert!(rendered.contains("p95 ms"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_run_tolerates_trailing_unterminated_line() {
        let dir = temp_dir("partial");
        let p = dir.join("run.jsonl");
        fs::write(
            &p,
            "{\"t\":0.0,\"type\":\"session\",\"provider\":\"fake:demo\"}\n{\"t\":0.1,\"type\":\"broken",
        )
        .unwrap();

        let loaded = load_run(&p).unwrap();
        assert_eq!(loaded.events.len(), 1);
        assert!(loaded.trailing_warning.is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn tail_run_reads_appended_events_until_run_done() {
        let dir = temp_dir("tail");
        let p = dir.join("live.jsonl");
        fs::write(&p, "{\"t\":0.0,\"type\":\"session\",\"provider\":\"fake:demo\"}\n").unwrap();

        let p_writer = p.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            let mut f = fs::OpenOptions::new().append(true).open(&p_writer).unwrap();
            writeln!(f, "{{\"t\":0.2,\"type\":\"turn\",\"turn\":1,\"frame_seq\":1}}").unwrap();
            writeln!(f, "{{\"t\":0.5,\"type\":\"run_done\",\"status\":\"done\",\"summary\":\"ok\"}}").unwrap();
        });

        let mut seen = Vec::new();
        let _offset = tail_run(&p, 0, Duration::from_millis(10), Some(20), |ev| {
            if let Some(t) = ev.get("type").and_then(Value::as_str) {
                seen.push(t.to_string());
            }
        })
        .await
        .unwrap();

        assert_eq!(seen, vec!["session", "turn", "run_done"]);
        let _ = fs::remove_dir_all(&dir);
    }
}
