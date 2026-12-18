//! Dexter Pointer Lane: strict msgpack wire protocol (v106), gesture
//! classification (`Lane`), virtual cursor rendering on JPEG frames, strict URL
//! validation, and `DexterPointer` WebSocket client.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::future::Future;
use std::io::Cursor;
use std::net::IpAddr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use image::codecs::jpeg::JpegEncoder;
use image::{Rgb, RgbImage};
use regex::Regex;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use url::Url;
use uuid::Uuid;

pub const PROTOCOL_VERSION: i64 = 106;
pub const STATE_WIDTH: usize = 5;
pub const ROW_WIDTH: usize = 5;
pub const MAX_ROWS: usize = 64;

pub const MOVE_MIN_PX: i32 = 3;
pub const DRAG_MIN_PX: i32 = 4;
pub const SCROLL_PX: i32 = 40;

pub const JPEG_QUALITY: u8 = 50;
pub const LIT_THRESHOLD: u8 = 24;
pub const WARMUP_TIMEOUT_S: f64 = 240.0;
pub const STEP_TIMEOUT_S: f64 = 10.0;
pub const OPEN_TIMEOUT_S: f64 = 10.0;

pub const CURSOR_POLYGON: [(i32, i32); 7] = [
    (0, 0),
    (0, 17),
    (4, 13),
    (7, 20),
    (10, 19),
    (7, 12),
    (12, 12),
];

#[derive(Debug, Error)]
pub enum WireError {
    #[error("{0}")]
    Malformed(String),
}

#[derive(Debug, Error)]
pub enum PointerError {
    #[error("{0}")]
    InvalidConfig(String),
    #[error("wire error: {0}")]
    Wire(#[from] WireError),
    #[error("image error: {0}")]
    Image(String),
    #[error("{0}")]
    Connection(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    pub control_hz: u32,
    pub request_stride: u32,
    pub images_per_request: u32,
    pub image_stride: u32,
    pub image_on_every_capture: bool,
    pub button_threshold: f64,
    pub cursor_deadzone: f64,
    pub scroll_threshold: f64,
    pub scroll_gain: f64,
    pub combine: String,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepStatus {
    None,
    Complete,
    Impossible,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Actions {
    pub session_id: String,
    pub rows: Vec<[f64; ROW_WIDTH]>,
    pub first_frame_id: i64,
    pub read_frame_id: i64,
    pub inference_ms: f64,
    pub step_status: Option<StepStatus>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ServerMessage {
    ServerConfig(ServerConfig),
    ViewSet(Rect),
    ViewRefused(String),
    WarmupDone,
    Keepalive,
    SessionReady(String),
    SessionEnded(String),
    ObsAck { session_id: String, frame_id: i64 },
    Actions(Actions),
}

fn session_id_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9_-]{1,64}$").expect("valid session id regex"))
}

// ---------------------------------------------------------------------------
// Msgpack client -> server encoders
// ---------------------------------------------------------------------------

struct MsgpackBytes<'a>(&'a [u8]);

impl Serialize for MsgpackBytes<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}

pub fn encode_config(package_version: &str) -> Result<Vec<u8>, WireError> {
    #[derive(Serialize)]
    struct Msg<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        protocol_version: i64,
        package_version: &'a str,
        platform: &'static str,
        features: &'static [&'static str],
    }
    rmp_serde::to_vec_named(&Msg {
        kind: "config",
        protocol_version: PROTOCOL_VERSION,
        package_version,
        platform: "macos",
        features: &[],
    })
    .map_err(|e| WireError::Malformed(e.to_string()))
}

pub fn encode_view(display: Rect, wanted: Rect) -> Result<Vec<u8>, WireError> {
    #[derive(Serialize)]
    struct Msg {
        #[serde(rename = "type")]
        kind: &'static str,
        display: Rect,
        wanted: Rect,
    }
    rmp_serde::to_vec_named(&Msg {
        kind: "view",
        display,
        wanted,
    })
    .map_err(|e| WireError::Malformed(e.to_string()))
}

pub fn encode_warmup(jpeg: &[u8]) -> Result<Vec<u8>, WireError> {
    #[derive(Serialize)]
    struct Msg<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        frame: MsgpackBytes<'a>,
    }
    rmp_serde::to_vec_named(&Msg {
        kind: "warmup",
        frame: MsgpackBytes(jpeg),
    })
    .map_err(|e| WireError::Malformed(e.to_string()))
}

pub fn encode_session(kind: &str, session_id: &str) -> Result<Vec<u8>, WireError> {
    if (kind != "session_begin" && kind != "session_end")
        || !session_id_regex().is_match(session_id)
    {
        return Err(WireError::Malformed("bad session message".into()));
    }
    #[derive(Serialize)]
    struct Msg<'a> {
        #[serde(rename = "type")]
        kind: &'a str,
        session_id: &'a str,
    }
    rmp_serde::to_vec_named(&Msg { kind, session_id })
        .map_err(|e| WireError::Malformed(e.to_string()))
}

pub fn encode_instruction(
    session_id: &str,
    text: &str,
    frame_id: i64,
) -> Result<Vec<u8>, WireError> {
    if text.trim().is_empty() {
        return Err(WireError::Malformed("blank instruction".into()));
    }
    #[derive(Serialize)]
    struct Msg<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        session_id: &'a str,
        text: &'a str,
        frame_id: i64,
    }
    rmp_serde::to_vec_named(&Msg {
        kind: "instruction",
        session_id,
        text,
        frame_id,
    })
    .map_err(|e| WireError::Malformed(e.to_string()))
}

pub fn encode_obs(
    session_id: &str,
    jpeg: &[u8],
    state: [f64; STATE_WIDTH],
    frame_id: i64,
    t: f64,
    request: bool,
) -> Result<Vec<u8>, WireError> {
    #[derive(Serialize)]
    struct Msg<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        session_id: &'a str,
        frame: MsgpackBytes<'a>,
        state: [f64; STATE_WIDTH],
        frame_id: i64,
        t: f64,
        request: bool,
    }
    rmp_serde::to_vec_named(&Msg {
        kind: "obs",
        session_id,
        frame: MsgpackBytes(jpeg),
        state,
        frame_id,
        t,
        request,
    })
    .map_err(|e| WireError::Malformed(e.to_string()))
}

pub fn encode_keepalive() -> Result<Vec<u8>, WireError> {
    #[derive(Serialize)]
    struct Msg {
        #[serde(rename = "type")]
        kind: &'static str,
    }
    rmp_serde::to_vec_named(&Msg { kind: "keepalive" })
        .map_err(|e| WireError::Malformed(e.to_string()))
}

// ---------------------------------------------------------------------------
// Strict msgpack server -> client decoder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum WireValue {
    Nil,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Bytes,
    Array(Vec<WireValue>),
    Map(HashMap<String, WireValue>),
}

impl<'de> Deserialize<'de> for WireValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct WireVisitor;
        impl<'de> Visitor<'de> for WireVisitor {
            type Value = WireValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a msgpack value")
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(WireValue::Nil)
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(WireValue::Nil)
            }

            fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
                WireValue::deserialize(d)
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(WireValue::Bool(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(WireValue::Int(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(WireValue::Uint(v))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(WireValue::Float(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(WireValue::Str(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(WireValue::Str(v))
            }

            fn visit_bytes<E: de::Error>(self, _v: &[u8]) -> Result<Self::Value, E> {
                Ok(WireValue::Bytes)
            }

            fn visit_byte_buf<E: de::Error>(self, _v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(WireValue::Bytes)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(elem) = seq.next_element()? {
                    out.push(elem);
                }
                Ok(WireValue::Array(out))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = HashMap::new();
                while let Some((k, v)) = map.next_entry::<String, WireValue>()? {
                    out.insert(k, v);
                }
                Ok(WireValue::Map(out))
            }
        }
        deserializer.deserialize_any(WireVisitor)
    }
}

fn get_map<'a>(
    raw: &'a HashMap<String, WireValue>,
    name: &str,
) -> Result<&'a HashMap<String, WireValue>, WireError> {
    match raw.get(name) {
        Some(WireValue::Map(m)) => Ok(m),
        Some(_) => Err(WireError::Malformed(format!(
            "field {name:?} has the wrong type"
        ))),
        None => Err(WireError::Malformed(format!("missing field {name:?}"))),
    }
}

fn get_str<'a>(raw: &'a HashMap<String, WireValue>, name: &str) -> Result<&'a str, WireError> {
    match raw.get(name) {
        Some(WireValue::Str(s)) => Ok(s.as_str()),
        Some(_) => Err(WireError::Malformed(format!(
            "field {name:?} has the wrong type"
        ))),
        None => Err(WireError::Malformed(format!("missing field {name:?}"))),
    }
}

fn get_bool(raw: &HashMap<String, WireValue>, name: &str) -> Result<bool, WireError> {
    match raw.get(name) {
        Some(WireValue::Bool(b)) => Ok(*b),
        Some(_) => Err(WireError::Malformed(format!(
            "field {name:?} has the wrong type"
        ))),
        None => Err(WireError::Malformed(format!("missing field {name:?}"))),
    }
}

fn get_int(raw: &HashMap<String, WireValue>, name: &str, low: i64, high: i64) -> Result<i64, WireError> {
    let v = match raw.get(name) {
        Some(WireValue::Int(i)) => *i,
        Some(WireValue::Uint(u)) => i64::try_from(*u)
            .map_err(|_| WireError::Malformed(format!("field {name:?} out of range")))?,
        Some(_) => {
            return Err(WireError::Malformed(format!(
                "field {name:?} has the wrong type"
            )));
        }
        None => return Err(WireError::Malformed(format!("missing field {name:?}"))),
    };
    if !(low..=high).contains(&v) {
        return Err(WireError::Malformed(format!("field {name:?} out of range")));
    }
    Ok(v)
}

fn as_finite_num(val: &WireValue, name: &str) -> Result<f64, WireError> {
    let f = match val {
        WireValue::Int(i) => *i as f64,
        WireValue::Uint(u) => *u as f64,
        WireValue::Float(f) => *f,
        _ => {
            return Err(WireError::Malformed(format!(
                "field {name:?} has the wrong type"
            )));
        }
    };
    if !f.is_finite() {
        return Err(WireError::Malformed(format!(
            "field {name:?} must be a finite number"
        )));
    }
    Ok(f)
}

fn get_num(raw: &HashMap<String, WireValue>, name: &str) -> Result<f64, WireError> {
    let val = raw
        .get(name)
        .ok_or_else(|| WireError::Malformed(format!("missing field {name:?}")))?;
    as_finite_num(val, name)
}

fn parse_rect(raw: &HashMap<String, WireValue>) -> Result<Rect, WireError> {
    let bound = 1i64 << 20;
    let x = get_int(raw, "x", -bound, bound)? as i32;
    let y = get_int(raw, "y", -bound, bound)? as i32;
    let w = get_int(raw, "w", -bound, bound)? as i32;
    let h = get_int(raw, "h", -bound, bound)? as i32;
    if w < 1 || h < 1 {
        return Err(WireError::Malformed("rect needs a positive size".into()));
    }
    Ok(Rect { x, y, w, h })
}

fn parse_session_id(raw: &HashMap<String, WireValue>) -> Result<String, WireError> {
    let sid = get_str(raw, "session_id")?;
    if !session_id_regex().is_match(sid) {
        return Err(WireError::Malformed("bad session id".into()));
    }
    Ok(sid.to_string())
}

/// Strictly decode one msgpack server message. Rejects malformed payloads,
/// non-finite floats, invalid ranges, and protocol mismatches.
pub fn decode_server_message(data: &[u8]) -> Result<ServerMessage, WireError> {
    let value: WireValue =
        rmp_serde::from_slice(data).map_err(|_| WireError::Malformed("not msgpack".into()))?;
    let WireValue::Map(raw) = value else {
        return Err(WireError::Malformed("missing field \"type\"".into()));
    };
    let kind = get_str(&raw, "type")?;
    let i53 = 1i64 << 53;

    match kind {
        "server_config" => {
            let pv = get_int(&raw, "protocol_version", i64::MIN, i64::MAX).ok();
            if pv != Some(PROTOCOL_VERSION) {
                return Err(WireError::Malformed(format!(
                    "server speaks protocol {pv:?}, this client {PROTOCOL_VERSION}"
                )));
            }
            let sched = get_map(&raw, "image_schedule")?;
            let play = get_map(&raw, "play")?;
            let combine = get_map(&raw, "combine")?;
            let model = match raw.get("model") {
                Some(WireValue::Str(s)) => Some(s.clone()),
                _ => None,
            };
            Ok(ServerMessage::ServerConfig(ServerConfig {
                control_hz: get_int(&raw, "control_hz", 1, 240)? as u32,
                request_stride: get_int(sched, "request_stride", 1, 1000)? as u32,
                images_per_request: get_int(sched, "images_per_request", 1, 1000)? as u32,
                image_stride: get_int(sched, "image_stride", 1, 1000)? as u32,
                image_on_every_capture: get_bool(sched, "image_on_every_capture")?,
                button_threshold: get_num(play, "button_threshold")?,
                cursor_deadzone: get_num(play, "cursor_deadzone")?,
                scroll_threshold: get_num(play, "scroll_threshold")?,
                scroll_gain: get_num(play, "scroll_gain")?,
                combine: get_str(combine, "name")?.to_string(),
                model,
            }))
        }
        "view_set" => {
            let cap = get_map(&raw, "capture")?;
            Ok(ServerMessage::ViewSet(parse_rect(cap)?))
        }
        "view_refused" => {
            let reason = get_str(&raw, "reason")?;
            Ok(ServerMessage::ViewRefused(
                reason.chars().take(300).collect(),
            ))
        }
        "warmup_done" => Ok(ServerMessage::WarmupDone),
        "keepalive" => Ok(ServerMessage::Keepalive),
        "session_ready" => Ok(ServerMessage::SessionReady(parse_session_id(&raw)?)),
        "session_ended" => Ok(ServerMessage::SessionEnded(parse_session_id(&raw)?)),
        "obs_ack" => Ok(ServerMessage::ObsAck {
            session_id: parse_session_id(&raw)?,
            frame_id: get_int(&raw, "frame_id", -i53, i53)?,
        }),
        "actions" => {
            let rows_val = match raw.get("rows") {
                Some(WireValue::Array(arr)) => arr,
                Some(_) => {
                    return Err(WireError::Malformed(
                        "field \"rows\" has the wrong type".into(),
                    ));
                }
                None => return Err(WireError::Malformed("missing field \"rows\"".into())),
            };
            if rows_val.is_empty() || rows_val.len() > MAX_ROWS {
                return Err(WireError::Malformed(
                    "actions need 1 to 64 rows".into(),
                ));
            }
            let mut parsed = Vec::with_capacity(rows_val.len());
            for row in rows_val {
                let WireValue::Array(items) = row else {
                    return Err(WireError::Malformed(
                        "an action row needs 5 values".into(),
                    ));
                };
                if items.len() != ROW_WIDTH {
                    return Err(WireError::Malformed(
                        "an action row needs 5 values".into(),
                    ));
                }
                let mut arr = [0.0f64; ROW_WIDTH];
                for (i, item) in items.iter().enumerate() {
                    arr[i] = as_finite_num(item, "v")?;
                }
                parsed.push(arr);
            }
            let step_status = match raw.get("step_status") {
                None | Some(WireValue::Nil) => None,
                Some(WireValue::Str(s)) => match s.as_str() {
                    "none" => Some(StepStatus::None),
                    "complete" => Some(StepStatus::Complete),
                    "impossible" => Some(StepStatus::Impossible),
                    other => {
                        return Err(WireError::Malformed(format!(
                            "unknown step_status {other:?}"
                        )));
                    }
                },
                Some(other) => {
                    return Err(WireError::Malformed(format!(
                        "unknown step_status {other:?}"
                    )));
                }
            };
            let first_frame_id = get_int(&raw, "first_frame_id", -i53, i53)?;
            let read_frame_id = get_int(&raw, "read_frame_id", -i53, i53)?;
            if first_frame_id <= read_frame_id {
                return Err(WireError::Malformed(
                    "first_frame_id must be after read_frame_id".into(),
                ));
            }
            Ok(ServerMessage::Actions(Actions {
                session_id: parse_session_id(&raw)?,
                rows: parsed,
                first_frame_id,
                read_frame_id,
                inference_ms: get_num(&raw, "inference_ms")?,
                step_status,
            }))
        }
        other => Err(WireError::Malformed(format!("unexpected message {other:?}"))),
    }
}

// ---------------------------------------------------------------------------
// Gesture classification and Lane (from point/gestures.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureKind {
    Move,
    Hold,
    Release,
    Click,
    Double,
    Right,
    Scroll,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gesture {
    pub kind: GestureKind,
    pub x: f64,
    pub y: f64,
    pub ticks: i32,
}

/// Classify a step's mouse rows into one high-level gesture, given whether
/// the left button was already held.
pub fn classify(
    rows: &[[f64; ROW_WIDTH]],
    held: bool,
    button_threshold: f64,
    scroll_threshold: f64,
    scroll_gain: f64,
) -> Gesture {
    let last = rows.last().copied().unwrap_or([0.0; ROW_WIDTH]);
    let (x, y) = (last[0], last[1]);
    let left: Vec<bool> = rows.iter().map(|r| r[2] > button_threshold).collect();

    if rows.iter().any(|r| r[3] > button_threshold) {
        return Gesture {
            kind: GestureKind::Right,
            x,
            y,
            ticks: 0,
        };
    }

    let scroll: f64 = rows
        .iter()
        .filter(|r| r[4].abs() >= scroll_threshold)
        .map(|r| r[4])
        .sum::<f64>()
        * scroll_gain;
    if scroll != 0.0 {
        let mut ticks = scroll as i32;
        if ticks == 0 {
            ticks = if scroll > 0.0 { 1 } else { -1 };
        }
        return Gesture {
            kind: GestureKind::Scroll,
            x,
            y,
            ticks,
        };
    }

    let mut presses = 0usize;
    let mut prev = held;
    for &now in &left {
        if now && !prev {
            presses += 1;
        }
        prev = now;
    }

    if presses >= 2 {
        return Gesture {
            kind: GestureKind::Double,
            x,
            y,
            ticks: 0,
        };
    }
    if !left.is_empty() && left.iter().all(|&b| b) {
        return Gesture {
            kind: GestureKind::Hold,
            x,
            y,
            ticks: 0,
        };
    }
    if held {
        return Gesture {
            kind: GestureKind::Release,
            x,
            y,
            ticks: 0,
        };
    }
    if left.first().copied().unwrap_or(false) || presses > 0 {
        return Gesture {
            kind: GestureKind::Click,
            x,
            y,
            ticks: 0,
        };
    }
    Gesture {
        kind: GestureKind::Move,
        x,
        y,
        ticks: 0,
    }
}

/// Convert normalized `0..1` capture coordinates to frame pixel coordinates.
pub fn to_px(x: f64, y: f64, capture: Rect) -> (i32, i32) {
    let px = (f64::from(capture.x) + x.clamp(0.0, 1.0) * f64::from(capture.w)).round() as i32;
    let py = (f64::from(capture.y) + y.clamp(0.0, 1.0) * f64::from(capture.h)).round() as i32;
    (
        px.min(capture.x + capture.w - 1),
        py.min(capture.y + capture.h - 1),
    )
}

/// True if either button column presses twice within `rows` (double click).
pub fn presses_twice(rows: &[[f64; ROW_WIDTH]], threshold: f64) -> bool {
    for col in [2usize, 3usize] {
        let mut prev = false;
        let mut count = 0usize;
        for row in rows {
            let now = row[col] >= threshold;
            if now && !prev {
                count += 1;
                if count >= 2 {
                    return true;
                }
            }
            prev = now;
        }
    }
    false
}

/// Translates Dexter [`Gesture`]s into Freefall command lines (`move`, `click`,
/// `double`, `click X Y right`, `scroll`, `drag`), tracking pending holds and
/// the last commanded cursor position.
#[derive(Debug, Clone)]
pub struct Lane {
    pub capture: Rect,
    pub cursor: Option<(i32, i32)>,
    pub hold_from: Option<(i32, i32)>,
    pub sent: Vec<String>,
}

impl Lane {
    pub fn new(capture: Rect, cursor: Option<(i32, i32)>) -> Self {
        Self {
            capture,
            cursor,
            hold_from: None,
            sent: Vec::new(),
        }
    }

    pub fn held(&self) -> bool {
        self.hold_from.is_some()
    }

    pub fn lines(&mut self, g: Gesture) -> Vec<String> {
        let (x, y) = to_px(g.x, g.y, self.capture);
        let mut out = Vec::new();

        match g.kind {
            GestureKind::Hold => {
                if self.hold_from.is_none() {
                    self.hold_from = Some((x, y));
                }
            }
            GestureKind::Release => {
                let (sx, sy) = self.hold_from.take().unwrap_or((x, y));
                if (sx - x).abs() + (sy - y).abs() < DRAG_MIN_PX {
                    out.push(format!("click {sx} {sy}"));
                } else {
                    out.push(format!("drag {sx} {sy} {x} {y}"));
                }
            }
            _ => {
                if self.held() {
                    self.hold_from = None;
                }
            }
        }

        match g.kind {
            GestureKind::Click => {
                out.push(format!("click {x} {y}"));
                self.cursor = Some((x, y));
            }
            GestureKind::Double => {
                out.push(format!("double {x} {y}"));
                self.cursor = Some((x, y));
            }
            GestureKind::Right => {
                out.push(format!("click {x} {y} right"));
                self.cursor = Some((x, y));
            }
            GestureKind::Scroll => {
                out.push(format!("scroll {x} {y} 0 {}", -g.ticks * SCROLL_PX));
                self.cursor = Some((x, y));
            }
            GestureKind::Move => {
                let should_send = match self.cursor {
                    None => true,
                    Some((lx, ly)) => (lx - x).abs() + (ly - y).abs() >= MOVE_MIN_PX,
                };
                if should_send {
                    out.push(format!("move {x} {y}"));
                    self.cursor = Some((x, y));
                }
            }
            GestureKind::Hold | GestureKind::Release => {
                self.cursor = Some((x, y));
            }
        }

        self.sent.extend(out.iter().cloned());
        out
    }
}

// ---------------------------------------------------------------------------
// Virtual cursor drawing & JPEG frame encoding
// ---------------------------------------------------------------------------

/// Bounding box of pixels brighter than [`LIT_THRESHOLD`], or `None` if all dark.
pub fn lit_bbox(img: &RgbImage) -> Option<Rect> {
    let (w, h) = img.dimensions();
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;

    for (x, y, px) in img.enumerate_pixels() {
        let luma = ((299u32 * u32::from(px[0])
            + 587u32 * u32::from(px[1])
            + 114u32 * u32::from(px[2])
            + 500)
            / 1000) as u8;
        if luma > LIT_THRESHOLD {
            found = true;
            if x < min_x {
                min_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if x > max_x {
                max_x = x;
            }
            if y > max_y {
                max_y = y;
            }
        }
    }

    if !found {
        return None;
    }
    Some(Rect {
        x: min_x as i32,
        y: min_y as i32,
        w: (max_x - min_x + 1) as i32,
        h: (max_y - min_y + 1) as i32,
    })
}

fn draw_line_clipped(img: &mut RgbImage, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: Rgb<u8>) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        if x0 >= 0 && x0 < w && y0 >= 0 && y0 < h {
            img.put_pixel(x0 as u32, y0 as u32, color);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

/// Draw the Dexter virtual pointer arrow (white fill with black outline) onto `img`
/// at `(cx, cy)` relative to `img`'s top-left corner.
pub fn draw_virtual_cursor(img: &mut RgbImage, cx: i32, cy: i32) {
    let pts: Vec<(i32, i32)> = CURSOR_POLYGON
        .iter()
        .map(|&(dx, dy)| (cx + dx, cy + dy))
        .collect();
    let w = img.width() as i32;
    let h = img.height() as i32;
    let min_y = pts.iter().map(|p| p.1).min().unwrap_or(0).max(0);
    let max_y = pts.iter().map(|p| p.1).max().unwrap_or(0).min(h - 1);

    let white = Rgb([255u8, 255, 255]);
    let black = Rgb([0u8, 0, 0]);

    let n = pts.len();
    for y in min_y..=max_y {
        let mut xs = Vec::new();
        for i in 0..n {
            let (x1, y1) = pts[i];
            let (x2, y2) = pts[(i + 1) % n];
            if (y1 <= y && y2 > y) || (y2 <= y && y1 > y) {
                let x = f64::from(x1)
                    + (f64::from(y - y1) / f64::from(y2 - y1)) * f64::from(x2 - x1);
                xs.push(x);
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in xs.chunks_exact(2) {
            let start = (pair[0].ceil() as i32).max(0);
            let end = (pair[1].floor() as i32).min(w - 1);
            for x in start..=end {
                img.put_pixel(x as u32, y as u32, white);
            }
        }
    }

    for i in 0..n {
        let (x1, y1) = pts[i];
        let (x2, y2) = pts[(i + 1) % n];
        draw_line_clipped(img, x1, y1, x2, y2, black);
    }
}

/// Crop `img` to `capture`, optionally draw the virtual cursor, and encode as JPEG.
pub fn encode_frame_jpeg(
    img: &RgbImage,
    capture: Rect,
    cursor: Option<(i32, i32)>,
    draw_cursor: bool,
) -> Result<Vec<u8>, PointerError> {
    if capture.x < 0
        || capture.y < 0
        || capture.w < 1
        || capture.h < 1
        || (capture.x as u32) + (capture.w as u32) > img.width()
        || (capture.y as u32) + (capture.h as u32) > img.height()
    {
        return Err(PointerError::Image(format!(
            "capture rect {capture:?} outside {}x{} frame",
            img.width(),
            img.height()
        )));
    }

    let mut crop = image::imageops::crop_imm(
        img,
        capture.x as u32,
        capture.y as u32,
        capture.w as u32,
        capture.h as u32,
    )
    .to_image();

    if draw_cursor && let Some((cx, cy)) = cursor {
        draw_virtual_cursor(&mut crop, cx - capture.x, cy - capture.y);
    }

    let mut out = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY);
    encoder
        .encode_image(&crop)
        .map_err(|e| PointerError::Image(e.to_string()))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Strict Dexter URL validation
// ---------------------------------------------------------------------------

/// Validate a dexter-server WebSocket URL. Errors never echo the URL itself.
pub fn check_url(url: &str) -> Result<String, PointerError> {
    let before_ws = url.split("/ws").next().unwrap_or(url);
    if before_ws.contains('@') {
        return Err(PointerError::InvalidConfig(
            "dexter url must not carry a user or password; set FREEFALL_DEXTER_KEY instead".into(),
        ));
    }
    let parsed = Url::parse(url)
        .map_err(|_| PointerError::InvalidConfig("dexter url is not a valid URL".into()))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(PointerError::InvalidConfig(
            "dexter url must not carry a user or password; set FREEFALL_DEXTER_KEY instead".into(),
        ));
    }
    if (parsed.scheme() != "ws" && parsed.scheme() != "wss") || parsed.host_str().is_none() {
        return Err(PointerError::InvalidConfig(format!(
            "dexter url must be ws:// or wss://host:port/ws (got scheme {:?})",
            parsed.scheme()
        )));
    }
    if parsed.path() != "/ws" || parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(PointerError::InvalidConfig(
            "dexter-server speaks on the /ws path only".into(),
        ));
    }
    Ok(url.to_string())
}

pub fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let trimmed = host.trim_start_matches('[').trim_end_matches(']');
    trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// True when `url` uses unencrypted `ws://` to a non-loopback host.
pub fn cleartext_remote(url: &str) -> bool {
    let Ok(parsed) = Url::parse(url) else {
        return false;
    };
    parsed.scheme() == "ws"
        && parsed
            .host_str()
            .is_some_and(|host| !is_loopback_host(host))
}

/// Validate a dexter URL and enforce TLS for remote hosts unless `allow_cleartext` is set.
pub fn validate_pointer_url(url: &str, allow_cleartext: bool) -> Result<String, PointerError> {
    let checked = check_url(url)?;
    if cleartext_remote(&checked) && !allow_cleartext {
        return Err(PointerError::InvalidConfig(
            "dexter URL would send app frames to another host unencrypted; use wss:// or a 127.0.0.1 tunnel, or allow cleartext on a trusted network".into(),
        ));
    }
    Ok(checked)
}

// ---------------------------------------------------------------------------
// Step pacer (port of _Steps)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct StepPacer {
    pub stride: i64,
    pub last_request: Option<i64>,
    pub awaiting: bool,
    pub request_after: i64,
    pub steps_end: i64,
    pub rows: VecDeque<(i64, [f64; ROW_WIDTH])>,
}

impl StepPacer {
    pub fn new(stride: u32) -> Self {
        Self {
            stride: i64::from(stride),
            last_request: None,
            awaiting: false,
            request_after: 0,
            steps_end: 0,
            rows: VecDeque::new(),
        }
    }

    pub fn due(&self, frame: i64) -> bool {
        match self.last_request {
            None => true,
            Some(last) => !self.awaiting && frame >= self.request_after && frame - last >= self.stride,
        }
    }

    pub fn requested(&mut self, frame: i64) {
        self.last_request = Some(frame);
        self.awaiting = true;
    }

    pub fn take(&mut self, actions: &Actions, frame: i64) {
        let start = frame.max(self.steps_end);
        let len = actions.rows.len() as i64;
        let end = start + len;
        self.steps_end = end;
        self.awaiting = false;
        let offset = actions.first_frame_id - actions.read_frame_id;
        self.request_after = if presses_twice(&actions.rows, 0.5) {
            end
        } else {
            start + (len - offset).max(1)
        };
        for (i, &row) in actions.rows.iter().enumerate() {
            self.rows.push_back((start + i as i64, row));
        }
    }
}

// ---------------------------------------------------------------------------
// DexterPointer WebSocket client
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RingFrame {
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    pub jpeg: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointStatus {
    Done,
    Pressed,
    Impossible,
    Timeout,
    Stopped,
    Error,
}

impl PointStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Pressed => "pressed",
            Self::Impossible => "impossible",
            Self::Timeout => "timeout",
            Self::Stopped => "stopped",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PointResult {
    pub status: PointStatus,
    pub detail: String,
    pub steps: usize,
    pub step_ms: Vec<f64>,
    pub inference_ms: Vec<f64>,
    pub lines: Vec<String>,
    pub setup_ms: f64,
    pub first_press_ms: Option<f64>,
    pub capture: Option<Rect>,
}

impl PointResult {
    pub fn error(detail: impl Into<String>) -> Self {
        Self {
            status: PointStatus::Error,
            detail: detail.into(),
            steps: 0,
            step_ms: Vec::new(),
            inference_ms: Vec::new(),
            lines: Vec::new(),
            setup_ms: 0.0,
            first_press_ms: None,
            capture: None,
        }
    }

    pub fn summary(&self) -> String {
        let mut s = format!("pointer {}", self.status.as_str());
        if !self.detail.is_empty() {
            s.push_str(&format!(" ({})", self.detail));
        }
        if !self.step_ms.is_empty() {
            let mut ordered = self.step_ms.clone();
            ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = ordered[ordered.len() / 2];
            let max = *ordered.last().unwrap_or(&0.0);
            s.push_str(&format!(
                ", {} steps, step median {med:.0} ms, max {max:.0} ms",
                self.steps
            ));
        }
        if !self.inference_ms.is_empty() {
            let mut ordered = self.inference_ms.clone();
            ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = ordered[ordered.len() / 2];
            s.push_str(&format!(", inference median {med:.0} ms"));
        }
        s.push_str(&format!(", setup {:.0} ms", self.setup_ms));
        if let Some(fp) = self.first_press_ms {
            s.push_str(&format!(", first press {fp:.0} ms"));
        }
        s
    }
}

pub type FrameGuard = Arc<dyn Fn(&[u8]) -> Result<(), String> + Send + Sync>;

const PRESS_VERBS: &[&str] = &["click", "double", "drag", "scroll"];

fn is_press_line(line: &str) -> bool {
    let verb = line.split_whitespace().next().unwrap_or("");
    PRESS_VERBS.contains(&verb)
}

/// Fast pointer lane client backed by a `dexter-server` WebSocket endpoint.
pub struct DexterPointer {
    pub url: String,
    pub key: Option<String>,
    pub max_seconds: f64,
    pub max_presses: usize,
    pub max_scrolls: usize,
    pub draw_cursor: bool,
    pub package_version: String,
    pub guard: Option<FrameGuard>,
}

impl DexterPointer {
    pub fn new(url: &str) -> Result<Self, PointerError> {
        Ok(Self {
            url: check_url(url)?,
            key: None,
            max_seconds: 20.0,
            max_presses: 2,
            max_scrolls: 10,
            draw_cursor: true,
            package_version: "freefall".into(),
            guard: None,
        })
    }

    fn decode_source(&self, frame: &RingFrame) -> Result<RgbImage, PointerError> {
        if let Some(guard) = &self.guard {
            guard(&frame.jpeg).map_err(PointerError::Image)?;
        }
        let reader = image::ImageReader::with_format(
            Cursor::new(&frame.jpeg),
            image::ImageFormat::Jpeg,
        );
        let img = reader
            .decode()
            .map_err(|e| PointerError::Image(e.to_string()))?;
        Ok(img.to_rgb8())
    }

    async fn open_ws(
        &self,
        timeout: Duration,
    ) -> Result<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        PointerError,
    > {
        let mut req = self
            .url
            .as_str()
            .into_client_request()
            .map_err(|e| PointerError::Connection(e.to_string()))?;
        if let Some(key) = &self.key {
            let val = format!("Bearer {key}")
                .parse()
                .map_err(|e: tokio_tungstenite::tungstenite::http::header::InvalidHeaderValue| {
                    PointerError::InvalidConfig(e.to_string())
                })?;
            req.headers_mut().insert("Authorization", val);
        }
        let (ws, _) = tokio::time::timeout(timeout, connect_async(req))
            .await
            .map_err(|_| PointerError::Connection("connect timed out".into()))?
            .map_err(|e| PointerError::Connection(e.to_string()))?;
        Ok(ws)
    }

    async fn expect_msg<S>(
        stream: &mut S,
        timeout: Duration,
        mut accept: impl FnMut(&ServerMessage) -> bool,
        expected_label: &str,
    ) -> Result<ServerMessage, PointerError>
    where
        S: futures_util::Stream<
                Item = Result<Message, tokio_tungstenite::tungstenite::Error>,
            > + Unpin,
    {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(PointerError::Connection(format!(
                    "no {expected_label} from dexter-server in {:.0} s",
                    timeout.as_secs_f64()
                )));
            }
            let next = tokio::time::timeout(left, stream.next())
                .await
                .map_err(|_| {
                    PointerError::Connection(format!(
                        "no {expected_label} from dexter-server in {:.0} s",
                        timeout.as_secs_f64()
                    ))
                })?
                .ok_or_else(|| PointerError::Connection("dexter-server closed connection".into()))?
                .map_err(|e| PointerError::Connection(e.to_string()))?;

            let data = match next {
                Message::Binary(b) => b,
                Message::Ping(_) | Message::Pong(_) => continue,
                Message::Close(_) => {
                    return Err(PointerError::Connection(
                        "dexter-server closed connection".into(),
                    ));
                }
                _ => {
                    return Err(PointerError::Wire(WireError::Malformed(
                        "expected a binary message".into(),
                    )));
                }
            };
            let msg = decode_server_message(&data)?;
            if accept(&msg) {
                return Ok(msg);
            }
            if !matches!(
                msg,
                ServerMessage::ObsAck { .. }
                    | ServerMessage::Keepalive
                    | ServerMessage::Actions(_)
            ) {
                return Err(PointerError::Connection(format!(
                    "unexpected {msg:?} from dexter-server"
                )));
            }
        }
    }

    /// Perform a config handshake with no frames and return a status summary.
    pub async fn probe(&self, timeout: Duration) -> Result<String, PointerError> {
        let t0 = Instant::now();
        let mut ws = self.open_ws(timeout).await?;
        let cfg_bytes = encode_config(&self.package_version)?;
        ws.send(Message::Binary(cfg_bytes.into()))
            .await
            .map_err(|e| PointerError::Connection(e.to_string()))?;
        let msg = Self::expect_msg(
            &mut ws,
            timeout,
            |m| matches!(m, ServerMessage::ServerConfig(_)),
            "server_config",
        )
        .await?;
        let _ = ws.close(None).await;
        let ServerMessage::ServerConfig(cfg) = msg else {
            unreachable!()
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(format!(
            "model {}, {} Hz, handshake {ms:.0} ms",
            cfg.model.as_deref().unwrap_or("unnamed"),
            cfg.control_hz
        ))
    }

    /// Run one pointer instruction against the configured `dexter-server`.
    pub async fn point<F, D, Fut, S>(
        &self,
        instruction: &str,
        newest_frame: F,
        mut dispatch: D,
        should_stop: S,
        stop_after_press: bool,
    ) -> PointResult
    where
        F: Fn() -> Option<RingFrame>,
        D: FnMut(String) -> Fut,
        Fut: Future<Output = bool>,
        S: Fn() -> bool,
    {
        if instruction.trim().is_empty() {
            return PointResult::error("empty instruction");
        }
        let t_start = Instant::now();
        let Some(frame) = newest_frame() else {
            return PointResult::error("no frame");
        };
        let mut img = match self.decode_source(&frame) {
            Ok(im) => im,
            Err(e) => return PointResult::error(format!("frame guard: {e}")),
        };
        let mut ws = match self
            .open_ws(Duration::from_secs_f64(OPEN_TIMEOUT_S))
            .await
        {
            Ok(s) => s,
            Err(e) => return PointResult::error(format!("cannot reach dexter-server: {e}")),
        };

        let res = self
            .run_session(
                &mut ws,
                instruction,
                &newest_frame,
                frame,
                &mut img,
                &mut dispatch,
                &should_stop,
                stop_after_press,
                t_start,
            )
            .await;
        let _ = ws.close(None).await;
        match res {
            Ok(r) => r,
            Err(e) => PointResult::error(e.to_string().chars().take(300).collect::<String>()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_session<F, D, Fut, S>(
        &self,
        ws: &mut tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        instruction: &str,
        newest_frame: &F,
        initial_frame: RingFrame,
        img: &mut RgbImage,
        dispatch: &mut D,
        should_stop: &S,
        stop_after_press: bool,
        t_start: Instant,
    ) -> Result<PointResult, PointerError>
    where
        F: Fn() -> Option<RingFrame>,
        D: FnMut(String) -> Fut,
        Fut: Future<Output = bool>,
        S: Fn() -> bool,
    {
        let open_to = Duration::from_secs_f64(OPEN_TIMEOUT_S);
        ws.send(Message::Binary(encode_config(&self.package_version)?.into()))
            .await
            .map_err(|e| PointerError::Connection(e.to_string()))?;
        let ServerMessage::ServerConfig(cfg) = Self::expect_msg(
            ws,
            open_to,
            |m| matches!(m, ServerMessage::ServerConfig(_)),
            "server_config",
        )
        .await?
        else {
            unreachable!()
        };
        if !cfg.image_on_every_capture || cfg.combine != "play_steps" {
            return Err(PointerError::InvalidConfig(
                "this dexter-server does not serve a step model".into(),
            ));
        }

        let display = Rect {
            x: 0,
            y: 0,
            w: initial_frame.width as i32,
            h: initial_frame.height as i32,
        };
        let wanted = lit_bbox(img).unwrap_or(display);
        ws.send(Message::Binary(encode_view(display, wanted)?.into()))
            .await
            .map_err(|e| PointerError::Connection(e.to_string()))?;
        let mut view_resp = Self::expect_msg(
            ws,
            open_to,
            |m| matches!(m, ServerMessage::ViewSet(_) | ServerMessage::ViewRefused(_)),
            "view_set/view_refused",
        )
        .await?;
        if matches!(view_resp, ServerMessage::ViewRefused(_)) && wanted != display {
            ws.send(Message::Binary(encode_view(display, display)?.into()))
                .await
                .map_err(|e| PointerError::Connection(e.to_string()))?;
            view_resp = Self::expect_msg(
                ws,
                open_to,
                |m| matches!(m, ServerMessage::ViewSet(_) | ServerMessage::ViewRefused(_)),
                "view_set/view_refused",
            )
            .await?;
        }
        let capture = match view_resp {
            ServerMessage::ViewSet(r) => r,
            ServerMessage::ViewRefused(reason) => {
                return Err(PointerError::Connection(format!(
                    "dexter-server refused the {}x{} frame: {reason}",
                    initial_frame.width, initial_frame.height
                )));
            }
            _ => unreachable!(),
        };
        if capture.x < 0
            || capture.y < 0
            || capture.x + capture.w > initial_frame.width as i32
            || capture.y + capture.h > initial_frame.height as i32
        {
            return Err(PointerError::Connection(format!(
                "dexter-server set a view {capture:?} outside the {}x{} frame",
                initial_frame.width, initial_frame.height
            )));
        }

        let mut lane = Lane::new(
            capture,
            Some((capture.x + capture.w / 2, capture.y + capture.h / 2)),
        );
        let warmup_jpeg = encode_frame_jpeg(img, capture, lane.cursor, self.draw_cursor)?;
        ws.send(Message::Binary(encode_warmup(&warmup_jpeg)?.into()))
            .await
            .map_err(|e| PointerError::Connection(e.to_string()))?;
        Self::expect_msg(
            ws,
            Duration::from_secs_f64(WARMUP_TIMEOUT_S),
            |m| matches!(m, ServerMessage::WarmupDone),
            "warmup_done",
        )
        .await?;

        let hex = Uuid::new_v4().simple().to_string();
        let sid = format!("ff_{}", &hex[..20]);
        ws.send(Message::Binary(encode_session("session_begin", &sid)?.into()))
            .await
            .map_err(|e| PointerError::Connection(e.to_string()))?;
        Self::expect_msg(
            ws,
            open_to,
            |m| matches!(m, ServerMessage::SessionReady(_)),
            "session_ready",
        )
        .await?;

        let mut result = PointResult {
            status: PointStatus::Timeout,
            detail: String::new(),
            steps: 0,
            step_ms: Vec::new(),
            inference_ms: Vec::new(),
            lines: Vec::new(),
            setup_ms: t_start.elapsed().as_secs_f64() * 1000.0,
            first_press_ms: None,
            capture: Some(capture),
        };

        ws.send(Message::Binary(
            encode_instruction(&sid, instruction, 0)?.into(),
        ))
        .await
        .map_err(|e| PointerError::Connection(e.to_string()))?;

        let hz = f64::from(cfg.control_hz);
        let mut pacer = StepPacer::new(cfg.request_stride);
        let mut requested_at: HashMap<i64, Instant> = HashMap::new();
        let (cx, cy) = lane.cursor.unwrap_or((capture.x, capture.y));
        let mut state: [f64; STATE_WIDTH] = [
            f64::from(cx - capture.x) / f64::from(capture.w),
            f64::from(cy - capture.y) / f64::from(capture.h),
            0.0,
            0.0,
            0.0,
        ];
        let t0 = Instant::now();
        let mut seq = initial_frame.seq;
        let mut cached_key: Option<(u64, (i32, i32))> = None;
        let mut cached_jpeg: Vec<u8> = Vec::new();
        let mut last_frame_id: i64 = -1;
        let mut used_presses = 0usize;
        let mut used_scrolls = 0usize;
        let (line_tx, mut line_rx) = mpsc::unbounded_channel::<String>();

        let mut tick_interval = tokio::time::interval(Duration::from_secs_f64(1.0 / hz));
        tick_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            if should_stop() {
                result.status = PointStatus::Stopped;
                result.detail = "interrupted".into();
                break;
            }
            if t0.elapsed().as_secs_f64() > self.max_seconds {
                result.status = PointStatus::Timeout;
                result.detail = format!("no done after {:.0} s", self.max_seconds);
                break;
            }

            let mut dispatch_stop = false;
            while let Ok(line) = line_rx.try_recv() {
                let ok = dispatch(line.clone()).await;
                if !ok {
                    result.status = PointStatus::Stopped;
                    result.detail = format!("command not run: {line}");
                    dispatch_stop = true;
                    break;
                }
                if result.first_press_ms.is_none() && is_press_line(&line) {
                    result.first_press_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    if stop_after_press {
                        result.status = PointStatus::Pressed;
                        dispatch_stop = true;
                        break;
                    }
                }
            }
            if dispatch_stop {
                break;
            }

            tokio::select! {
                biased;
                maybe_msg = ws.next() => {
                    let msg = match maybe_msg {
                        Some(Ok(Message::Binary(b))) => decode_server_message(&b)?,
                        Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                        Some(Ok(Message::Close(_))) | None => {
                            result.status = PointStatus::Error;
                            result.detail = "dexter-server closed connection".into();
                            break;
                        }
                        Some(Ok(_)) => {
                            return Err(PointerError::Wire(WireError::Malformed(
                                "expected a binary message".into(),
                            )));
                        }
                        Some(Err(e)) => {
                            return Err(PointerError::Connection(e.to_string()));
                        }
                    };
                    match msg {
                        ServerMessage::ObsAck { .. } | ServerMessage::Keepalive => {}
                        ServerMessage::Actions(actions) => {
                            if actions.session_id != sid {
                                return Err(PointerError::Connection("actions for another session".into()));
                            }
                            if let Some(sent_at) = requested_at.remove(&actions.read_frame_id) {
                                result.step_ms.push(sent_at.elapsed().as_secs_f64() * 1000.0);
                            }
                            result.inference_ms.push(actions.inference_ms);
                            result.steps += 1;
                            let fid_now = (t0.elapsed().as_secs_f64() * hz) as i64;
                            pacer.take(&actions, fid_now);
                            if matches!(actions.step_status, Some(StepStatus::Complete | StepStatus::Impossible)) {
                                result.status = if actions.step_status == Some(StepStatus::Complete) {
                                    PointStatus::Done
                                } else {
                                    PointStatus::Impossible
                                };
                                break;
                            }
                            let g = classify(
                                &actions.rows,
                                lane.held(),
                                cfg.button_threshold,
                                cfg.scroll_threshold,
                                cfg.scroll_gain,
                            );
                            let mut hit_limit = false;
                            for line in lane.lines(g) {
                                let verb = line.split_whitespace().next().unwrap_or("");
                                if verb == "scroll" {
                                    used_scrolls += 1;
                                } else if PRESS_VERBS.contains(&verb) {
                                    used_presses += 1;
                                }
                                if used_presses > self.max_presses || used_scrolls > self.max_scrolls {
                                    result.status = PointStatus::Stopped;
                                    result.detail = format!(
                                        "press limit ({} clicks, {} scrolls) reached",
                                        self.max_presses, self.max_scrolls
                                    );
                                    hit_limit = true;
                                    break;
                                }
                                let _ = line_tx.send(line);
                            }
                            if hit_limit {
                                break;
                            }
                        }
                        other => {
                            return Err(PointerError::Connection(format!(
                                "unexpected {other:?} during a session"
                            )));
                        }
                    }
                }
                _ = tick_interval.tick() => {
                    let fid = (t0.elapsed().as_secs_f64() * hz) as i64;
                    if fid <= last_frame_id {
                        continue;
                    }
                    last_frame_id = fid;

                    if let Some(newest) = newest_frame()
                        && newest.seq != seq
                    {
                        if (newest.width, newest.height) != (initial_frame.width, initial_frame.height) {
                            result.status = PointStatus::Error;
                            result.detail = "frame size changed".into();
                            break;
                        }
                        match self.decode_source(&newest) {
                            Ok(new_img) => {
                                *img = new_img;
                                seq = newest.seq;
                            }
                            Err(e) => {
                                result.status = PointStatus::Error;
                                result.detail = format!("frame guard refused a frame mid-run: {e}");
                                break;
                            }
                        }
                    }

                    while let Some(&(row_fid, _)) = pacer.rows.front() {
                        if row_fid > fid {
                            break;
                        }
                        let (_, row) = pacer.rows.pop_front().unwrap();
                        state = [
                            row[0],
                            row[1],
                            if row[2] > cfg.button_threshold { 1.0 } else { 0.0 },
                            if row[3] > cfg.button_threshold { 1.0 } else { 0.0 },
                            if row[4].abs() >= cfg.scroll_threshold { row[4] } else { 0.0 },
                        ];
                    }

                    let request = pacer.due(fid);
                    if request {
                        pacer.requested(fid);
                        requested_at.insert(fid, Instant::now());
                    }
                    let cursor_px = to_px(state[0], state[1], capture);
                    let key = (seq, cursor_px);
                    if cached_key != Some(key) {
                        cached_jpeg = encode_frame_jpeg(img, capture, Some(cursor_px), self.draw_cursor)?;
                        cached_key = Some(key);
                    }
                    let obs_bytes = encode_obs(&sid, &cached_jpeg, state, fid, fid as f64 / hz, request)?;
                    ws.send(Message::Binary(obs_bytes.into()))
                        .await
                        .map_err(|e| PointerError::Connection(e.to_string()))?;
                    state[4] = 0.0;
                }
            }
        }

        if matches!(result.status, PointStatus::Done | PointStatus::Impossible) {
            while let Ok(line) = line_rx.try_recv() {
                let ok = dispatch(line.clone()).await;
                if !ok {
                    result.status = PointStatus::Stopped;
                    result.detail = format!("command not run: {line}");
                    break;
                }
                if result.first_press_ms.is_none() && is_press_line(&line) {
                    result.first_press_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }

        result.lines = lane.sent;
        if let Ok(end_msg) = encode_session("session_end", &sid) {
            let _ = ws.send(Message::Binary(end_msg.into())).await;
            let _ = Self::expect_msg(
                ws,
                Duration::from_secs(2),
                |m| matches!(m, ServerMessage::SessionEnded(_)),
                "session_ended",
            )
            .await;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;

    fn pack_server_map(val: &serde_json::Value) -> Vec<u8> {
        rmp_serde::to_vec_named(val).unwrap()
    }

    #[test]
    fn wire_encode_and_strict_decode() {
        let cfg_bytes = encode_config("freefall-0.3.0").unwrap();
        let val: WireValue = rmp_serde::from_slice(&cfg_bytes).unwrap();
        assert!(matches!(val, WireValue::Map(_)));

        let srv_cfg = pack_server_map(&serde_json::json!({
            "type": "server_config",
            "protocol_version": 106,
            "control_hz": 30,
            "image_schedule": {
                "request_stride": 4,
                "images_per_request": 2,
                "image_stride": 2,
                "image_on_every_capture": true
            },
            "play": {
                "button_threshold": 0.5,
                "cursor_deadzone": 0.01,
                "scroll_threshold": 0.5,
                "scroll_gain": 1.0
            },
            "combine": { "name": "play_steps" },
            "model": "dexter-v1"
        }));
        match decode_server_message(&srv_cfg).unwrap() {
            ServerMessage::ServerConfig(c) => {
                assert_eq!(c.control_hz, 30);
                assert_eq!(c.combine, "play_steps");
                assert_eq!(c.model.as_deref(), Some("dexter-v1"));
            }
            other => panic!("unexpected {other:?}"),
        }

        let bad_proto = pack_server_map(&serde_json::json!({
            "type": "server_config",
            "protocol_version": 99
        }));
        assert!(decode_server_message(&bad_proto).is_err());

        let bad_actions = pack_server_map(&serde_json::json!({
            "type": "actions",
            "session_id": "ff_abc",
            "rows": [[0.5, 0.5, 0.0, 0.0, 0.0]],
            "first_frame_id": 5,
            "read_frame_id": 5,
            "inference_ms": 12.5,
            "step_status": "none"
        }));
        assert!(decode_server_message(&bad_actions).is_err());

        let bad_status = pack_server_map(&serde_json::json!({
            "type": "actions",
            "session_id": "ff_abc",
            "rows": [[0.5, 0.5, 0.0, 0.0, 0.0]],
            "first_frame_id": 6,
            "read_frame_id": 5,
            "inference_ms": 12.5,
            "step_status": "bogus"
        }));
        assert!(decode_server_message(&bad_status).is_err());
    }

    #[test]
    fn gestures_classify_and_lane_accumulation() {
        let mut lane = Lane::new(
            Rect {
                x: 0,
                y: 0,
                w: 300,
                h: 200,
            },
            None,
        );
        let mut sent = Vec::new();
        for i in 0..11 {
            sent.extend(lane.lines(Gesture {
                kind: GestureKind::Move,
                x: (i * 2) as f64 / 300.0,
                y: 0.5,
                ticks: 0,
            }));
        }
        assert_eq!(
            sent,
            vec![
                "move 0 100",
                "move 4 100",
                "move 8 100",
                "move 12 100",
                "move 16 100",
                "move 20 100"
            ]
        );
        assert_eq!(lane.cursor, Some((20, 100)));

        let mut lane2 = Lane::new(
            Rect {
                x: 0,
                y: 0,
                w: 100,
                h: 100,
            },
            None,
        );
        assert!(lane2
            .lines(Gesture {
                kind: GestureKind::Hold,
                x: 0.1,
                y: 0.1,
                ticks: 0
            })
            .is_empty());
        assert!(lane2.held());
        assert_eq!(
            lane2.lines(Gesture {
                kind: GestureKind::Release,
                x: 0.5,
                y: 0.5,
                ticks: 0
            }),
            vec!["drag 10 10 50 50"]
        );

        let dbl_rows = [
            [0.5, 0.5, 0.9, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.9, 0.0, 0.0],
        ];
        assert_eq!(
            classify(&dbl_rows, false, 0.5, 0.5, 1.0).kind,
            GestureKind::Double
        );
        assert!(presses_twice(&dbl_rows, 0.5));

        let scroll_rows = [[0.5, 0.5, 0.0, 0.0, 1.2], [0.5, 0.5, 0.0, 0.0, 1.0]];
        let g = classify(&scroll_rows, false, 0.5, 0.5, 1.0);
        assert_eq!(g.kind, GestureKind::Scroll);
        assert_eq!(g.ticks, 2);
        assert_eq!(lane2.lines(g), vec!["scroll 50 50 0 -80"]);
    }

    #[test]
    fn url_validation_and_cleartext_check() {
        assert!(check_url("ws://127.0.0.1:8770/ws").is_ok());
        assert!(check_url("wss://dexter.example.com/ws").is_ok());
        assert!(check_url("ws://user:secret@127.0.0.1:8770/ws").is_err());
        assert!(check_url("http://127.0.0.1:8770/ws").is_err());
        assert!(check_url("ws://127.0.0.1:8770/other").is_err());
        assert!(check_url("ws://127.0.0.1:8770/ws?token=1").is_err());

        assert!(!cleartext_remote("ws://127.0.0.1:8770/ws"));
        assert!(!cleartext_remote("ws://localhost:8770/ws"));
        assert!(cleartext_remote("ws://192.168.1.10:8770/ws"));
        assert!(!cleartext_remote("wss://192.168.1.10:8770/ws"));

        assert!(validate_pointer_url("ws://192.168.1.10:8770/ws", false).is_err());
        assert!(validate_pointer_url("ws://192.168.1.10:8770/ws", true).is_ok());
    }

    #[test]
    fn virtual_cursor_drawing_and_lit_bbox() {
        let mut img = RgbImage::from_pixel(100, 80, Rgb([0, 0, 0]));
        assert!(lit_bbox(&img).is_none());

        for y in 10..30 {
            for x in 20..60 {
                img.put_pixel(x, y, Rgb([100, 100, 100]));
            }
        }
        assert_eq!(
            lit_bbox(&img),
            Some(Rect {
                x: 20,
                y: 10,
                w: 40,
                h: 20
            })
        );

        let jpeg = encode_frame_jpeg(
            &img,
            Rect {
                x: 0,
                y: 0,
                w: 100,
                h: 80,
            },
            Some((30, 20)),
            true,
        )
        .unwrap();
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));
    }

    #[tokio::test]
    async fn dexter_pointer_websocket_probe_and_session() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                let mut ws = accept_async(stream).await.unwrap();
                let _ = ws.next().await;
                let resp = pack_server_map(&serde_json::json!({
                    "type": "server_config",
                    "protocol_version": 106,
                    "control_hz": 30,
                    "image_schedule": {
                        "request_stride": 2,
                        "images_per_request": 1,
                        "image_stride": 1,
                        "image_on_every_capture": true
                    },
                    "play": {
                        "button_threshold": 0.5,
                        "cursor_deadzone": 0.0,
                        "scroll_threshold": 0.5,
                        "scroll_gain": 1.0
                    },
                    "combine": { "name": "play_steps" },
                    "model": "mock-dexter"
                }));
                let _ = ws.send(Message::Binary(resp.into())).await;
            }

            if let Ok((stream, _)) = listener.accept().await {
                let mut ws = accept_async(stream).await.unwrap();
                let mut sid = String::new();
                let mut sent_click = false;
                while let Some(Ok(Message::Binary(data))) = ws.next().await {
                    let WireValue::Map(m) = rmp_serde::from_slice(&data).unwrap() else {
                        break;
                    };
                    let kind = get_str(&m, "type").unwrap();
                    match kind {
                        "config" => {
                            let resp = pack_server_map(&serde_json::json!({
                                "type": "server_config",
                                "protocol_version": 106,
                                "control_hz": 60,
                                "image_schedule": {
                                    "request_stride": 1,
                                    "images_per_request": 1,
                                    "image_stride": 1,
                                    "image_on_every_capture": true
                                },
                                "play": {
                                    "button_threshold": 0.5,
                                    "cursor_deadzone": 0.0,
                                    "scroll_threshold": 0.5,
                                    "scroll_gain": 1.0
                                },
                                "combine": { "name": "play_steps" },
                                "model": "mock-dexter"
                            }));
                            let _ = ws.send(Message::Binary(resp.into())).await;
                        }
                        "view" => {
                            let resp = pack_server_map(&serde_json::json!({
                                "type": "view_set",
                                "capture": { "x": 0, "y": 0, "w": 100, "h": 100 }
                            }));
                            let _ = ws.send(Message::Binary(resp.into())).await;
                        }
                        "warmup" => {
                            let resp = pack_server_map(&serde_json::json!({ "type": "warmup_done" }));
                            let _ = ws.send(Message::Binary(resp.into())).await;
                        }
                        "session_begin" => {
                            sid = get_str(&m, "session_id").unwrap().to_string();
                            let resp = pack_server_map(&serde_json::json!({
                                "type": "session_ready",
                                "session_id": sid
                            }));
                            let _ = ws.send(Message::Binary(resp.into())).await;
                        }
                        "obs" => {
                            let req = get_bool(&m, "request").unwrap_or(false);
                            let fid = get_int(&m, "frame_id", -1000, 100000).unwrap_or(0);
                            if req {
                                let (rows, status) = if !sent_click {
                                    sent_click = true;
                                    (vec![vec![0.5, 0.5, 0.9, 0.0, 0.0], vec![0.5, 0.5, 0.0, 0.0, 0.0]], "none")
                                } else {
                                    (vec![vec![0.5, 0.5, 0.0, 0.0, 0.0]], "complete")
                                };
                                let resp = pack_server_map(&serde_json::json!({
                                    "type": "actions",
                                    "session_id": sid,
                                    "rows": rows,
                                    "first_frame_id": fid + 1,
                                    "read_frame_id": fid,
                                    "inference_ms": 5.0,
                                    "step_status": status
                                }));
                                let _ = ws.send(Message::Binary(resp.into())).await;
                            }
                        }
                        "session_end" => {
                            let resp = pack_server_map(&serde_json::json!({
                                "type": "session_ended",
                                "session_id": sid
                            }));
                            let _ = ws.send(Message::Binary(resp.into())).await;
                            break;
                        }
                        _ => {}
                    }
                }
            }
        });

        let url = format!("ws://{addr}/ws");
        let pointer = DexterPointer::new(&url).unwrap();
        let probe_str = pointer.probe(Duration::from_secs(3)).await.unwrap();
        assert!(probe_str.contains("mock-dexter"), "probe={probe_str}");

        let img = RgbImage::from_pixel(100, 100, Rgb([120, 120, 120]));
        let jpeg = encode_frame_jpeg(
            &img,
            Rect {
                x: 0,
                y: 0,
                w: 100,
                h: 100,
            },
            None,
            false,
        )
        .unwrap();
        let frame = RingFrame {
            seq: 1,
            width: 100,
            height: 100,
            jpeg,
        };
        let dispatched = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let dispatched_clone = Arc::clone(&dispatched);

        let res = pointer
            .point(
                "Click the center",
                || Some(frame.clone()),
                |line| {
                    let d = Arc::clone(&dispatched_clone);
                    async move {
                        d.lock().unwrap().push(line);
                        true
                    }
                },
                || false,
                false,
            )
            .await;

        assert_eq!(res.status, PointStatus::Done, "res={res:?}");
        assert_eq!(res.lines, vec!["click 50 50"]);
        assert_eq!(*dispatched.lock().unwrap(), vec!["click 50 50"]);
        assert!(res.summary().contains("pointer done"));
    }
}
