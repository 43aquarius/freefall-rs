//! Image helpers (downscale, JPEG encode, change gating) and thread-safe async
//! frame ring buffer.
//!
//! Port of `freefall/capture/gate.py` and `freefall/capture/ring.py`.

use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, GrayImage};
use tokio::sync::Notify;

use crate::types::Frame;

// ------------------------------------------------------------------ gate.py

/// Thumbnail dimensions `(width, height)` used for change detection.
pub const THUMB: (u32, u32) = (96, 60);

/// Size with the long edge capped at `max_edge`, aspect preserved, never upscaled.
pub fn fit_size(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let long_edge = width.max(height);
    if long_edge <= max_edge || long_edge == 0 {
        return (width, height);
    }
    let s = max_edge as f64 / long_edge as f64;
    let w = (width as f64 * s).round().max(1.0) as u32;
    let h = (height as f64 * s).round().max(1.0) as u32;
    (w, h)
}

/// Downscale `img` so its long edge is at most `max_edge` (bilinear).
pub fn downscale(img: &DynamicImage, max_edge: u32) -> DynamicImage {
    let (w, h) = fit_size(img.width(), img.height(), max_edge);
    if (w, h) == (img.width(), img.height()) {
        return img.clone();
    }
    img.resize_exact(w, h, FilterType::Triangle)
}

/// Encode `img` as RGB JPEG with the given quality (`1..=100`).
pub fn encode_jpeg(img: &DynamicImage, quality: u8) -> Result<Vec<u8>, image::ImageError> {
    let rgb = img.to_rgb8();
    let mut buf = Cursor::new(Vec::new());
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
    enc.encode_image(&rgb)?;
    Ok(buf.into_inner())
}

/// Convert `img` to a `96x60` grayscale thumbnail (bilinear).
pub fn thumbnail(img: &DynamicImage) -> GrayImage {
    img.grayscale()
        .resize_exact(THUMB.0, THUMB.1, FilterType::Triangle)
        .to_luma8()
}

/// Mean absolute difference of two grayscale thumbnails in `0.0..=255.0`.
/// Returns `255.0` when `a` is `None`.
pub fn diff_score(a: Option<&GrayImage>, b: &GrayImage) -> f64 {
    let Some(a) = a else {
        return 255.0;
    };
    let a_raw = a.as_raw();
    let b_raw = b.as_raw();
    let len = a_raw.len().min(b_raw.len());
    if len == 0 {
        return 0.0;
    }
    let sum: u64 = a_raw[..len]
        .iter()
        .zip(&b_raw[..len])
        .map(|(&x, &y)| x.abs_diff(y) as u64)
        .sum();
    sum as f64 / len as f64
}

/// Keep a frame when it differs enough from the last kept frame, or when
/// `heartbeat_s` has passed so the model never works from a stale view.
#[derive(Debug, Clone)]
pub struct ChangeGate {
    pub threshold: f64,
    pub heartbeat_s: f64,
    pub last_thumb: Option<GrayImage>,
    pub last_kept_t: Option<f64>,
}

impl Default for ChangeGate {
    fn default() -> Self {
        Self::new(1.5, 2.0)
    }
}

impl ChangeGate {
    pub fn new(threshold: f64, heartbeat_s: f64) -> Self {
        Self {
            threshold,
            heartbeat_s,
            last_thumb: None,
            last_kept_t: None,
        }
    }

    /// Returns `(keep, changed, score)`.
    pub fn check(&mut self, img: &DynamicImage, t: f64) -> (bool, bool, f64) {
        let th = thumbnail(img);
        let score = diff_score(self.last_thumb.as_ref(), &th);
        let changed = score >= self.threshold;
        let heartbeat = match self.last_kept_t {
            None => true,
            Some(prev) => (t - prev) >= self.heartbeat_s,
        };
        let keep = changed || heartbeat;
        if keep {
            self.last_thumb = Some(th);
            self.last_kept_t = Some(t);
        }
        (keep, changed, score)
    }
}

// ------------------------------------------------------------------ ring.py

/// How long `wait_change_after` waits for a frame's metadata (`captured`) after
/// the JPEG arrives.
pub const META_GRACE_S: f64 = 0.05;

/// True when `frame` shows the screen after an action at session time `t`
/// (or client clock time `client_t` when `frame.meta["captured"]` is present).
pub fn shows_after(frame: &Frame, t: f64, client_t: Option<f64>) -> bool {
    if let Some(ct) = client_t
        && let Some(captured) = frame.meta.get("captured").and_then(|v| v.as_f64())
    {
        return captured > ct;
    }
    frame.t > t
}

#[derive(Debug)]
struct RingState {
    frames: VecDeque<Frame>,
    capacity: usize,
    seq: u32,
    last_changed_t: Option<f64>,
    changes: u64,
}

/// Thread-safe ring buffer of timestamped frames with async waiting.
#[derive(Debug, Clone)]
pub struct FrameRing {
    state: Arc<Mutex<RingState>>,
    notify: Arc<Notify>,
}

impl Default for FrameRing {
    fn default() -> Self {
        Self::new(8)
    }
}

impl FrameRing {
    pub fn new(size: usize) -> Self {
        let capacity = size.max(1);
        Self {
            state: Arc::new(Mutex::new(RingState {
                frames: VecDeque::with_capacity(capacity),
                capacity,
                seq: 0,
                last_changed_t: None,
                changes: 0,
            })),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Push a frame into the ring, assigning `seq` (or incrementing the internal
    /// sequence counter), and wake all async waiters.
    pub fn push(&self, mut frame: Frame, seq: Option<u32>) -> Frame {
        {
            let mut st = self.state.lock().unwrap();
            st.seq = seq.unwrap_or_else(|| st.seq.saturating_add(1));
            frame.seq = st.seq;
            if st.frames.len() >= st.capacity {
                st.frames.pop_front();
            }
            if frame.changed {
                st.last_changed_t = Some(frame.t);
                st.changes += 1;
            }
            st.frames.push_back(frame.clone());
        }
        self.notify.notify_waiters();
        frame
    }

    /// Mutate the newest frame matching `seq` in place (e.g. when `media.frame.meta`
    /// arrives after the JPEG) and wake waiters.
    pub fn update_meta(&self, seq: u32, f: impl FnOnce(&mut Frame)) -> bool {
        let updated = {
            let mut st = self.state.lock().unwrap();
            if let Some(frame) = st.frames.iter_mut().rev().find(|fr| fr.seq == seq) {
                f(frame);
                true
            } else {
                false
            }
        };
        if updated {
            self.notify.notify_waiters();
        }
        updated
    }

    /// Wake readers after a kept frame changed in place.
    pub fn notify(&self) {
        self.notify.notify_waiters();
    }

    /// Up to the `n` newest frames in chronological order.
    pub fn latest(&self, n: usize) -> Vec<Frame> {
        if n == 0 {
            return Vec::new();
        }
        let st = self.state.lock().unwrap();
        let start = st.frames.len().saturating_sub(n);
        st.frames.iter().skip(start).cloned().collect()
    }

    pub fn newest(&self) -> Option<Frame> {
        let st = self.state.lock().unwrap();
        st.frames.back().cloned()
    }

    pub fn seq(&self) -> u32 {
        self.state.lock().unwrap().seq
    }

    pub fn last_changed_t(&self) -> Option<f64> {
        self.state.lock().unwrap().last_changed_t
    }

    pub fn changes(&self) -> u64 {
        self.state.lock().unwrap().changes
    }

    /// First kept frame marked changed with capture time `> t`.
    pub fn changed_after(&self, t: f64) -> Option<Frame> {
        let st = self.state.lock().unwrap();
        st.frames.iter().find(|f| f.changed && f.t > t).cloned()
    }

    /// Wait up to `timeout` for any frame in the ring matching `predicate`.
    pub async fn wait_for<F>(&self, mut predicate: F, timeout: Duration) -> Option<Frame>
    where
        F: FnMut(&Frame) -> bool,
    {
        let deadline = Instant::now() + timeout;
        loop {
            let notified = self.notify.notified();
            {
                let st = self.state.lock().unwrap();
                if let Some(found) = st.frames.iter().find(|f| predicate(f)) {
                    return Some(found.clone());
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let remaining = deadline - now;
            if tokio::time::timeout(remaining, notified).await.is_err() {
                let st = self.state.lock().unwrap();
                return st.frames.iter().find(|f| predicate(f)).cloned();
            }
        }
    }

    /// Wait up to `timeout` for at least one frame to be present.
    pub async fn wait_first(&self, timeout: Duration) -> Option<Frame> {
        self.wait_for(|_| true, timeout).await
    }

    /// Wait up to `timeout` for the first changed frame showing the screen after
    /// an action at session time `t` (and optional client clock time `client_t`).
    pub async fn wait_change_after(&self, t: f64, timeout: Duration, client_t: Option<f64>) -> Option<Frame> {
        let deadline = Instant::now() + timeout;
        let grace = Duration::from_secs_f64(META_GRACE_S);
        let mut seen: HashMap<u32, Instant> = HashMap::new();

        loop {
            let notified = self.notify.notified();
            let mut earliest_grace: Option<Instant> = None;
            {
                let st = self.state.lock().unwrap();
                let now = Instant::now();
                for f in &st.frames {
                    if !(f.changed && shows_after(f, t, client_t)) {
                        continue;
                    }
                    let has_meta = client_t.is_none()
                        || f.meta.contains_key("captured")
                        || f.meta.get("meta_received").and_then(|v| v.as_bool()) == Some(true);
                    if has_meta {
                        return Some(f.clone());
                    }
                    let first_seen = *seen.entry(f.seq).or_insert(now);
                    let end = first_seen + grace;
                    if now >= end {
                        return Some(f.clone());
                    }
                    earliest_grace = Some(match earliest_grace {
                        Some(cur) => cur.min(end),
                        None => end,
                    });
                }
            }

            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let wait_until = match earliest_grace {
                Some(g) => g.min(deadline),
                None => deadline,
            };
            let _ = tokio::time::timeout(wait_until.saturating_duration_since(now), notified).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};
    use serde_json::Value;

    fn solid_img(w: u32, h: u32, v: u8) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, Rgb([v, v, v])))
    }

    #[test]
    fn fit_size_downscale_and_encode_jpeg() {
        assert_eq!(fit_size(2560, 1440, 1280), (1280, 720));
        assert_eq!(fit_size(800, 600, 1280), (800, 600));
        let img = solid_img(200, 100, 128);
        let ds = downscale(&img, 100);
        assert_eq!((ds.width(), ds.height()), (100, 50));
        let jpg = encode_jpeg(&ds, 70).unwrap();
        assert!(jpg.starts_with(&[0xFF, 0xD8]));
    }

    #[test]
    fn change_gate_detects_change_and_heartbeat() {
        let mut gate = ChangeGate::new(1.5, 2.0);
        let dark = solid_img(100, 100, 10);
        let bright = solid_img(100, 100, 200);

        let (keep, changed, score) = gate.check(&dark, 0.0);
        assert!(keep && changed && score == 255.0);

        let (keep, changed, score) = gate.check(&dark, 0.5);
        assert!(!keep && !changed && score < 0.01);

        let (keep, changed, _) = gate.check(&dark, 2.5);
        assert!(keep && !changed);

        let (keep, changed, score) = gate.check(&bright, 2.6);
        assert!(keep && changed && score > 100.0);
    }

    #[tokio::test]
    async fn frame_ring_async_wait_and_meta_grace() {
        let ring = FrameRing::new(4);
        let ring_tx = ring.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            let mut f = Frame::new(vec![1, 2, 3], 100, 100, 1.5);
            f.meta.insert("captured".into(), Value::from(10.5));
            ring_tx.push(f, None);
        });

        let got = ring
            .wait_change_after(1.0, Duration::from_millis(500), Some(10.0))
            .await
            .unwrap();
        assert_eq!(got.seq, 1);
        assert_eq!(ring.changes(), 1);
        assert_eq!(ring.last_changed_t(), Some(1.5));

        let f2 = Frame::new(vec![4, 5], 100, 100, 2.5);
        ring.push(f2, None);
        let got2 = ring
            .wait_change_after(2.0, Duration::from_millis(300), Some(11.0))
            .await
            .unwrap();
        assert_eq!(got2.seq, 2);
    }
}
