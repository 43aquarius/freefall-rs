//! Energy VAD with adaptive noise floor, speech onset hysteresis, hangover,
//! and steady-noise escape.

use std::collections::VecDeque;

/// Compute RMS level in dBFS for little-endian 16-bit signed PCM audio.
///
/// Returns `-120.0` for empty or all-zero audio.
pub fn rms_dbfs(pcm: &[u8]) -> f64 {
    let n = pcm.len() / 2;
    if n == 0 {
        return -120.0;
    }
    let mut acc = 0.0f64;
    for pair in pcm[..n * 2].chunks_exact(2) {
        let x = f64::from(i16::from_le_bytes([pair[0], pair[1]]));
        acc += x * x;
    }
    let mean_sq = acc / (n as f64);
    if mean_sq <= 0.0 {
        return -120.0;
    }
    20.0 * (mean_sq.sqrt() / 32768.0).log10()
}

/// Kind of event emitted by [`EnergyVad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEventKind {
    Start,
    Speech,
    End,
}

/// Event emitted by [`EnergyVad::feed`] or [`EnergyVad::flush`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadEvent {
    pub kind: VadEventKind,
    /// Whole utterance so far (`Speech`) or final utterance (`End`), empty for `Start`.
    pub pcm: Vec<u8>,
    /// Seconds elapsed since stream start.
    pub t: f64,
}

/// Energy/RMS Voice Activity Detector with adaptive noise floor and noise escape.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    pub rate: u32,
    pub margin_db: f64,
    pub min_db: f64,
    pub start_ms: u32,
    pub hangover_ms: u32,
    pub noise_escape_ms: u32,
    pub noise_escape_db: f64,
    pub noise_steady_db: f64,
    pub max_utterance_s: f64,
    pub noise_db: f64,

    voiced_samples: u64,
    silent_samples: u64,
    steady_samples: u64,
    steady_lo: f64,
    steady_hi: f64,
    peak_db: f64,
    active: bool,
    buf: Vec<u8>,
    pre: VecDeque<Vec<u8>>,
    total_samples: u64,
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self::new(16_000)
    }
}

impl EnergyVad {
    /// Create a new [`EnergyVad`] with default thresholds for the given sample rate.
    pub fn new(rate: u32) -> Self {
        Self {
            rate: rate.max(1),
            margin_db: 12.0,
            min_db: -45.0,
            start_ms: 90,
            hangover_ms: 500,
            noise_escape_ms: 750,
            noise_escape_db: 10.0,
            noise_steady_db: 6.0,
            max_utterance_s: 20.0,
            noise_db: -60.0,
            voiced_samples: 0,
            silent_samples: 0,
            steady_samples: 0,
            steady_lo: 0.0,
            steady_hi: 0.0,
            peak_db: -120.0,
            active: false,
            buf: Vec::new(),
            pre: VecDeque::with_capacity(10),
            total_samples: 0,
        }
    }

    /// Current stream time in seconds.
    pub fn elapsed_s(&self) -> f64 {
        self.total_samples as f64 / f64::from(self.rate)
    }

    /// Whether an utterance is currently open.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// The open utterance so far (pre-roll included), or empty between utterances.
    pub fn utterance(&self) -> Vec<u8> {
        if self.active {
            self.buf.clone()
        } else {
            Vec::new()
        }
    }

    /// Process a PCM16LE chunk. Callers can pass `emit_speech = false` to skip
    /// cloning the growing utterance snapshot between partial transcriptions.
    pub fn feed(&mut self, pcm: &[u8], emit_speech: bool) -> Vec<VadEvent> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let samples = (pcm.len() / 2) as u64;
        self.total_samples += samples;
        let db = rms_dbfs(pcm);
        let voiced = db > self.min_db.max(self.noise_db + self.margin_db);

        if !voiced && !self.active {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }

        let mut out = Vec::new();
        if !self.active {
            if self.pre.len() == 10 {
                self.pre.pop_front();
            }
            self.pre.push_back(pcm.to_vec());
            if voiced {
                self.voiced_samples += samples;
                self.peak_db = self.peak_db.max(db);
            } else {
                self.voiced_samples = 0;
                self.peak_db = -120.0;
            }
            if self.voiced_samples * 1000 >= u64::from(self.start_ms) * u64::from(self.rate) {
                self.active = true;
                self.silent_samples = 0;
                self.steady_samples = 0;
                self.buf.clear();
                for chunk in &self.pre {
                    self.buf.extend_from_slice(chunk);
                }
                out.push(VadEvent {
                    kind: VadEventKind::Start,
                    pcm: Vec::new(),
                    t: self.elapsed_s(),
                });
            }
            return out;
        }

        self.buf.extend_from_slice(pcm);
        if voiced {
            self.peak_db = self.peak_db.max(db);
            self.silent_samples = 0;
        } else {
            self.silent_samples += samples;
        }
        self.update_steady(db, voiced, samples);

        if emit_speech {
            out.push(VadEvent {
                kind: VadEventKind::Speech,
                pcm: self.buf.clone(),
                t: self.elapsed_s(),
            });
        }

        let escaped = self.noise_escape_ms > 0
            && self.steady_samples * 1000
                >= u64::from(self.noise_escape_ms) * u64::from(self.rate);
        if escaped {
            self.noise_db = self.noise_db.max(self.steady_hi);
        }

        let hangover_hit =
            self.silent_samples * 1000 >= u64::from(self.hangover_ms) * u64::from(self.rate);
        let max_len_hit =
            (self.buf.len() as f64) / 2.0 / f64::from(self.rate) >= self.max_utterance_s;

        if hangover_hit || escaped || max_len_hit {
            let final_pcm = std::mem::take(&mut self.buf);
            out.push(VadEvent {
                kind: VadEventKind::End,
                pcm: final_pcm,
                t: self.elapsed_s(),
            });
            self.active = false;
            self.voiced_samples = 0;
            self.peak_db = -120.0;
            self.pre.clear();
        }
        out
    }

    fn update_steady(&mut self, db: f64, voiced: bool, samples: u64) {
        if !voiced {
            return;
        }
        if db > self.peak_db - self.noise_escape_db {
            self.steady_samples = 0;
            return;
        }
        let lo = self.steady_lo.min(db);
        let hi = self.steady_hi.max(db);
        if self.steady_samples > 0 && (hi - lo) <= self.noise_steady_db {
            self.steady_lo = lo;
            self.steady_hi = hi;
            self.steady_samples += samples;
        } else {
            self.steady_lo = db;
            self.steady_hi = db;
            self.steady_samples = samples;
        }
    }

    /// Close any open utterance at stream end.
    pub fn flush(&mut self) -> Vec<VadEvent> {
        if self.active && !self.buf.is_empty() {
            self.active = false;
            let pcm = std::mem::take(&mut self.buf);
            return vec![VadEvent {
                kind: VadEventKind::End,
                pcm,
                t: self.elapsed_s(),
            }];
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const RATE: u32 = 16_000;

    fn tone(seconds: f64, amp: f64, freq: f64) -> Vec<u8> {
        let n = (f64::from(RATE) * seconds) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s = (amp * (2.0 * PI * freq * (i as f64) / f64::from(RATE)).sin()) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn silence(seconds: f64) -> Vec<u8> {
        vec![0u8; (f64::from(RATE) * seconds) as usize * 2]
    }

    fn fan(seconds: f64, level: f64, mut seed: u64) -> Vec<u8> {
        // Deterministic LCG-based low-passed noise (~ -35 dBFS).
        let n = (f64::from(RATE) * seconds) as usize;
        let mut out = Vec::with_capacity(n * 2);
        let mut lp = 0.0f64;
        for _ in 0..n {
            // Simple Box-Muller-like sum of uniforms for zero-mean ~unit variance noise.
            let mut u = 0.0;
            for _ in 0..12 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                u += ((seed >> 33) as f64) / ((1u64 << 31) as f64);
            }
            let gauss = u - 6.0;
            lp = 0.9 * lp + 0.1 * gauss;
            let s = (lp * level * 4.4).clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn syllables(seconds: f64, amp: f64) -> Vec<u8> {
        let n = (f64::from(RATE) * seconds) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let env = 0.15 + 0.85 * (PI * 4.0 * (i as f64) / f64::from(RATE)).sin().abs();
            let s = (amp * env * (2.0 * PI * 220.0 * (i as f64) / f64::from(RATE)).sin()) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn boundaries(pcm: &[u8], vad: &mut EnergyVad, chunk_ms: u32) -> Vec<(VadEventKind, f64)> {
        let step = (vad.rate as usize * chunk_ms as usize) / 1000 * 2;
        let mut out = Vec::new();
        for chunk in pcm.chunks(step) {
            for ev in vad.feed(chunk, true) {
                if ev.kind != VadEventKind::Speech {
                    out.push((ev.kind, (ev.t * 1000.0).round() / 1000.0));
                }
            }
        }
        out
    }

    #[test]
    fn empty_frame_does_not_reset_onset_or_repeat_partial() {
        let mut vad = EnergyVad::new(1000);
        vad.start_ms = 20;
        let mut pcm = Vec::new();
        for _ in 0..10 {
            pcm.extend_from_slice(&[0x00, 0x20]);
        }

        assert!(vad.feed(&pcm, true).is_empty());
        assert!(vad.feed(&[], true).is_empty());
        let events = vad.feed(&pcm, true);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, VadEventKind::Start);
        assert!((events[0].t - 0.02).abs() < 1e-9);
        assert!(vad.feed(&[], true).is_empty());
        let flushed = vad.flush();
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].kind, VadEventKind::End);
        let mut expected = pcm.clone();
        expected.extend_from_slice(&pcm);
        assert_eq!(flushed[0].pcm, expected);
    }

    #[test]
    fn silence_ends_after_hangover() {
        let mut pcm = silence(0.3);
        pcm.extend_from_slice(&tone(1.0, 8000.0, 220.0));
        pcm.extend_from_slice(&silence(1.5));
        let mut vad = EnergyVad::new(RATE);
        let events = boundaries(&pcm, &mut vad, 40);
        assert_eq!(
            events.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        let end = events[1].1;
        assert!((1.3 + 0.48..=1.3 + 0.56).contains(&end), "events={events:?}");
    }

    #[test]
    fn fan_after_speech_triggers_noise_escape() {
        let mut pcm = silence(0.3);
        pcm.extend_from_slice(&tone(1.0, 8000.0, 220.0));
        pcm.extend_from_slice(&fan(4.0, 600.0, 3));

        let mut vad = EnergyVad::new(RATE);
        let events = boundaries(&pcm, &mut vad, 40);
        assert_eq!(
            events.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        let end = events[1].1;
        assert!((1.3 + 0.7..=1.3 + 0.95).contains(&end), "events={events:?}");

        // Second request over the fan starts and ends again.
        let mut pcm2 = pcm.clone();
        pcm2.extend_from_slice(&tone(1.0, 8000.0, 220.0));
        pcm2.extend_from_slice(&fan(2.0, 600.0, 4));
        let mut vad2 = EnergyVad::new(RATE);
        let events2 = boundaries(&pcm2, &mut vad2, 40);
        assert_eq!(
            events2.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![
                VadEventKind::Start,
                VadEventKind::End,
                VadEventKind::Start,
                VadEventKind::End
            ],
            "events2={events2:?}"
        );

        // Without escape, the fan holds the utterance open.
        let mut vad_no_escape = EnergyVad::new(RATE);
        vad_no_escape.noise_escape_ms = 0;
        let held = boundaries(&pcm, &mut vad_no_escape, 40);
        assert_eq!(
            held.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start]
        );
    }

    #[test]
    fn softer_speech_and_held_vowel_do_not_escape() {
        let mut pcm = silence(0.3);
        pcm.extend_from_slice(&tone(0.5, 8000.0, 220.0));
        pcm.extend_from_slice(&syllables(1.5, 1600.0));
        pcm.extend_from_slice(&silence(1.0));
        let mut vad = EnergyVad::new(RATE);
        let events = boundaries(&pcm, &mut vad, 40);
        assert_eq!(
            events.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        assert!(events[1].1 >= 0.3 + 0.5 + 1.5 + 0.48, "events={events:?}");

        let mut held = silence(0.3);
        held.extend_from_slice(&tone(2.0, 8000.0, 220.0));
        held.extend_from_slice(&silence(1.0));
        let mut vad2 = EnergyVad::new(RATE);
        let events2 = boundaries(&held, &mut vad2, 40);
        assert_eq!(
            events2.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        assert!(events2[1].1 >= 2.3 + 0.48, "events2={events2:?}");
    }
}
