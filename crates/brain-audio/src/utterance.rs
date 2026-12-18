//! Utterance segmentation state machine, non-speech tag cleanup, and
//! multilingual stop-word detection.

use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;

use crate::vad::{EnergyVad, VadEventKind, rms_dbfs};

/// Silence floor in dBFS across 30 ms windows for [`heard_speech`].
pub const SILENCE_DBFS: f64 = -55.0;
const WINDOW_S: f64 = 0.03;

/// Return `true` if any 30 ms window of `pcm` rises above [`SILENCE_DBFS`].
pub fn heard_speech(pcm: &[u8], rate: u32) -> bool {
    if pcm.is_empty() || rate == 0 {
        return false;
    }
    let step = (((f64::from(rate) * WINDOW_S) as usize) * 2).max(2);
    pcm.chunks(step).any(|chunk| rms_dbfs(chunk) > SILENCE_DBFS)
}

fn tag_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫]+").expect("valid tag regex"))
}

/// Remove non-speech STT tags (`[BLANK_AUDIO]`, `(coughing)`, `*laughs*`, `♪`)
/// and return empty string if no spoken letters or numbers remain.
pub fn clean_transcript(text: &str) -> String {
    let stripped = tag_regex().replace_all(text, " ");
    if !stripped.chars().any(|c| c.is_alphanumeric()) {
        return String::new();
    }
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}' // Combining Diacritical Marks
            | '\u{064B}'..='\u{065F}' // Arabic tashkeel / harakat
            | '\u{0670}' // Arabic superscript alef
            | '\u{06D6}'..='\u{06ED}' // Arabic small high marks
    )
}

fn strip_diacritic_base(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'ç' => 'c',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ñ' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'ý' | 'ÿ' => 'y',
        // Arabic alef / waw / yeh hamza & madda forms (matches NFD + drop Mn)
        'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
        'ؤ' => 'و',
        'ئ' => 'ي',
        _ => ch,
    }
}

fn is_unicode_punctuation(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || matches!(
            ch,
            '¡' | '¿'
                | '«'
                | '»'
                | '—'
                | '–'
                | '…'
                | '“'
                | '”'
                | '‘'
                | '‚'
                | '„'
                | '،'
                | '؛'
                | '؟'
                | '۔'
                | '。'
                | '、'
                | '！'
                | '？'
                | '，'
                | '．'
                | '：'
                | '；'
                | '（'
                | '）'
                | '「'
                | '」'
                | '『'
                | '』'
                | '・'
        )
}

/// Normalize text for stop-word comparison: lowercase, strip diacritics and
/// Arabic harakat/hamza marks, replace punctuation (except `'` and `-`) with
/// spaces, and collapse whitespace.
pub fn normalize_for_stop(text: &str) -> String {
    let lowered = text.replace('’', "'").to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    for ch in lowered.chars() {
        if is_combining_mark(ch) {
            continue;
        }
        let base = strip_diacritic_base(ch);
        if is_unicode_punctuation(base) && base != '\'' && base != '-' {
            out.push(' ');
        } else {
            out.push(base);
        }
    }
    let collapsed = out.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .trim_matches(|c| c == ' ' || c == '\'' || c == '-')
        .to_string()
}

fn stop_words() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| {
        const RAW: &[&str] = &[
            // English
            "stop",
            "stop it",
            "stop now",
            "stop that",
            "stop stop",
            "cancel",
            "cancel that",
            "cancel it",
            "abort",
            "halt",
            "never mind",
            "nevermind",
            "freeze",
            // French
            "arrête",
            "arrete",
            "arrêtez",
            "arretez",
            "arrête-toi",
            "arrête toi",
            "arrête ça",
            "stoppe",
            "annule",
            "annuler",
            // Spanish, Portuguese
            "para",
            "pare",
            "detente",
            "alto",
            "cancela",
            "basta",
            "parar",
            // German
            "stopp",
            "abbrechen",
            "aufhören",
            "hör auf",
            // Arabic
            "توقف",
            "وقف",
            "قف",
            "أوقف",
            "اوقف",
            "كفى",
            "إلغاء",
            "الغاء",
            "ألغ",
            "الغ",
            // Hindi, Chinese, Japanese, Korean, Russian
            "रुको",
            "बंद करो",
            "रुक जाओ",
            "停",
            "停止",
            "停下",
            "别动",
            "取消",
            "止めて",
            "やめて",
            "ストップ",
            "止まれ",
            "멈춰",
            "그만",
            "정지",
            "стоп",
            "остановись",
            "хватит",
            "отмена",
        ];
        RAW.iter().map(|w| normalize_for_stop(w)).collect()
    })
}

fn polite_lead_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:(?:hey|ok|okay|please|freefall|s'il te plait|por favor|bitte|من فضلك)\s+)+")
            .expect("valid lead regex")
    })
}

fn polite_trail_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:\s+(?:hey|ok|okay|please|freefall|s'il te plait|por favor|bitte|من فضلك))+$")
            .expect("valid trail regex")
    })
}

/// Return `true` when the whole utterance is a stop command (allowing polite
/// wrappers and 2–3x repetition like `"stop, stop"`), while keeping task
/// requests like `"stop the timer"` as `false`.
pub fn is_stop(text: &str) -> bool {
    let cleaned = clean_transcript(text);
    let norm = normalize_for_stop(&cleaned);
    let no_lead = polite_lead_regex().replace(&norm, "");
    let s = polite_trail_regex().replace(&no_lead, "").trim().to_string();
    if s.is_empty() {
        return false;
    }
    let words = stop_words();
    if words.contains(&s) {
        return true;
    }
    let parts: Vec<&str> = s.split_whitespace().collect();
    (parts.len() == 2 || parts.len() == 3)
        && parts.iter().all(|&p| p == parts[0])
        && words.contains(parts[0])
}

/// State of [`UtteranceSegmenter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentState {
    Idle,
    Speaking,
}

/// High-level utterance segmentation events emitted by [`UtteranceSegmenter`].
#[derive(Debug, Clone, PartialEq)]
pub enum UtteranceEvent {
    Started {
        t: f64,
    },
    Partial {
        pcm: Vec<u8>,
        t: f64,
    },
    Completed {
        pcm: Vec<u8>,
        t: f64,
        heard_speech: bool,
    },
}

/// Utterance segmentation state machine built on top of [`EnergyVad`].
#[derive(Debug, Clone)]
pub struct UtteranceSegmenter {
    vad: EnergyVad,
    state: SegmentState,
}

impl UtteranceSegmenter {
    pub fn new(rate: u32) -> Self {
        Self {
            vad: EnergyVad::new(rate),
            state: SegmentState::Idle,
        }
    }

    pub fn with_vad(vad: EnergyVad) -> Self {
        let state = if vad.is_active() {
            SegmentState::Speaking
        } else {
            SegmentState::Idle
        };
        Self { vad, state }
    }

    pub fn state(&self) -> SegmentState {
        self.state
    }

    pub fn vad(&self) -> &EnergyVad {
        &self.vad
    }

    pub fn vad_mut(&mut self) -> &mut EnergyVad {
        &mut self.vad
    }

    /// Feed a PCM16LE chunk into the segmenter.
    pub fn feed(&mut self, pcm: &[u8], emit_partial: bool) -> Vec<UtteranceEvent> {
        let rate = self.vad.rate;
        let mut out = Vec::new();
        for ev in self.vad.feed(pcm, emit_partial) {
            match ev.kind {
                VadEventKind::Start => {
                    self.state = SegmentState::Speaking;
                    out.push(UtteranceEvent::Started { t: ev.t });
                }
                VadEventKind::Speech => {
                    self.state = SegmentState::Speaking;
                    out.push(UtteranceEvent::Partial {
                        pcm: ev.pcm,
                        t: ev.t,
                    });
                }
                VadEventKind::End => {
                    self.state = SegmentState::Idle;
                    let speech = heard_speech(&ev.pcm, rate);
                    out.push(UtteranceEvent::Completed {
                        pcm: ev.pcm,
                        t: ev.t,
                        heard_speech: speech,
                    });
                }
            }
        }
        out
    }

    /// Flush any open utterance at stream end.
    pub fn flush(&mut self) -> Vec<UtteranceEvent> {
        let rate = self.vad.rate;
        let mut out = Vec::new();
        for ev in self.vad.flush() {
            if ev.kind == VadEventKind::End {
                self.state = SegmentState::Idle;
                let speech = heard_speech(&ev.pcm, rate);
                out.push(UtteranceEvent::Completed {
                    pcm: ev.pcm,
                    t: ev.t,
                    heard_speech: speech,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heard_speech_distinguishes_silence_and_tone() {
        let silent = vec![0u8; 16_000 * 2];
        assert!(!heard_speech(&silent, 16_000));

        let mut loud = vec![0u8; 16_000 * 2];
        for pair in loud[0..960].chunks_exact_mut(2) {
            pair.copy_from_slice(&4000i16.to_le_bytes());
        }
        assert!(heard_speech(&loud, 16_000));
    }

    #[test]
    fn clean_transcript_strips_noise_tags() {
        assert_eq!(clean_transcript("[BLANK_AUDIO]"), "");
        assert_eq!(clean_transcript(" (coughing) ♪ ♫ "), "");
        assert_eq!(
            clean_transcript("[music] open Safari (sighs) *laughs*"),
            "open Safari"
        );
        assert_eq!(clean_transcript("..."), "");
    }

    #[test]
    fn multilingual_stop_word_detection() {
        for stop in [
            "stop",
            "Stop!",
            "Hey Freefall, stop please.",
            "stop, stop",
            "arrête",
            "Arrête-toi s'il te plaît!",
            "arrête arrête",
            "para por favor",
            "aufhören bitte",
            "توقف من فضلك",
            "أوقف",
            "إلغاء",
            "रुको",
            "停止",
            "やめて",
            "멈춰",
            "стоп",
        ] {
            assert!(is_stop(stop), "expected stop for {stop:?}");
        }

        for non_stop in [
            "stop the timer",
            "please cancel my 3pm meeting",
            "open Safari",
            "[BLANK_AUDIO]",
            "",
        ] {
            assert!(!is_stop(non_stop), "expected non-stop for {non_stop:?}");
        }
    }

    #[test]
    fn segmenter_transitions_idle_speaking_idle() {
        let mut seg = UtteranceSegmenter::new(16_000);
        assert_eq!(seg.state(), SegmentState::Idle);

        let loud_chunk: Vec<u8> = (0..480)
            .flat_map(|_| 6000i16.to_le_bytes())
            .collect();
        let silent_chunk = vec![0u8; 480 * 2];

        let mut saw_start = false;
        for _ in 0..5 {
            for ev in seg.feed(&loud_chunk, false) {
                if matches!(ev, UtteranceEvent::Started { .. }) {
                    saw_start = true;
                }
            }
        }
        assert!(saw_start);
        assert_eq!(seg.state(), SegmentState::Speaking);

        let mut completed = None;
        for _ in 0..25 {
            for ev in seg.feed(&silent_chunk, false) {
                if let UtteranceEvent::Completed { heard_speech, .. } = ev {
                    completed = Some(heard_speech);
                }
            }
        }
        assert_eq!(completed, Some(true));
        assert_eq!(seg.state(), SegmentState::Idle);
    }
}
