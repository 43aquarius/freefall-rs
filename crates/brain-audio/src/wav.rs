//! PCM16 mono WAV reading/writing, linear resampling, validation, and frame chunking.

use std::io::Cursor;
use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use thiserror::Error;

/// Default frame chunk duration in milliseconds (30 ms).
pub const CHUNK_MS: u32 = 30;
/// Default speech sample rate (16 kHz).
pub const DEFAULT_RATE: u32 = 16_000;

#[derive(Debug, Error)]
pub enum WavError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("WAV codec error: {0}")]
    Hound(#[from] hound::Error),
    #[error("{0}")]
    UnsupportedFormat(String),
    #[error("{0}")]
    Truncated(String),
    #[error("{0}")]
    InvalidParameter(String),
}

/// Validate raw RIFF/WAVE `fmt ` and `data` chunks for strict 16-bit PCM format,
/// truncation, and complete frame alignment before decoding with `hound`.
fn validate_riff_pcm16(bytes: &[u8]) -> Result<(u16, u32, usize), WavError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavError::UnsupportedFormat(
            "only 16-bit PCM WAV is supported".into(),
        ));
    }

    let mut offset = 12usize;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let data_start = offset + 8;

        if chunk_id == b"fmt " {
            if chunk_size < 16 || data_start + 16 > bytes.len() {
                return Err(WavError::Truncated(
                    "truncated PCM WAV: incomplete fmt chunk".into(),
                ));
            }
            let audio_format = u16::from_le_bytes([bytes[data_start], bytes[data_start + 1]]);
            let ch = u16::from_le_bytes([bytes[data_start + 2], bytes[data_start + 3]]);
            let rate = u32::from_le_bytes([
                bytes[data_start + 4],
                bytes[data_start + 5],
                bytes[data_start + 6],
                bytes[data_start + 7],
            ]);
            let bits_per_sample =
                u16::from_le_bytes([bytes[data_start + 14], bytes[data_start + 15]]);
            if audio_format != 1 || bits_per_sample != 16 || ch == 0 {
                return Err(WavError::UnsupportedFormat(
                    "only 16-bit PCM WAV is supported".into(),
                ));
            }
            channels = Some(ch);
            sample_rate = Some(rate);
        } else if chunk_id == b"data" {
            let ch = channels.ok_or_else(|| {
                WavError::UnsupportedFormat("only 16-bit PCM WAV is supported".into())
            })?;
            let rate = sample_rate.unwrap_or(0);
            if data_start.saturating_add(chunk_size) > bytes.len() {
                return Err(WavError::Truncated(
                    "truncated PCM WAV: audio ends before the declared frame count".into(),
                ));
            }
            let frame_bytes = (ch as usize) * 2;
            if chunk_size % frame_bytes != 0 {
                return Err(WavError::Truncated(
                    "truncated PCM WAV: incomplete final frame".into(),
                ));
            }
            return Ok((ch, rate, chunk_size / frame_bytes));
        }

        let padded = chunk_size.saturating_add(chunk_size & 1);
        offset = match data_start.checked_add(padded) {
            Some(next) => next,
            None => break,
        };
    }

    Err(WavError::Truncated(
        "truncated PCM WAV: missing data chunk".into(),
    ))
}

/// Read a 16-bit PCM WAV from raw bytes and return `(mono PCM16LE bytes, sample_rate)`.
///
/// Rejects non-16-bit PCM WAVs, truncated audio data, and incomplete final frames,
/// while ignoring trailing metadata chunks after complete audio.
pub fn read_wav_bytes(bytes: &[u8]) -> Result<(Vec<u8>, u32), WavError> {
    let (channels, expected_rate, frames) = validate_riff_pcm16(bytes)?;
    let mut reader = WavReader::new(Cursor::new(bytes))?;
    let spec = reader.spec();
    if spec.sample_format != SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(WavError::UnsupportedFormat(
            "only 16-bit PCM WAV is supported".into(),
        ));
    }

    let expected_samples = frames * (channels as usize);
    let mut samples = Vec::with_capacity(expected_samples);
    for sample in reader.samples::<i16>().take(expected_samples) {
        samples.push(sample?);
    }
    if samples.len() != expected_samples {
        return Err(WavError::Truncated(
            "truncated PCM WAV: audio ends before the declared frame count".into(),
        ));
    }

    let rate = if spec.sample_rate > 0 {
        spec.sample_rate
    } else {
        expected_rate
    };

    if channels == 1 {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        return Ok((out, rate));
    }

    let ch = channels as usize;
    let mut mono = Vec::with_capacity(frames * 2);
    for frame in samples.chunks_exact(ch) {
        let sum: i64 = frame.iter().map(|&s| i64::from(s)).sum();
        let avg = sum.div_euclid(ch as i64) as i16;
        mono.extend_from_slice(&avg.to_le_bytes());
    }
    Ok((mono, rate))
}

/// Read a 16-bit PCM WAV file from disk and return `(mono PCM16LE bytes, sample_rate)`.
pub fn read_wav(path: impl AsRef<Path>) -> Result<(Vec<u8>, u32), WavError> {
    let bytes = std::fs::read(path)?;
    read_wav_bytes(&bytes)
}

/// Encode mono PCM16LE bytes into an in-memory WAV byte vector.
pub fn pcm_to_wav(pcm: &[u8], rate: u32) -> Result<Vec<u8>, WavError> {
    if rate == 0 {
        return Err(WavError::InvalidParameter(
            "WAV sample rate must be positive".into(),
        ));
    }
    if pcm.len() % 2 != 0 {
        return Err(WavError::InvalidParameter(
            "PCM16 audio must contain whole samples".into(),
        ));
    }

    let spec = WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut buf = Vec::with_capacity(44 + pcm.len());
    {
        let mut writer = WavWriter::new(Cursor::new(&mut buf), spec)?;
        for pair in pcm.chunks_exact(2) {
            let sample = i16::from_le_bytes([pair[0], pair[1]]);
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
    }
    Ok(buf)
}

/// Write mono PCM16LE bytes to a WAV file on disk.
pub fn write_wav(path: impl AsRef<Path>, pcm: &[u8], rate: u32) -> Result<(), WavError> {
    let wav = pcm_to_wav(pcm, rate)?;
    std::fs::write(path, wav)?;
    Ok(())
}

/// Duration of 16-bit mono PCM audio in seconds.
pub fn pcm_seconds(pcm: &[u8], rate: u32) -> f64 {
    if rate == 0 {
        return 0.0;
    }
    pcm.len() as f64 / (2.0 * f64::from(rate))
}

/// Linear resampling of mono PCM16LE audio.
///
/// Matches the integer-decimation, 24 kHz -> 16 kHz midpoint, and general linear
/// interpolation paths from `freefall.audio.sources.resample`.
pub fn resample(pcm: &[u8], src: u32, dst: u32) -> Result<Vec<u8>, WavError> {
    if src == 0 || dst == 0 {
        return Err(WavError::InvalidParameter(
            "sample rates must be positive".into(),
        ));
    }
    if pcm.len() % 2 != 0 {
        return Err(WavError::InvalidParameter(
            "PCM16 audio must contain whole samples".into(),
        ));
    }
    if src == dst {
        return Ok(pcm.to_vec());
    }

    let samples: Vec<i16> = pcm
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    let n = ((samples.len() as u64 * u64::from(dst)) / u64::from(src)) as usize;
    let mut out = Vec::with_capacity(n * 2);

    if src > dst && src % dst == 0 {
        let step = (src / dst) as usize;
        for i in 0..n {
            out.extend_from_slice(&samples[i * step].to_le_bytes());
        }
        return Ok(out);
    }

    if 2 * u64::from(src) == 3 * u64::from(dst) {
        let mut res = vec![0i16; n];
        let mut idx = 0usize;
        let mut src_i = 0usize;
        while idx < n && src_i < samples.len() {
            res[idx] = samples[src_i];
            idx += 2;
            src_i += 3;
        }
        let mut odd_i = 1usize;
        let mut s1 = 1usize;
        while odd_i < n && s1 + 1 < samples.len() {
            let a = i32::from(samples[s1]);
            let b = i32::from(samples[s1 + 1]);
            res[odd_i] = ((a + b) / 2) as i16;
            odd_i += 2;
            s1 += 3;
        }
        for s in res {
            out.extend_from_slice(&s.to_le_bytes());
        }
        return Ok(out);
    }

    for i in 0..n {
        let pos = (i as f64) * f64::from(src) / f64::from(dst);
        let j = pos as usize;
        let frac = pos - (j as f64);
        let a = samples.get(j).copied().unwrap_or(0) as f64;
        let b = samples.get(j + 1).copied().map(f64::from).unwrap_or(a);
        let interp = (a + (b - a) * frac) as i16;
        out.extend_from_slice(&interp.to_le_bytes());
    }
    Ok(out)
}

/// Split mono PCM16LE audio into fixed-duration frame chunks (default 30 ms).
pub fn chunk_frames(pcm: &[u8], rate: u32, chunk_ms: u32) -> Vec<&[u8]> {
    if pcm.is_empty() {
        return Vec::new();
    }
    let step = ((rate as usize * chunk_ms as usize) / 1000 * 2).max(2);
    pcm.chunks(step).collect()
}

/// Convenience helper: split mono PCM16LE audio into 30 ms frame chunks.
pub fn chunk_frames_30ms(pcm: &[u8], rate: u32) -> Vec<&[u8]> {
    chunk_frames(pcm, rate, CHUNK_MS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples_to_pcm(samples: &[i16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn pcm_to_samples(pcm: &[u8]) -> Vec<i16> {
        pcm.chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn build_raw_wav(channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let block_align = channels * (bits / 8);
        let byte_rate = rate * u32::from(block_align);
        let riff_size = 36 + data.len() as u32;
        let mut out = Vec::with_capacity(44 + data.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn roundtrip_mono_wav() {
        let samples = vec![0i16, 1000, -1000, 32767, -32768];
        let pcm = samples_to_pcm(&samples);
        let wav = pcm_to_wav(&pcm, 16_000).unwrap();
        let (decoded, rate) = read_wav_bytes(&wav).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(decoded, pcm);
    }

    #[test]
    fn write_wav_validation() {
        assert!(pcm_to_wav(&[0, 0], 0).is_err());
        assert!(pcm_to_wav(&[1, 2, 3], 16_000).is_err());
    }

    #[test]
    fn rejects_missing_pcm_bytes_for_mono_and_stereo() {
        for channels in [1u16, 2u16] {
            let pcm = samples_to_pcm(&vec![300i16; channels as usize * 2]);
            let mut wav = build_raw_wav(channels, 16_000, 16, &pcm);
            wav.truncate(wav.len() - 2);
            let err = read_wav_bytes(&wav).unwrap_err();
            assert!(
                err.to_string().contains("truncated PCM WAV"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn rejects_incomplete_final_frame() {
        for (channels, extra) in [(1u16, 1usize), (2, 1), (2, 2), (2, 3)] {
            let mut pcm = samples_to_pcm(&vec![300i16; channels as usize * 2]);
            pcm.extend(vec![0u8; extra]);
            let wav = build_raw_wav(channels, 16_000, 16, &pcm);
            let err = read_wav_bytes(&wav).unwrap_err();
            assert!(
                err.to_string().contains("incomplete final frame"),
                "unexpected error for ch={channels}, extra={extra}: {err}"
            );
        }
    }

    #[test]
    fn ignores_trailing_chunk_and_downmixes_stereo() {
        let stereo = samples_to_pcm(&[100, 300, 200, 400]);
        let mut wav = build_raw_wav(2, 16_000, 16, &stereo);
        wav.extend_from_slice(b"JUNK");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(b"abcd");
        let new_riff_size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&new_riff_size.to_le_bytes());

        let (mono, rate) = read_wav_bytes(&wav).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(pcm_to_samples(&mono), vec![200, 300]);
    }

    #[test]
    fn downsample_pcm16_prefixes_match_python() {
        let samples = [-32768i16, -4, -1, 32767, 3, 4, -9, -32768, 32767, 8, 5, -2];
        let cases: &[(u32, u32, &[i16])] = &[
            (48_000, 16_000, &[-32768, 32767, -9, 8]),
            (48_000, 24_000, &[-32768, -1, 3, -9, 32767, 5]),
            (24_000, 16_000, &[-32768, -2, 32767, 3, -9, 0, 8, 1]),
        ];
        for &(src, dst, expected) in cases {
            for size in 0..=samples.len() {
                let pcm = samples_to_pcm(&samples[..size]);
                let got = resample(&pcm, src, dst).unwrap();
                let exp_len = (size * dst as usize) / src as usize;
                assert_eq!(
                    pcm_to_samples(&got),
                    expected[..exp_len],
                    "mismatch for {src}->{dst} at size={size}"
                );
            }
        }
    }

    #[test]
    fn resample_rejects_incomplete_pcm16() {
        assert!(resample(&[1, 0, 2], 24_000, 16_000).is_err());
        assert!(resample(&[1, 0, 2], 48_000, 16_000).is_err());
    }

    #[test]
    fn chunk_frames_30ms_splits_16khz() {
        // 16000 Hz * 30ms = 480 samples = 960 bytes per frame.
        let pcm = vec![0u8; 960 * 3 + 100];
        let chunks = chunk_frames_30ms(&pcm, 16_000);
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0].len(), 960);
        assert_eq!(chunks[1].len(), 960);
        assert_eq!(chunks[2].len(), 960);
        assert_eq!(chunks[3].len(), 100);
    }
}
