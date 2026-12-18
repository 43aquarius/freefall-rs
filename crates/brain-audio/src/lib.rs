//! Audio / Voice STT pipeline and Dexter Pointer Lane for Freefall.

pub mod dexter;
pub mod stt;
pub mod utterance;
pub mod vad;
pub mod wav;

pub use dexter::{
    Actions, DexterPointer, Gesture, GestureKind, Lane, PointResult, PointStatus, PointerError,
    Rect, RingFrame, ServerConfig, ServerMessage, StepPacer, StepStatus, WireError, check_url,
    classify, cleartext_remote, decode_server_message, draw_virtual_cursor, encode_frame_jpeg,
    lit_bbox, presses_twice, to_px, validate_pointer_url,
};
pub use stt::{
    CloudStt, CloudVendor, EarlyMode, EarlyStats, EarlyVoicePipeline, FakeStt, LocalModelCatalog,
    LocalModelDescriptor, ModelFile, OffStt, SttBackend, SttError, WhisperLocalStt, language_name,
    loopback_url, normalize_language, split_spec, voice_stays_local,
};
pub use utterance::{
    SILENCE_DBFS, SegmentState, UtteranceEvent, UtteranceSegmenter, clean_transcript, heard_speech,
    is_stop, normalize_for_stop,
};
pub use vad::{EnergyVad, VadEvent, VadEventKind, rms_dbfs};
pub use wav::{
    CHUNK_MS, DEFAULT_RATE, WavError, chunk_frames, chunk_frames_30ms, pcm_seconds, pcm_to_wav,
    read_wav, read_wav_bytes, resample, write_wav,
};
