//! Shared foundation modules for the Freefall Rust brain.

pub mod capture;
pub mod clock;
pub mod config;
pub mod instant;
pub mod privacy;
pub mod redact;
pub mod routines;
pub mod safety;
pub mod types;

pub use capture::{ChangeGate, FrameRing};
pub use clock::{ActionTiming, RunRecordError, SessionClock, Telemetry, read_run, timing_table};
pub use config::{Config, ConfigError, FreefallConfig, Store, is_loopback, load_config, resolve_platform, split_spec, ws_proxy};
pub use instant::{InstantError, Intent, IntentKind, is_browser, match_command, plan, pointer_in_frame};
pub use privacy::{AppNotes, AppNotesError, FrameGuard, PrivacyError};
pub use redact::{MARK, error_text, redact, redact_provider_text, remember_env, scrub_long_tokens};
pub use routines::{Recording, Routine, RoutineError, RoutineStore, Step};
pub use safety::{ActingError, ActingGuard, EgressError, KillSwitch, acquire_acting_lock, check_egress, check_terminal_danger};
pub use types::{ActionResult, DecisionKind, DisplayGeometry, Element, Frame, Message, Mode, PlanTurn, Rect, Role, ToolSpec};
