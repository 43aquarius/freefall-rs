//! Freefall Brain Runtime: prompt builder, streaming line guard, turn-by-turn
//! `PlannerLoop`, multimodal `LiveAgent`, and loopback WebSocket Brain Server.

pub mod live;
pub mod loop_runner;
pub mod prompt;
pub mod server;
pub mod stream_guard;

pub use live::{
    AxQuerySource, FakeLiveBackend, Found, GeminiLiveBackend, LiveAgent, LiveBackend, LiveEvent,
    LiveEventKind, LiveMetrics, LiveSessionBridge, OpenAIRealtimeBackend, QwenOmniBackend,
    Resolver, ResolverStats, create_live_backend,
};
pub use loop_runner::{
    BrainConfig, ConfirmHandler, DryRunExecutor, Executor, GateAssessment, LoopObserver,
    NoopObserver, PlannerLoop, RunResult, RunSummary, SafetyGate, StaticConfirmHandler,
};
pub use prompt::{SystemPromptOptions, TurnContext, build_context, system_prompt};
pub use server::{
    BrainSession, Hub, OWNER_APP_ROLE, OWNER_BRAIN_ROLE, OWNER_TOKEN_ENV, RoutineCatalog,
    build_router, compute_owner_proof, decode_binary_media, encode_binary_media, run_once,
    run_once_with_provider, serve, serve_with_hub, validate_owner_nonce,
};
pub use stream_guard::{
    GuardedLineStream, RepeatGuard, RepeatOutcome, StrokeLimitGuard, validate_before_dispatch,
};
