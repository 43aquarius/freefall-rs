//! LLM planner providers, fast decision models, and model catalog for Freefall.

pub mod catalog;
pub mod decide;
pub mod http;
pub mod providers;
pub mod types;

pub use catalog::{
    AccountState, Catalog, CatalogError, CatalogModel, ModelBenchmark, ModelPicks, ProviderPicks,
    default_base_url, default_key_envs, default_model, default_spec, measured_safe_order,
    pick_first_model, picks, resolve_decider_vendor, resolve_provider_vendor, tested_ids,
    vision_model,
};
pub use decide::{Decider, FallbackDecider, create_decider};
pub use http::{SseParser, client_for, is_loopback, parse_retry_after, redact, safe_error_text};
pub use providers::{PlanStream, PlannerProvider, create_provider};
pub use types::{
    CoordinateSpace, DeciderError, DecisionAnswer, DecisionInput, DecisionKind, DecisionQuestion,
    Frame, Message, PlanChunk, PlanRequest, ProviderConfig, ProviderError, ProviderSpec,
    StreamTiming, ToolSpec, split_spec,
};
