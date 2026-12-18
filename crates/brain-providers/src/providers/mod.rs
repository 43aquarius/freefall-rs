//! Planner provider trait and factory registry.

pub mod anthropic;
pub mod chatgpt;
pub mod fake;
pub mod gemini;
pub mod openai;

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::Stream;

use crate::catalog::resolve_provider_vendor;
use crate::types::{
    CoordinateSpace, PlanChunk, PlanRequest, ProviderConfig, ProviderError, StreamTiming,
    split_spec,
};

pub type PlanStream = Pin<Box<dyn Stream<Item = Result<PlanChunk, ProviderError>> + Send>>;

/// Contract shared by every planner model adapter.
#[async_trait]
pub trait PlannerProvider: Send + Sync {
    fn name(&self) -> &str;
    fn supports_images(&self) -> bool {
        true
    }
    fn supports_audio_in(&self) -> bool {
        false
    }
    fn coordinate_space(&self) -> CoordinateSpace {
        CoordinateSpace::Pixels
    }
    fn last_timing(&self) -> StreamTiming {
        StreamTiming::new()
    }
    async fn stream(&self, req: PlanRequest) -> Result<PlanStream, ProviderError>;
}

/// Instantiate a `PlannerProvider` from a `"vendor:model"` spec string and config.
pub fn create_provider(
    spec: &str,
    config: &ProviderConfig,
) -> Result<Arc<dyn PlannerProvider>, ProviderError> {
    let (vendor, model) = split_spec(spec);
    let canonical = resolve_provider_vendor(&vendor).ok_or_else(|| {
        let mut known: Vec<&str> = crate::catalog::PROVIDER_VENDOR_ALIASES
            .iter()
            .map(|(a, _)| *a)
            .collect();
        known.sort();
        ProviderError::config(format!(
            "unknown provider vendor '{vendor}'; known: {}",
            known.join(", ")
        ))
    })?;

    if model.is_empty() && !matches!(vendor.as_str(), "fake" | "chatgpt" | "codex") {
        return Err(ProviderError::config(format!(
            "provider spec '{spec}' needs a model, e.g. {vendor}:<model>"
        )));
    }

    let provider: Arc<dyn PlannerProvider> = match canonical {
        "fake" => Arc::new(fake::FakeProvider::from_env(&model)?),
        "openai-responses" => Arc::new(openai::OpenAIResponsesProvider::from_config(&model, config)),
        "openai-compatible" => Arc::new(openai::OpenAICompatibleProvider::from_config(
            &model, &vendor, config,
        )),
        "openrouter" => Arc::new(openai::OpenRouterProvider::from_config(&model, config)),
        "deepseek" => Arc::new(openai::DeepSeekProvider::from_config(&model, config)),
        "vercel" => Arc::new(openai::VercelProvider::from_config(&model, config)),
        "anthropic" => Arc::new(anthropic::AnthropicProvider::from_config(&model, config)),
        "gemini" => Arc::new(gemini::GeminiProvider::from_config(&model, config)),
        "gemini-computer-use" => {
            Arc::new(gemini::GeminiComputerUseProvider::from_config(&model, config))
        }
        "chatgpt" => Arc::new(chatgpt::ChatGPTProvider::from_config(&model, config)),
        other => {
            return Err(ProviderError::config(format!(
                "provider '{other}' is not implemented in this build"
            )));
        }
    };
    Ok(provider)
}
