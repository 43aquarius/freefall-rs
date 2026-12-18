//! Fast decision models (`Decider` trait, `FallbackDecider`, and factory registry).

pub mod fake;
pub mod local;
pub mod remote;

use std::sync::Arc;

use async_trait::async_trait;

use crate::catalog::resolve_decider_vendor;
use crate::providers::create_provider;
use crate::types::{
    DecisionAnswer, DecisionInput, DecisionQuestion, DeciderError, ProviderConfig, split_spec,
};

/// Contract shared by every fast decision backend.
#[async_trait]
pub trait Decider: Send + Sync {
    fn name(&self) -> &str;

    async fn decide(
        &self,
        questions: &[DecisionQuestion],
        input: &DecisionInput,
    ) -> Result<Vec<DecisionAnswer>, DeciderError>;
}

/// Wraps a primary decider with an offline fallback (typically `LocalDecider`).
///
/// If the primary decider returns `DeciderError::Malformed` or `DeciderError::Validation`,
/// this fails closed (propagates the error without falling back). On network/unavailable
/// errors it falls back to `fallback`.
pub struct FallbackDecider {
    pub primary: Arc<dyn Decider>,
    pub fallback: Arc<dyn Decider>,
    name: String,
}

impl FallbackDecider {
    pub fn new(primary: Arc<dyn Decider>, fallback: Arc<dyn Decider>) -> Self {
        let name = format!("{}->{}", primary.name(), fallback.name());
        Self {
            primary,
            fallback,
            name,
        }
    }

    pub fn with_local_fallback(primary: Arc<dyn Decider>) -> Self {
        Self::new(primary, Arc::new(local::LocalDecider::new()))
    }
}

#[async_trait]
impl Decider for FallbackDecider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn decide(
        &self,
        questions: &[DecisionQuestion],
        input: &DecisionInput,
    ) -> Result<Vec<DecisionAnswer>, DeciderError> {
        match self.primary.decide(questions, input).await {
            Ok(answers) => Ok(answers),
            Err(err) if err.fails_closed() => Err(err),
            Err(_) => self.fallback.decide(questions, input).await,
        }
    }
}

/// Instantiate a `Decider` from a spec string (e.g., `"local"`, `"openai:gpt-6-luna"`,
/// `"gemini-decision:gemini-decision-2"`, `"structured:fake:scripted"`).
pub fn create_decider(
    spec: &str,
    config: &ProviderConfig,
) -> Result<Arc<dyn Decider>, DeciderError> {
    let (kind, rest) = split_spec(spec);
    let canonical = resolve_decider_vendor(&kind).ok_or_else(|| {
        let mut known: Vec<&str> = crate::catalog::DECIDER_VENDOR_ALIASES
            .iter()
            .map(|(a, _)| *a)
            .collect();
        known.sort();
        DeciderError::Config(format!(
            "unknown decider '{kind}'; known: {}",
            known.join(", ")
        ))
    })?;

    let decider: Arc<dyn Decider> = match canonical {
        "local" => Arc::new(local::LocalDecider::new()),
        "fake" => Arc::new(fake::FakeDecider::from_env()?),
        "openai-decisions" => {
            Arc::new(remote::OpenAIDecisionsDecider::from_config(&rest, config)?)
        }
        "gemini-decisions" => {
            Arc::new(remote::GeminiDecisionsDecider::from_config(&rest, config)?)
        }
        "structured" => {
            let provider = create_provider(&rest, config)?;
            Arc::new(remote::StructuredDecider::new(provider))
        }
        other => {
            return Err(DeciderError::Config(format!(
                "decider '{other}' is not implemented in this build"
            )));
        }
    };
    Ok(decider)
}
