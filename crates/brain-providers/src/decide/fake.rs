//! Scripted decider for offline tests: answers come from a map and calls are recorded.
//!
//! Ported from `freefall/decide/fake.py`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::decide::Decider;
use crate::types::{DecisionAnswer, DecisionInput, DecisionKind, DecisionQuestion, DeciderError};

#[derive(Debug, Clone)]
pub struct FakeDeciderCall {
    pub questions: Vec<String>,
    pub text: String,
    pub images_count: usize,
}

/// Scripted offline decider for deterministic unit tests.
pub struct FakeDecider {
    pub name: String,
    pub answers: HashMap<String, Value>,
    pub delay: Duration,
    calls: Arc<Mutex<Vec<FakeDeciderCall>>>,
}

impl Default for FakeDecider {
    fn default() -> Self {
        Self::new(HashMap::new())
    }
}

impl FakeDecider {
    pub fn new(answers: HashMap<String, Value>) -> Self {
        Self {
            name: "fake".to_string(),
            answers,
            delay: Duration::ZERO,
            calls: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    pub fn calls(&self) -> Vec<FakeDeciderCall> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn from_env() -> Result<Self, DeciderError> {
        let answers_raw = std::env::var("FREEFALL_FAKE_ANSWERS").unwrap_or_else(|_| "{}".into());
        let answers: HashMap<String, Value> = serde_json::from_str(&answers_raw)
            .map_err(|e| DeciderError::Config(format!("invalid FREEFALL_FAKE_ANSWERS JSON: {e}")))?;
        let delay_ms = std::env::var("FREEFALL_FAKE_DECIDE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        Ok(Self::new(answers).with_delay(Duration::from_secs_f64((delay_ms / 1000.0).max(0.0))))
    }
}

#[async_trait]
impl Decider for FakeDecider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn decide(
        &self,
        questions: &[DecisionQuestion],
        input: &DecisionInput,
    ) -> Result<Vec<DecisionAnswer>, DeciderError> {
        {
            let mut guard = self.calls.lock().unwrap_or_else(|e| e.into_inner());
            guard.push(FakeDeciderCall {
                questions: questions.iter().map(|q| q.name.clone()).collect(),
                text: input.text.clone(),
                images_count: input.images.len(),
            });
        }
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        let mut out = Vec::with_capacity(questions.len());
        for q in questions {
            let v = self.answers.get(&q.name);
            let mut ans = DecisionAnswer::new(&q.name, q.kind, &self.name);
            match q.kind {
                DecisionKind::Predicate => {
                    ans.probability = Some(v.and_then(Value::as_f64).unwrap_or(0.5));
                }
                DecisionKind::Choice => {
                    ans.choice = v
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or_else(|| q.options.as_ref().and_then(|o| o.first().cloned()));
                }
                DecisionKind::Score => {
                    ans.score = Some(v.and_then(Value::as_f64).unwrap_or(0.0));
                }
            }
            out.push(ans);
        }
        Ok(out)
    }
}
