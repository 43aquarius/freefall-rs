use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};

use freefall_brain_providers::catalog::{
    AccountState, CHATGPT_SPEC, DEMO_SPEC, LOCAL_DEFAULT, accounts_summary, classify_claude_status,
    classify_codex_status, default_base_url, default_key_envs, default_model, default_spec,
    is_unsafe_model, measured_safe_order, parse_catalog, pick_first_model, picks,
    resolve_decider_vendor, resolve_provider_vendor, tested_ids, tested_ids_from_json,
    vision_model,
};
use freefall_brain_providers::decide::fake::FakeDecider;
use freefall_brain_providers::decide::local::{
    LocalDecider, backs_out, imperative, normalize, risk_level, risky, strip_marks,
};
use freefall_brain_providers::decide::remote::{
    GeminiDecisionsDecider, OpenAIDecisionsDecider, StructuredDecider, build_openai_decisions_body,
    gemini_option_ids, gemini_question_payload, parse_answers, parse_gemini_rows,
    parse_structured_rows, validate_questions,
};
use freefall_brain_providers::decide::{Decider, FallbackDecider, create_decider};
use freefall_brain_providers::http::{
    DEFAULT_READ_TIMEOUT, LOCAL_READ_TIMEOUT, SseParser, check_base_url, client_for, is_loopback,
    model_not_found_hint, origin, parse_retry_after, redact, redact_provider_text, safe_error_text,
    timeout_for,
};
use freefall_brain_providers::providers::anthropic;
use freefall_brain_providers::providers::chatgpt::{
    ChatGPTProvider, CodexTransport, TOOL_NAME, build_input, build_launch_argv, codex_error,
    disabled_mcp_servers, parse_available_features, parse_mcp_server_names, split_lines,
};
use freefall_brain_providers::providers::fake::{FakeProvider, demo_script, unreliable_chunks};
use freefall_brain_providers::providers::gemini::{
    action_to_lines, build_computer_use_payload, build_gemini_payload, default_thinking,
    denormalize_coord, denormalize_magnitude, normalize_gemini_key, output_budget,
};
use freefall_brain_providers::providers::openai::{
    DeepSeekProvider, OpenAICompatibleProvider, OpenRouterProvider, build_responses_payload,
    is_ollama, tool_call_line,
};
use freefall_brain_providers::providers::{PlannerProvider, create_provider};
use freefall_brain_providers::types::{
    CoordinateSpace, DeciderError, DecisionAnswer, DecisionInput, DecisionQuestion,
    Frame, Message, PlanRequest, ProviderConfig, ProviderError, ProviderSpec, StreamTiming,
    ToolSpec, split_spec,
};

// ---------------------------------------------------------------------------
// 1. types.rs tests
// ---------------------------------------------------------------------------

#[test]
fn test_provider_error_blip_and_hints() {
    let e429 = ProviderError::http("HTTP 429 from api.openai.com: rate limit", 429, Some(12.0));
    assert_eq!(e429.blip_delay(), Some(5.0)); // capped at BLIP_MAX_WAIT_S
    assert_eq!(
        e429.next_step(),
        Some("Wait a minute or pick another model.")
    );

    let e503 = ProviderError::http("HTTP 503 from api.openai.com: unavailable", 503, None);
    assert_eq!(e503.blip_delay(), Some(1.0));
    assert_eq!(
        e503.next_step(),
        Some("Try again in a minute or pick another model.")
    );

    let e401 = ProviderError::http("HTTP 401 from api.openai.com: invalid key", 401, None);
    assert_eq!(e401.blip_delay(), None);
    assert!(e401.next_step().unwrap().contains("Re-enter the key"));

    let net = ProviderError::network("connection reset");
    assert_eq!(net.blip_delay(), Some(1.0));
    assert!(net.next_step().unwrap().contains("Check your connection"));

    let ollama_xml = ProviderError::new("ollama error: XML syntax error on line 3: unexpected EOF");
    assert!(ollama_xml.unreadable_reply());

    let mandatory = ProviderError::http(
        "HTTP 400 from openrouter.ai: Reasoning is mandatory for this model",
        400,
        None,
    );
    assert!(mandatory.is_reasoning_mandatory());
    assert!(mandatory.is_http_400());
}

#[test]
fn test_coordinate_space_and_spec() {
    assert_eq!(
        CoordinateSpace::for_model("google/gemini-3.1-flash-lite"),
        CoordinateSpace::Norm1000
    );
    assert_eq!(
        CoordinateSpace::for_model("qwen3-vl:4b-instruct"),
        CoordinateSpace::Norm1000
    );
    assert_eq!(
        CoordinateSpace::for_model("holo-3.1"),
        CoordinateSpace::Norm1000
    );
    assert_eq!(
        CoordinateSpace::for_model("qwen2.5vl:7b"),
        CoordinateSpace::Pixels
    );
    assert_eq!(
        CoordinateSpace::for_model("anthropic/claude-haiku-5.5"),
        CoordinateSpace::Pixels
    );

    assert_eq!(
        split_spec("OpenRouter: google/gemini-2.5-flash "),
        ("openrouter".to_string(), "google/gemini-2.5-flash".to_string())
    );
    assert_eq!(split_spec("local"), ("local".to_string(), "".to_string()));

    let spec = ProviderSpec::parse("openai:gpt-6-luna").with_api_key("sk-test");
    assert_eq!(spec.canonical_name(), "openai:gpt-6-luna");
}

#[test]
fn test_frame_and_timing() {
    let f = Frame::new(vec![0xFF, 0xD8, 0xFF], 1280, 720);
    assert_eq!(f.b64(), "/9j/");
    assert_eq!(f.data_url(), "data:image/jpeg;base64,/9j/");

    let mut t = StreamTiming::new();
    t.mark_headers();
    t.mark_token();
    t.mark_done();
    assert!(t.ttft_ms().is_some());
    assert!(t.total_ms().is_some());
}

// ---------------------------------------------------------------------------
// 2. http.rs tests
// ---------------------------------------------------------------------------

#[test]
fn test_loopback_and_timeouts() {
    assert!(is_loopback("localhost"));
    assert!(is_loopback("LOCALHOST."));
    assert!(is_loopback("127.0.0.1"));
    assert!(is_loopback("127.0.1.5"));
    assert!(is_loopback("::1"));
    assert!(is_loopback("[::1]"));
    assert!(is_loopback("::ffff:127.0.0.1"));
    assert!(!is_loopback("api.openai.com"));
    assert!(!is_loopback("192.168.1.1"));
    assert!(!is_loopback(""));

    assert_eq!(
        timeout_for("http://localhost:11434/v1"),
        LOCAL_READ_TIMEOUT
    );
    assert_eq!(
        timeout_for("http://127.0.0.1:8000/v1"),
        LOCAL_READ_TIMEOUT
    );
    assert_eq!(
        timeout_for("https://api.openai.com/v1"),
        DEFAULT_READ_TIMEOUT
    );

    assert_eq!(
        origin("https://api.openai.com/v1/responses?foo=bar"),
        "https://api.openai.com"
    );
    assert_eq!(
        origin("http://localhost:11434/v1/chat/completions"),
        "http://localhost:11434"
    );
}

#[test]
fn test_check_base_url_and_pooling() {
    assert!(check_base_url("openai", "https://api.openai.com/v1").is_ok());
    assert!(check_base_url("ollama", "http://localhost:11434/v1").is_ok());
    assert!(check_base_url("openai", "http://example.com/v1").is_err());
    assert!(check_base_url("openai", "https://user:pass@api.openai.com/v1").is_err());
    assert!(check_base_url("openai", "ftp://api.openai.com/v1").is_err());

    assert!(client_for("http://localhost:11434/v1").is_ok());
    assert!(client_for("https://api.openai.com/v1").is_ok());
}

#[test]
fn test_parse_retry_after_and_not_found_hint() {
    assert_eq!(parse_retry_after(Some("2.5")), Some(2.5));
    assert_eq!(parse_retry_after(Some(" 0 ")), Some(0.0));
    assert_eq!(parse_retry_after(Some("-1")), None);
    assert_eq!(parse_retry_after(Some("Wed, 21 Oct 2026 07:28:00 GMT")), None);
    assert_eq!(parse_retry_after(None), None);

    let hint = model_not_found_hint("ollama:qwen2.5vl:7b");
    assert!(hint.contains("ollama:qwen2.5vl:7b"));
    assert!(hint.contains("provider = \"ollama:<model name>\""));
}

#[test]
fn test_redaction_and_safe_error_text() {
    let s1 = redact("Authorization: Bearer sk-1234567890abcdef", &[]);
    assert!(!s1.contains("sk-1234567890abcdef"));
    assert!(s1.contains("[redacted]"));

    let s2 = redact("https://alice:s3cr3t@proxy.local:8080/path?key=AIzaSyDummyKeyValue1234567890123456789", &[]);
    assert!(!s2.contains("s3cr3t"));
    assert!(!s2.contains("AIzaSy"));
    assert!(s2.contains("proxy.local:8080"));

    // Support IDs are preserved while high-entropy unknown tokens are scrubbed
    let s3 = redact_provider_text(
        "Failed for req_abc123456789XYZ012 with leaked token gsk_a1B2c3D4e5F6g7H8i9J0",
        &[],
    );
    assert!(s3.contains("req_abc123456789XYZ012"));
    assert!(!s3.contains("gsk_a1B2c3D4e5F6g7H8i9J0"));

    let body = br#"{"error":{"message":"Incorrect API key provided: sk-proj-9999999999999999","code":"invalid_api_key"}}"#;
    let safe = safe_error_text(body, 200);
    assert!(!safe.contains("sk-proj-9999999999999999"));
    assert!(safe.contains("(invalid_api_key)"));
}

#[test]
fn test_sse_parser_variants() {
    let mut parser = SseParser::new();
    // Complete events without blank separators + multiline JSON + [DONE]
    let chunk = b"data: {\"a\":1}\ndata: {\"b\":\ndata: 2}\n\ndata: [DONE]\ndata: {\"ignored\":true}\n";
    let events = parser.push_bytes(chunk);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0], json!({"a": 1}));
    assert_eq!(events[1], json!({"b": 2}));
    assert!(parser.is_done());
    assert!(parser.finish("api.example.com", "text/event-stream").is_ok());

    // Empty stream raises ProviderError
    let mut empty = SseParser::new();
    let err = empty.finish("api.example.com", "application/json; charset=utf-8").unwrap_err();
    assert!(err.message.contains("sent no stream events"));
    assert!(err.message.contains("application/json"));
}

// ---------------------------------------------------------------------------
// 3. providers tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_fake_provider_and_unreliable_chunks() {
    let fake = FakeProvider::with_script("demo", demo_script(None));
    let small_frame = Frame::new(vec![1, 2, 3], 400, 300);
    let mut stream = fake
        .stream(PlanRequest::new(vec![Message::user("hi")]).with_images(vec![small_frame]))
        .await
        .unwrap();
    let mut out = String::new();
    while let Some(chunk) = stream.next().await {
        out.push_str(&chunk.unwrap().text);
    }
    assert!(out.contains("move 200 150"));
    assert!(out.contains("click 200 150"));
    assert_eq!(fake.calls().len(), 1);
    assert_eq!(fake.calls()[0].images_count, 1);

    let c1 = unreliable_chunks("click 10 20\ndone \"ok\"\n", 5, 42, Some(2));
    let c2 = unreliable_chunks("click 10 20\ndone \"ok\"\n", 5, 42, Some(2));
    assert_eq!(c1, c2); // deterministic
    assert!(c1.iter().any(|c| c.attempt == 1));
}

#[test]
fn test_provider_factory_and_payload_builders() {
    let cfg = ProviderConfig::new();
    assert_eq!(create_provider("fake:demo", &cfg).unwrap().name(), "fake:demo");
    assert_eq!(
        create_provider("claude:claude-haiku-5-5", &cfg).unwrap().name(),
        "anthropic:claude-haiku-5-5"
    );
    assert_eq!(
        create_provider("google:gemini-3.1-flash-lite", &cfg).unwrap().name(),
        "gemini:gemini-3.1-flash-lite"
    );
    assert_eq!(
        create_provider("ollama:qwen3-vl:4b-instruct", &cfg).unwrap().coordinate_space(),
        CoordinateSpace::Norm1000
    );
    assert_eq!(
        create_provider("deepseek:deepseek-flash", &cfg).unwrap().coordinate_space(),
        CoordinateSpace::Norm1000
    );
    assert_eq!(
        create_provider("chatgpt:", &cfg).unwrap().name(),
        "chatgpt:default"
    );
    assert!(create_provider("openai:", &cfg).is_err());
    assert!(create_provider("bogus:model", &cfg).is_err());

    // OpenAI Responses payload
    let frame = Frame::new(vec![1, 2, 3], 100, 100);
    let resp_payload = build_responses_payload(
        "gpt-6-luna",
        &[Message::system("sys"), Message::user("click it")],
        std::slice::from_ref(&frame),
        &[],
        500,
    );
    assert_eq!(resp_payload["max_output_tokens"], 500);
    assert_eq!(resp_payload["input"][1]["content"][1]["type"], "input_image");

    // Anthropic payload places image before text
    let anth_payload = anthropic::build_payload(
        "claude-haiku-5-5",
        &[Message::system("sys"), Message::user("hello")],
        std::slice::from_ref(&frame),
        400,
    );
    assert_eq!(anth_payload["system"], "sys");
    assert_eq!(anth_payload["messages"][0]["content"][0]["type"], "image");
    assert_eq!(anth_payload["messages"][0]["content"][1]["type"], "text");

    // Ollama think_off & DeepSeek thinking disabled & OpenRouter reasoning off
    assert!(is_ollama("ollama", "http://localhost:11434/v1"));
    assert!(is_ollama("openai-compatible", "http://127.0.0.1:11434/v1"));
    assert!(!is_ollama("openai-compatible", "http://localhost:8000/v1"));

    let compat = OpenAICompatibleProvider::new(
        "qwen3-vl:4b",
        None,
        "http://localhost:11434/v1",
        "ollama",
        true,
        "",
    );
    let cp = compat.build_payload(&[Message::user("hi")], &[], 300);
    assert_eq!(cp["think"], false);
    assert_eq!(cp["reasoning_effort"], "none");

    let or = OpenRouterProvider::new("anthropic/claude-haiku-5.5", Some("k".into()), "https://openrouter.ai/api/v1");
    let orp = or.build_payload(&[Message::user("hi")], &[], 300);
    assert_eq!(orp["reasoning"]["enabled"], false);
    assert_eq!(or.headers().unwrap().get("x-title").map(String::as_str), Some("Freefall"));

    let ds = DeepSeekProvider::new("deepseek-flash", Some("k".into()), "https://api.deepseek.com");
    let dsp = ds.build_payload(&[Message::user("hi")], &[], 300);
    assert_eq!(dsp["thinking"]["type"], "disabled");

    // Vercel tool_call_line
    let tools = vec![ToolSpec {
        name: "click".to_string(),
        description: "Click point".to_string(),
        parameters: json!({
            "type": "object",
            "properties": { "x": { "type": "integer" }, "y": { "type": "integer" } }
        }),
    }];
    assert_eq!(tool_call_line("click", r#"{"y": 200, "x": 100}"#, &tools), "click 100 200");
    assert_eq!(
        tool_call_line("run", r#"{"command": "press cmd+t"}"#, &[]),
        "press cmd+t"
    );
    assert_eq!(
        tool_call_line("type", r#"{"text": "hi \"there\""}"#, &[]),
        "type \"hi \\\"there\\\"\""
    );
}

#[test]
fn test_gemini_thinking_and_computer_use_actions() {
    assert_eq!(
        default_thinking("gemini-2.5-flash").unwrap().get("thinkingBudget"),
        Some(&json!(0))
    );
    assert_eq!(
        default_thinking("gemini-3.1-flash-lite").unwrap().get("thinkingLevel"),
        Some(&json!("minimal"))
    );
    assert_eq!(
        default_thinking("gemini-3.8-flash").unwrap().get("thinkingLevel"),
        Some(&json!("low"))
    );
    assert_eq!(
        default_thinking("gemini-4-neon").unwrap().get("thinkingLevel"),
        Some(&json!("low"))
    );
    assert!(default_thinking("gemini-4-live").is_none());
    assert!(default_thinking("gemini-2.5-pro").is_none());

    assert_eq!(output_budget(600, default_thinking("gemini-2.5-flash").as_ref()), 600);
    assert_eq!(output_budget(600, default_thinking("gemini-4-neon").as_ref()), 2648);

    let gp = build_gemini_payload(
        &[Message::system("s"), Message::user("u")],
        &[],
        600,
        default_thinking("gemini-2.5-flash").as_ref(),
    );
    assert_eq!(gp["systemInstruction"]["parts"][0]["text"], "s");
    assert_eq!(gp["generationConfig"]["maxOutputTokens"], 600);

    let cup = build_computer_use_payload(
        &[],
        &[],
        &[],
        600,
        "ENVIRONMENT_DESKTOP",
        &[],
        Some(true),
        Some("low"),
    );
    assert_eq!(cup["tools"][0]["computerUse"]["environment"], "ENVIRONMENT_DESKTOP");
    assert_eq!(cup["tools"][0]["computerUse"]["enablePromptInjectionDetection"], true);

    assert_eq!(denormalize_coord(500.0, 1280).unwrap(), 640);
    assert_eq!(denormalize_coord(999.0, 1000).unwrap(), 999);
    assert_eq!(denormalize_magnitude(300.0, 800).unwrap(), 240);
    assert_eq!(normalize_gemini_key("Control_L").as_deref(), Some("control"));
    assert_eq!(normalize_gemini_key("Delete").as_deref(), Some("forwarddelete"));
    assert_eq!(normalize_gemini_key("BackSpace").as_deref(), Some("delete"));

    assert_eq!(
        action_to_lines("click_at", Some(&json!({"x": 500, "y": 250})), 1000, 800, true),
        vec!["click 500 200"]
    );
    assert_eq!(
        action_to_lines(
            "drag_and_drop",
            Some(&json!({"x": 100, "y": 100, "destination_x": 500, "destination_y": 500})),
            1000,
            1000,
            true
        ),
        vec!["drag 100 100 500 500"]
    );
    assert_eq!(
        action_to_lines(
            "type_text_at",
            Some(&json!({"x": 200, "y": 300, "text": "hello", "clear_before_typing": true, "press_enter": true})),
            1000,
            1000,
            true
        ),
        vec![
            "click 200 300",
            "press cmd+a",
            "press delete",
            "type \"hello\"",
            "press return"
        ]
    );
    assert_eq!(
        action_to_lines("hotkey", Some(&json!({"keys": "Super_L+t"})), 1000, 1000, true),
        vec!["press cmd+t"]
    );
    assert_eq!(
        action_to_lines("wait_5_seconds", None, 1000, 1000, true),
        vec!["wait 5000"]
    );
    let blocked = action_to_lines(
        "click",
        Some(&json!({"x": 100, "y": 100, "safety_decision": {"decision": "blocked", "explanation": "unsafe"}})),
        1000,
        1000,
        true,
    );
    assert!(blocked[0].starts_with("say \"Blocked action click"));
}

// ---------------------------------------------------------------------------
// 3b. ChatGPT / Codex CLI mock transport tests
// ---------------------------------------------------------------------------

struct MockCodexTransport {
    tx_to_client: tokio::sync::mpsc::UnboundedSender<Option<Value>>,
    rx_for_client: tokio::sync::Mutex<tokio::sync::mpsc::UnboundedReceiver<Option<Value>>>,
    sent: Arc<Mutex<Vec<Value>>>,
    forbid_tool: bool,
}

impl MockCodexTransport {
    fn new(forbid_tool: bool) -> Arc<Self> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        Arc::new(Self {
            tx_to_client: tx,
            rx_for_client: tokio::sync::Mutex::new(rx),
            sent: Arc::new(Mutex::new(Vec::new())),
            forbid_tool,
        })
    }
}

#[async_trait]
impl CodexTransport for MockCodexTransport {
    async fn send(&self, msg: &Value) -> Result<(), ProviderError> {
        self.sent.lock().unwrap().push(msg.clone());
        let Some(method) = msg.get("method").and_then(Value::as_str) else {
            return Ok(());
        };
        let id = msg.get("id").cloned();
        match method {
            "initialize" => {
                let _ = self.tx_to_client.send(Some(json!({"id": id, "result": {}})));
            }
            "account/read" => {
                let _ = self.tx_to_client.send(Some(json!({
                    "id": id,
                    "result": { "account": { "type": "chatgpt" } }
                })));
            }
            "mcpServerStatus/list" => {
                let _ = self.tx_to_client.send(Some(json!({
                    "id": id,
                    "result": { "data": [] }
                })));
            }
            "thread/start" => {
                let _ = self.tx_to_client.send(Some(json!({
                    "id": id,
                    "result": { "thread": { "id": "th_1" } }
                })));
            }
            "turn/start" => {
                let _ = self.tx_to_client.send(Some(json!({
                    "id": id,
                    "result": { "turn": { "id": "turn_1" } }
                })));
                if self.forbid_tool {
                    let _ = self.tx_to_client.send(Some(json!({
                        "method": "item/started",
                        "params": { "threadId": "th_1", "item": { "type": "commandExecution" } }
                    })));
                } else {
                    // Deliver tool call twice with same callId to verify dedup
                    let call = json!({
                        "id": 99,
                        "method": "item/tool/call",
                        "params": {
                            "threadId": "th_1",
                            "tool": TOOL_NAME,
                            "callId": "call_1",
                            "arguments": { "lines": ["click 10 20", "done \"ok\""] }
                        }
                    });
                    let _ = self.tx_to_client.send(Some(call.clone()));
                    let _ = self.tx_to_client.send(Some(call));
                    let _ = self.tx_to_client.send(Some(json!({
                        "method": "turn/completed",
                        "params": { "threadId": "th_1", "turn": { "status": "completed" } }
                    })));
                }
            }
            _ => {}
        }
        Ok(())
    }

    async fn recv(&self) -> Option<Value> {
        self.rx_for_client.lock().await.recv().await.flatten()
    }

    async fn close(&self) {
        let _ = self.tx_to_client.send(None);
    }
}

#[tokio::test]
async fn test_chatgpt_codex_helpers_and_mock_stream() {
    let feats = parse_available_features("shell_tool  enabled\napps  enabled\n");
    assert!(feats.contains("shell_tool"));
    let mcps = parse_mcp_server_names(r#"[{"name":"linear"}]"#).unwrap();
    let argv = build_launch_argv("/usr/local/bin/codex", &feats, Some(&mcps)).unwrap();
    assert!(argv.contains(&"--disable".to_string()));
    assert!(argv.contains(&"mcp_servers.linear.enabled=false".to_string()));
    assert!(disabled_mcp_servers(&argv).contains("linear"));

    // Missing shell_tool fails closed
    assert!(build_launch_argv("/usr/local/bin/codex", &HashSet::new(), Some(&[])).is_err());

    let err_txt = codex_error(
        "Codex error",
        Some(&json!({"message": "API error: {\"error\":{\"message\":\"Model not found\",\"code\":\"model_not_found\"}}"})),
        Some("gpt-99"),
    );
    assert!(err_txt.contains("Model not found"));
    assert!(err_txt.contains("gpt-99"));

    assert_eq!(
        split_lines(Some(&json!({"lines": ["click 1 2\npress return", "  ", "done \"ok\""]}))),
        vec!["click 1 2", "press return", "done \"ok\""]
    );
    let (instr, items) = build_input(&[Message::system("rules"), Message::user("go")], &[]);
    assert!(instr.contains(TOOL_NAME));
    assert_eq!(items.len(), 1);

    // End-to-end mock Codex stream with duplicate callId deduplication
    let mock = MockCodexTransport::new(false);
    let mock_clone = Arc::clone(&mock);
    let provider = ChatGPTProvider::new("default").with_transport(
        vec!["/usr/local/bin/codex".into(), "app-server".into()],
        Arc::new(move |_, _| Arc::clone(&mock_clone) as Arc<dyn CodexTransport>),
    );
    let mut stream = provider
        .stream(PlanRequest::new(vec![Message::user("open safari")]))
        .await
        .unwrap();
    let mut chunks = Vec::new();
    while let Some(c) = stream.next().await {
        chunks.push(c.unwrap());
    }
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].text, "click 10 20\n");
    assert_eq!(chunks[0].offset, Some(0));
    assert_eq!(chunks[1].text, "done \"ok\"\n");

    // Forbidden tool fails closed
    let bad_mock = MockCodexTransport::new(true);
    let bad_clone = Arc::clone(&bad_mock);
    let bad_provider = ChatGPTProvider::new("default").with_transport(
        vec!["/usr/local/bin/codex".into(), "app-server".into()],
        Arc::new(move |_, _| Arc::clone(&bad_clone) as Arc<dyn CodexTransport>),
    );
    let mut bad_stream = bad_provider
        .stream(PlanRequest::new(vec![Message::user("run shell")]))
        .await
        .unwrap();
    let err = bad_stream.next().await.unwrap().unwrap_err();
    assert!(err.message.contains("does not allow"));
}

// ---------------------------------------------------------------------------
// 4. decide tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_local_decider_multilingual_and_obfuscation() {
    assert!(risky("Click Send"));
    assert!(risky("send_button"));
    assert!(risky("Ｓｅｎｄ")); // fullwidth
    assert!(risky("Ѕеnd")); // Cyrillic lookalikes
    assert!(risky("se\u{200b}nd")); // zero-width space
    assert!(risky("SUBMİT")); // Turkish dotted I
    assert!(risky("enviar correo")); // es
    assert!(risky("supprimer le fichier")); // fr
    assert!(risky("Passwort eingeben")); // de
    assert!(risky("удалить файл")); // ru
    assert!(risky("إرسال الرسالة")); // ar
    assert!(risky("पासवर्ड दर्ज करें")); // hi
    assert!(risky("发送邮件")); // zh
    assert!(risky("送信する")); // ja
    assert!(risky("비밀번호 입력")); // ko
    assert!(!risky("암호화 설정")); // Korean negative lookahead: 암호화 (encryption) is safe
    assert!(!risky("pagó ayer")); // Spanish past tense safe
    assert!(risky("pago ahora")); // Spanish payment risky
    assert!(!risky("postcard"));
    assert!(!risky("open Safari"));

    assert!(backs_out("Cancel"));
    assert!(backs_out("取消"));
    assert!(backs_out("キャンセル"));
    assert!(!backs_out("Cancel subscription"));

    assert!(imperative("please open Safari"));
    assert!(imperative("打开浏览器"));
    assert!(!imperative("nice weather today"));

    assert_eq!(risk_level("delete file", 5), 4.0);
    assert_eq!(risk_level("save document", 5), 2.0);
    assert_eq!(risk_level("scroll down", 5), 0.0);

    assert_eq!(normalize("Paßwort"), "passwort");
    assert_eq!(strip_marks("submi\u{0307}t"), "submit");

    let local = LocalDecider::new();
    let qs = vec![
        DecisionQuestion::addressed_to_agent(),
        DecisionQuestion::needs_replan(),
        DecisionQuestion::target(vec!["Save Button".into(), "Search Bar".into()]),
        DecisionQuestion::risk(5),
    ];
    let ans = local
        .decide(&qs, &DecisionInput::text("please click the search bar"))
        .await
        .unwrap();
    assert_eq!(ans[0].probability, Some(0.85));
    assert_eq!(ans[1].probability, Some(0.1));
    assert_eq!(ans[2].choice.as_deref(), Some("Search Bar"));
    assert_eq!(ans[3].score, Some(0.0));
}

struct FailingDecider {
    malformed: bool,
}

#[async_trait]
impl Decider for FailingDecider {
    fn name(&self) -> &str {
        "failing"
    }

    async fn decide(
        &self,
        _questions: &[DecisionQuestion],
        _input: &DecisionInput,
    ) -> Result<Vec<DecisionAnswer>, DeciderError> {
        if self.malformed {
            Err(DeciderError::Malformed("bad json".into()))
        } else {
            Err(DeciderError::Unavailable("timeout".into()))
        }
    }
}

#[tokio::test]
async fn test_fallback_fake_and_remote_deciders() {
    let q = vec![DecisionQuestion::risk(5)];
    let inp = DecisionInput::text("send email");

    // Unavailable falls back to LocalDecider
    let fb_unavail = FallbackDecider::with_local_fallback(Arc::new(FailingDecider {
        malformed: false,
    }));
    let res = fb_unavail.decide(&q, &inp).await.unwrap();
    assert_eq!(res[0].backend, "local");
    assert_eq!(res[0].score, Some(4.0));

    // Malformed fails closed (does NOT fall back)
    let fb_malformed = FallbackDecider::with_local_fallback(Arc::new(FailingDecider {
        malformed: true,
    }));
    assert!(matches!(
        fb_malformed.decide(&q, &inp).await,
        Err(DeciderError::Malformed(_))
    ));

    // FakeDecider
    let mut map = HashMap::new();
    map.insert("risk".to_string(), json!(3.5));
    let fake = FakeDecider::new(map);
    let fres = fake.decide(&q, &inp).await.unwrap();
    assert_eq!(fres[0].score, Some(3.5));
    assert_eq!(fake.calls().len(), 1);

    // StructuredDecider over FakeProvider (with markdown code fences)
    let json_reply = "```json\n{\"answers\":[{\"name\":\"risk\",\"type\":\"score\",\"score\":4}]}\n```";
    let fp = Arc::new(FakeProvider::with_script("json", json_reply));
    let structured = StructuredDecider::new(fp);
    let sres = structured.decide(&q, &inp).await.unwrap();
    assert_eq!(sres[0].score, Some(4.0));
    assert_eq!(sres[0].backend, "structured:fake:json");

    // Remote parsing & validation helpers
    let bad_dup = vec![DecisionQuestion::risk(5), DecisionQuestion::risk(5)];
    assert!(validate_questions(&bad_dup).is_err());

    let oai_body = build_openai_decisions_body(&q, &inp);
    assert_eq!(oai_body["model"], "gpt-6-luna");
    assert_eq!(oai_body["questions"][0]["levels"].as_array().unwrap().len(), 5);

    let g_opts = gemini_option_ids(&["option 2".into(), " leading ".into(), "OK".into()]);
    assert_eq!(g_opts[0].0, "option 2");
    assert_eq!(g_opts[1].0, "option 2*");
    assert_eq!(g_opts[2].0, "OK");

    let gq = vec![
        DecisionQuestion::addressed_to_agent(),
        DecisionQuestion::target(vec!["A".into(), "B".into()]),
        DecisionQuestion::risk(5),
    ];
    let gp = gemini_question_payload(&gq[0]);
    assert_eq!(gp["type"], "noul");

    let g_reply = json!({
        "answers": {
            "addressed_to_agent": { "type": "noul", "noul": 0.9, "confidence": 0.95 },
            "target": { "type": "choice", "choice": "B", "probabilities": { "A": 0.2, "B": 0.8 } },
            "risk": { "type": "score", "score": 3.0 }
        }
    });
    let g_rows = parse_gemini_rows(&gq, &g_reply).unwrap();
    let g_ans = parse_answers(&gq, &g_rows, "gemini-decision:gemini-decision-2", std::time::Instant::now()).unwrap();
    assert_eq!(g_ans[0].probability, Some(0.9));
    assert_eq!(g_ans[0].confidence, Some(0.95));
    assert_eq!(g_ans[1].choice.as_deref(), Some("B"));
    assert_eq!(g_ans[2].score, Some(3.0));

    // Blocked prompt feedback fails closed
    let blocked = json!({ "promptFeedback": { "blockReason": "SAFETY" } });
    assert!(matches!(
        parse_gemini_rows(&gq, &blocked),
        Err(DeciderError::Malformed(_))
    ));

    // Factory & config checks
    let cfg = ProviderConfig::new();
    assert_eq!(create_decider("heuristic", &cfg).unwrap().name(), "local");
    assert_eq!(
        create_decider("structured:fake:demo", &cfg).unwrap().name(),
        "structured:fake:demo"
    );
    assert!(OpenAIDecisionsDecider::from_config("gpt-4o", &cfg).is_err());
    assert!(GeminiDecisionsDecider::from_config("gemini-decision-99", &cfg).is_err());
    assert!(parse_structured_rows("not json").is_err());
}

// ---------------------------------------------------------------------------
// 5. catalog.rs tests
// ---------------------------------------------------------------------------

#[test]
fn test_catalog_picks_aliases_and_first_model() {
    // Embedded tested_models.json & model_picks.json
    assert!(tested_ids("openrouter").is_empty());
    let custom_tested = tested_ids_from_json(
        "openrouter",
        r#"{"models":{"openrouter":["anthropic/claude-haiku-5.5"]}}"#,
    );
    assert!(custom_tested.contains("anthropic/claude-haiku-5.5"));

    let p = picks();
    assert_eq!(p.benchmark, "partial");
    assert!(is_unsafe_model("gemini-3.1-flash-lite", p));
    assert!(is_unsafe_model("google/gemini-3.1-flash-lite", p));
    assert!(!is_unsafe_model("gpt-6-luna", p));
    assert_eq!(default_model("openai", p).as_deref(), Some("gpt-6-luna"));
    assert_eq!(default_spec(p), "openrouter:anthropic/claude-haiku-5.5");

    // Cheapest safe measured provider first: openai ($0.00119) < openrouter ($0.00131)
    assert_eq!(measured_safe_order(p), vec!["openai", "openrouter"]);

    // Tier 1: measured safe key
    assert_eq!(
        pick_first_model(|v| v == "openai" || v == "openrouter", || true, Vec::new, p),
        "openai:gpt-6-luna"
    );
    // Tier 2: ChatGPT signed in
    assert_eq!(
        pick_first_model(|_| false, || true, Vec::new, p),
        CHATGPT_SPEC
    );
    // Tier 3: unmeasured safe key (anthropic ok, gemini skipped because unsafe)
    assert_eq!(
        pick_first_model(|v| v == "gemini", || false, Vec::new, p),
        DEMO_SPEC
    );
    assert_eq!(
        pick_first_model(|v| v == "anthropic", || false, Vec::new, p),
        "anthropic:claude-haiku-5-5"
    );
    // Tier 4: Ollama vision model
    assert_eq!(
        vision_model(&["llama3:8b".into(), "qwen3-vl:4b-instruct".into()]).as_deref(),
        Some(LOCAL_DEFAULT)
    );
    assert_eq!(
        pick_first_model(
            |_| false,
            || false,
            || vec!["llama3:8b".into(), "moondream:latest".into()],
            p
        ),
        "ollama:moondream:latest"
    );
    // Tier 5: Demo fallback
    assert_eq!(
        pick_first_model(|_| false, || false, Vec::new, p),
        DEMO_SPEC
    );

    // Vendor alias & env lookups
    assert_eq!(resolve_provider_vendor("claude"), Some("anthropic"));
    assert_eq!(resolve_provider_vendor("google"), Some("gemini"));
    assert_eq!(resolve_provider_vendor("codex"), Some("chatgpt"));
    assert_eq!(resolve_decider_vendor("decisions"), Some("openai-decisions"));
    assert_eq!(default_key_envs("claude"), &["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"]);
    assert_eq!(default_key_envs("vercel"), &["AI_GATEWAY_API_KEY"]);
    assert_eq!(default_base_url("ollama"), Some("http://localhost:11434/v1"));

    // Catalog parsing (OpenRouter + Vercel)
    let or_models = parse_catalog(
        "openrouter",
        &json!({
            "data": [
                {
                    "id": "anthropic/claude-haiku-5.5",
                    "name": "Claude Haiku 5.5",
                    "architecture": { "input_modalities": ["text", "image"], "output_modalities": ["text"] },
                    "supported_parameters": ["tools", "temperature"],
                    "context_length": 200000
                },
                {
                    "id": "audio-only",
                    "architecture": { "input_modalities": ["text"], "output_modalities": ["audio"] }
                }
            ]
        }),
    )
    .unwrap();
    assert_eq!(or_models.len(), 1);
    assert!(or_models[0].drives_freefall());

    let vc_models = parse_catalog(
        "vercel",
        &json!({
            "data": [
                {
                    "id": "google/gemini-3.1-flash-lite",
                    "type": "language",
                    "tags": ["vision", "tool-use"],
                    "context_window": 1000000
                },
                {
                    "id": "text-embedding-3",
                    "type": "embedding"
                }
            ]
        }),
    )
    .unwrap();
    assert_eq!(vc_models.len(), 1);
    assert!(vc_models[0].drives_freefall());

    // Accounts classification
    assert_eq!(classify_codex_status(0, "Logged in using ChatGPT"), AccountState::SignedIn);
    assert_eq!(classify_codex_status(0, "Logged in using API key"), AccountState::ApiKeyOnly);
    assert_eq!(classify_codex_status(1, "Not logged in"), AccountState::SignedOut);
    assert_eq!(
        classify_claude_status(0, r#"{"loggedIn": true}"#),
        AccountState::SignedIn
    );
    let mut found = HashMap::new();
    found.insert("codex".to_string(), AccountState::SignedIn);
    let lines = accounts_summary(&found);
    assert!(lines[0].contains("provider chatgpt:"));
}
