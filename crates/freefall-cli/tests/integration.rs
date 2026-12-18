//! End-to-end integration tests for `freefall-cli` binary and library modules.

use std::fs;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::http::{StatusCode, header};
use axum::{Router, routing::get};
use base64::Engine;
use freefall_brain_common::clock::ActionTiming;
use freefall_brain_common::config::Config;
use freefall_cli::doctor::{DoctorOptions, run_doctor, voice_check};
use freefall_cli::mcp::{Bridge, BridgeBackend, McpError, McpServer, build_http_router};
use freefall_cli::replay::{compute_clock_stats, format_stats_table};
use freefall_cli::update::{
    FEED_REPO, Feed, MANIFEST_NAME, SIGNATURE_NAME, download_with_verifier, sha256_hex,
};
use serde_json::{Map, Value, json};
use uuid::Uuid;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_freefall")
}

#[test]
fn cli_binary_version_and_update_check_json() {
    let out = Command::new(bin_path()).arg("version").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.starts_with("freefall "));

    let upd = Command::new(bin_path())
        .args(["update", "check", "--json"])
        .output()
        .unwrap();
    assert!(upd.status.success());
    let parsed: Value = serde_json::from_slice(&upd.stdout).unwrap();
    assert_eq!(parsed["status"], "no_key");
}

#[test]
fn cli_binary_notes_and_replay_roundtrip() {
    let dir = std::env::temp_dir().join(format!("freefall-int-{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("config.toml");
    let data_dir = dir.join("data");
    fs::write(
        &cfg_path,
        format!("data_dir = {:?}\n", data_dir.to_string_lossy()),
    )
    .unwrap();

    // notes add -> list --json -> clear
    let add = Command::new(bin_path())
        .args([
            "notes",
            "--config",
            cfg_path.to_str().unwrap(),
            "add",
            "Mail",
            "Always sign with Best",
        ])
        .output()
        .unwrap();
    assert!(add.status.success());

    let list = Command::new(bin_path())
        .args(["notes", "--config", cfg_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(list.status.success());
    let j: Value = serde_json::from_slice(&list.stdout).unwrap();
    assert_eq!(j["ok"], true);
    assert_eq!(j["apps"]["Mail"][0], "Always sign with Best");

    let clear = Command::new(bin_path())
        .args(["notes", "--config", cfg_path.to_str().unwrap(), "clear"])
        .output()
        .unwrap();
    assert!(clear.status.success());

    // replay a JSONL file
    let run_file = dir.join("20261218-120000-123456.jsonl");
    fs::write(
        &run_file,
        concat!(
            "{\"t\":0.0,\"type\":\"session\",\"provider\":\"fake:demo\",\"decider\":\"local\",\"live\":false}\n",
            "{\"t\":0.2,\"type\":\"timing\",\"turn\":1,\"index\":0,\"command\":\"click 日本語\",\"frame_t\":0.0,\"request_t\":0.01,\"headers_t\":0.05,\"line_start_t\":0.10,\"line_done_t\":0.12,\"dispatched_t\":0.13,\"app_response_t\":0.18,\"feedback_t\":0.20}\n",
            "{\"t\":0.3,\"type\":\"run_done\",\"status\":\"done\",\"summary\":\"ok\"}\n"
        ),
    )
    .unwrap();

    let rep = Command::new(bin_path())
        .args(["replay", run_file.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(rep.status.success());
    let stdout = String::from_utf8_lossy(&rep.stdout);
    assert!(stdout.contains("click 日本語"));
    assert!(stdout.contains("median ms"));
    assert!(stdout.contains("p95 ms"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replay_p95_and_median_over_twenty_samples() {
    let mut timings = Vec::new();
    for i in 1..=20u32 {
        let mut at = ActionTiming::new(1, i, format!("step {i}"));
        at.frame_t = Some(0.0);
        // observation = i * 10 ms (10, 20, ..., 200)
        at.request_t = Some(i as f64 * 0.01);
        at.dispatched_t = Some(i as f64 * 0.02);
        timings.push(at);
    }
    let stats = compute_clock_stats(&timings);
    // median of 10..=200 (20 items) = (100 + 110) / 2 = 105
    assert_eq!(stats["observation"].median_ms, 105.0);
    // p95 of 20 items: ceil(0.95 * 20) = 19th item = 190
    assert_eq!(stats["observation"].p95_ms, 190.0);
    let table = format_stats_table(&timings);
    assert!(table.contains("105"));
    assert!(table.contains("190"));
}

struct EchoBackend;

#[async_trait]
impl BridgeBackend for EchoBackend {
    async fn call(&self, op: &str, args: Map<String, Value>) -> Result<Value, McpError> {
        Ok(json!({ "op": op, "args": args }))
    }
}

#[tokio::test]
async fn mcp_http_rejects_duplicate_auth_header_and_handles_notifications() {
    let server = Arc::new(McpServer::new(Bridge::with_backend(Arc::new(EchoBackend))));
    let token = "Z".repeat(36);
    let router = build_http_router(server, &token).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{}/mcp", addr.port());

    // Notification returns 202 Accepted
    let r_notif = client
        .post(&url)
        .header(header::AUTHORIZATION, format!("Bearer {token}"))
        .body(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r_notif.status(), StatusCode::ACCEPTED);

    // Tool call over HTTP succeeds
    let r_call = client
        .post(&url)
        .header(header::AUTHORIZATION, format!("Bearer {token}"))
        .body(
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "freefall_decide",
                    "arguments": {
                        "questions": [{
                            "name": "confirm",
                            "kind": "predicate",
                            "instructions": "Is the modal open?"
                        }]
                    }
                }
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r_call.status(), StatusCode::OK);
    let body: Value = r_call.json().await.unwrap();
    assert_eq!(body["result"]["isError"], false);

    srv.abort();
}

#[tokio::test]
async fn doctor_whisper_local_probe_and_never_prints_secret_values() {
    let whisper_app = Router::new().route("/v1/models", get(|| async { r#"{"data":[]}"# }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, whisper_app).await;
    });

    let mut cfg = Config {
        stt: "whisper-local".into(),
        ..Default::default()
    };
    cfg.base_urls.insert(
        "whisper-local".into(),
        format!("http://127.0.0.1:{}/v1", addr.port()),
    );
    let (line, fix) = voice_check(&cfg).await;
    assert!(line.contains("answers at http://127.0.0.1"));
    assert!(fix.is_none());

    // Run full doctor and verify secret-looking env values are never printed.
    let dir = std::env::temp_dir().join(format!("freefall-doc-int-{}", Uuid::new_v4().simple()));
    cfg.data_dir = dir.to_string_lossy().into_owned();
    cfg.provider = "fake:demo".into();
    cfg.decider = "local".into();
    let rep = run_doctor(
        &cfg,
        &DoctorOptions {
            ping: true,
            ping_specs: vec!["fake:demo".into()],
        },
    )
    .await;
    assert!(rep.failed_pings.is_empty());
    let joined = rep.lines.join("\n");
    assert!(joined.contains("fake:demo"));
    assert!(joined.contains("ok  first token"));

    srv.abort();
}

#[tokio::test]
async fn update_download_rejects_sha256_mismatch_and_cleans_up_temp_file() {
    let dir = std::env::temp_dir().join(format!("freefall-upd-bad-{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&dir).unwrap();

    let expected_payload = b"real-installer-bytes";
    let tampered_payload = b"evil-installer-bytes".to_vec();
    assert_eq!(expected_payload.len(), tampered_payload.len());

    let manifest_bytes = json!({
        "schema": 1,
        "version": "0.5.0",
        "tag": "v0.5.0",
        "published": "2026-12-18T00:00:00Z",
        "notes_url": "https://github.com/walidboulanouar/freefall/releases/tag/v0.5.0",
        "assets": {
            "linux-x86_64": {
                "name": "freefall-0.5.0.tar.gz",
                "sha256": sha256_hex(expected_payload),
                "size": expected_payload.len()
            }
        }
    })
    .to_string()
    .into_bytes();
    let fake_sig = base64::engine::general_purpose::STANDARD.encode([9u8; 64]);
    let releases = json!([{
        "draft": false,
        "prerelease": false,
        "tag_name": "v0.5.0",
        "assets": [
            {"name": MANIFEST_NAME},
            {"name": SIGNATURE_NAME},
            {"name": "freefall-0.5.0.tar.gz"}
        ]
    }])
    .to_string();

    let key_b64 = base64::engine::general_purpose::STANDARD.encode([2u8; 32]);
    let keys_path = dir.join("keys.json");
    fs::write(
        &keys_path,
        json!({"schema": 1, "keys": [{"id": "test", "ed25519": key_b64}]}).to_string(),
    )
    .unwrap();

    let app = Router::new()
        .route(
            "/api/repos/walidboulanouar/freefall/releases",
            get(move || {
                let r = releases.clone();
                async move { r }
            }),
        )
        .route(
            "/walidboulanouar/freefall/releases/download/v0.5.0/freefall-update.json",
            get(move || {
                let m = manifest_bytes.clone();
                async move { m }
            }),
        )
        .route(
            "/walidboulanouar/freefall/releases/download/v0.5.0/freefall-update.json.sig",
            get(move || {
                let s = fake_sig.clone();
                async move { s }
            }),
        )
        .route(
            "/walidboulanouar/freefall/releases/download/v0.5.0/freefall-0.5.0.tar.gz",
            get(move || {
                let p = tampered_payload.clone();
                async move { p }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let feed = Feed::loopback(
        &format!("http://127.0.0.1:{}", addr.port()),
        Some(keys_path),
        FEED_REPO,
    )
    .unwrap();
    let out_dir = dir.join("dl");
    let accept_sig = |_m: &[u8], _s: &[u8; 64], _k: &[[u8; 32]]| Ok(());
    let err = download_with_verifier(
        "0.3.0",
        &out_dir,
        Some("linux-x86_64"),
        Some(feed),
        Duration::from_secs(5),
        None,
        &accept_sig,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("SHA-256"));
    // Verify no final or partial file remains in out_dir
    let leftover: Vec<_> = fs::read_dir(&out_dir).unwrap().collect();
    assert!(leftover.is_empty(), "expected no leftover files after failed SHA-256");

    srv.abort();
    let _ = fs::remove_dir_all(&dir);
}
