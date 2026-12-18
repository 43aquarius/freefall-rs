//! Subcommand handlers dispatching parsed [`crate::cli::Command`] arguments.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use freefall_brain_audio::{
    LocalModelCatalog, language_name, loopback_url, normalize_language, validate_pointer_url,
};
use freefall_brain_common::config::{Config, ConfigError, load_config, split_spec};
use freefall_brain_common::safety::keep_unnamed_local;
use freefall_brain_providers::catalog::load_catalog;
use serde_json::json;

use crate::cli::{
    BenchArgs, BenchTarget, CatalogVendor, Command, CommonArgs, DoctorArgs, McpArgs, ModelsArgs,
    NotesArgs, NotesSubcommand, ReplayArgs, RunArgs, ServeArgs, SpeechModelAction, SpeechModelArgs,
    UpdateArgs, UpdateSubcommand,
};
use crate::doctor::{
    DoctorOptions, key_env_for, key_vendor, ping_provider, run_doctor, to_provider_config,
    vendor_has_key,
};
use crate::mcp::{Bridge, McpServer, run_http, run_stdio};
use crate::notes::{NotesAction, config_error_json, execute_notes};
use crate::replay::{format_event, load_run, render_replay, tail_run};
use crate::update::{
    Feed, TIMEOUT_SECS, check as update_check, download as update_download, format_update_message,
};

pub const APP_KEYS_ENV: &str = "FREEFALL_APP_KEYS";

/// Top-level command dispatcher returning a process exit code.
pub async fn dispatch(cmd: Command) -> i32 {
    match cmd {
        Command::Run(args) => handle_run(args).await,
        Command::Serve(args) => handle_serve(args).await,
        Command::Mcp(args) => handle_mcp(args).await,
        Command::Doctor(args) => handle_doctor(args).await,
        Command::Replay(args) => handle_replay(args).await,
        Command::Notes(args) => handle_notes(args),
        Command::SpeechModel(args) => handle_speech_model(args),
        Command::Bench(args) => handle_bench(args).await,
        Command::Update(args) => handle_update(args).await,
        Command::Models(args) => handle_models(args).await,
        Command::Version => handle_version(),
    }
}

/// Build a [`Config`] from TOML + env + CLI overrides.
pub fn load_config_with_overrides(
    config_path: Option<&Path>,
    common: Option<&CommonArgs>,
    overrides: toml::Table,
    app_provider: Option<&str>,
) -> Result<Config, String> {
    let mut cfg = load_config(
        config_path,
        if overrides.is_empty() {
            None
        } else {
            Some(&overrides)
        },
        app_provider,
    )
    .map_err(|e: ConfigError| e.to_string())?;

    if !cfg.stt_language.is_empty() {
        cfg.stt_language =
            normalize_language(Some(&cfg.stt_language)).map_err(|e| e.to_string())?;
    }

    if let Some(c) = common {
        if !c.exclude_app.is_empty() {
            cfg.exclude_bundle_ids.extend(c.exclude_app.iter().cloned());
        }
        for pair in &c.key_env {
            let Some((vendor, env)) = pair.split_once('=') else {
                return Err(format!("--key-env expects VENDOR=ENV_NAME, got {pair:?}"));
            };
            if env.trim().is_empty() {
                return Err(format!("--key-env expects VENDOR=ENV_NAME, got {pair:?}"));
            }
            cfg.set_key_env(&vendor.trim().to_ascii_lowercase(), env.trim());
        }
    }

    Ok(cfg)
}

/// Adjust `cfg` for an unattended `freefall serve` brain and return plain-English notes.
pub fn serve_notes(cfg: &mut Config) -> Vec<String> {
    let mut notes = cfg.kept_local.clone();

    if !vendor_has_key(cfg, &cfg.decider) {
        notes.push(format!(
            "safety checker {} has no key, using the offline 'local' checker",
            cfg.decider
        ));
        cfg.decider = "local".into();
    }

    if !vendor_has_key(cfg, &cfg.stt)
        && key_vendor(&cfg.provider).as_deref() == Some("deepseek")
        && vendor_has_key(cfg, &cfg.provider)
    {
        notes.push(format!(
            "speech-to-text {} has no key, using deepseek:asr",
            cfg.stt
        ));
        cfg.stt = "deepseek:asr".into();
    }

    if !vendor_has_key(cfg, &cfg.stt) {
        notes.push(format!(
            "speech-to-text {} has no key, so push to talk is off until you pick a speech model \
             on this computer or give it its key",
            cfg.stt
        ));
        cfg.stt = "off".into();
    }

    let from_app = std::env::var(APP_KEYS_ENV).ok();
    let kv = key_vendor(&cfg.provider);
    if !vendor_has_key(cfg, &cfg.provider) {
        let k = kv.as_deref().unwrap_or("");
        let env = key_env_for(k)
            .map(str::to_string)
            .unwrap_or_else(|| format!("a {k} key"));
        if from_app.is_some() {
            notes.push(format!(
                "model {} needs {env}, which is not saved in Freefall.app: tasks will fail \
                 until you paste it in Settings > Models or pick another model",
                cfg.provider
            ));
        } else {
            notes.push(format!(
                "model {} needs {env}, which is not set: tasks will fail until you export \
                 {env}=... before starting this brain, or pick another model.",
                cfg.provider
            ));
        }
    } else if let Some(k) = kv
        && let Some(src) = cfg.api_key_source(&k)
    {
        let supplied: std::collections::HashSet<&str> = from_app
            .as_deref()
            .unwrap_or("")
            .split(',')
            .filter(|s| !s.is_empty())
            .collect();
        let where_str = if supplied.contains(src.as_str()) {
            "from Freefall.app (Keychain)"
        } else {
            "from this environment"
        };
        notes.push(format!("model {} uses {src}, {where_str}", cfg.provider));
    }

    if split_spec(&cfg.stt).0 == "whisper-local" {
        let base = cfg.base_url_unchecked("whisper-local");
        match loopback_url(&base) {
            Ok(url) => notes.push(format!(
                "speech-to-text {} at {url}: audio stays on this device",
                cfg.stt
            )),
            Err(e) => notes.push(format!("speech-to-text {} is refused: {e}", cfg.stt)),
        }
    }

    if !cfg.stt_language.is_empty() {
        let name = language_name(Some(&cfg.stt_language))
            .unwrap_or_else(|_| cfg.stt_language.clone());
        notes.push(format!("spoken language: {name} ({})", cfg.stt_language));
    }

    notes
}

pub fn handle_version() -> i32 {
    println!("freefall {}", env!("CARGO_PKG_VERSION"));
    0
}

pub async fn handle_doctor(args: DoctorArgs) -> i32 {
    let mut ov = toml::Table::new();
    if let Some(d) = args.common.display {
        ov.insert("display".into(), toml::Value::Integer(d as i64));
    }
    if let Some(s) = args.stt {
        ov.insert("stt".into(), toml::Value::String(s));
    }
    if let Some(l) = args.stt_language {
        ov.insert("stt_language".into(), toml::Value::String(l));
    }
    let cfg = match load_config_with_overrides(
        args.common.config.as_deref(),
        Some(&args.common),
        ov,
        None,
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let report = run_doctor(
        &cfg,
        &DoctorOptions {
            ping: args.ping,
            ping_specs: args.ping_spec,
        },
    )
    .await;
    for line in &report.lines {
        println!("{line}");
    }
    0
}

pub async fn handle_replay(args: ReplayArgs) -> i32 {
    let loaded = match load_run(&args.run) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    if let Some(warn) = &loaded.trailing_warning {
        eprintln!("{warn}");
    }
    println!("{}", render_replay(&loaded));

    if args.follow {
        let start_offset = std::fs::metadata(&loaded.path)
            .map(|m| m.len())
            .unwrap_or(0);
        if let Err(e) = tail_run(
            &loaded.path,
            start_offset,
            Duration::from_millis(200),
            None,
            |ev| {
                for line in format_event(ev) {
                    println!("{line}");
                }
            },
        )
        .await
        {
            eprintln!("{e}");
            return 1;
        }
    }

    if loaded.trailing_warning.is_some() {
        1
    } else {
        0
    }
}

pub fn handle_notes(args: NotesArgs) -> i32 {
    let cfg = match load_config(args.config.as_deref(), None, None) {
        Ok(c) => c,
        Err(e) => {
            if args.json {
                println!("{}", config_error_json(&e.to_string()));
            } else {
                eprintln!("error: {e}");
            }
            return 2;
        }
    };
    let action = match args.action {
        None | Some(NotesSubcommand::List) => NotesAction::List,
        Some(NotesSubcommand::Add { app, text }) => NotesAction::Add { app, text },
        Some(NotesSubcommand::Remove { app }) => NotesAction::Remove { app },
        Some(NotesSubcommand::Clear) => NotesAction::Clear,
    };
    let outcome = execute_notes(&cfg, action, args.json, &[]);
    if !outcome.stdout.is_empty() {
        println!("{}", outcome.stdout);
    }
    if !outcome.stderr.is_empty() {
        eprintln!("{}", outcome.stderr);
    }
    outcome.exit_code
}

pub async fn handle_mcp(args: McpArgs) -> i32 {
    let server = Arc::new(McpServer::new(Bridge::default()));
    let res = match args.http {
        None => run_stdio(server).await,
        Some(bind) => run_http(server, &bind).await,
    };
    match res {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    }
}

pub fn handle_speech_model(args: SpeechModelArgs) -> i32 {
    let cfg = load_config(None, None, None).unwrap_or_default();
    let models_root = PathBuf::from(&cfg.data_dir).join("speech-models");

    match args.action {
        SpeechModelAction::Status => {
            for model in LocalModelCatalog::all() {
                let state = if LocalModelCatalog::is_installed(&models_root, model.spec) {
                    "ready"
                } else {
                    "missing"
                };
                println!("{} {state}", model.spec);
            }
            0
        }
        SpeechModelAction::Remove => {
            let Some(desc) = LocalModelCatalog::get(&args.model) else {
                println!("error unknown speech model '{}'", args.model);
                return 1;
            };
            let folder = models_root.join(desc.folder);
            if folder.exists()
                && let Err(e) = std::fs::remove_dir_all(&folder)
            {
                println!("error cannot remove {}: {e}", folder.display());
                return 1;
            }
            println!("missing");
            0
        }
        SpeechModelAction::Install => {
            let Some(desc) = LocalModelCatalog::get(&args.model) else {
                println!("error unknown speech model '{}'", args.model);
                return 1;
            };
            if LocalModelCatalog::is_installed(&models_root, desc.spec) {
                println!("ready");
                return 0;
            }
            let total = LocalModelCatalog::total_bytes(desc.spec).unwrap_or(0);
            println!(
                "error on-device model download for {} ({} bytes) requires the native runtime downloader",
                desc.spec, total
            );
            1
        }
    }
}

pub async fn handle_update(args: UpdateArgs) -> i32 {
    let timeout = Duration::from_secs(TIMEOUT_SECS);
    let (as_json, current, res) = match args.action {
        UpdateSubcommand::Check {
            json,
            current,
            platform,
        } => {
            let cur = current.unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
            let r = update_check(&cur, platform.as_deref(), None, timeout).await;
            (json, cur, r)
        }
        UpdateSubcommand::Download {
            json,
            current,
            platform,
            to,
            progress,
        } => {
            let cur = current.unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
            let mut last_pct: i64 = -1;
            let mut cb = |got: u64, total: u64| {
                let pct = (got * 100 / total.max(1)) as i64;
                if pct != last_pct {
                    last_pct = pct;
                    eprintln!("{}", json!({ "progress": got, "total": total }));
                }
            };
            let r = update_download(
                &cur,
                &to,
                platform.as_deref(),
                None,
                timeout,
                if progress { Some(&mut cb) } else { None },
            )
            .await;
            (json, cur, r)
        }
    };

    let out = match res {
        Ok(v) => v,
        Err(e) => json!({
            "status": "error",
            "current": current,
            "error": e.to_string(),
            "releases_url": Feed::default().releases_page(),
        }),
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string(&out).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!("{}", format_update_message(&out));
    }

    if out.get("status").and_then(|v| v.as_str()) == Some("error") {
        1
    } else {
        0
    }
}

pub async fn handle_models(args: ModelsArgs) -> i32 {
    let cfg = match load_config(args.config.as_deref(), None, None) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let vendor = match args.catalog_vendor {
        CatalogVendor::Openrouter => "openrouter",
        CatalogVendor::Vercel => "vercel",
    };
    let pcfg = to_provider_config(&cfg);
    let cat = match load_catalog(vendor, &pcfg, args.refresh).await {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let models = cat.filtered(args.vision, args.tools);
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&cat.to_json(&models)).unwrap_or_else(|_| "{}".into())
        );
        return 0;
    }
    println!(
        "{} models: {} of {} (catalog from {}, {})",
        cat.vendor,
        models.len(),
        cat.models.len(),
        cat.date(),
        cat.source
    );
    for m in &models {
        let mut caps = Vec::new();
        if m.vision {
            caps.push("images");
        }
        if m.tools {
            caps.push("tools");
        }
        let caps_str = if caps.is_empty() {
            "-".to_string()
        } else {
            caps.join(",")
        };
        let mark = if m.tested { "  tested with Freefall" } else { "" };
        println!("  {}:{:<48} {:<13}{mark}", cat.vendor, m.id, caps_str);
    }
    if !args.vision || !args.tools {
        println!(
            "Freefall needs both: freefall models --provider {} --vision --tools",
            cat.vendor
        );
    }
    0
}

pub async fn handle_bench(args: BenchArgs) -> i32 {
    let mut ov = toml::Table::new();
    if let Some(d) = args.common.display {
        ov.insert("display".into(), toml::Value::Integer(d as i64));
    }
    let cfg = match load_config_with_overrides(
        args.common.config.as_deref(),
        Some(&args.common),
        ov,
        None,
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    if args.target == BenchTarget::Live {
        eprintln!("bench live requires the macOS app and live runtime");
        return 2;
    }
    if let Some(spec) = &args.provider {
        for _ in 0..args.provider_n {
            let (_, msg) = ping_provider(spec, &cfg).await;
            println!("{spec}: {msg}");
        }
        return 0;
    }
    eprintln!("capture benchmark requires a native capture backend (pass --provider <spec> to benchmark provider latency)");
    0
}

pub async fn handle_serve(args: ServeArgs) -> i32 {
    let mut ov = toml::Table::new();
    if let Some(p) = args.provider {
        ov.insert("provider".into(), toml::Value::String(p));
    }
    if let Some(d) = args.decider {
        ov.insert("decider".into(), toml::Value::String(d));
    }
    if let Some(s) = args.stt {
        ov.insert("stt".into(), toml::Value::String(s));
    }
    if let Some(l) = args.stt_language {
        ov.insert("stt_language".into(), toml::Value::String(l));
    }
    if let Some(r) = &args.runs_dir {
        ov.insert("runs_dir".into(), toml::Value::String(r.clone()));
    }
    if let Some(ptr) = args.pointer {
        ov.insert("pointer".into(), toml::Value::String(ptr));
    }

    let mut cfg = match load_config_with_overrides(
        args.config.as_deref(),
        None,
        ov,
        args.app_provider.as_deref(),
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };

    if args.runs_dir.is_some() {
        cfg.log_sessions = true;
    }
    if args.only_named_hosted {
        let extra = keep_unnamed_local(
            &mut cfg,
            "this brain sends data only to hosted services you named",
            "pass --stt to name one",
        );
        cfg.kept_local.extend(extra);
    }

    println!("freefall-rs brain v{}", env!("CARGO_PKG_VERSION"));
    if !cfg.provider_note.is_empty() {
        println!("note: {}", cfg.provider_note);
    }
    for note in serve_notes(&mut cfg) {
        println!("note: {note}");
    }

    let ptr = cfg.pointer.trim();
    if !ptr.is_empty() && !matches!(ptr.to_ascii_lowercase().as_str(), "off" | "none") {
        let url = ptr
            .strip_prefix("dexter:")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if cfg.dexter_url.trim().is_empty() {
                    "ws://127.0.0.1:8770/ws"
                } else {
                    cfg.dexter_url.trim()
                }
            });
        if let Err(e) = validate_pointer_url(url, cfg.dexter_allow_cleartext) {
            eprintln!("error: {e}");
            return 2;
        }
        println!(
            "pointer lane: {} at {url} (used only by clients with a target app)",
            cfg.pointer
        );
    }

    println!(
        "brain listening on ws://{}:{}/v1/session (provider={} decider={})",
        args.host, args.port, cfg.provider, cfg.decider
    );

    match freefall_brain_runtime::serve(cfg, &args.host, args.port).await {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

pub async fn handle_run(args: RunArgs) -> i32 {
    let mut ov = toml::Table::new();
    if let Some(p) = args.provider {
        ov.insert("provider".into(), toml::Value::String(p));
    }
    if let Some(d) = args.decider {
        ov.insert("decider".into(), toml::Value::String(d));
    }
    if let Some(t) = args.max_turns {
        ov.insert("max_turns".into(), toml::Value::Integer(t as i64));
    }
    if let Some(f) = args.fps {
        ov.insert("fps".into(), toml::Value::Float(f));
    }
    if let Some(d) = args.common.display {
        ov.insert("display".into(), toml::Value::Integer(d as i64));
    }
    if let Some(s) = args.stt {
        ov.insert("stt".into(), toml::Value::String(s));
    }
    if let Some(l) = args.stt_language {
        ov.insert("stt_language".into(), toml::Value::String(l));
    }
    if let Some(r) = args.runs_dir {
        ov.insert("runs_dir".into(), toml::Value::String(r));
    }

    let cfg = match load_config_with_overrides(
        args.common.config.as_deref(),
        Some(&args.common),
        ov,
        None,
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };

    if let Some(vf) = &args.voice_file
        && vf.trim().is_empty()
    {
        eprintln!("error: --voice-file requires a nonblank WAV path");
        return 2;
    }

    if args.live && split_spec(&cfg.provider).0 == "fake" {
        println!(
            "refusing --live: {} is a scripted model that does not look at the screen, \
             so it runs in dry-run only. Pick a real model for --live.",
            cfg.provider
        );
        return 2;
    }

    let has_text = args
        .text
        .as_deref()
        .is_some_and(|t| !t.trim().is_empty());
    if !args.voice && args.voice_file.is_none() && !has_text {
        println!("nothing to do: pass --text or --voice/--voice-file");
        return 2;
    }

    let mode = if args.live {
        freefall_protocol::Mode::Drive
    } else {
        freefall_protocol::Mode::DryRun
    };
    let request_text = args.text.as_deref().unwrap_or("").trim();
    if request_text.is_empty() {
        eprintln!("error: voice capture in headless CLI requires --text or a connected client session");
        return 2;
    }
    match freefall_brain_runtime::run_once(cfg, request_text, mode).await {
        Ok(summary) => {
            println!(
                "done: status={} turns={} commands={} dry_run={} instant={}",
                summary.status,
                summary.turns,
                summary.commands,
                summary.dry_run,
                summary.instant
            );
            if !summary.summary.is_empty() {
                println!("{}", summary.summary);
            }
            if let Some(err) = &summary.error {
                eprintln!("error: {err}");
                return 1;
            }
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_notes_falls_back_to_local_decider_and_off_stt_without_keys() {
        let mut cfg = Config {
            provider: "fake:demo".into(),
            decider: "openai:gpt-6-luna".into(),
            stt: "openai:gpt-4o-mini-transcribe".into(),
            ..Default::default()
        };
        cfg.key_envs.insert("openai".into(), vec!["FREEFALL_TEST_UNSET_KEY_XYZ".into()]);

        let notes = serve_notes(&mut cfg);
        assert_eq!(cfg.decider, "local");
        assert_eq!(cfg.stt, "off");
        assert!(notes.iter().any(|n| n.contains("offline 'local' checker")));
        assert!(notes.iter().any(|n| n.contains("push to talk is off")));
    }

    #[tokio::test]
    async fn handle_run_validates_fake_live_and_missing_task() {
        let args = RunArgs {
            common: CommonArgs::default(),
            provider: Some("fake:demo".into()),
            decider: None,
            text: Some("hi".into()),
            voice: false,
            voice_file: None,
            stt: None,
            stt_language: None,
            dry_run: false,
            live: true,
            yes_live: true,
            max_turns: None,
            fps: None,
            runs_dir: None,
            no_tap: false,
            no_confirm: false,
            quiet: false,
        };
        assert_eq!(handle_run(args).await, 2);
    }

    #[test]
    fn handle_version_returns_zero() {
        assert_eq!(handle_version(), 0);
    }
}
