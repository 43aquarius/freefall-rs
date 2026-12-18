//! Command-line argument definitions (`clap` derive) for the `freefall` binary.
//!
//! Port of `build_parser` from `freefall/cli.py` and `add_parser` from `freefall/update.py`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

pub const STT_LANGUAGE_HELP: &str =
    "spoken language as an ISO 639-1 code (es, fr, de, pt-BR, ar, hi, zh, ja, ko, ru ...) \
     or auto (default): sent to speech-to-text and named in the planner prompt";

/// Voice-and-screen computer-use agent for macOS, Windows, and Linux.
#[derive(Debug, Parser)]
#[command(
    name = "freefall",
    version,
    about = "Voice-and-screen computer-use agent for macOS, Windows, and Linux",
    propagate_version = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum CaptureBackend {
    #[default]
    Auto,
    Sck,
    Mss,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BenchTarget {
    Capture,
    Live,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SpeechModelAction {
    Install,
    Status,
    Remove,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CatalogVendor {
    Openrouter,
    Vercel,
}

#[derive(Debug, Clone, Args, Default)]
pub struct CommonArgs {
    /// TOML config path
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Read VENDOR's key from env var ENV (e.g. anthropic=MY_CLAUDE_KEY)
    #[arg(long = "key-env", value_name = "VENDOR=ENV")]
    pub key_env: Vec<String>,

    /// 0 = display under cursor (default), N = Nth display
    #[arg(long)]
    pub display: Option<i32>,

    /// Hide an app from capture (macOS only)
    #[arg(long = "exclude-app", value_name = "BUNDLE_ID")]
    pub exclude_app: Vec<String>,

    /// Screen capture backend
    #[arg(long = "capture-backend", value_enum, default_value_t = CaptureBackend::Auto)]
    pub capture_backend: CaptureBackend,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run the agent loop
    Run(RunArgs),

    /// Listen for v1 app sessions
    Serve(ServeArgs),

    /// Expose local brain tools over stdio or Streamable HTTP
    Mcp(McpArgs),

    /// Check permissions, keys, local servers, and providers
    Doctor(DoctorArgs),

    /// Print a recorded run (JSONL) with its timing table
    Replay(ReplayArgs),

    /// Per-app notes: instructions the model follows in one app only
    Notes(NotesArgs),

    /// On-device speech-to-text: download, check, or remove the model
    #[command(name = "speech-model")]
    SpeechModel(SpeechModelArgs),

    /// Measure capture and provider latency, or Live mode vs the planner
    Bench(BenchArgs),

    /// Check GitHub for a signed newer release, or download and verify it
    Update(UpdateArgs),

    /// List a provider's public models (OpenRouter, Vercel AI Gateway); no key is sent
    Models(ModelsArgs),

    /// Print the Freefall version
    Version,
}

#[derive(Debug, Args)]
pub struct RunArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// vendor:model, e.g. openrouter:anthropic/claude-haiku-5.5
    #[arg(long)]
    pub provider: Option<String>,

    /// local | openai:gpt-6-luna | gemini-decision[:...] | structured:<provider> | jev | nemotron
    #[arg(long)]
    pub decider: Option<String>,

    /// Task text
    #[arg(long)]
    pub text: Option<String>,

    /// Listen on the microphone
    #[arg(long)]
    pub voice: bool,

    /// Use a 16-bit WAV file as the microphone
    #[arg(long = "voice-file")]
    pub voice_file: Option<String>,

    /// Speech-to-text spec, e.g. openai:gpt-4o-mini-transcribe, parakeet:v3, or whisper-local
    #[arg(long)]
    pub stt: Option<String>,

    #[arg(long = "stt-language", value_name = "CODE", help = STT_LANGUAGE_HELP)]
    pub stt_language: Option<String>,

    /// Print commands, inject nothing (default)
    #[arg(long = "dry-run", conflicts_with = "live")]
    pub dry_run: bool,

    /// Inject real input
    #[arg(long, conflicts_with = "dry_run")]
    pub live: bool,

    /// Skip the interactive live-mode confirmation
    #[arg(long = "yes-live")]
    pub yes_live: bool,

    /// Turn limit (default: 10 with --live, 6 in dry-run)
    #[arg(long = "max-turns")]
    pub max_turns: Option<usize>,

    /// Capture frames per second
    #[arg(long)]
    pub fps: Option<f64>,

    /// Directory for JSONL telemetry logs
    #[arg(long = "runs-dir")]
    pub runs_dir: Option<String>,

    /// Disable the input monitor (dry-run only on Windows)
    #[arg(long = "no-tap")]
    pub no_tap: bool,

    /// Never ask before sending, deleting, paying, or entering credentials
    #[arg(long = "no-confirm")]
    pub no_confirm: bool,

    /// Hide mapped OS events
    #[arg(long)]
    pub quiet: bool,
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    #[arg(long, default_value_t = 8765)]
    pub port: u16,

    #[arg(long)]
    pub provider: Option<String>,

    #[arg(long)]
    pub decider: Option<String>,

    #[arg(long)]
    pub stt: Option<String>,

    #[arg(long)]
    pub config: Option<PathBuf>,

    /// The app's model choice: used unless config or env sets provider
    #[arg(long = "app-provider", value_name = "SPEC")]
    pub app_provider: Option<String>,

    #[arg(long = "stt-language", value_name = "CODE", help = STT_LANGUAGE_HELP)]
    pub stt_language: Option<String>,

    /// Write a JSONL timing log per app session here (local only)
    #[arg(long = "runs-dir")]
    pub runs_dir: Option<String>,

    /// Pointer lane for `point` lines: dexter or dexter:ws://host:port/ws
    #[arg(long)]
    pub pointer: Option<String>,

    /// Use a hosted safety checker or STT only when explicitly named
    #[arg(long = "only-named-hosted")]
    pub only_named_hosted: bool,
}

#[derive(Debug, Args)]
pub struct McpArgs {
    /// Serve Streamable HTTP on 127.0.0.1:PORT (requires FREEFALL_MCP_TOKEN)
    #[arg(long, value_name = "127.0.0.1:8766")]
    pub http: Option<String>,
}

#[derive(Debug, Args)]
pub struct DoctorArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// Send a tiny request to each provider with a key
    #[arg(long)]
    pub ping: bool,

    /// Provider spec to ping (repeatable)
    #[arg(long = "ping-spec")]
    pub ping_spec: Vec<String>,

    /// Check this speech-to-text spec instead of the configured one
    #[arg(long)]
    pub stt: Option<String>,

    #[arg(long = "stt-language", value_name = "CODE", help = STT_LANGUAGE_HELP)]
    pub stt_language: Option<String>,
}

#[derive(Debug, Args)]
pub struct ReplayArgs {
    /// Run JSONL file or runs/ directory (latest)
    #[arg(default_value = "runs")]
    pub run: PathBuf,

    /// Tail the run file for newly appended events until run_done
    #[arg(short = 'f', long)]
    pub follow: bool,
}

#[derive(Debug, Args)]
pub struct NotesArgs {
    /// TOML config path
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Print one JSON object (Freefall.app reads it)
    #[arg(long)]
    pub json: bool,

    #[command(subcommand)]
    pub action: Option<NotesSubcommand>,
}

#[derive(Debug, Subcommand)]
pub enum NotesSubcommand {
    /// Show every app's notes (the default)
    List,
    /// Add a note for an app
    Add { app: String, text: String },
    /// Forget every note for an app
    Remove { app: String },
    /// Forget all notes for all apps
    Clear,
}

#[derive(Debug, Args)]
pub struct SpeechModelArgs {
    #[arg(value_enum)]
    pub action: SpeechModelAction,

    #[arg(default_value = "parakeet:v3")]
    pub model: String,
}

#[derive(Debug, Args)]
pub struct BenchArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    #[arg(value_enum, default_value_t = BenchTarget::Capture)]
    pub target: BenchTarget,

    #[arg(short = 'n', default_value_t = 10)]
    pub n: usize,

    /// Also ping this provider
    #[arg(long)]
    pub provider: Option<String>,

    #[arg(long = "provider-n", default_value_t = 3)]
    pub provider_n: usize,

    #[arg(long, default_value_t = 10)]
    pub runs: usize,

    #[arg(long, default_value = "live,planner")]
    pub modes: String,

    #[arg(long, default_value = "headless")]
    pub clients: String,

    #[arg(long = "live-provider", default_value = "gemini-live:gemini-live-1")]
    pub live_provider: String,

    #[arg(long, default_value = "gemini-computer-use:gemini-3.5-flash-lite")]
    pub planner: String,

    #[arg(long)]
    pub decider: Option<String>,

    #[arg(long)]
    pub stt: Option<String>,

    #[arg(long, default_value_t = 40.0)]
    pub timeout: f64,

    #[arg(long, default_value_t = 2.0)]
    pub pause: f64,
}

#[derive(Debug, Args)]
pub struct UpdateArgs {
    #[command(subcommand)]
    pub action: UpdateSubcommand,
}

#[derive(Debug, Subcommand)]
pub enum UpdateSubcommand {
    /// Say whether a verified newer release exists (one GET)
    Check {
        /// Print one JSON object
        #[arg(long)]
        json: bool,
        /// The installed version (default: this binary's)
        #[arg(long)]
        current: Option<String>,
        /// Target platform (default: this computer)
        #[arg(long)]
        platform: Option<String>,
    },
    /// Download the installer and verify it; prints its path
    Download {
        /// Print one JSON object
        #[arg(long)]
        json: bool,
        /// The installed version (default: this binary's)
        #[arg(long)]
        current: Option<String>,
        /// Target platform (default: this computer)
        #[arg(long)]
        platform: Option<String>,
        /// Folder for the verified file (created 0700)
        #[arg(long, value_name = "DIR")]
        to: PathBuf,
        /// JSON progress lines on stderr
        #[arg(long)]
        progress: bool,
    },
}

#[derive(Debug, Args)]
pub struct ModelsArgs {
    /// TOML config path
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Provider catalog to query
    #[arg(long = "provider", value_enum)]
    pub catalog_vendor: CatalogVendor,

    /// Only models that take images
    #[arg(long)]
    pub vision: bool,

    /// Only models that call tools
    #[arg(long)]
    pub tools: bool,

    /// Machine-readable output
    #[arg(long)]
    pub json: bool,

    /// Fetch now instead of using the cache (24 h)
    #[arg(long)]
    pub refresh: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_primary_subcommands() {
        let cli = Cli::try_parse_from(["freefall", "version"]).unwrap();
        assert!(matches!(cli.command, Command::Version));

        let cli = Cli::try_parse_from(["freefall", "doctor", "--ping", "--ping-spec", "fake:demo"]).unwrap();
        match cli.command {
            Command::Doctor(d) => {
                assert!(d.ping);
                assert_eq!(d.ping_spec, vec!["fake:demo"]);
            }
            _ => panic!("expected doctor"),
        }

        let cli = Cli::try_parse_from(["freefall", "mcp", "--http", "127.0.0.1:8766"]).unwrap();
        match cli.command {
            Command::Mcp(m) => assert_eq!(m.http.as_deref(), Some("127.0.0.1:8766")),
            _ => panic!("expected mcp"),
        }

        let cli = Cli::try_parse_from(["freefall", "notes", "add", "Mail", "Sign with Best"]).unwrap();
        match cli.command {
            Command::Notes(n) => match n.action {
                Some(NotesSubcommand::Add { app, text }) => {
                    assert_eq!(app, "Mail");
                    assert_eq!(text, "Sign with Best");
                }
                _ => panic!("expected notes add"),
            },
            _ => panic!("expected notes"),
        }

        let cli = Cli::try_parse_from(["freefall", "replay", "runs/foo.jsonl", "--follow"]).unwrap();
        match cli.command {
            Command::Replay(r) => {
                assert_eq!(r.run, PathBuf::from("runs/foo.jsonl"));
                assert!(r.follow);
            }
            _ => panic!("expected replay"),
        }

        let cli = Cli::try_parse_from(["freefall", "speech-model", "status"]).unwrap();
        match cli.command {
            Command::SpeechModel(s) => {
                assert_eq!(s.action, SpeechModelAction::Status);
                assert_eq!(s.model, "parakeet:v3");
            }
            _ => panic!("expected speech-model"),
        }

        let cli = Cli::try_parse_from(["freefall", "update", "check", "--json"]).unwrap();
        assert!(matches!(cli.command, Command::Update(_)));

        let cli = Cli::try_parse_from(["freefall", "serve", "--port", "9000", "--only-named-hosted"]).unwrap();
        match cli.command {
            Command::Serve(s) => {
                assert_eq!(s.port, 9000);
                assert!(s.only_named_hosted);
            }
            _ => panic!("expected serve"),
        }

        let cli = Cli::try_parse_from(["freefall", "run", "--text", "open Mail", "--provider", "fake:demo"]).unwrap();
        match cli.command {
            Command::Run(r) => {
                assert_eq!(r.text.as_deref(), Some("open Mail"));
                assert_eq!(r.provider.as_deref(), Some("fake:demo"));
            }
            _ => panic!("expected run"),
        }

        let cli = Cli::try_parse_from(["freefall", "bench", "--provider", "fake:demo", "--provider-n", "2"]).unwrap();
        assert!(matches!(cli.command, Command::Bench(_)));
    }

    #[test]
    fn dry_run_and_live_are_mutually_exclusive() {
        let res = Cli::try_parse_from(["freefall", "run", "--dry-run", "--live", "--text", "hi"]);
        assert!(res.is_err());
    }
}
