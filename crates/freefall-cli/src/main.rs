//! Entry point for the `freefall` CLI binary.

use clap::Parser;
use freefall_cli::cli::Cli;
use freefall_cli::handlers::dispatch;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();

    let cli = Cli::parse();
    let code = dispatch(cli.command).await;
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}
