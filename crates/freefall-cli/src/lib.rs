//! Freefall CLI, MCP server, diagnostics (`doctor`), JSONL run `replay`,
//! per-app `notes`, terminal `console` formatting, and signed `update` checker.

pub mod cli;
pub mod console;
pub mod doctor;
pub mod handlers;
pub mod mcp;
pub mod notes;
pub mod replay;
pub mod update;
