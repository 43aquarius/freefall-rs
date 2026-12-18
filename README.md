# freefall-rs

Pure Rust rewrite of [Freefall](https://github.com/walidboulanouar/freefall) — a model-agnostic voice & screen desktop agent, Brain WebSocket server, and MCP server, with zero Python runtime dependency.

## Workspace Layout

- `crates/protocol`: Wire contract matching `protocol/freefall-protocol.v1.json`
- `crates/client-core`: Cross-platform session, safety, privacy, and fake backends
- `crates/client-windows`: Native Windows client (WGC + UIA + SendInput)
- `crates/client-linux`: Native Linux client (X11/Wayland + AT-SPI + PipeWire)
- `crates/brain-pycompat`, `crates/brain-gate`, `crates/brain-lines`: Safety gate rules and streaming line grammar
- `crates/brain-common`: Types, config, six-clock telemetry, redaction, privacy/app-notes, instant commands, capture ring, routines
- `crates/brain-providers`: Thin HTTP/SSE LLM providers (OpenAI, Anthropic, Gemini, OpenRouter, DeepSeek, Ollama, Codex CLI, Fake) and fast deciders
- `crates/brain-audio`: WAV/resampling, VAD, utterance segmentation, loopback `whisper-local` & cloud STT, Dexter pointer lane
- `crates/brain-runtime`: Planner loop, prompt builder, stream guard, Live multimodal agent, WebSocket Brain server
- `crates/freefall-cli`: Unified `freefall` CLI binary and MCP server (stdio + Streamable HTTP)

## License

MIT — derived from `walidboulanouar/freefall` (MIT) with pure-Rust desktop/audio idioms inspired by `colonelpanic8/freefall` (MIT).
