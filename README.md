<div align="center">

# Freefall-RS

**Talk, it clicks — now in 100% Pure Rust.**

A single-binary, zero-Python, model-agnostic voice & screen desktop agent, Brain WebSocket server, and MCP server for **Windows**, **Linux**, and **macOS**.

[![CI](https://github.com/43aquarius/freefall-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/43aquarius/freefall-rs/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/43aquarius/freefall-rs?include_prereleases&color=096BFA)](https://github.com/43aquarius/freefall-rs/releases)
[![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**English** · [简体中文](README_ZH.md)

</div>

---

## Why Freefall-RS?

Freefall-RS is a ground-up pure-Rust rewrite of [Freefall](https://github.com/walidboulanouar/freefall) (the open-source, model-agnostic alternative to OpenAI Skydive), incorporating pure-Rust overlay and audio idioms inspired by [colonelpanic8/freefall](https://github.com/colonelpanic8/freefall).

| Capability | OpenAI Skydive | Upstream Freefall (Python + Swift) | **Freefall-RS (Pure Rust)** |
| :--- | :---: | :---: | :---: |
| **Any Model** (OpenAI, Claude, Gemini, DeepSeek, Ollama, OpenRouter, Codex CLI) | No | Yes | **Yes** |
| **Runtime Dependencies** | Closed app | Python 3.11+ `.venv` + ~40 wheels | **Single native binary** |
| **Cross-Platform Clients** (Windows / Linux / macOS) | macOS only | Swift (macOS) + Rust (Win/Linux) | **100% Rust across all 3 OSes** |
| **Local-Only Privacy** (`whisper-local` loopback + Private mode) | No | Yes | **Yes** |
| **MCP Server** (Claude Code, Cursor, Codex integration) | No | Python FastMCP | **Native Rust stdio + HTTP** |
| **Safety Gate & Instant Commands** | Closed | Python + partial Rust | **100% Native Rust** |

---

## Quick Start (Prebuilt Release)

No Rust toolchain or Python installation required.

### 1. Download & Extract

Grab the latest archive for your OS from **[GitHub Releases](https://github.com/43aquarius/freefall-rs/releases)**:

- **Windows**: Download `freefall-windows-x86_64.zip` and extract it (unpacks directly to `freefall.exe`, `freefall-client.exe`, and `start-freefall.bat`).
- **Linux**: Download `freefall-linux-x86_64.tar.gz` and extract it (`tar -xzf freefall-linux-x86_64.tar.gz`).
- **macOS**: Download `freefall-macos-aarch64.tar.gz` (Apple Silicon) or `freefall-macos-x86_64.tar.gz` (Intel) and extract it.

### 2. Try an Offline Dry-Run (No API Key Needed)

```bash
# Instant zero-model command (~1ms, no network)
./freefall run --provider fake:demo --decider local --text "scroll down"

# Full PlannerLoop + SafetyGate dry-run (plans steps, injects nothing)
./freefall run --provider fake:demo --decider local --text "hi"
```

### 3. Run With Your Own Model

Export your provider key (or point to local Ollama / LM Studio / vLLM — no key needed):

```bash
# Examples: pick any vendor:model
export OPENROUTER_API_KEY="sk-or-..."
# or OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY / DEEPSEEK_API_KEY

# Check setup, keys, and local servers
./freefall doctor

# Start the local Brain WebSocket server (ws://127.0.0.1:8765/v1/session)
# On Windows, you can also double-click start-freefall.bat
./freefall serve --provider openrouter:anthropic/claude-haiku-5.5 --decider local
```

Connect the native OS client in another terminal:

```bash
./freefall-client --mode dry-run --text "search for release notes in the browser"
```

---

## Architecture

```mermaid
flowchart LR
    C["OS Client (Rust)<br/>Win WGC/UIA · Linux X11/Wayland · macOS CG/AX"] -->|Binary Frames + Audio| S["Brain WS Server<br/>ws://127.0.0.1:8765/v1/session"]
    S --> R["Change-Gated FrameRing"]
    S --> A["Audio / VAD / STT<br/>whisper-local or Cloud"]
    A --> D{"Fast Decider<br/>Local Heuristic / Decisions API"}
    R --> P["PlannerLoop<br/>OpenAI · Claude · Gemini · Ollama"]
    D --> P
    P -->|Streamed Line-by-Line| G["Safety Gate<br/>freefall-gate + KillSwitch"]
    D --> G
    G -->|Approved Commands| C
    G -->|Guide Annotations| O["Overlay Renderer<br/>Arrows · Boxes · Labels · Pill"]
    M["MCP Server<br/>stdio / Streamable HTTP"] <--> S
```

---

## Core Features

- **Four Operating Modes**:
  - `dry-run` *(default)* — Plans and logs every action without injecting input.
  - `background` — Acts inside the target app via Accessibility/UIA/AT-SPI while your mouse stays free.
  - `drive` — Full keyboard & pointer control with double-`Esc` kill switch and user-takeover pause.
  - `guide` — Explains and draws click-through arrows, boxes, circles, and labels (`freefall-overlay`), never acting.
- **Zero-Latency Instant Commands**: `"scroll down"`, `"next tab"`, `"zoom in"`, `"press cmd+t"`, `"open Safari"`, `"again"` execute locally in ~1 ms without calling an LLM.
- **Streaming Execution & Fast Decider**: Executes each command line the instant it streams out of the planner, while routing bounded judgments (*is this for me?*, *is it done?*, *is it risky?*) to a fast local heuristic or Decisions API.
- **Strict Safety & Privacy by Default**:
  - Hard-blocks dangerous shell text (`sudo`, `rm -rf`, etc.) and requires explicit confirmation for sending, deleting, paying, quitting, or credential entry.
  - Password / secure text fields are redacted fail-closed at the OS client layer.
  - `--stt whisper-local` enforces literal loopback (`127.0.0.1` / `::1`) only, refusing proxies and redirects.
- **Built-In MCP Server**: Expose screen observation, task execution, and gated commands to Claude Code, Cursor, or Codex:
  ```bash
  # Stdio MCP transport
  ./freefall mcp

  # Streamable HTTP on 127.0.0.1:8766 (requires >=32-char Bearer token)
  export FREEFALL_MCP_TOKEN="$(openssl rand -hex 24)"
  ./freefall mcp --http
  ```
- **Six-Clock Telemetry & Replay**: Every run logs observation, transport, inference, dispatch, app response, and feedback latencies to local JSONL (`./freefall replay runs/`).

---

## Workspace Crates (14 Crates, 100% Rust)

| Crate | Purpose |
| :--- | :--- |
| `crates/protocol` | Wire contract matching `protocol/freefall-protocol.v1.json` |
| `crates/brain-pycompat` | Unicode & regex compatibility tables for safety rules |
| `crates/brain-gate` | High-speed deny & key-combo safety gate (verified against parity fixtures) |
| `crates/brain-lines` | Streaming command grammar, key chords, draw commands, element tables |
| `crates/brain-common` | Config, six-clock telemetry, secret redaction, privacy/app-notes, instant commands, FrameRing, routines |
| `crates/brain-providers` | Thin HTTP/SSE LLM adapters (no vendor SDKs), fast deciders, embedded model catalog |
| `crates/brain-audio` | WAV/resampling, adaptive VAD, utterance segmentation, loopback/cloud STT, Dexter `msgpack` pointer lane |
| `crates/brain-runtime` | `PlannerLoop`, prompt builder, `StreamGuard`, `LiveAgent` (Gemini Live / OpenAI Realtime / Qwen), `axum` WS server |
| `crates/freefall-cli` | Unified `freefall` CLI binary (`run`, `serve`, `mcp`, `doctor`, `replay`, `notes`, `bench`, `update`) |
| `crates/overlay` | Pure-Rust Guide-mode ink, arrows, boxes, labels, and companion pill renderer |
| `crates/client-core` | Shared OS client session, consent, disclosure, privacy, and fake test backends |
| `crates/client-windows` | Native Windows client (Windows.Graphics.Capture, UI Automation, `SendInput`, hooks) |
| `crates/client-linux` | Native Linux client (X11/Wayland, AT-SPI, xdg-desktop-portal, PipeWire) |
| `crates/client-macos` | Native macOS client (CoreGraphics, Accessibility, `CGEvent`, Retina scaling) |

---

<details>
<summary><strong>Build from Source (Developers)</strong></summary>

Requires Rust **1.85+** (Edition 2024).

```bash
git clone https://github.com/43aquarius/freefall-rs.git
cd freefall-rs

# Run the full test suite
cargo test -p freefall-protocol -p freefall-pycompat -p freefall-lines -p freefall-gate \
  -p freefall-brain-common -p freefall-brain-providers -p freefall-brain-audio \
  -p freefall-brain-runtime -p freefall-cli -p freefall-overlay -p freefall-macos

# Build optimized release binary
cargo build --release -p freefall-cli
./target/release/freefall version
```

</details>

---

## Credits & License

Licensed under the **[MIT License](LICENSE)**.

Derived from the open-source [walidboulanouar/freefall](https://github.com/walidboulanouar/freefall) project (MIT), with pure-Rust overlay and audio architecture inspired by [colonelpanic8/freefall](https://github.com/colonelpanic8/freefall) (MIT).
