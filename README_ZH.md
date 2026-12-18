<div align="center">

# Freefall-RS

**开口即点 —— 100% 纯 Rust 重构的桌面语音与屏幕 Agent**

零 Python 依赖、单二进制、模型无关的跨平台桌面 Agent、Brain WebSocket 服务端与 MCP 服务器，支持 **Windows**、**Linux** 与 **macOS**。

[![CI](https://github.com/43aquarius/freefall-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/43aquarius/freefall-rs/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/43aquarius/freefall-rs?include_prereleases&color=096BFA)](https://github.com/43aquarius/freefall-rs/releases)
[![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[English](README.md) · **简体中文**

</div>

---

## 为什么选择 Freefall-RS？

Freefall-RS 是对 [Freefall](https://github.com/walidboulanouar/freefall)（OpenAI Skydive 开源替代品）的全量纯 Rust 重构版本，并融合了 [colonelpanic8/freefall](https://github.com/colonelpanic8/freefall) 在纯 Rust 屏幕引导与音频处理方面的设计思路。

| 特性对比 | OpenAI Skydive | 原版 Freefall (Python + Swift) | **Freefall-RS（纯 Rust）** |
| :--- | :---: | :---: | :---: |
| **任意模型支持**（OpenAI / Claude / Gemini / DeepSeek / Ollama / OpenRouter / Codex CLI） | 不支持 | 支持 | **支持** |
| **运行时依赖** | 闭源客户端 | Python 3.11+ `.venv` + 40+ wheel | **原生单二进制，开箱即用** |
| **三端原生客户端**（Windows / Linux / macOS） | 仅 macOS | Swift（macOS）+ Rust（Win/Linux） | **三端 100% 纯 Rust** |
| **本地隐私保护**（`whisper-local` 仅回环 + Private 模式） | 不支持 | 支持 | **支持** |
| **内置 MCP Server**（接入 Claude Code / Cursor / Codex） | 不支持 | Python FastMCP | **原生 Rust stdio + HTTP** |
| **安全门与零延迟瞬时指令** | 闭源 | Python + 部分 Rust | **100% 原生 Rust** |

---

## 快速上手（预编译 Release，无需安装 Rust/Python）

### 1. 下载并解压

前往 **[GitHub Releases](https://github.com/43aquarius/freefall-rs/releases)** 下载对应系统的压缩包：

- **Windows**：下载 `freefall-windows-x86_64.zip` 并解压，内含 `freefall.exe`、`freefall-client.exe` 和一键启动脚本 `start-freefall.bat`。
- **Linux**：下载 `freefall-linux-x86_64.tar.gz` 并解压（`tar -xzf freefall-linux-x86_64.tar.gz`）。
- **macOS**：下载 `freefall-macos-aarch64.tar.gz`（Apple Silicon）或 `freefall-macos-x86_64.tar.gz`（Intel）并解压。

### 2. 离线 Dry-Run 体验（无需 API Key）

```bash
# 零模型瞬时指令（~1ms，不走网络）
./freefall run --provider fake:demo --decider local --text "scroll down"

# 完整 PlannerLoop + 安全门 Dry-Run（仅规划动作，不注入真实键鼠）
./freefall run --provider fake:demo --decider local --text "hi"
```

### 3. 接入你自己的模型

配置任意模型商 API Key（或直接连本地 Ollama / LM Studio / vLLM，无需 Key）：

```bash
export OPENROUTER_API_KEY="sk-or-..."
# 也支持 OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY / DEEPSEEK_API_KEY

# 检查配置、密钥与本地服务状态
./freefall doctor

# 启动本地 Brain WebSocket 服务端（Windows 可直接双击 start-freefall.bat）
./freefall serve --provider openrouter:anthropic/claude-haiku-5.5 --decider local
```

在另一个终端启动对应平台的原生客户端：

```bash
./freefall-client --mode dry-run --text "在浏览器里搜索最新文档"
```

---

## 系统架构

```mermaid
flowchart LR
    C["原生客户端 (Rust)<br/>Win WGC/UIA · Linux X11/Wayland · macOS CG/AX"] -->|二进制视频帧 + 音频| S["Brain WS 服务端<br/>ws://127.0.0.1:8765/v1/session"]
    S --> R["变化门控帧环 FrameRing"]
    S --> A["音频 / VAD / STT<br/>whisper-local 或云端"]
    A --> D{"快速决策器<br/>本地启发式 / Decisions API"}
    R --> P["PlannerLoop 流式规划<br/>OpenAI · Claude · Gemini · Ollama"]
    D --> P
    P -->|逐行流式输出| G["安全门 Safety Gate<br/>freefall-gate + 双 Esc 急停"]
    D --> G
    G -->|通过审批的动作| C
    G -->|引导标注指令| O["Overlay 渲染器<br/>箭头 · 方框 · 标签 · 状态胶囊"]
    M["MCP Server<br/>stdio / Streamable HTTP"] <--> S
```

---

## 核心特性

- **四种工作模式**：
  - `dry-run` *（默认）* — 只规划并打印预期动作，不触发真实输入。
  - `background` — 通过无障碍树（UIA / AT-SPI / AX）在后台操作目标应用，不抢占你的鼠标指针。
  - `drive` — 完整键鼠操控，支持连按两次 `Esc` 急停，用户触碰键鼠自动暂停。
  - `guide` — 在屏幕上绘制箭头、框选、圆圈与文字说明（`freefall-overlay`），绝不代为点击。
- **零延迟本地瞬时指令**：`"scroll down"`、`"next tab"`、`"zoom in"`、`"press cmd+t"`、`"open Safari"`、`"again"` 等常见指令约 1 ms 内本地直出，不消耗 Token。
- **流式逐行执行 + 快慢双模型**：大模型边输出命令行边过安全门执行；是否对我说话、步骤是否完成、动作是否高危等有界判断交给本地启发式或轻量决策 API。
- **默认安全与隐私隔离**：
  - 硬拦截危险终端命令（`sudo`、`rm -rf` 等）；发送消息、删除文件、付款、退出应用或输入凭据强制二次确认。
  - 密码框在 OS 客户端层即 fail-closed 屏蔽，绝不上传至 Brain。
  - `--stt whisper-local` 严格限定字面回环地址（`127.0.0.1` / `::1`），拒绝代理与重定向。
- **原生 MCP Server**：直接接入 Claude Code、Cursor、Codex 等外部 Agent：
  ```bash
  # Stdio 模式
  ./freefall mcp

  # Streamable HTTP 模式（监听 127.0.0.1:8766，强制 >=32 位 Bearer 令牌）
  export FREEFALL_MCP_TOKEN="$(openssl rand -hex 24)"
  ./freefall mcp --http
  ```
- **六时钟遥测与回放**：自动记录观察、传输、推理、分发、应用响应、反馈六段耗时到本地 JSONL，执行 `./freefall replay runs/` 查看完整耗时表。

---

## Workspace 结构（14 个纯 Rust Crate）

| Crate | 职责 |
| :--- | :--- |
| `crates/protocol` | 与 `protocol/freefall-protocol.v1.json` 对齐的通信协议契约 |
| `crates/brain-pycompat` | 安全门正则与 Unicode 兼容表 |
| `crates/brain-gate` | 高速危险文本与快捷键安全门（全量对齐基准测试） |
| `crates/brain-lines` | 流式命令行语法、快捷键组合、屏幕绘制指令与元素表 |
| `crates/brain-common` | 配置、六时钟遥测、密钥脱敏、隐私/应用笔记、瞬时指令、帧环、例程 |
| `crates/brain-providers` | 无厂商 SDK 的薄 HTTP/SSE 模型适配层、快速决策器与内嵌模型目录 |
| `crates/brain-audio` | WAV 重采样、自适应 VAD、语句切分、本地/云端 STT、Dexter `msgpack` 指针通道 |
| `crates/brain-runtime` | `PlannerLoop`、Prompt 构建、`StreamGuard`、`LiveAgent` 与 `axum` WS 服务端 |
| `crates/freefall-cli` | 统一 `freefall` 单二进制入口（`run`/`serve`/`mcp`/`doctor`/`replay`/`notes`/`bench`/`update`） |
| `crates/overlay` | 纯 Rust 引导模式画笔（箭头/方框/圆圈/标签）与状态胶囊渲染器 |
| `crates/client-core` | 跨平台客户端会话、授权确认、隐私围栏与离线 Mock 后端 |
| `crates/client-windows` | Windows 原生客户端（WGC 截屏、UIA、SendInput、全局钩子） |
| `crates/client-linux` | Linux 原生客户端（X11/Wayland、AT-SPI、Portal、PipeWire） |
| `crates/client-macos` | macOS 原生客户端（CoreGraphics、Accessibility、CGEvent、Retina 适配） |

---

<details>
<summary><strong>从源码编译（开发者）</strong></summary>

需要 Rust **1.85+**（Edition 2024）。

```bash
git clone https://github.com/43aquarius/freefall-rs.git
cd freefall-rs

# 运行全量测试
cargo test -p freefall-protocol -p freefall-pycompat -p freefall-lines -p freefall-gate \
  -p freefall-brain-common -p freefall-brain-providers -p freefall-brain-audio \
  -p freefall-brain-runtime -p freefall-cli -p freefall-overlay -p freefall-macos

# 编译发布版单二进制
cargo build --release -p freefall-cli
./target/release/freefall version
```

</details>

---

## 致谢与协议

本项目采用 **[MIT License](LICENSE)** 开源。

核心架构与协议源自 [walidboulanouar/freefall](https://github.com/walidboulanouar/freefall)（MIT），纯 Rust 引导覆盖层与音频处理借鉴了 [colonelpanic8/freefall](https://github.com/colonelpanic8/freefall)（MIT）。
