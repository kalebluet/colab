# Colab Studio MCP & Web Console

[![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![MCP Compatible](https://img.shields.io/badge/MCP-1.x-green.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**中文简介** | [English](#english-overview) | [中文详细调优指南 (USAGE_GUIDE.md)](./USAGE_GUIDE.md)

## 中文简介

**Colab Studio** 是一个基于 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) 构建的 **MCP Server + 本地 Web 综合控制台**，让你可以在本地通过 AI 客户端（Claude Desktop / Cursor / Antigravity 等）或浏览器界面，一键调度 **Google Colab 云端 GPU（T4 / L4 / A100）** 完成以下多模态生成任务，并自动把成片下载到本地 `~/Downloads`：

1. **AI 视频生成**：支持纯文字提示词、图生视频（I2V）、以及多 `.ipynb` / [Frame90](https://frame90.andthen.site/) 施工蓝图排队出片（集成 `LTX-Video`、`CogVideoX-2B/5B`、`Wan2.1-T2V-1.3B/14B`、`Wan2.1-I2V-14B`），支持 Step 0 参考图下发、可选段间尾帧接力与模型分辨率约束。
2. **音频、声音克隆与自动字幕**：支持 `F5-TTS` / `CosyVoice2-0.5B` 零样本声音克隆、`Edge-TTS` 多音色配音、`Whisper` 语音识别与字幕烧录、`Demucs` 人声伴奏分离。
3. **带贴图 3D 资产生成**：支持 `Hunyuan3D-2mv`（多视角融合）、`Hunyuan3D-2`（单图）、`TripoSR`，支持 `Hunyuan3DPaintPipeline` 高清贴图烘焙导出 `.glb`，并在 Web 端内置 Three.js 3D 预览与多角度渲染出图。
4. **高可用机制**：内置 **GPU 算力无余量自动排队**（遇 `HTTP 503` 每 30 秒自动重试，最多 20 次）、WebSocket 瞬断自动重连、以及将 `<= 20 MB` 输入文件直接内嵌执行脚本（规避 Colab `upload 500` 报错）。

### 中文快速开始

1. 安装 `google-colab-cli` 并完成一次 Google 账号登录授权：
   ```bash
   uv tool install git+https://github.com/googlecolab/google-colab-cli
   colab --auth=oauth2 login
   ```
2. **作为 MCP Server 接入**（推荐，填入你的 MCP 客户端配置）：
   ```json
   {
     "mcpServers": {
       "colab-studio": {
         "command": "uvx",
         "args": ["--from", "git+https://github.com/kalebluet/colab", "colab-studio-mcp"]
       }
     }
   }
   ```
3. **作为本地 Web 控制台启动**：
   ```bash
   uvx --from git+https://github.com/kalebluet/colab colab-studio-web
   ```
   启动后浏览器访问 `http://127.0.0.1:8765`。更多参数调优与排错请见 [USAGE_GUIDE.md](./USAGE_GUIDE.md)。

---

## English Overview

**Colab Studio** bridges your local AI agents (via **MCP**) or browser (via **Local Web Console**) to **Google Colab GPUs (T4 / L4 / A100)** using [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) — enabling zero-setup remote execution for:

1. **AI Video Generation**: Text-to-Video, Image-to-Video, and multi-`.ipynb` / [Frame90](https://frame90.andthen.site/) blueprint queuing (`LTX-Video`, `CogVideoX-2B/5B`, `Wan2.1-T2V-1.3B/14B`, `Wan2.1-I2V-14B`) with automatic Step 0 reference image staging and optional last-frame chaining.
2. **Audio, Voice Cloning & Auto-Subtitles**: Zero-shot voice cloning (`F5-TTS`, `CosyVoice2-0.5B`), fast multi-voice TTS (`Edge-TTS`), `Whisper` speech-to-SRT with optional subtitle burn-in, and `Demucs` vocal/accompaniment separation.
3. **Textured 3D Asset Generation**: Single-view & multi-view Image-to-3D (`Hunyuan3D-2mv`, `Hunyuan3D-2`, `TripoSR`) with `Hunyuan3DPaintPipeline` high-res texture baking and a built-in Three.js WebGL preview/snapshot renderer.

---

## Architecture

```text
┌─────────────────────────────┐      stdio (MCP)       ┌──────────────────────────┐
│  Claude / Cursor / Agy      │ ─────────────────────▶ │  mcp_server.py (FastMCP) │
└─────────────────────────────┘                        └────────────┬─────────────┘
                                                                    │
┌─────────────────────────────┐      HTTP (:8765)      ┌────────────▼─────────────┐
│  Browser (Web Console UI)   │ ─────────────────────▶ │  server.py (JobManager)  │
└─────────────────────────────┘                        └────────────┬─────────────┘
                                                                    │ subprocess
                                                       ┌────────────▼─────────────┐
                                                       │  google-colab-cli (OAuth)│
                                                       └────────────┬─────────────┘
                                                                    │
                                                       ┌────────────▼─────────────┐
                                                       │ Google Colab GPU (T4/L4) │
                                                       └──────────────────────────┘
```

- **Local-First & Credential-Safe**: Runs on your machine using your own `colab` OAuth2 session. Outputs (`.mp4`, `.wav`, `.mp3`, `.srt`, `.glb`) are downloaded directly to your local `~/Downloads` (or custom `output_dir`).
- **Resilient Execution**:
  - **Auto-Queue on GPU Busy**: Automatically queues and retries every `30s` (up to `20` attempts) when Colab returns `HTTP 503` / `Allocation refused`.
  - **WebSocket & Upload Resilience**: Retries transient `Connection was lost` / `WebSocketConnectionClosedException` drops, and embeds input images/audio (`<= 20 MB`) directly into the execution script to avoid Jupyter `/api/contents/` upload 500 errors.

---

## Prerequisites

1. **Python 3.10+** and [`uv`](https://docs.astral.sh/uv/) (recommended).
2. **Install `google-colab-cli`**:
   ```bash
   uv tool install git+https://github.com/googlecolab/google-colab-cli
   ```
3. **Authenticate with Google Colab** (must be done once on your machine):
   ```bash
   colab --auth=oauth2 login
   ```
   Verify your account and Compute Units:
   ```bash
   colab --auth=oauth2 usage
   ```

---

## Quick Start

### Option 1: Use as an MCP Server

Add to your MCP client config (Claude Desktop, Cursor, Antigravity, etc.):

```json
{
  "mcpServers": {
    "colab-studio": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/kalebluet/colab",
        "colab-studio-mcp"
      ]
    }
  }
}
```

Or run from a local clone:

```json
{
  "mcpServers": {
    "colab-studio": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/colab-video-studio",
        "--with",
        "mcp>=1.2.0,<2",
        "python",
        "mcp_server.py"
      ]
    }
  }
}
```

### Option 2: Use as a Local Web Console

Run via `uvx`:
```bash
uvx --from git+https://github.com/kalebluet/colab colab-studio-web
```

Or run locally:
```bash
python3 server.py --host 127.0.0.1 --port 8765
```
Open `http://127.0.0.1:8765` in your browser.

---

## MCP Tool Reference

| Tool | Description | Key Parameters |
| :--- | :--- | :--- |
| `colab_usage` | Check Colab OAuth2 login status, Compute Units balance, and subscription tier. | `auth="oauth2"` |
| `colab_status` | Get current job state (`idle`/`running`/`done`/`error`/`stopped`), step progress, recent logs, outputs, and active remote VMs. | *(none)* |
| `colab_generate_video` | Start a video job from a text prompt or `.ipynb` blueprint(s). | `prompt`, `notebook_paths`, `model="LTX-Video"`, `gpu="L4"`, `aspect="16:9"`, `resolution="480p"`, `duration=4`, `output_dir="~/Downloads"`, `auto_stop=True` |
| `colab_generate_audio` | Run TTS/voice cloning, Whisper subtitles, or Demucs vocal separation. | `mode="tts"` (`tts`\|`whisper`\|`demucs`), `tts_engine="f5-tts"` (`f5-tts`\|`cosyvoice`\|`edge-tts`), `tts_text`, `local_ref_audio_path`, `ref_prompt_text`, `local_media_path`, `whisper_model="large-v3-turbo"`, `language="zh"`, `burn_subtitles=False`, `gpu="T4"`, `output_dir="~/Downloads"`, `auto_stop=True` |
| `colab_generate_3d` | Generate a `.glb` 3D asset (with optional PBR/albedo texture baking). | `engine="hunyuan3d-mv"` (`hunyuan3d-mv`\|`hunyuan3d`\|`triposr`), `front_image_path`, `left_image_path`, `right_image_path`, `back_image_path`, `enable_texture=True`, `remove_bg=True`, `gpu="L4"`, `output_dir="~/Downloads"`, `auto_stop=True` |
| `colab_stop_session` | Request immediate stop of the local job (including GPU queue) and run `colab stop`. | `session="video-studio"` |
| `colab_open_web_console` | Start the local Web Console in the background if not running and return `http://127.0.0.1:<port>`. | `port=8765` |

---

## GPU & Model Compatibility Matrix

| Task / Model | T4 (15GB VRAM / 12.7GB RAM) | L4 (22.5GB VRAM / 53GB RAM) | A100 (40GB+ VRAM) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Video: `LTX-Video`** | Not recommended (CPU RAM OOM) | **Recommended** | Supported | Best speed/quality balance; supports T2V & I2V |
| **Video: `CogVideoX-2B` / `5B`** | Not recommended (CPU RAM OOM) | **Recommended** | Supported | `5B` supports I2V |
| **Video: `Wan2.1-T2V-1.3B`** | Tight | **Recommended** | Supported | Lightweight T2V |
| **Video: `Wan2.1-T2V/I2V-14B`** | OOM | OOM (22.5GB insufficient) | **Required** | High VRAM requirement |
| **Audio: `F5-TTS` / `Whisper` / `Demucs`** | **Recommended** | Supported | Supported | Fast & low memory |
| **Audio: `CosyVoice2-0.5B`** | **Recommended** | Supported | Supported | Pins `transformers==4.51.3` automatically |
| **3D: `Hunyuan3D-2mv` / `2` (+Texture)** | Tight | **Recommended** | Supported | Compiles `custom_rasterizer` & `differentiable_renderer` on first run |
| **3D: `TripoSR`** | Supported | Supported | Supported | Fast vertex-colored mesh |

---

## License

MIT
