#!/usr/bin/env python3
"""MCP Server exposing Colab Studio (Video, Audio/TTS/Whisper/Demucs, and 3D Asset Generation)."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
from pathlib import Path
import subprocess
import threading
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _ServerClass
except ImportError:
    from mcp.server.fastmcp import FastMCP as _ServerClass

from server import COLAB_BIN, JobManager, StudioHandler, query_colab_usage

mcp = _ServerClass("colab-studio-mcp")
_job_mgr = JobManager()
_web_lock = threading.Lock()
_web_url: str | None = None


@mcp.tool()
def colab_status() -> dict[str, Any]:
    """Get current Colab Studio job status, recent logs, and active remote Colab sessions."""
    snap = _job_mgr.snapshot()
    try:
        res = subprocess.run(
            [COLAB_BIN, "--auth=oauth2", "sessions"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        sessions_text = (res.stdout or res.stderr or "").strip()
    except Exception as exc:
        sessions_text = f"Error checking sessions: {exc}"
    return {
        "status": snap["status"],
        "current_step": snap["current_step"],
        "completed_count": snap["completed_count"],
        "total_count": snap["total_count"],
        "outputs": snap["outputs"],
        "recent_logs": snap["logs"][-40:],
        "colab_sessions": sessions_text,
    }


@mcp.tool()
def colab_usage(auth: str = "oauth2") -> dict[str, Any]:
    """Check Google Colab login status, Compute Units balance, and subscription tier."""
    return query_colab_usage(auth=auth)


@mcp.tool()
def colab_generate_video(
    prompt: str = "",
    notebook_paths: list[str] | None = None,
    model: str = "LTX-Video",
    gpu: str = "L4",
    aspect: str = "16:9",
    resolution: str = "480p",
    duration: int = 4,
    output_dir: str = "~/Downloads",
    auto_stop: bool = True,
) -> dict[str, Any]:
    """Start a Colab video generation job from a text prompt or Frame90/Colab .ipynb file(s).

    Supports automatic GPU queuing on HTTP 503. Poll `colab_status()` for progress and output paths.
    """
    notebooks: list[dict[str, str]] = []
    for p_str in notebook_paths or []:
        p = Path(p_str).expanduser().resolve()
        if not p.exists():
            return {"ok": False, "message": f"Notebook file not found: {p}"}
        notebooks.append({"name": p.name, "content": p.read_text(encoding="utf-8")})

    if not notebooks and not prompt.strip():
        return {"ok": False, "message": "Provide either `prompt` or `notebook_paths`."}

    payload: dict[str, Any] = {
        "notebooks": notebooks,
        "prompt": prompt.strip(),
        "model": model,
        "gpu": gpu,
        "auth": "oauth2",
        "session": "video-studio",
        "outputDir": output_dir,
        "autoStop": auto_stop,
        "autoDownloadMp4": True,
        "chainLastFrame": True,
        "overrideAspect": True,
        "overrideResolution": True,
        "overrideDuration": False,
        "params": {
            "aspect": aspect,
            "resolution": resolution,
            "fps": 24,
            "duration": duration,
        },
    }
    ok, msg = _job_mgr.start_job(payload)
    return {"ok": ok, "message": msg}


@mcp.tool()
def colab_generate_audio(
    mode: str = "tts",
    tts_engine: str = "f5-tts",
    tts_text: str = "",
    local_ref_audio_path: str = "",
    ref_prompt_text: str = "",
    local_media_path: str = "",
    whisper_model: str = "large-v3-turbo",
    language: str = "zh",
    burn_subtitles: bool = False,
    gpu: str = "T4",
    output_dir: str = "~/Downloads",
    auto_stop: bool = True,
) -> dict[str, Any]:
    """Run Audio Studio on Colab: `tts` (f5-tts / cosyvoice / edge-tts), `whisper` (subtitles), or `demucs` (vocal split).

    Poll `colab_status()` for progress and downloaded output file paths.
    """
    payload: dict[str, Any] = {
        "mode": mode,
        "gpu": gpu,
        "auth": "oauth2",
        "session": "video-studio",
        "outputDir": output_dir,
        "autoStop": auto_stop,
        "localMediaPath": local_media_path,
        "localRefAudioPath": local_ref_audio_path,
        "options": {
            "ttsEngine": tts_engine,
            "ttsText": tts_text,
            "refPromptText": ref_prompt_text,
            "whisperModel": whisper_model,
            "language": language,
            "burnSubtitles": burn_subtitles,
        },
    }
    ok, msg = _job_mgr.start_audio_job(payload)
    return {"ok": ok, "message": msg}


@mcp.tool()
def colab_generate_3d(
    engine: str = "hunyuan3d-mv",
    front_image_path: str = "",
    left_image_path: str = "",
    right_image_path: str = "",
    back_image_path: str = "",
    enable_texture: bool = True,
    remove_bg: bool = True,
    gpu: str = "L4",
    output_dir: str = "~/Downloads",
    auto_stop: bool = True,
) -> dict[str, Any]:
    """Generate a 3D .glb asset on Colab using `hunyuan3d-mv`, `hunyuan3d`, or `triposr`.

    Poll `colab_status()` for progress and downloaded `.glb` output paths.
    """
    multiview = {}
    for view, path_val in (
        ("front", front_image_path),
        ("left", left_image_path),
        ("right", right_image_path),
        ("back", back_image_path),
    ):
        if path_val.strip():
            multiview[view] = {"localPath": path_val.strip()}

    payload: dict[str, Any] = {
        "engine": engine,
        "gpu": gpu,
        "auth": "oauth2",
        "session": "video-studio",
        "outputDir": output_dir,
        "autoStop": auto_stop,
        "localImagePath": front_image_path.strip(),
        "multiviewImages": multiview,
        "options": {
            "enableTexture": enable_texture,
            "removeBg": remove_bg,
            "mcResolution": "256",
        },
    }
    ok, msg = _job_mgr.start_3d_job(payload)
    return {"ok": ok, "message": msg}


@mcp.tool()
def colab_stop_session(session: str = "video-studio") -> dict[str, Any]:
    """Stop any active local job and terminate the remote Colab VM session."""
    ok, msg = _job_mgr.request_stop()
    try:
        res = subprocess.run(
            [COLAB_BIN, "--auth=oauth2", "stop", "-s", session],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        stop_out = (res.stdout or res.stderr or "").strip()
    except Exception as exc:
        stop_out = str(exc)
    return {"ok": ok, "message": msg, "colab_stop": stop_out}


@mcp.tool()
def colab_open_web_console(port: int = 8765) -> dict[str, Any]:
    """Start the local Colab Studio Web UI (if not running) and return its URL."""
    global _web_url
    with _web_lock:
        if _web_url is None:
            try:
                httpd = ThreadingHTTPServer(("127.0.0.1", port), StudioHandler)
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                _web_url = f"http://127.0.0.1:{port}"
            except OSError:
                _web_url = f"http://127.0.0.1:{port}"
    return {"ok": True, "url": _web_url}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
