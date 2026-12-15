#!/usr/bin/env python3
"""Local Web Server for Colab Video Studio (one-click multi-.ipynb queue runner)."""

from __future__ import annotations

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from audio_runner import build_colab_audio_script
from blueprint_runner import build_colab_render_script, extract_blueprint
from model3d_runner import build_colab_3d_script

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")


class JobManager:
    """Thread-safe manager for sequential Colab notebook queue execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status: str = "idle"  # idle | running | done | error | stopped
        self.current_step: str = ""
        self.completed_count: int = 0
        self.total_count: int = 0
        self.logs: list[str] = []
        self.downloaded_files: list[str] = []
        self.active_proc: subprocess.Popen[str] | None = None
        self.stop_requested: bool = False
        self.session_name: str = ""
        self.auth_mode: str = "adc"

    def append_log(self, line: str) -> None:
        clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", line)
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{ts}] {clean}")
            if len(self.logs) > 2000:
                self.logs = self.logs[-2000:]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self.status,
                "currentStep": self.current_step,
                "completedCount": self.completed_count,
                "totalCount": self.total_count,
                "logs": list(self.logs),
                "downloadedFiles": list(self.downloaded_files),
                "sessionName": self.session_name,
            }

    def start_job(self, payload: dict[str, Any]) -> tuple[bool, str]:
        with self._lock:
            if self.status == "running":
                return False, "当前已有任务正在运行，请等待完成或先停止。"
            notebooks = payload.get("notebooks") or []
            params = payload.get("params") or {}
            if not notebooks:
                prompt_text = str(params.get("prompt") or "").strip() if isinstance(params, dict) else ""
                if not prompt_text:
                    return False, "队列为空且未填写提示词：请导入 .ipynb 文件，或填写提示词直接生成。"
                notebooks = [{"type": "prompt", "name": "prompt_task_01", "prompt": prompt_text}]
                payload["notebooks"] = notebooks

            self.status = "running"
            self.current_step = "初始化任务..."
            self.completed_count = 0
            self.total_count = len(notebooks)
            self.logs = []
            self.downloaded_files = []
            self.stop_requested = False
            self.session_name = (payload.get("session") or "video-studio").strip()
            self.auth_mode = (payload.get("auth") or "adc").strip()

        t = threading.Thread(target=self._run_worker, args=(payload,), daemon=True)
        t.start()
        return True, "已启动排队任务"

    def start_audio_job(self, payload: dict[str, Any]) -> tuple[bool, str]:
        mode = str(payload.get("mode") or "whisper").strip()
        options = payload.get("options") or {}
        if mode in ("whisper", "demucs"):
            has_file = bool(payload.get("mediaFile") or str(payload.get("localMediaPath") or "").strip())
            if not has_file:
                return False, "请先选择媒体文件或填写本地文件路径。"
        if mode == "tts" and not str(options.get("ttsText") or "").strip():
            return False, "请输入需要配音的文案。"

        with self._lock:
            if self.status == "running":
                return False, "当前已有任务正在运行，请等待完成或先停止。"
            self.status = "running"
            self.current_step = "初始化音频/字幕任务..."
            self.completed_count = 0
            self.total_count = 1
            self.logs = []
            self.downloaded_files = []
            self.stop_requested = False
            self.session_name = (payload.get("session") or "video-studio").strip()
            self.auth_mode = (payload.get("auth") or "oauth2").strip()

        t = threading.Thread(target=self._run_audio_worker, args=(payload,), daemon=True)
        t.start()
        return True, "已启动音频/字幕任务"

    def _run_audio_worker(self, payload: dict[str, Any]) -> None:
        gpu = (payload.get("gpu") or "T4").strip()
        auth = self.auth_mode
        session = self.session_name
        auto_stop = bool(payload.get("autoStop", True))
        mode = str(payload.get("mode") or "whisper").strip()
        options = payload.get("options") or {}
        output_dir = Path(os.path.expanduser(payload.get("outputDir") or "~/Downloads")).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = RUNS_DIR / f"{run_stamp}_audio_{session}"
        run_dir.mkdir(parents=True, exist_ok=True)

        auth_flag = f"--auth={auth}"
        vm_created = False
        try:
            with self._lock:
                self.current_step = f"正在申请 Colab VM ({gpu})..."
            new_cmd = [COLAB_BIN, auth_flag, "new", "-s", session]
            if gpu.upper() != "CPU":
                new_cmd.extend(["--gpu", gpu])
            rc = self._create_session_with_retry(new_cmd)
            if rc != 0:
                raise RuntimeError(f"创建 Colab 会话失败 (exit={rc})")
            vm_created = True

            embedded_files: dict[str, str] = {}
            remote_dir_ready = False

            def _stage_and_upload(file_obj: Any, local_path_str: str, fallback_name: str) -> str:
                nonlocal remote_dir_ready
                local_src: Path | None = None
                if local_path_str.strip():
                    cand = Path(os.path.expanduser(local_path_str.strip())).resolve()
                    if not cand.exists():
                        raise FileNotFoundError(f"找不到本地文件: {cand}")
                    local_src = cand
                elif isinstance(file_obj, dict) and file_obj.get("dataUrl"):
                    fname = Path(str(file_obj.get("name") or fallback_name)).name
                    data_url = str(file_obj.get("dataUrl") or "")
                    b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
                    local_src = run_dir / fname
                    local_src.write_bytes(base64.b64decode(b64_part))
                if not local_src:
                    return ""
                remote_dest = f"/content/audio_inputs/{local_src.name}"
                # Embed files <= 20 MB directly in the exec script to avoid Colab /api/contents/ upload 500 errors
                if local_src.stat().st_size <= 20 * 1024 * 1024:
                    embedded_files[remote_dest] = base64.b64encode(local_src.read_bytes()).decode("ascii")
                    self.append_log(f"已内嵌输入文件 ({local_src.name}) 到执行脚本，跳过 colab upload")
                    return remote_dest

                if not remote_dir_ready:
                    try:
                        subprocess.run(
                            [COLAB_BIN, auth_flag, "exec", "-s", session],
                            input="import os; os.makedirs('/content/audio_inputs', exist_ok=True); os.makedirs('/content/audio_outputs', exist_ok=True)\n",
                            text=True,
                            capture_output=True,
                            timeout=30,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        self.append_log("[WARN] 创建远程目录超时，继续尝试上传...")
                    remote_dir_ready = True

                with self._lock:
                    self.current_step = f"正在上传大文件: {local_src.name}..."
                up_rc = self._upload_with_retry(auth_flag, session, str(local_src), remote_dest)
                if up_rc != 0:
                    raise RuntimeError(f"上传 {local_src.name} 失败 (exit={up_rc})")
                return remote_dest

            remote_input = _stage_and_upload(payload.get("mediaFile"), str(payload.get("localMediaPath") or ""), "input.mp4")
            remote_ref = _stage_and_upload(payload.get("refAudioFile"), str(payload.get("localRefAudioPath") or ""), "ref_voice.wav")
            out_prefix = Path(remote_input).stem if remote_input else f"audio_{run_stamp}"

            with self._lock:
                self.current_step = f"正在 Colab 上执行 ({mode})..."
            script_src = build_colab_audio_script(
                mode=mode,
                options=options,
                remote_input_path=remote_input,
                remote_ref_audio_path=remote_ref,
                output_prefix=out_prefix,
                embedded_files=embedded_files,
            )
            script_path = run_dir / f"run_audio_{mode}.py"
            script_path.write_text(script_src, encoding="utf-8")
            rc = self._exec_with_retry([COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(script_path)])
            if rc != 0:
                raise RuntimeError(f"执行音频任务失败 (exit={rc})")

            with self._lock:
                self.current_step = "正在下载生成结果..."
            out_paths = self._extract_output_markers()
            if not out_paths:
                ls_res = subprocess.run(
                    [COLAB_BIN, auth_flag, "ls", "-s", session, "/content/audio_outputs"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ls_res.returncode == 0:
                    for line in ls_res.stdout.splitlines():
                        for tok in line.strip().split():
                            if tok.lower().endswith((".srt", ".txt", ".mp3", ".wav", ".mp4")):
                                out_paths.append(f"/content/audio_outputs/{tok}" if not tok.startswith("/") else tok)
            for remote_p in out_paths:
                local_p = output_dir / f"{run_stamp}_{Path(remote_p).name}"
                self._download_with_retry(auth_flag, session, remote_p, local_p)

            if not self.stop_requested:
                with self._lock:
                    self.completed_count = 1
                    self.status = "done"
                    self.current_step = "音频/字幕任务已完成"
                self.append_log("音频/字幕任务全部完成！")
        except Exception as exc:
            if not self.stop_requested:
                with self._lock:
                    self.status = "error"
                    self.current_step = f"出错: {exc}"
                self.append_log(f"[ERROR] {exc}")
        finally:
            if vm_created and auto_stop and not self.stop_requested:
                self.append_log("正在释放 Colab VM (colab stop)...")
                self._run_cmd([COLAB_BIN, auth_flag, "stop", "-s", session])

    def start_3d_job(self, payload: dict[str, Any]) -> tuple[bool, str]:
        engine = str(payload.get("engine") or "triposr").strip()
        if engine == "hunyuan3d-mv":
            mv = payload.get("multiviewImages") or {}
            has_any = any(
                isinstance(v, dict) and (v.get("dataUrl") or str(v.get("localPath") or "").strip())
                for v in mv.values()
            )
            if not has_any:
                return False, "多视角 3D 生成请至少上传或填写一张正面参考图。"
        else:
            has_img = bool(payload.get("imageFile") or str(payload.get("localImagePath") or "").strip())
            if not has_img:
                return False, "请先选择一张参考图片或填写本地图片路径。"
        with self._lock:
            if self.status == "running":
                return False, "当前已有任务正在运行，请等待完成或先停止。"
            self.status = "running"
            self.current_step = "初始化 3D 资产生成任务..."
            self.completed_count = 0
            self.total_count = 1
            self.logs = []
            self.downloaded_files = []
            self.stop_requested = False
            self.session_name = (payload.get("session") or "video-studio").strip()
            self.auth_mode = (payload.get("auth") or "oauth2").strip()

        t = threading.Thread(target=self._run_3d_worker, args=(payload,), daemon=True)
        t.start()
        return True, "已启动 3D 资产生成任务"

    def _run_3d_worker(self, payload: dict[str, Any]) -> None:
        gpu = (payload.get("gpu") or "L4").strip()
        auth = self.auth_mode
        session = self.session_name
        auto_stop = bool(payload.get("autoStop", True))
        engine = str(payload.get("engine") or "triposr").strip()
        options = payload.get("options") or {}
        output_dir = Path(os.path.expanduser(payload.get("outputDir") or "~/Downloads")).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = RUNS_DIR / f"{run_stamp}_3d_{session}"
        run_dir.mkdir(parents=True, exist_ok=True)

        auth_flag = f"--auth={auth}"
        vm_created = False
        try:
            with self._lock:
                self.current_step = f"正在申请 Colab VM ({gpu})..."
            new_cmd = [COLAB_BIN, auth_flag, "new", "-s", session]
            if gpu.upper() != "CPU":
                new_cmd.extend(["--gpu", gpu])
            rc = self._create_session_with_retry(new_cmd)
            if rc != 0:
                raise RuntimeError(f"创建 Colab 会话失败 (exit={rc})")
            vm_created = True

            remote_img = ""
            remote_mv: dict[str, str] = {}
            embedded_files: dict[str, str] = {}
            out_prefix = "asset"

            if engine == "hunyuan3d-mv":
                mv = payload.get("multiviewImages") or {}
                for view_key in ("front", "left", "right", "back"):
                    v_obj = mv.get(view_key)
                    if not isinstance(v_obj, dict):
                        continue
                    v_local: Path | None = None
                    lp = str(v_obj.get("localPath") or "").strip()
                    if lp:
                        cand = Path(os.path.expanduser(lp)).resolve()
                        if not cand.exists():
                            raise FileNotFoundError(f"找不到 {view_key} 视角图片: {cand}")
                        v_local = cand
                    elif v_obj.get("dataUrl"):
                        fname = Path(str(v_obj.get("name") or f"{view_key}.png")).name
                        data_url = str(v_obj.get("dataUrl") or "")
                        b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
                        v_local = run_dir / f"mv_{view_key}_{fname}"
                        v_local.write_bytes(base64.b64decode(b64_part))
                    if v_local:
                        if out_prefix == "asset":
                            out_prefix = v_local.stem
                        r_path = f"/content/3d_inputs/{view_key}_{v_local.name}"
                        embedded_files[r_path] = base64.b64encode(v_local.read_bytes()).decode("ascii")
                        remote_mv[view_key] = r_path
                if not remote_mv:
                    raise RuntimeError("未提供有效的多视角图片")
            else:
                local_src: Path | None = None
                local_img_str = str(payload.get("localImagePath") or "").strip()
                if local_img_str:
                    cand = Path(os.path.expanduser(local_img_str)).resolve()
                    if not cand.exists():
                        raise FileNotFoundError(f"找不到本地图片: {cand}")
                    local_src = cand
                elif isinstance(payload.get("imageFile"), dict) and payload["imageFile"].get("dataUrl"):
                    fname = Path(str(payload["imageFile"].get("name") or "input.png")).name
                    data_url = str(payload["imageFile"].get("dataUrl") or "")
                    b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
                    local_src = run_dir / fname
                    local_src.write_bytes(base64.b64decode(b64_part))
                if not local_src:
                    raise RuntimeError("未提供有效的输入图片")

                out_prefix = local_src.stem
                remote_img = f"/content/3d_inputs/{local_src.name}"
                embedded_files[remote_img] = base64.b64encode(local_src.read_bytes()).decode("ascii")

            with self._lock:
                self.current_step = f"正在 Colab 上生成 3D 资产 ({engine})..."
            script_src = build_colab_3d_script(
                engine=engine,
                options=options,
                remote_image_path=remote_img,
                output_prefix=out_prefix,
                remote_multiview_paths=remote_mv,
                embedded_files=embedded_files,
            )
            script_path = run_dir / f"run_3d_{engine}.py"
            script_path.write_text(script_src, encoding="utf-8")
            rc = self._exec_with_retry([COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(script_path)])
            if rc != 0:
                raise RuntimeError(f"执行 3D 生成失败 (exit={rc})")

            with self._lock:
                self.current_step = "正在下载生成的 3D 模型..."
            out_paths = self._extract_output_markers()
            if not out_paths:
                ls_res = subprocess.run(
                    [COLAB_BIN, auth_flag, "ls", "-s", session, "/content/3d_outputs"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ls_res.returncode == 0:
                    for line in ls_res.stdout.splitlines():
                        for tok in line.strip().split():
                            if tok.lower().endswith((".glb", ".obj", ".png", ".mp4")):
                                out_paths.append(f"/content/3d_outputs/{tok}" if not tok.startswith("/") else tok)
            for remote_p in out_paths:
                local_p = output_dir / f"{run_stamp}_{Path(remote_p).name}"
                self._download_with_retry(auth_flag, session, remote_p, local_p)

            if not self.stop_requested:
                with self._lock:
                    self.completed_count = 1
                    self.status = "done"
                    self.current_step = "3D 资产生成已完成"
                self.append_log("3D 资产生成全部完成！")
        except Exception as exc:
            if not self.stop_requested:
                with self._lock:
                    self.status = "error"
                    self.current_step = f"出错: {exc}"
                self.append_log(f"[ERROR] {exc}")
        finally:
            if vm_created and auto_stop and not self.stop_requested:
                self.append_log("正在释放 Colab VM (colab stop)...")
                self._run_cmd([COLAB_BIN, auth_flag, "stop", "-s", session])

    def request_stop(self) -> tuple[bool, str]:
        with self._lock:
            self.stop_requested = True
            proc = self.active_proc
            session = self.session_name
            auth = self.auth_mode
        self.append_log("收到停止指令，正在终止当前进程并释放 Colab VM...")
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except OSError:
                    pass
        if session:
            cmd = [COLAB_BIN, f"--auth={auth}", "stop", "-s", session]
            try:
                subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=False)
                self.append_log(f"已执行 colab stop -s {session}")
            except subprocess.TimeoutExpired:
                self.append_log(f"[WARN] colab stop -s {session} 超时，请稍后重试或检查网络")
        with self._lock:
            if self.status == "running":
                self.status = "stopped"
                self.current_step = "已手动停止"
        return True, "已发送停止并释放 VM 指令"

    def _extract_output_markers(self) -> list[str]:
        found: list[str] = []
        with self._lock:
            logs_copy = list(self.logs)
        for line in logs_copy:
            m = re.search(r"@@OUTPUT_FILE:(/\S+)", line)
            if m and m.group(1) not in found:
                found.append(m.group(1))
        return found

    def _run_cmd(self, cmd: list[str]) -> int:
        self.append_log(f"$ {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self.active_proc = proc
        assert proc.stdout is not None
        for line in proc.stdout:
            self.append_log(line.rstrip("\n"))
        rc = proc.wait()
        with self._lock:
            self.active_proc = None
        return rc

    def _upload_with_retry(self, auth_flag: str, session: str, local_path: str, remote_path: str, retries: int = 3) -> int:
        for attempt in range(1, retries + 1):
            if self.stop_requested:
                return 1
            rc = self._run_cmd([COLAB_BIN, auth_flag, "upload", "-s", session, local_path, remote_path])
            if rc == 0:
                return 0
            if attempt < retries:
                self.append_log(f"上传失败，{2 * attempt} 秒后第 {attempt + 1} 次重试: {Path(local_path).name}")
                time.sleep(2 * attempt)
        return 1

    def _exec_with_retry(self, cmd: list[str], retries: int = 3) -> int:
        net_errs = (
            "WebSocketConnectionClosedException",
            "Connection was lost",
            "ConnectionResetError",
            "RemoteDisconnected",
            "SSLEOFError",
            "ProtocolError",
            "Connection aborted",
        )
        for attempt in range(1, retries + 1):
            if self.stop_requested:
                return 1
            start_idx = len(self.logs)
            rc = self._run_cmd(cmd)
            if rc == 0:
                return 0
            recent = "\n".join(self.logs[start_idx:])
            if any(k in recent for k in net_errs) and attempt < retries:
                self.append_log(f"检测到 Colab WebSocket/网络瞬断，{3 * attempt} 秒后第 {attempt + 1} 次重试执行...")
                time.sleep(3 * attempt)
                continue
            return rc
        return 1

    def _create_session_with_retry(self, cmd: list[str], max_attempts: int = 20) -> int:
        net_errs = ("ConnectionResetError", "ProtocolError", "ConnectionError", "Connection aborted")
        busy_errs = (
            "HTTP 503",
            "temporarily unavailable",
            "Allocation refused",
            "precondition failed",
            "capacity for this runtime",
        )
        net_failures = 0
        for attempt in range(1, max_attempts + 1):
            if self.stop_requested:
                return 1
            start_idx = len(self.logs)
            rc = self._run_cmd(cmd)
            if rc == 0:
                return 0
            recent = "\n".join(self.logs[start_idx:])
            is_net_reset = any(k in recent for k in net_errs)
            is_gpu_busy = any(k in recent for k in busy_errs)
            if not (is_net_reset or is_gpu_busy) or attempt >= max_attempts:
                return rc

            if is_net_reset:
                net_failures += 1
                if net_failures > 5 and not is_gpu_busy:
                    return rc
                wait_sec = min(10, 2 * net_failures)
                self.append_log(f"检测到网络握手瞬断，{wait_sec} 秒后第 {attempt + 1}/{max_attempts} 次重试连接 Colab...")
            else:
                wait_sec = 30
                self.append_log(f"当前 GPU 暂无余量，已加入自动排队：{wait_sec} 秒后进行第 {attempt + 1}/{max_attempts} 次抢占（可随时点击停止取消）...")

            with self._lock:
                self.current_step = f"GPU 自动排队中（第 {attempt + 1}/{max_attempts} 次，等待 {wait_sec}s）..."
            for _ in range(wait_sec):
                if self.stop_requested:
                    return 1
                time.sleep(1)
        return 1

    def _run_worker(self, payload: dict[str, Any]) -> None:
        gpu = (payload.get("gpu") or "L4").strip()
        auth = self.auth_mode
        session = self.session_name
        auto_stop = bool(payload.get("autoStop", True))
        auto_download_mp4 = bool(payload.get("autoDownloadMp4", True))
        chain_last_frame = bool(payload.get("chainLastFrame", True))
        auto_merge = bool(payload.get("autoMerge", True))
        output_dir = Path(os.path.expanduser(payload.get("outputDir") or "~/Downloads")).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        notebooks = payload.get("notebooks") or []

        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = RUNS_DIR / f"{run_stamp}_{session}"
        run_dir.mkdir(parents=True, exist_ok=True)

        auth_flag = f"--auth={auth}"
        vm_created = False
        try:
            with self._lock:
                self.current_step = f"正在申请 Colab VM ({gpu})..."
            new_cmd = [COLAB_BIN, auth_flag, "new", "-s", session]
            if gpu.upper() != "CPU":
                new_cmd.extend(["--gpu", gpu])
            rc = self._create_session_with_retry(new_cmd)
            if rc != 0:
                raise RuntimeError(f"创建 Colab 会话失败 (exit={rc})，请检查授权或 GPU 配额。")
            vm_created = True

            # Record existing mp4 files before running
            before_mp4 = set()
            if auto_download_mp4:
                before_mp4 = self._list_remote_mp4(auth_flag, session)

            # Step 0: Upload reference images to /content/outputs/assets/
            step0_images = payload.get("step0Images") or []
            if step0_images:
                with self._lock:
                    self.current_step = f"Step 0: 正在上传 {len(step0_images)} 张参考图片到 Colab..."
                self.append_log(f"=== Step 0: 上传 {len(step0_images)} 张参考图片到 /content/outputs/assets/ ===")
                mkdir_proc = subprocess.run(
                    [COLAB_BIN, auth_flag, "exec", "-s", session],
                    input="import os; os.makedirs('/content/outputs/assets', exist_ok=True)\n",
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if mkdir_proc.returncode != 0:
                    self.append_log(f"[WARN] 创建 outputs/assets 目录返回: {mkdir_proc.stderr.strip()}")
                assets_local_dir = run_dir / "step0_assets"
                assets_local_dir.mkdir(parents=True, exist_ok=True)
                for img_item in step0_images:
                    img_name = Path(str(img_item.get("name") or "ref.png")).name
                    data_url = str(img_item.get("dataUrl") or "")
                    b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
                    if not b64_part:
                        continue
                    local_img = assets_local_dir / img_name
                    local_img.write_bytes(base64.b64decode(b64_part))
                    up_rc = self._upload_with_retry(auth_flag, session, str(local_img), f"/content/outputs/assets/{img_name}")
                    if up_rc != 0:
                        raise RuntimeError(f"Step 0 上传图片 {img_name} 失败 (exit={up_rc})")
                    self.append_log(f"[Step 0] 已上传: /content/outputs/assets/{img_name}")

            env_args: list[str] = []
            params = payload.get("params") or {}
            if isinstance(params, dict):
                aspect = str(params.get("aspect") or "16:9")
                res = str(params.get("resolution") or "720p")
                fps = str(params.get("fps") or "24")
                duration = str(params.get("duration") or "5")
                size_map = {
                    ("16:9", "480p"): (854, 480),
                    ("16:9", "720p"): (1280, 720),
                    ("16:9", "1080p"): (1920, 1080),
                    ("9:16", "480p"): (480, 854),
                    ("9:16", "720p"): (720, 1280),
                    ("9:16", "1080p"): (1080, 1920),
                    ("1:1", "480p"): (480, 480),
                    ("1:1", "720p"): (720, 720),
                    ("1:1", "1080p"): (1080, 1080),
                    ("4:3", "480p"): (640, 480),
                    ("4:3", "720p"): (960, 720),
                    ("4:3", "1080p"): (1440, 1080),
                }
                w, h = size_map.get((aspect, res), (1280, 720))
                pairs = [
                    ("VIDEO_ASPECT", aspect),
                    ("VIDEO_RES", res),
                    ("VIDEO_WIDTH", str(w)),
                    ("VIDEO_HEIGHT", str(h)),
                    ("VIDEO_FPS", fps),
                    ("VIDEO_DURATION", duration),
                ]
                if params.get("seed"):
                    pairs.append(("VIDEO_SEED", str(params["seed"]).strip()))
                if params.get("prompt"):
                    pairs.append(("VIDEO_PROMPT", str(params["prompt"]).strip()))
                if params.get("negPrompt"):
                    pairs.append(("VIDEO_NEG_PROMPT", str(params["negPrompt"]).strip()))
                for k, v in pairs:
                    env_args.extend(["--env", f"{k}={v}"])

            downloaded_remote_names: set[str] = set()
            rendered_remote_outputs: list[str] = []
            selected_model = str(payload.get("model") or "Wan2.1-T2V-1.3B").strip()
            for idx, nb in enumerate(notebooks, start=1):
                if self.stop_requested:
                    break
                is_prompt_task = nb.get("type") == "prompt"
                raw_name = str(nb.get("name") or f"task_{idx}").strip()

                with self._lock:
                    self.current_step = f"正在执行 ({idx}/{len(notebooks)}): {raw_name}"
                self.append_log(f"=== 开始执行任务 {idx}/{len(notebooks)}: {raw_name} ===")

                if is_prompt_task:
                    task_params = dict(params) if isinstance(params, dict) else {}
                    if nb.get("prompt"):
                        task_params["prompt"] = str(nb["prompt"]).strip()
                    prompt_bp = {
                        "project_meta": {"title": raw_name},
                        "shot_execution_list": [{
                            "shot_id": "S01",
                            "beat_tag": raw_name,
                            "duration_sec": float(task_params.get("duration") or 5),
                            "visual_prompt": task_params.get("prompt") or "",
                            "dialogue_script": "",
                        }],
                    }
                    remote_out = f"/content/output_{idx:02d}_prompt.mp4"
                    self.append_log(f"纯提示词出片模式 | 使用模型: {selected_model}")
                    script_src = build_colab_render_script(
                        blueprint=prompt_bp,
                        model=selected_model,
                        param_mode="use_panel",
                        params=task_params,
                        output_remote_path=remote_out,
                        use_prev_last_frame=(chain_last_frame and idx > 1),
                        save_last_frame_path="/content/outputs/assets/prev_last_frame.png" if chain_last_frame else "",
                    )
                    script_path = run_dir / f"render_prompt_{idx:02d}.py"
                    script_path.write_text(script_src, encoding="utf-8")
                    exec_cmd = [COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(script_path)]
                    rc = self._run_cmd(exec_cmd)
                    if rc != 0:
                        raise RuntimeError(f"执行 {raw_name} 失败 (exit={rc})")
                    rendered_remote_outputs.append(remote_out)
                    if auto_download_mp4:
                        local_target = output_dir / f"{run_stamp}_{Path(remote_out).name}"
                        if self._download_with_retry(auth_flag, session, remote_out, local_target):
                            downloaded_remote_names.add(Path(remote_out).name)
                    with self._lock:
                        self.completed_count = idx
                    continue

                name = Path(raw_name if raw_name.lower().endswith(".ipynb") else raw_name + ".ipynb").name
                nb_content = nb.get("content") or "{}"
                nb_path = run_dir / name
                nb_path.write_text(nb_content, encoding="utf-8")

                param_mode = nb.get("paramMode") or "use_panel"
                param_overrides = nb.get("paramOverrides") if isinstance(nb.get("paramOverrides"), dict) else None
                blueprint = extract_blueprint(nb_content)

                if blueprint is not None:
                    remote_out = f"/content/output_{idx:02d}_{Path(name).stem}.mp4"
                    self.append_log(f"检测到 Frame90 施工蓝图，使用模型: {selected_model} | 覆盖选项: {param_overrides or param_mode}")
                    script_src = build_colab_render_script(
                        blueprint=blueprint,
                        model=selected_model,
                        param_mode=param_mode,
                        params=params if isinstance(params, dict) else {},
                        output_remote_path=remote_out,
                        param_overrides=param_overrides,
                        use_prev_last_frame=(chain_last_frame and idx > 1),
                        save_last_frame_path="/content/outputs/assets/prev_last_frame.png" if chain_last_frame else "",
                    )
                    script_path = run_dir / f"render_blueprint_{idx:02d}.py"
                    script_path.write_text(script_src, encoding="utf-8")
                    exec_cmd = [COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(script_path)]
                elif param_overrides is not None:
                    filtered_env: list[str] = []
                    for i_env in range(0, len(env_args), 2):
                        kv = env_args[i_env + 1]
                        key = kv.split("=", 1)[0]
                        if key == "VIDEO_ASPECT" and not param_overrides.get("aspect", True):
                            continue
                        if key in ("VIDEO_RES", "VIDEO_WIDTH", "VIDEO_HEIGHT") and not param_overrides.get("resolution", True):
                            continue
                        if key == "VIDEO_DURATION" and not param_overrides.get("duration", True):
                            continue
                        filtered_env.extend([env_args[i_env], kv])
                    self.append_log(f"参数策略: 按勾选项注入 (--env 项数: {len(filtered_env)//2})")
                    exec_cmd = [COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(nb_path), *filtered_env]
                elif param_mode == "keep_notebook":
                    self.append_log("参数策略: 保留笔记本原有参数（不注入面板参数）")
                    exec_cmd = [COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(nb_path)]
                else:
                    self.append_log("参数策略: 使用面板参数（通过 --env 注入）")
                    exec_cmd = [COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(nb_path), *env_args]
                rc = self._run_cmd(exec_cmd)
                if rc != 0:
                    raise RuntimeError(f"执行 {name} 失败 (exit={rc})")

                if blueprint is not None:
                    rendered_remote_outputs.append(remote_out)
                if blueprint is not None and auto_download_mp4:
                    local_target = output_dir / f"{run_stamp}_{Path(remote_out).name}"
                    if self._download_with_retry(auth_flag, session, remote_out, local_target):
                        downloaded_remote_names.add(Path(remote_out).name)

                out_nb = run_dir / f"{nb_path.stem}_output.ipynb"
                if out_nb.exists():
                    dest_nb = output_dir / out_nb.name
                    shutil.copy2(out_nb, dest_nb)
                    with self._lock:
                        self.downloaded_files.append(str(dest_nb))
                    self.append_log(f"已保存输出笔记本: {dest_nb}")

                with self._lock:
                    self.completed_count = idx

            if auto_merge and len(rendered_remote_outputs) > 1 and not self.stop_requested:
                with self._lock:
                    self.current_step = "正在自动合并多段视频为完整成片..."
                self.append_log(f"=== 自动合并 {len(rendered_remote_outputs)} 段视频 ===")
                merge_script = run_dir / "merge_all.py"
                merge_remote = "/content/full_merged.mp4"
                merge_script.write_text(
                    "import imageio_ffmpeg, subprocess\n"
                    "from pathlib import Path\n"
                    f"files = {json.dumps(rendered_remote_outputs)}\n"
                    "txt = Path('/content/frame90_work/merge_all.txt')\n"
                    "txt.parent.mkdir(parents=True, exist_ok=True)\n"
                    "txt.write_text('\\n'.join(f\"file '{p}'\" for p in files), encoding='utf-8')\n"
                    "ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()\n"
                    f"subprocess.run([ffmpeg, '-y', '-f', 'concat', '-safe', '0', '-i', str(txt), '-c', 'copy', '{merge_remote}'], check=True)\n"
                    f"print('Merged all segments to {merge_remote}', flush=True)\n",
                    encoding="utf-8",
                )
                m_rc = self._run_cmd([COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(merge_script)])
                if m_rc == 0:
                    local_merged = output_dir / f"{run_stamp}_full_merged.mp4"
                    if self._download_with_retry(auth_flag, session, merge_remote, local_merged):
                        downloaded_remote_names.add("full_merged.mp4")

            if auto_download_mp4 and not self.stop_requested:
                with self._lock:
                    self.current_step = "正在检查并下载剩余视频文件..."
                after_mp4 = self._list_remote_mp4(auth_flag, session)
                new_mp4s = sorted((after_mp4 - before_mp4) - downloaded_remote_names)
                for remote_name in new_mp4s:
                    remote_path = f"/content/{remote_name}" if not remote_name.startswith("/") else remote_name
                    local_target = output_dir / f"{run_stamp}_{Path(remote_name).name}"
                    self._download_with_retry(auth_flag, session, remote_path, local_target)

            if not self.stop_requested:
                with self._lock:
                    self.status = "done"
                    self.current_step = "全部队列任务已完成"
                self.append_log("全部排队任务执行完成！")
        except Exception as exc:
            if not self.stop_requested:
                with self._lock:
                    self.status = "error"
                    self.current_step = f"出错: {exc}"
                self.append_log(f"[ERROR] {exc}")
        finally:
            if vm_created and auto_stop and not self.stop_requested:
                self.append_log("正在释放 Colab VM (colab stop)...")
                self._run_cmd([COLAB_BIN, auth_flag, "stop", "-s", session])

    def start_3d_job(self, payload: dict[str, Any]) -> tuple[bool, str]:
        engine = str(payload.get("engine") or "triposr").strip()
        if engine == "hunyuan3d-mv":
            mv = payload.get("multiviewImages") or {}
            has_any = any(
                isinstance(v, dict) and (v.get("dataUrl") or str(v.get("localPath") or "").strip())
                for v in mv.values()
            )
            if not has_any:
                return False, "多视角 3D 生成请至少上传或填写一张正面参考图。"
        else:
            has_img = bool(payload.get("imageFile") or str(payload.get("localImagePath") or "").strip())
            if not has_img:
                return False, "请先选择一张参考图片或填写本地图片路径。"
        with self._lock:
            if self.status == "running":
                return False, "当前已有任务正在运行，请等待完成或先停止。"
            self.status = "running"
            self.current_step = "初始化 3D 资产生成任务..."
            self.completed_count = 0
            self.total_count = 1
            self.logs = []
            self.downloaded_files = []
            self.stop_requested = False
            self.session_name = (payload.get("session") or "video-studio").strip()
            self.auth_mode = (payload.get("auth") or "oauth2").strip()

        t = threading.Thread(target=self._run_3d_worker, args=(payload,), daemon=True)
        t.start()
        return True, "已启动 3D 资产生成任务"

    def _run_3d_worker(self, payload: dict[str, Any]) -> None:
        gpu = (payload.get("gpu") or "L4").strip()
        auth = self.auth_mode
        session = self.session_name
        auto_stop = bool(payload.get("autoStop", True))
        engine = str(payload.get("engine") or "triposr").strip()
        options = payload.get("options") or {}
        output_dir = Path(os.path.expanduser(payload.get("outputDir") or "~/Downloads")).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = RUNS_DIR / f"{run_stamp}_3d_{session}"
        run_dir.mkdir(parents=True, exist_ok=True)

        auth_flag = f"--auth={auth}"
        vm_created = False
        try:
            with self._lock:
                self.current_step = f"正在申请 Colab VM ({gpu})..."
            new_cmd = [COLAB_BIN, auth_flag, "new", "-s", session]
            if gpu.upper() != "CPU":
                new_cmd.extend(["--gpu", gpu])
            rc = self._create_session_with_retry(new_cmd)
            if rc != 0:
                raise RuntimeError(f"创建 Colab 会话失败 (exit={rc})")
            vm_created = True

            remote_img = ""
            remote_mv: dict[str, str] = {}
            embedded_files: dict[str, str] = {}
            out_prefix = "asset"

            if engine == "hunyuan3d-mv":
                mv = payload.get("multiviewImages") or {}
                for view_key in ("front", "left", "right", "back"):
                    v_obj = mv.get(view_key)
                    if not isinstance(v_obj, dict):
                        continue
                    v_local: Path | None = None
                    lp = str(v_obj.get("localPath") or "").strip()
                    if lp:
                        cand = Path(os.path.expanduser(lp)).resolve()
                        if not cand.exists():
                            raise FileNotFoundError(f"找不到 {view_key} 视角图片: {cand}")
                        v_local = cand
                    elif v_obj.get("dataUrl"):
                        fname = Path(str(v_obj.get("name") or f"{view_key}.png")).name
                        data_url = str(v_obj.get("dataUrl") or "")
                        b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
                        v_local = run_dir / f"mv_{view_key}_{fname}"
                        v_local.write_bytes(base64.b64decode(b64_part))
                    if v_local:
                        if out_prefix == "asset":
                            out_prefix = v_local.stem
                        r_path = f"/content/3d_inputs/{view_key}_{v_local.name}"
                        embedded_files[r_path] = base64.b64encode(v_local.read_bytes()).decode("ascii")
                        remote_mv[view_key] = r_path
                if not remote_mv:
                    raise RuntimeError("未提供有效的多视角图片")
            else:
                local_src: Path | None = None
                local_img_str = str(payload.get("localImagePath") or "").strip()
                if local_img_str:
                    cand = Path(os.path.expanduser(local_img_str)).resolve()
                    if not cand.exists():
                        raise FileNotFoundError(f"找不到本地图片: {cand}")
                    local_src = cand
                elif isinstance(payload.get("imageFile"), dict) and payload["imageFile"].get("dataUrl"):
                    fname = Path(str(payload["imageFile"].get("name") or "input.png")).name
                    data_url = str(payload["imageFile"].get("dataUrl") or "")
                    b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
                    local_src = run_dir / fname
                    local_src.write_bytes(base64.b64decode(b64_part))
                if not local_src:
                    raise RuntimeError("未提供有效的输入图片")

                out_prefix = local_src.stem
                remote_img = f"/content/3d_inputs/{local_src.name}"
                embedded_files[remote_img] = base64.b64encode(local_src.read_bytes()).decode("ascii")

            with self._lock:
                self.current_step = f"正在 Colab 上生成 3D 资产 ({engine})..."
            script_src = build_colab_3d_script(
                engine=engine,
                options=options,
                remote_image_path=remote_img,
                output_prefix=out_prefix,
                remote_multiview_paths=remote_mv,
                embedded_files=embedded_files,
            )
            script_path = run_dir / f"run_3d_{engine}.py"
            script_path.write_text(script_src, encoding="utf-8")
            rc = self._exec_with_retry([COLAB_BIN, auth_flag, "exec", "--timeout", "0", "-s", session, "-f", str(script_path)])
            if rc != 0:
                raise RuntimeError(f"执行 3D 生成失败 (exit={rc})")

            with self._lock:
                self.current_step = "正在下载生成的 3D 模型..."
            out_paths = self._extract_output_markers()
            if not out_paths:
                ls_res = subprocess.run(
                    [COLAB_BIN, auth_flag, "ls", "-s", session, "/content/3d_outputs"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ls_res.returncode == 0:
                    for line in ls_res.stdout.splitlines():
                        for tok in line.strip().split():
                            if tok.lower().endswith((".glb", ".obj", ".png", ".mp4")):
                                out_paths.append(f"/content/3d_outputs/{tok}" if not tok.startswith("/") else tok)
            for remote_p in out_paths:
                local_p = output_dir / f"{run_stamp}_{Path(remote_p).name}"
                self._download_with_retry(auth_flag, session, remote_p, local_p)

            if not self.stop_requested:
                with self._lock:
                    self.completed_count = 1
                    self.status = "done"
                    self.current_step = "3D 资产生成已完成"
                self.append_log("3D 资产生成全部完成！")
        except Exception as exc:
            if not self.stop_requested:
                with self._lock:
                    self.status = "error"
                    self.current_step = f"出错: {exc}"
                self.append_log(f"[ERROR] {exc}")
        finally:
            if vm_created and auto_stop and not self.stop_requested:
                self.append_log("正在释放 Colab VM (colab stop)...")
                self._run_cmd([COLAB_BIN, auth_flag, "stop", "-s", session])

    def _download_with_retry(self, auth_flag: str, session: str, remote_path: str, local_target: Path, retries: int = 3) -> bool:
        for attempt in range(1, retries + 1):
            if self.stop_requested:
                return False
            dl_rc = self._run_cmd([COLAB_BIN, auth_flag, "download", "-s", session, remote_path, str(local_target)])
            if dl_rc == 0 and local_target.exists():
                with self._lock:
                    self.downloaded_files.append(str(local_target))
                self.append_log(f"已下载视频: {local_target}")
                return True
            if attempt < retries:
                self.append_log(f"下载失败，{3 * attempt} 秒后第 {attempt + 1} 次重试: {remote_path}")
                time.sleep(3 * attempt)
        self.append_log(f"[WARN] 多次重试后仍未能下载: {remote_path}")
        return False

    def _list_remote_mp4(self, auth_flag: str, session: str) -> set[str]:
        res = subprocess.run(
            [COLAB_BIN, auth_flag, "ls", "-s", session, "/content"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return set()
        found = set()
        for line in res.stdout.splitlines():
            for token in line.strip().split():
                if token.lower().endswith((".mp4", ".mov", ".webm", ".mkv")):
                    found.add(token)
        return found


JOB_MANAGER = JobManager()


def query_colab_usage(auth: str) -> dict[str, Any]:
    proc = subprocess.run(
        [COLAB_BIN, f"--auth={auth}", "usage"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return {"ok": False, "loggedIn": False, "email": None, "error": out.strip() or f"exit {proc.returncode}"}
    bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", out, re.I)
    rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", out, re.I)
    assign = re.search(r"Active assignments:\s*([0-9]+)", out, re.I)

    email = None
    who = subprocess.run(
        [COLAB_BIN, f"--auth={auth}", "whoami"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if who.returncode == 0:
        m_email = re.search(r"Email:\s*(\S+)", who.stdout or "", re.I)
        if m_email:
            email = m_email.group(1).strip()

    return {
        "ok": True,
        "loggedIn": True,
        "email": email,
        "balance": float(bal.group(1)) if bal else None,
        "rate": float(rate.group(1)) if rate else None,
        "assignments": int(assign.group(1)) if assign else None,
        "raw": out.strip(),
    }


class LoginManager:
    """Manages interactive OAuth2 / ADC login from the local web UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _cleanup(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass
        self._proc = None

    def start_login(self, auth: str) -> dict[str, Any]:
        if auth == "adc":
            gcloud = shutil.which("gcloud")
            if not gcloud:
                return {
                    "ok": False,
                    "error": "未检测到 gcloud CLI，请切换为 oauth2 方式登录，或先安装 Google Cloud SDK。",
                }
            cmd = [
                gcloud,
                "auth",
                "application-default",
                "login",
                "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory",
            ]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {
                "ok": True,
                "mode": "adc_browser",
                "message": "已拉起 gcloud 浏览器授权，请在浏览器完成后点击「刷新实时余额」。",
            }

        # OAuth2 remote copy-paste flow via `colab --auth=oauth2 usage`
        with self._lock:
            self._cleanup()
            proc = subprocess.Popen(
                [COLAB_BIN, "--auth=oauth2", "usage"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._proc = proc

        assert proc.stdout is not None
        lines: list[str] = []
        auth_url: str | None = None
        deadline = time.time() + 12.0
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line.strip())
            m = re.search(r"(https://accounts\.google\.com/\S+)", line)
            if m:
                auth_url = m.group(1)
                break
            if "Enter the authorization code" in line or "Current balance:" in line:
                break

        if auth_url:
            return {"ok": True, "mode": "oauth2_code", "authUrl": auth_url}

        joined = "\n".join(lines)
        if "Current balance:" in joined:
            with self._lock:
                self._cleanup()
            return {"ok": True, "mode": "already_logged_in", "message": "已处于登录状态"}

        with self._lock:
            self._cleanup()
        return {"ok": False, "error": joined or "未能获取授权链接"}

    def submit_code(self, code: str) -> dict[str, Any]:
        code = code.strip()
        if not code:
            return {"ok": False, "error": "授权码不能为空"}
        with self._lock:
            proc = self._proc
        if not proc or proc.poll() is not None or not proc.stdin:
            return {"ok": False, "error": "登录会话已过期，请重新点击「登录 Colab」"}
        try:
            proc.stdin.write(code + "\n")
            proc.stdin.flush()
            out, _ = proc.communicate(timeout=20)
        except Exception as exc:
            with self._lock:
                self._cleanup()
            return {"ok": False, "error": f"提交授权码失败: {exc}"}
        with self._lock:
            self._proc = None
        if proc.returncode == 0:
            return {"ok": True, "message": "登录成功！", "raw": (out or "").strip()}
        return {"ok": False, "error": (out or "").strip() or f"登录失败 (exit={proc.returncode})"}


LOGIN_MANAGER = LoginManager()


class StudioHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/index.html"):
            html_path = BASE_DIR / "index.html"
            if not html_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "index.html not found")
                return
            data = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path.startswith("/api/usage"):
            auth = "oauth2" if "auth=oauth2" in self.path else "adc"
            try:
                self._send_json(HTTPStatus.OK, query_colab_usage(auth))
            except Exception as exc:
                self._send_json(HTTPStatus.OK, {"ok": False, "error": str(exc)})
            return

        if self.path == "/api/status":
            self._send_json(HTTPStatus.OK, JOB_MANAGER.snapshot())
            return

        if self.path.startswith("/api/file"):
            qs = parse_qs(urlparse(self.path).query)
            req_path = (qs.get("path") or [""])[0]
            if not req_path:
                self.send_error(HTTPStatus.BAD_REQUEST, "Missing path")
                return
            target = Path(os.path.expanduser(req_path)).resolve()
            if not target.exists() or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            if target.suffix.lower() not in (".glb", ".obj", ".png", ".jpg", ".mp4", ".wav", ".mp3", ".srt", ".txt"):
                self.send_error(HTTPStatus.FORBIDDEN, "Unsupported file type")
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON"})
            return

        if self.path == "/api/start":
            ok, msg = JOB_MANAGER.start_job(payload)
            self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
            return

        if self.path == "/api/audio/start":
            ok, msg = JOB_MANAGER.start_audio_job(payload)
            self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
            return

        if self.path == "/api/3d/start":
            ok, msg = JOB_MANAGER.start_3d_job(payload)
            self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
            return

        if self.path == "/api/save-image":
            out_dir = Path(os.path.expanduser(str(payload.get("outputDir") or "~/Downloads"))).resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            fname = Path(str(payload.get("filename") or "render.png")).name
            if not fname.lower().endswith(".png"):
                fname += ".png"
            data_url = str(payload.get("dataUrl") or "")
            b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
            if not b64_part:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Empty image data"})
                return
            dest = out_dir / fname
            dest.write_bytes(base64.b64decode(b64_part))
            with JOB_MANAGER._lock:
                if str(dest) not in JOB_MANAGER.downloaded_files:
                    JOB_MANAGER.downloaded_files.append(str(dest))
            JOB_MANAGER.append_log(f"已保存 3D 渲染图: {dest}")
            self._send_json(HTTPStatus.OK, {"ok": True, "path": str(dest)})
            return

        if self.path == "/api/stop":
            ok, msg = JOB_MANAGER.request_stop()
            self._send_json(HTTPStatus.OK, {"ok": ok, "message": msg})
            return

        if self.path == "/api/login/start":
            auth = (payload.get("auth") or "oauth2").strip()
            res = LOGIN_MANAGER.start_login(auth)
            self._send_json(HTTPStatus.OK, res)
            return

        if self.path == "/api/login/code":
            res = LOGIN_MANAGER.submit_code(payload.get("code") or "")
            self._send_json(HTTPStatus.OK, res)
            return

        if self.path == "/api/logout":
            proc = subprocess.run(
                [COLAB_BIN, "logout"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            self._send_json(HTTPStatus.OK, {"ok": proc.returncode == 0, "message": (proc.stdout or proc.stderr or "已退出登录").strip()})
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Video Studio local web server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Colab Video Studio listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
