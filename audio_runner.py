"""Colab script generator for Audio, TTS/Voice Cloning, and Whisper Auto-Subtitles."""

from __future__ import annotations

import json
from typing import Any


def build_colab_audio_script(
    mode: str,
    options: dict[str, Any],
    remote_input_path: str,
    remote_ref_audio_path: str,
    output_prefix: str,
    embedded_files: dict[str, str] | None = None,
) -> str:
    """Build a self-contained Python script to run Whisper / TTS / CosyVoice / Demucs on Colab."""
    cfg_json = json.dumps({
        "mode": mode,  # whisper | tts | demucs
        "options": options,
        "remote_input_path": remote_input_path,
        "remote_ref_audio_path": remote_ref_audio_path,
        "embedded_files": embedded_files or {},
        "output_prefix": output_prefix,
    }, ensure_ascii=False, indent=2)

    template = r'''#!/usr/bin/env python3
"""Auto-generated Colab runner for Audio, Dubbing & Auto-Subtitles."""
import asyncio
import base64
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

CONFIG = json.loads(__CONFIG_JSON__)
OUT_DIR = Path("/content/audio_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_coro(coro):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def run_whisper():
    opts = CONFIG["options"]
    model_size = opts.get("whisperModel") or "large-v3-turbo"
    lang = opts.get("language") or "zh"
    burn_subs = bool(opts.get("burnSubtitles", False))
    inp = Path(CONFIG["remote_input_path"])
    if not inp.exists():
        raise FileNotFoundError(f"输入文件不存在: {inp}")

    if globals().get("_COLAB_AUDIO_PKGS") != "whisper":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "faster-whisper", "imageio-ffmpeg"], check=True)
        globals()["_COLAB_AUDIO_PKGS"] = "whisper"

    import torch
    from faster_whisper import WhisperModel
    import imageio_ffmpeg

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Loading faster-whisper ({model_size}) on {device} ({compute_type})...", flush=True)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    lang_arg = None if lang == "auto" else lang
    segments, info = model.transcribe(str(inp), language=lang_arg, vad_filter=True)
    print(f"Detected language: {info.language} (prob={info.language_probability:.2f})", flush=True)

    srt_lines = []
    txt_lines = []
    for i, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if not text:
            continue
        srt_lines.append(f"{i}\n{fmt_srt_time(seg.start)} --> {fmt_srt_time(seg.end)}\n{text}\n")
        txt_lines.append(text)
        print(f"[{fmt_srt_time(seg.start)}] {text}", flush=True)

    prefix = CONFIG["output_prefix"]
    srt_path = OUT_DIR / f"{prefix}.srt"
    txt_path = OUT_DIR / f"{prefix}.txt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
    print(f"Saved SRT: {srt_path}", flush=True)
    print(f"Saved TXT: {txt_path}", flush=True)
    print(f"@@OUTPUT_FILE:{srt_path}", flush=True)
    print(f"@@OUTPUT_FILE:{txt_path}", flush=True)

    if burn_subs and inp.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        sub_mp4 = OUT_DIR / f"{prefix}_subtitled.mp4"
        # Use subtitles filter with absolute path escaped
        srt_escaped = str(srt_path).replace(":", r"\:")
        subprocess.run([
            ffmpeg, "-y", "-i", str(inp),
            "-vf", f"subtitles='{srt_escaped}'",
            "-c:a", "copy", str(sub_mp4)
        ], check=True)
        print(f"Saved Subtitled Video: {sub_mp4}", flush=True)
        print(f"@@OUTPUT_FILE:{sub_mp4}", flush=True)


def run_tts():
    opts = CONFIG["options"]
    engine = opts.get("ttsEngine") or "edge-tts"
    text = str(opts.get("ttsText") or "").strip()
    voice = opts.get("ttsVoice") or "zh-CN-YunxiNeural"
    rate = opts.get("ttsRate") or "+0%"
    if not text:
        raise ValueError("配音文案不能为空")

    prefix = CONFIG["output_prefix"]
    if engine == "f5-tts":
        ref_path = Path(CONFIG["remote_ref_audio_path"]) if CONFIG.get("remote_ref_audio_path") else None
        if not ref_path or not ref_path.exists():
            raise FileNotFoundError("选择 F5-TTS 声音克隆时，请先上传一段 3~12 秒的参考人声音频！")
        if globals().get("_COLAB_AUDIO_PKGS") != "f5tts":
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "f5-tts", "imageio-ffmpeg", "soundfile"], check=True)
            globals()["_COLAB_AUDIO_PKGS"] = "f5tts"

        import imageio_ffmpeg
        clean_ref_wav = OUT_DIR / f"{prefix}_f5_ref.wav"
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([
            ffmpeg_exe, "-y", "-i", str(ref_path),
            "-t", "15", "-ac", "1", "-ar", "24000", "-sample_fmt", "s16",
            str(clean_ref_wav),
        ], check=True)

        prompt_text = str(opts.get("refPromptText") or "").strip()
        out_name = f"{prefix}_f5_cloned.wav"
        out_wav = OUT_DIR / out_name
        cmd = [
            "f5-tts_infer-cli",
            "--model", "F5TTS_v1_Base",
            "--ref_audio", str(clean_ref_wav),
            "--ref_text", prompt_text,
            "--gen_text", text,
            "--output_dir", str(OUT_DIR),
            "--output_file", out_name,
        ]
        print("Running F5-TTS zero-shot cloning ...", flush=True)
        subprocess.run(cmd, check=True)
        if not out_wav.exists():
            cands = sorted(OUT_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            cands = [p for p in cands if p != clean_ref_wav]
            if not cands:
                raise FileNotFoundError("F5-TTS 未生成输出音频")
            out_wav = cands[0]
        print(f"Saved F5-TTS Cloned Audio: {out_wav}", flush=True)
        print(f"@@OUTPUT_FILE:{out_wav}", flush=True)
        return

    if engine == "cosyvoice":
        ref_path = Path(CONFIG["remote_ref_audio_path"]) if CONFIG.get("remote_ref_audio_path") else None
        if not ref_path or not ref_path.exists():
            raise FileNotFoundError("选择 CosyVoice 声音克隆时，请先上传一段 3~10 秒的参考人声音频！")
        if globals().get("_COLAB_AUDIO_PKGS") != "cosyvoice":
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "modelscope", "torchaudio", "soundfile", "imageio-ffmpeg"], check=True)
            if not Path("/content/CosyVoice").exists():
                subprocess.run(["git", "clone", "--recursive", "https://github.com/FunAudioLLM/CosyVoice.git", "/content/CosyVoice"], check=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "/content/CosyVoice/requirements.txt"], check=False)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3"], check=True)
            subprocess.run([
                sys.executable, "-m", "pip", "install", "-q",
                "HyperPyYAML", "hydra-core", "omegaconf", "conformer", "diffusers", "lightning",
                "inflect", "librosa", "onnxruntime", "openai-whisper", "pyworld", "x-transformers",
                "wget", "gdown", "matplotlib", "rich", "pyarrow", "protobuf", "einops",
                "wetext",
            ], check=False)
            globals()["_COLAB_AUDIO_PKGS"] = "cosyvoice"

        sys.path.insert(0, "/content/CosyVoice")
        sys.path.insert(0, "/content/CosyVoice/third_party/Matcha-TTS")
        import imageio_ffmpeg
        import soundfile as sf
        import torch
        import torchaudio

        # Ensure torchaudio.load works cleanly on Colab without TorchCodec errors
        _orig_ta_load = torchaudio.load
        def _safe_ta_load(uri, *args, **kwargs):
            if isinstance(uri, torch.Tensor):
                return uri, 16000
            try:
                data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
                return torch.from_numpy(data.T.copy()), int(sr)
            except Exception:
                return _orig_ta_load(uri, *args, **kwargs)
        torchaudio.load = _safe_ta_load

        prompt_text = str(opts.get("refPromptText") or "").strip()
        clean_ref_wav = OUT_DIR / f"{prefix}_ref_clean.wav"
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        max_dur = "15" if prompt_text else "10"
        subprocess.run([
            ffmpeg_exe, "-y", "-i", str(ref_path),
            "-af", "silenceremove=start_periods=1:start_silence=0.1:start_threshold=-40dB",
            "-t", max_dur, "-ac", "1", "-ar", "24000", "-sample_fmt", "s16",
            str(clean_ref_wav),
        ], check=True)
        if not prompt_text:
            try:
                import whisper
                print("Auto-transcribing reference audio with Whisper ...", flush=True)
                w_model = whisper.load_model("base")
                has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
                tr_kwargs = {"language": "zh", "initial_prompt": "以下是普通话的句子。"} if has_cjk else {}
                prompt_text = (w_model.transcribe(str(clean_ref_wav), **tr_kwargs).get("text") or "").strip()
                del w_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"Auto-transcribed prompt_text: {prompt_text}", flush=True)
            except Exception as exc:
                print(f"Auto-transcribe skipped: {exc}", flush=True)

        from modelscope import snapshot_download
        from cosyvoice.cli.cosyvoice import CosyVoice2

        model_dir = snapshot_download("iic/CosyVoice2-0.5B", local_dir="/content/CosyVoice/pretrained_models/CosyVoice2-0.5B")
        cosyvoice = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=False)
        out_wav = OUT_DIR / f"{prefix}_cloned.wav"
        chunks = []
        if prompt_text:
            gen = cosyvoice.inference_zero_shot(text, prompt_text, str(clean_ref_wav), stream=False)
        else:
            gen = cosyvoice.inference_cross_lingual(text, str(clean_ref_wav), stream=False)
        for out in gen:
            chunks.append(out["tts_speech"])
        merged = torch.cat(chunks, dim=1)
        sf.write(str(out_wav), merged.squeeze(0).cpu().numpy(), cosyvoice.sample_rate)
        print(f"Saved Cloned Audio: {out_wav}", flush=True)
        print(f"@@OUTPUT_FILE:{out_wav}", flush=True)
        return

    # Default: Edge-TTS
    if globals().get("_COLAB_AUDIO_PKGS") != "edge-tts":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "edge-tts"], check=True)
        globals()["_COLAB_AUDIO_PKGS"] = "edge-tts"

    import edge_tts
    out_mp3 = OUT_DIR / f"{prefix}_dub.mp3"
    out_srt = OUT_DIR / f"{prefix}_dub.srt"

    async def _synth():
        comm = edge_tts.Communicate(text, voice=voice, rate=rate)
        submaker = edge_tts.SubMaker()
        with open(out_mp3, "wb") as f:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    submaker.feed(chunk)
        try:
            out_srt.write_text(submaker.get_srt(), encoding="utf-8")
        except Exception:
            pass

    run_coro(_synth())
    print(f"Saved TTS Audio: {out_mp3}", flush=True)
    print(f"@@OUTPUT_FILE:{out_mp3}", flush=True)
    if out_srt.exists() and out_srt.stat().st_size > 0:
        print(f"Saved TTS SRT: {out_srt}", flush=True)
        print(f"@@OUTPUT_FILE:{out_srt}", flush=True)


def run_demucs():
    inp = Path(CONFIG["remote_input_path"])
    if not inp.exists():
        raise FileNotFoundError(f"输入文件不存在: {inp}")
    if globals().get("_COLAB_AUDIO_PKGS") != "demucs":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "demucs", "soundfile", "imageio-ffmpeg"], check=True)
        globals()["_COLAB_AUDIO_PKGS"] = "demucs"

    sep_out = Path("/content/demucs_work")
    sep_out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-o", str(sep_out), str(inp)], check=True)

    prefix = CONFIG["output_prefix"]
    for p in sep_out.rglob("*.wav"):
        dest = OUT_DIR / f"{prefix}_{p.name}"
        dest.write_bytes(p.read_bytes())
        print(f"Saved Stem: {dest}", flush=True)
        print(f"@@OUTPUT_FILE:{dest}", flush=True)


def main():
    # Clean previous audio outputs so only current job files are downloaded
    for old in OUT_DIR.iterdir():
        if old.is_file():
            old.unlink()

    for r_path, b64_str in (CONFIG.get("embedded_files") or {}).items():
        dest = Path(r_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(base64.b64decode(b64_str))
        print(f"Prepared input audio: {dest}", flush=True)

    mode = CONFIG["mode"]
    print(f"=== Audio Studio Mode: {mode} ===", flush=True)
    if mode == "whisper":
        run_whisper()
    elif mode == "tts":
        run_tts()
    elif mode == "demucs":
        run_demucs()
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    print("Audio task finished!", flush=True)


if __name__ == "__main__":
    main()
'''
    return template.replace("__CONFIG_JSON__", json.dumps(cfg_json, ensure_ascii=False))
