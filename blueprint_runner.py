"""Blueprint detection and Colab render script generator for Frame90 .ipynb files."""

from __future__ import annotations

import json
import re
from typing import Any

SIZE_MAP: dict[tuple[str, str], tuple[int, int]] = {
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


def extract_blueprint(nb_text: str) -> dict[str, Any] | None:
    """Return parsed BLUEPRINT_RAW dict if the notebook is a Frame90 blueprint without active inference."""
    try:
        nb = json.loads(nb_text)
    except Exception:
        return None
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return None

    code_sources = []
    for c in cells:
        if c.get("cell_type") == "code":
            src = c.get("source", "")
            code_sources.append("".join(src) if isinstance(src, list) else str(src))
    full_code = "\n".join(code_sources)

    if "BLUEPRINT_RAW" not in full_code:
        return None
    is_dry_run = bool(re.search(r"\bDRY_RUN\s*=\s*True\b", full_code))
    has_active_video_pipe = any(
        k in full_code
        for k in (
            "WanPipeline",
            "WanImageToVideoPipeline",
            "CogVideoXPipeline",
            "CogVideoXImageToVideoPipeline",
            "LTXPipeline",
            "LTXImageToVideoPipeline",
            "HunyuanVideoPipeline",
            "MochiPipeline",
            "moviepy",
        )
    )
    if has_active_video_pipe and not is_dry_run:
        return None

    m = re.search(r'BLUEPRINT_RAW\s*=\s*(".*?")\s*\n', full_code, re.DOTALL)
    if not m:
        return None
    try:
        raw_str = json.loads(m.group(1))
        bp = json.loads(raw_str)
        if isinstance(bp, dict) and "shot_execution_list" in bp:
            return bp
    except Exception:
        return None
    return None


def _detect_blueprint_aspect(bp: dict[str, Any], fallback: str) -> str:
    shots = bp.get("shot_execution_list") or []
    text = " ".join(str(s.get("visual_prompt") or "") for s in shots)
    for ratio in ("9:16", "16:9", "1:1", "4:3"):
        if ratio in text:
            return ratio
    return fallback


def build_colab_render_script(
    blueprint: dict[str, Any],
    model: str,
    param_mode: str,
    params: dict[str, Any],
    output_remote_path: str,
    param_overrides: dict[str, bool] | None = None,
    use_prev_last_frame: bool = False,
    save_last_frame_path: str = "/content/outputs/assets/prev_last_frame.png",
    prefer_t2v_first_segment: bool = True,
) -> str:
    """Build a self-contained Python script to render a Frame90 blueprint on Colab (T2V & I2V)."""
    panel_aspect = str(params.get("aspect") or "16:9")
    panel_res = str(params.get("resolution") or "720p")
    fps = int(params.get("fps") or 24)
    panel_duration = float(params.get("duration") or 10)
    seed_val = str(params.get("seed") or "").strip()
    panel_prompt = str(params.get("prompt") or "").strip()
    panel_neg = str(params.get("negPrompt") or "blurry, distorted, low quality, watermark").strip()

    use_blueprint_specs = param_mode in ("keep_notebook", "keep_blueprint")
    if isinstance(param_overrides, dict):
        use_panel_aspect = bool(param_overrides.get("aspect", not use_blueprint_specs))
        use_panel_res = bool(param_overrides.get("resolution", True))
        use_panel_dur = bool(param_overrides.get("duration", not use_blueprint_specs))
    else:
        use_panel_aspect = not use_blueprint_specs
        use_panel_res = True
        use_panel_dur = not use_blueprint_specs

    aspect = panel_aspect if use_panel_aspect else _detect_blueprint_aspect(blueprint, panel_aspect)
    res = panel_res if use_panel_res else "720p"
    width, height = SIZE_MAP.get((aspect, res), (1280, 720))

    shots_raw = blueprint.get("shot_execution_list") or []
    shots: list[dict[str, Any]] = []
    per_shot_panel_dur = max(2.0, panel_duration / max(1, len(shots_raw)))
    for s in shots_raw:
        dur = per_shot_panel_dur if use_panel_dur else float(s.get("duration_sec") or 5)
        vp = str(s.get("visual_prompt") or "")
        mp = str(s.get("motion_prompt") or "").strip()
        if panel_prompt and (not use_blueprint_specs or use_panel_aspect or use_panel_dur):
            vp = f"{panel_prompt} | {vp}" if vp else panel_prompt
        shots.append({
            "shot_id": s.get("shot_id") or f"S{len(shots)+1:02d}",
            "beat_tag": s.get("beat_tag") or "",
            "duration_sec": dur,
            "visual_prompt": vp,
            "motion_prompt": mp,
            "dialogue_script": str(s.get("dialogue_script") or ""),
            "ref_asset_ids": list(s.get("ref_asset_ids") or []),
        })

    config_json = json.dumps({
        "title": (blueprint.get("project_meta") or {}).get("title") or "Colab Video",
        "model": model,
        "res": res,
        "width": width,
        "height": height,
        "fps": fps,
        "seed": int(seed_val) if seed_val.isdigit() else 42,
        "neg_prompt": panel_neg,
        "output_path": output_remote_path,
        "use_prev_last_frame": use_prev_last_frame,
        "prefer_t2v_first_segment": prefer_t2v_first_segment,
        "prev_last_frame_path": "/content/outputs/assets/prev_last_frame.png",
        "save_last_frame_path": save_last_frame_path,
        "shots": shots,
    }, ensure_ascii=False, indent=2)

    template = r'''#!/usr/bin/env python3
"""Auto-generated Colab renderer for Frame90 blueprint (supports T2V, I2V & last-frame chaining)."""
import asyncio
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

CONFIG = json.loads(__CONFIG_JSON__)


def ensure_packages():
    pkg_key = "diffusers" if CONFIG["model"] != "edge-tts-preview" else "preview"
    if globals().get("_COLAB_STUDIO_PKGS_KEY") == pkg_key:
        return
    pkgs = ["edge-tts", "Pillow", "imageio-ffmpeg"]
    if CONFIG["model"] != "edge-tts-preview":
        pkgs.extend(["protobuf>=7.36.1", "ftfy", "diffusers>=0.32.0", "transformers>=4.46.0", "accelerate", "sentencepiece", "imageio"])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
    globals()["_COLAB_STUDIO_PKGS_KEY"] = pkg_key


def get_cached_pipe(cache_key: str, loader_fn):
    import gc
    import torch
    cache = globals().setdefault("_COLAB_STUDIO_PIPE_CACHE", {})
    if cache_key in cache:
        print(f"Reusing cached pipeline: {cache_key}", flush=True)
        return cache[cache_key]
    if cache:
        cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    pipe = loader_fn()
    cache[cache_key] = pipe
    return pipe


def run_coro(coro):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def synth_tts(text: str, out_mp3: Path):
    import edge_tts
    if not text.strip():
        return False
    comm = edge_tts.Communicate(text.strip(), voice="zh-CN-YunxiNeural")
    await comm.save(str(out_mp3))
    return True


def get_audio_duration(audio_path: Path) -> float:
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    res = subprocess.run([ffmpeg, "-i", str(audio_path)], capture_output=True, text=True)
    for line in res.stderr.splitlines():
        if "Duration:" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


def extract_last_frame(video_path: Path, out_png: Path) -> bool:
    import imageio_ffmpeg
    if not video_path.exists():
        return False
    out_png.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    res = subprocess.run(
        [ffmpeg, "-y", "-sseof", "-0.1", "-i", str(video_path), "-vframes", "1", str(out_png)],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and out_png.exists()


def boost_motion_prompt(prompt: str) -> str:
    low = prompt.lower()
    if "dynamic motion" in low or "fluid camera" in low:
        return prompt
    return f"{prompt}, dynamic motion, expressive body movement, fluid camera motion"


def find_ref_image(shot: dict, shot_idx: int, prev_clip_last_frame: Path | None) -> Path | None:
    import re as _re
    assets_dir = Path("/content/outputs/assets")
    shot_id = str(shot.get("shot_id") or "").strip()

    # Extract explicit numeric index from shot_id (e.g. S02 -> 02) or title (e.g. SEG_02 -> 02)
    shot_digits_m = _re.search(r"(\d+)", shot_id)
    shot_digits = f"{int(shot_digits_m.group(1)):02d}" if shot_digits_m else ""
    title_digits_m = _re.search(r"(?:SEG|PART|CLIP)[_\s-]*(\d+)", str(CONFIG.get("title") or ""), _re.IGNORECASE)
    title_digits = f"{int(title_digits_m.group(1)):02d}" if title_digits_m else ""
    fallback_digits = f"{shot_idx + 1:02d}"

    # 1. If user provided an explicit keyframe for this specific shot (e.g. KF_S02.jpg, S02.png, KF_02.jpg), prefer it
    if assets_dir.exists():
        exact_stems: list[str] = []
        for s in (
            f"KF_{shot_id}" if shot_id else "",
            shot_id,
            f"KF_{shot_digits}" if shot_digits else "",
            f"KF_{title_digits}" if title_digits else "",
            f"KF_{fallback_digits}" if (not shot_digits and not title_digits) else "",
        ):
            if s and s not in exact_stems:
                exact_stems.append(s)
        for stem_cand in exact_stems:
            for p in sorted(assets_dir.iterdir()):
                if p.stem.upper() == stem_cand.upper() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    return p

    # 2. Otherwise chain from previous shot / previous segment last frame
    if shot_idx > 0 and prev_clip_last_frame and prev_clip_last_frame.exists():
        return prev_clip_last_frame
    if shot_idx == 0 and CONFIG.get("use_prev_last_frame"):
        p = Path(CONFIG["prev_last_frame_path"])
        if p.exists():
            print(f"[Chaining] Using previous segment last frame: {p}", flush=True)
            return p

    if not assets_dir.exists():
        return None

    for p in sorted(assets_dir.iterdir()):
        if (p.stem.upper().startswith("KF_") or p.stem.upper().startswith("SCENE")) and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            return p

    non_char_imgs = [
        p for p in sorted(assets_dir.iterdir())
        if p.name != "prev_last_frame.png"
        and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        and not p.stem.upper().startswith("CHAR_")
    ]
    if non_char_imgs:
        return non_char_imgs[0]

    is_i2v_only = CONFIG.get("model") in ("CogVideoX-5B-I2V", "Wan2.1-I2V-14B")
    if CONFIG.get("prefer_t2v_first_segment") and not CONFIG.get("use_prev_last_frame") and not is_i2v_only:
        print(f"[{shot_id or 'S01'}] Only character sheet found; using T2V for dynamic first segment.", flush=True)
        return None

    for aid in shot.get("ref_asset_ids") or []:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = assets_dir / f"{aid}{ext}"
            if cand.exists():
                return cand

    for p in sorted(assets_dir.iterdir()):
        if p.name == "prev_last_frame.png":
            continue
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            return p
    return None


def load_pil_image(img_path: Path, target_w: int, target_h: int):
    from PIL import Image, ImageOps
    img = Image.open(img_path).convert("RGB")
    src_w, src_h = img.size
    if (src_h > src_w and target_w > target_h) or (src_w > src_h and target_h > target_w):
        print(f"[WARN] 图像方向 ({src_w}x{src_h}) 与目标分辨率 ({target_w}x{target_h}) 不一致，已等比补边防止拉伸变形（竖屏 I2V 推荐使用 LTX-Video）", flush=True)
        return ImageOps.pad(img, (target_w, target_h), method=Image.Resampling.LANCZOS, color=(16, 18, 24))
    return ImageOps.fit(img, (target_w, target_h), method=Image.Resampling.LANCZOS)


def pick_prompt(shot: dict, has_ref: bool) -> str:
    import re as _re
    raw = str(shot.get("motion_prompt") or "").strip() if (has_ref and shot.get("motion_prompt")) else str(shot.get("visual_prompt") or "").strip()
    raw = _re.sub(r"\[Ref Files:[^\]]*\]\s*,?\s*", "", raw)
    return raw.strip()


def render_storyboard_clip(shot: dict, dur: float, out_mp4: Path, ref_img: Path | None = None):
    from PIL import Image, ImageDraw, ImageFont
    import imageio_ffmpeg
    import textwrap

    w, h = CONFIG["width"], CONFIG["height"]
    if ref_img and ref_img.exists():
        img = load_pil_image(ref_img, w, h)
    else:
        img = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    lines = [f"[{shot['shot_id']}] {shot['beat_tag']}", ""]
    lines.extend(textwrap.wrap(shot["dialogue_script"] or shot["visual_prompt"], width=max(24, w // 22)))
    y = int(h * 0.25)
    for ln in lines[:14]:
        draw.text((int(w * 0.08), y), ln, fill=(241, 245, 249), font=font)
        y += 28

    frame_png = out_mp4.with_suffix(".png")
    img.save(frame_png)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([
        ffmpeg, "-y", "-loop", "1", "-i", str(frame_png),
        "-t", f"{dur:.2f}", "-vf", f"scale={w}:{h},format=yuv420p",
        "-r", str(CONFIG["fps"]), "-c:v", "libx264", str(out_mp4)
    ], check=True)


def render_diffusion_shots(shots_info: list[tuple[dict, float, Path]]):
    import torch
    from diffusers.utils import export_to_video

    model_name = CONFIG["model"]
    w, h = CONFIG["width"], CONFIG["height"]
    w = max(256, (w // 16) * 16)
    h = max(256, (h // 16) * 16)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0

    prev_clip_last: Path | None = None

    if model_name == "Wan2.1-I2V-14B":
        from diffusers import WanImageToVideoPipeline
        repo = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers" if CONFIG.get("res") in ("720p", "1080p") else "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
        def _load_wan_i2v():
            print(f"Loading {repo} (I2V) ...", flush=True)
            p = WanImageToVideoPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
            if vram_gb < 32:
                p.enable_sequential_cpu_offload()
            else:
                p.enable_model_cpu_offload()
            if hasattr(p, "vae") and hasattr(p.vae, "enable_tiling"):
                p.vae.enable_tiling()
            return p
        pipe = get_cached_pipe(f"wan-i2v:{repo}", _load_wan_i2v)
        gen_fps = 16
        for idx, (shot, dur, out_mp4) in enumerate(shots_info):
            ref_path = find_ref_image(shot, idx, prev_clip_last)
            num_frames = min(81, max(17, int(dur * gen_fps // 4 * 4 + 1)))
            gen = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + idx)
            if ref_path:
                print(f"[{shot['shot_id']}] I2V ref image: {ref_path}", flush=True)
                pil_img = load_pil_image(ref_path, w, h)
                out = pipe(
                    image=pil_img,
                    prompt=shot["visual_prompt"],
                    negative_prompt=CONFIG["neg_prompt"],
                    height=h,
                    width=w,
                    num_frames=num_frames,
                    guidance_scale=5.0,
                    generator=gen,
                ).frames[0]
            else:
                from PIL import Image
                pil_img = Image.new("RGB", (w, h), (20, 24, 34))
                out = pipe(
                    image=pil_img,
                    prompt=shot["visual_prompt"],
                    negative_prompt=CONFIG["neg_prompt"],
                    height=h,
                    width=w,
                    num_frames=num_frames,
                    guidance_scale=5.0,
                    generator=gen,
                ).frames[0]
            export_to_video(out, str(out_mp4), fps=gen_fps)
            last_png = out_mp4.with_suffix(".last.png")
            if extract_last_frame(out_mp4, last_png):
                prev_clip_last = last_png

    elif model_name.startswith("Wan2.1"):
        from diffusers import WanPipeline
        repo = "Wan-AI/Wan2.1-T2V-14B-Diffusers" if "14B" in model_name else "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        def _load_wan_t2v():
            print(f"Loading {repo} ...", flush=True)
            p = WanPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
            if "14B" in model_name and vram_gb < 32:
                print(f"Detected {vram_gb:.1f}GB VRAM (<32GB), enabling sequential CPU offload...", flush=True)
                p.enable_sequential_cpu_offload()
            else:
                p.enable_model_cpu_offload()
            if hasattr(p, "vae") and hasattr(p.vae, "enable_tiling"):
                p.vae.enable_tiling()
            return p
        pipe = get_cached_pipe(f"wan-t2v:{repo}", _load_wan_t2v)
        gen_fps = 16
        for idx, (shot, dur, out_mp4) in enumerate(shots_info):
            num_frames = min(81, max(17, int(dur * gen_fps // 4 * 4 + 1)))
            gen = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + idx)
            out = pipe(
                prompt=shot["visual_prompt"],
                negative_prompt=CONFIG["neg_prompt"],
                height=h,
                width=w,
                num_frames=num_frames,
                guidance_scale=5.0,
                generator=gen,
            ).frames[0]
            export_to_video(out, str(out_mp4), fps=gen_fps)

    elif model_name == "LTX-Video":
        from diffusers import LTXPipeline, LTXImageToVideoPipeline
        repo = "Lightricks/LTX-Video"
        lw = max(256, (w // 32) * 32)
        lh = max(256, (h // 32) * 32)
        gen_fps = 24
        for idx, (shot, dur, out_mp4) in enumerate(shots_info):
            ref_path = find_ref_image(shot, idx, prev_clip_last)
            num_frames = min(161, max(25, int(dur * gen_fps // 8 * 8 + 1)))
            gen = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + idx)
            if ref_path:
                def _load_ltx_i2v():
                    print(f"Loading {repo} (I2V) ...", flush=True)
                    p = LTXImageToVideoPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
                    p.enable_model_cpu_offload()
                    return p
                i2v_pipe = get_cached_pipe(f"ltx-i2v:{repo}", _load_ltx_i2v)
                print(f"[{shot['shot_id']}] LTX I2V ref image: {ref_path}", flush=True)
                pil_img = load_pil_image(ref_path, lw, lh)
                out = i2v_pipe(
                    image=pil_img,
                    prompt=boost_motion_prompt(pick_prompt(shot, True)),
                    negative_prompt=CONFIG["neg_prompt"],
                    width=lw,
                    height=lh,
                    num_frames=num_frames,
                    num_inference_steps=40,
                    guidance_scale=3.5,
                    max_sequence_length=256,
                    generator=gen,
                ).frames[0]
            else:
                def _load_ltx_t2v():
                    print(f"Loading {repo} (T2V) ...", flush=True)
                    p = LTXPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
                    p.enable_model_cpu_offload()
                    return p
                t2v_pipe = get_cached_pipe(f"ltx-t2v:{repo}", _load_ltx_t2v)
                out = t2v_pipe(
                    prompt=boost_motion_prompt(shot["visual_prompt"]),
                    negative_prompt=CONFIG["neg_prompt"],
                    width=lw,
                    height=lh,
                    num_frames=num_frames,
                    num_inference_steps=40,
                    guidance_scale=3.5,
                    max_sequence_length=256,
                    generator=gen,
                ).frames[0]
            export_to_video(out, str(out_mp4), fps=gen_fps)
            last_png = out_mp4.with_suffix(".last.png")
            if extract_last_frame(out_mp4, last_png):
                prev_clip_last = last_png

    elif model_name == "CogVideoX-5B-I2V":
        from diffusers import CogVideoXImageToVideoPipeline
        repo = "THUDM/CogVideoX-5b-I2V"
        def _load_cog_i2v():
            print(f"Loading {repo} (I2V) ...", flush=True)
            p = CogVideoXImageToVideoPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
            p.enable_model_cpu_offload()
            p.vae.enable_slicing()
            p.vae.enable_tiling()
            return p
        pipe = get_cached_pipe(f"cog-i2v:{repo}", _load_cog_i2v)
        gen_fps = 8
        for idx, (shot, dur, out_mp4) in enumerate(shots_info):
            ref_path = find_ref_image(shot, idx, prev_clip_last)
            num_frames = min(49, max(17, ((int(round(dur * gen_fps)) + 3) // 4) * 4 + 1))
            gen = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + idx)
            if ref_path:
                print(f"[{shot['shot_id']}] CogVideoX I2V ref image: {ref_path}", flush=True)
                pil_img = load_pil_image(ref_path, 720, 480)
            else:
                from PIL import Image
                pil_img = Image.new("RGB", (720, 480), (20, 24, 34))
            out = pipe(
                image=pil_img,
                prompt=pick_prompt(shot, bool(ref_path)),
                num_videos_per_prompt=1,
                num_inference_steps=50,
                num_frames=num_frames,
                guidance_scale=6.0,
                use_dynamic_cfg=True,
                generator=gen,
            ).frames[0]
            export_to_video(out, str(out_mp4), fps=gen_fps)
            last_png = out_mp4.with_suffix(".last.png")
            if extract_last_frame(out_mp4, last_png):
                prev_clip_last = last_png

    elif model_name == "HunyuanVideo":
        from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel
        repo = "hunyuanvideo-community/HunyuanVideo"
        print(f"Loading {repo} ...", flush=True)
        transformer = HunyuanVideoTransformer3DModel.from_pretrained(repo, subfolder="transformer", torch_dtype=torch.bfloat16)
        pipe = HunyuanVideoPipeline.from_pretrained(repo, transformer=transformer, torch_dtype=torch.float16)
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_tiling()
        gen_fps = 15
        for idx, (shot, dur, out_mp4) in enumerate(shots_info):
            num_frames = min(61, max(17, int(dur * gen_fps // 4 * 4 + 1)))
            gen = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + idx)
            out = pipe(
                prompt=shot["visual_prompt"],
                height=h,
                width=w,
                num_frames=num_frames,
                num_inference_steps=30,
                generator=gen,
            ).frames[0]
            export_to_video(out, str(out_mp4), fps=gen_fps)

    elif model_name == "Mochi-1":
        from diffusers import MochiPipeline
        repo = "genmo/mochi-1-preview"
        print(f"Loading {repo} ...", flush=True)
        pipe = MochiPipeline.from_pretrained(repo, variant="bf16", torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_tiling()
        gen_fps = 30
        for idx, (shot, dur, out_mp4) in enumerate(shots_info):
            num_frames = min(85, max(19, int(dur * gen_fps // 6 * 6 + 1)))
            gen = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + idx)
            out = pipe(
                prompt=shot["visual_prompt"],
                num_frames=num_frames,
                num_inference_steps=30,
                generator=gen,
            ).frames[0]
            export_to_video(out, str(out_mp4), fps=gen_fps)

    else:
        from diffusers import CogVideoXPipeline
        repo = "THUDM/CogVideoX-5b" if "5B" in model_name else "THUDM/CogVideoX-2b"
        print(f"Loading {repo} ...", flush=True)
        pipe = CogVideoXPipeline.from_pretrained(repo, torch_dtype=torch.float16)
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        gen_fps = 8
        for idx, (shot, dur, out_mp4) in enumerate(shots_info):
            num_frames = min(49, max(17, ((int(round(dur * gen_fps)) + 3) // 4) * 4 + 1))
            gen = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + idx)
            out = pipe(
                prompt=shot["visual_prompt"],
                num_videos_per_prompt=1,
                num_inference_steps=50,
                num_frames=num_frames,
                guidance_scale=6.0,
                use_dynamic_cfg=True,
                generator=gen,
            ).frames[0]
            export_to_video(out, str(out_mp4), fps=gen_fps)


def main():
    ensure_packages()
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    work = Path("/content/frame90_work")
    work.mkdir(parents=True, exist_ok=True)

    print(f"Rendering {CONFIG['title']} | model={CONFIG['model']} | {CONFIG['width']}x{CONFIG['height']} @ {CONFIG['fps']}fps", flush=True)
    shots_info = []
    audio_paths = []
    for i, shot in enumerate(CONFIG["shots"]):
        mp3 = work / f"shot_{i}.mp3"
        has_audio = run_coro(synth_tts(shot["dialogue_script"], mp3))
        aud_dur = get_audio_duration(mp3) if has_audio else 0.0
        dur = max(float(shot["duration_sec"]), aud_dur)
        raw_mp4 = work / f"shot_{i}_raw.mp4"
        shots_info.append((shot, dur, raw_mp4))
        audio_paths.append(mp3 if has_audio else None)

    if CONFIG["model"] == "edge-tts-preview":
        prev_clip_last = None
        for idx, (shot, dur, raw_mp4) in enumerate(shots_info):
            ref_path = find_ref_image(shot, idx, prev_clip_last)
            render_storyboard_clip(shot, dur, raw_mp4, ref_path)
    else:
        render_diffusion_shots(shots_info)

    muxed_list = []
    for i, ((shot, dur, raw_mp4), mp3) in enumerate(zip(shots_info, audio_paths)):
        muxed = work / f"shot_{i}_muxed.mp4"
        if mp3 and mp3.exists():
            subprocess.run([
                ffmpeg, "-y", "-stream_loop", "-1", "-i", str(raw_mp4), "-i", str(mp3),
                "-t", f"{dur:.2f}", "-vf", f"scale={CONFIG['width']}:{CONFIG['height']},fps={CONFIG['fps']},format=yuv420p",
                "-c:v", "libx264", "-c:a", "aac", "-shortest", str(muxed)
            ], check=True)
        else:
            subprocess.run([
                ffmpeg, "-y", "-i", str(raw_mp4),
                "-t", f"{dur:.2f}", "-vf", f"scale={CONFIG['width']}:{CONFIG['height']},fps={CONFIG['fps']},format=yuv420p",
                "-c:v", "libx264", "-an", str(muxed)
            ], check=True)
        muxed_list.append(muxed)

    concat_txt = work / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in muxed_list), encoding="utf-8")
    out_path = Path(CONFIG["output_path"])
    subprocess.run([
        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", str(out_path)
    ], check=True)
    print(f"Done! Saved video to {out_path}", flush=True)

    save_last = CONFIG.get("save_last_frame_path")
    if save_last and extract_last_frame(out_path, Path(save_last)):
        print(f"Saved last frame for next segment: {save_last}", flush=True)


if __name__ == "__main__":
    main()
'''
    return template.replace("__CONFIG_JSON__", json.dumps(config_json, ensure_ascii=False))
