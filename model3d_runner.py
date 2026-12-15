"""Colab script generator for Image-to-3D Asset Generation (TripoSR / Hunyuan3D-2)."""

from __future__ import annotations

import json
from typing import Any


def build_colab_3d_script(
    engine: str,
    options: dict[str, Any],
    remote_image_path: str,
    output_prefix: str,
    remote_multiview_paths: dict[str, str] | None = None,
    embedded_files: dict[str, str] | None = None,
) -> str:
    """Build a self-contained Python script to generate 3D assets (.glb/.obj) on Colab."""
    cfg_json = json.dumps({
        "engine": engine,  # triposr | hunyuan3d | hunyuan3d-mv
        "options": options,
        "remote_image_path": remote_image_path,
        "remote_multiview_paths": remote_multiview_paths or {},
        "embedded_files": embedded_files or {},
        "output_prefix": output_prefix,
    }, ensure_ascii=False, indent=2)

    template = r'''#!/usr/bin/env python3
"""Auto-generated Colab runner for Image-to-3D Asset Generation."""
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

CONFIG = json.loads(__CONFIG_JSON__)
OUT_DIR = Path("/content/3d_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_triposr():
    opts = CONFIG["options"]
    remove_bg = bool(opts.get("removeBg", True))
    mc_res = int(opts.get("mcResolution") or 256)
    inp = Path(CONFIG["remote_image_path"])
    if not inp.exists():
        raise FileNotFoundError(f"输入图片不存在: {inp}")

    if globals().get("_COLAB_3D_PKGS") != "triposr":
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-q", "-U",
            "torch", "transformers>=4.40.0,<5.0.0", "einops", "omegaconf", "trimesh", "rembg", "onnxruntime", "Pillow", "huggingface_hub", "PyMCubes"
        ], check=True)
        if not Path("/content/TripoSR").exists():
            subprocess.run(["git", "clone", "https://github.com/VAST-AI-Research/TripoSR.git", "/content/TripoSR"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "git+https://github.com/tatsy/torchmcubes.git"], check=False)
        globals()["_COLAB_3D_PKGS"] = "triposr"

    sys.path.insert(0, "/content/TripoSR")
    import numpy as np
    import torch
    from PIL import Image

    try:
        import torchmcubes  # noqa: F401
    except ImportError:
        import types
        import mcubes

        def _fallback_marching_cubes(volume, threshold=0.0):
            vol_np = volume.detach().cpu().numpy() if hasattr(volume, "detach") else np.asarray(volume)
            verts, faces = mcubes.marching_cubes(vol_np, float(threshold))
            return torch.from_numpy(verts.copy()).float(), torch.from_numpy(faces.astype(np.int64)).long()

        shim = types.ModuleType("torchmcubes")
        shim.marching_cubes = _fallback_marching_cubes
        sys.modules["torchmcubes"] = shim
        print("Using PyMCubes fallback for torchmcubes.", flush=True)

    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading stabilityai/TripoSR on {device} ...", flush=True)
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)

    image = Image.open(inp)
    if remove_bg:
        import rembg
        rembg_session = rembg.new_session()
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, 0.85)
        img_np = np.array(image).astype(np.float32) / 255.0
        img_np = img_np[:, :, :3] * img_np[:, :, 3:4] + (1 - img_np[:, :, 3:4]) * 0.5
        image = Image.fromarray((img_np * 255.0).astype(np.uint8))
    else:
        image = image.convert("RGB")

    print(f"Running TripoSR inference (mc_resolution={mc_res}) ...", flush=True)
    with torch.no_grad():
        scene_codes = model([image], device=device)
    meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=mc_res)
    mesh = meshes[0]

    prefix = CONFIG["output_prefix"]
    glb_path = OUT_DIR / f"{prefix}_triposr.glb"
    obj_path = OUT_DIR / f"{prefix}_triposr.obj"
    mesh.export(str(glb_path))
    mesh.export(str(obj_path))
    print(f"Saved GLB: {glb_path}", flush=True)
    print(f"Saved OBJ: {obj_path}", flush=True)
    print(f"@@OUTPUT_FILE:{glb_path}", flush=True)
    print(f"@@OUTPUT_FILE:{obj_path}", flush=True)


def _ensure_hunyuan3d_installed(with_texture: bool = True):
    import gc
    want_tag = "hunyuan3d_tex" if with_texture else "hunyuan3d"
    if globals().get("_COLAB_3D_PKGS") != want_tag:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-q", "-U",
            "diffusers", "transformers>=4.46.0,<5.0.0", "accelerate", "trimesh",
            "rembg", "onnxruntime", "Pillow", "huggingface_hub", "einops",
            "ninja", "pybind11", "xatlas", "pygltflib", "opencv-python-headless"
        ], check=True)
        if not Path("/content/Hunyuan3D-2").exists():
            subprocess.run(["git", "clone", "https://github.com/Tencent/Hunyuan3D-2.git", "/content/Hunyuan3D-2"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "/content/Hunyuan3D-2/requirements.txt"], check=False)

        if with_texture:
            import importlib.util
            cr_dir = Path("/content/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer")
            if cr_dir.exists() and not globals().get("_HY3D_CR_BUILT") and importlib.util.find_spec("custom_rasterizer") is None:
                print("Compiling Hunyuan3D custom_rasterizer ...", flush=True)
                subprocess.run([sys.executable, "setup.py", "install"], cwd=str(cr_dir), check=True)
                globals()["_HY3D_CR_BUILT"] = True

            dr_dir = Path("/content/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer")
            if dr_dir.exists() and not globals().get("_HY3D_DR_BUILT"):
                print("Compiling Hunyuan3D differentiable_renderer ...", flush=True)
                if (dr_dir / "setup.py").exists():
                    subprocess.run([sys.executable, "setup.py", "install"], cwd=str(dr_dir), check=False)
                elif (dr_dir / "compile_mesh_painter.sh").exists():
                    subprocess.run(["bash", "compile_mesh_painter.sh"], cwd=str(dr_dir), check=False)
                globals()["_HY3D_DR_BUILT"] = True

        globals()["_COLAB_3D_PKGS"] = want_tag


def _paint_hunyuan3d_mesh(mesh, ref_image):
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer
        print("Cleaning & simplifying mesh faces before UV/texture painting ...", flush=True)
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh, max_facenum=40000)
    except Exception as exc:
        print(f"Mesh pre-clean skipped: {exc}", flush=True)

    print("=== Stage 2: Loading Hunyuan3DPaintPipeline for texture generation ===", flush=True)
    mv_utils = Path("/content/Hunyuan3D-2/hy3dgen/texgen/utils/multiview_utils.py")
    if mv_utils.exists():
        src = mv_utils.read_text()
        if "trust_remote_code" not in src:
            src = src.replace(
                "custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16)",
                "custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16, trust_remote_code=True)",
            )
            mv_utils.write_text(src)
            print("Patched multiview_utils.py with trust_remote_code=True", flush=True)
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    paint_pipeline = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    print("Painting high-res texture onto 3D mesh ...", flush=True)
    textured_mesh = paint_pipeline(mesh, image=ref_image)
    del paint_pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return textured_mesh


def run_hunyuan3d():
    import gc
    import torch

    opts = CONFIG["options"]
    remove_bg = bool(opts.get("removeBg", True))
    enable_texture = bool(opts.get("enableTexture", True))
    inp = Path(CONFIG["remote_image_path"])
    if not inp.exists():
        raise FileNotFoundError(f"输入图片不存在: {inp}")

    _ensure_hunyuan3d_installed(with_texture=enable_texture)

    sys.path.insert(0, "/content/Hunyuan3D-2")
    from PIL import Image
    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    image = Image.open(inp).convert("RGBA")
    if remove_bg:
        image = BackgroundRemover()(image.convert("RGB"))

    print("=== Stage 1: Loading tencent/Hunyuan3D-2 shape pipeline ===", flush=True)
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
    mesh = pipeline(image=image)[0]
    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if enable_texture:
        mesh = _paint_hunyuan3d_mesh(mesh, image)

    prefix = CONFIG["output_prefix"]
    glb_path = OUT_DIR / f"{prefix}_hunyuan3d.glb"
    mesh.export(str(glb_path))
    print(f"Saved GLB: {glb_path}", flush=True)
    print(f"@@OUTPUT_FILE:{glb_path}", flush=True)


def run_hunyuan3d_mv():
    import gc
    import torch

    opts = CONFIG["options"]
    remove_bg = bool(opts.get("removeBg", True))
    enable_texture = bool(opts.get("enableTexture", True))
    mv_paths = CONFIG.get("remote_multiview_paths") or {}
    if not mv_paths:
        raise ValueError("多视图 3D 生成至少需要提供一张正面参考图")

    _ensure_hunyuan3d_installed(with_texture=enable_texture)

    sys.path.insert(0, "/content/Hunyuan3D-2")
    from PIL import Image
    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    rembg_fn = BackgroundRemover() if remove_bg else None
    views_dict = {}
    for view_key, path_str in mv_paths.items():
        p = Path(path_str)
        if not p.exists():
            continue
        img = Image.open(p)
        if rembg_fn is not None:
            if img.mode == "RGBA":
                img = img.convert("RGB")
            img = rembg_fn(img.convert("RGB"))
        else:
            img = img.convert("RGBA")
        views_dict[view_key] = img
        print(f"Loaded view [{view_key}]: {p}", flush=True)

    if not views_dict:
        raise FileNotFoundError("未找到有效的多视角输入图片")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Stage 1: Loading tencent/Hunyuan3D-2mv on {device} (views={list(views_dict.keys())}) ===", flush=True)
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv",
        subfolder="hunyuan3d-dit-v2-mv",
        use_safetensors=True,
        device=device,
    )
    mesh = pipeline(
        image=views_dict,
        num_inference_steps=30,
        octree_resolution=380,
        num_chunks=20000,
        output_type="trimesh",
    )[0]
    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if enable_texture:
        ref_image = views_dict.get("front") or next(iter(views_dict.values()))
        mesh = _paint_hunyuan3d_mesh(mesh, ref_image)

    prefix = CONFIG["output_prefix"]
    glb_path = OUT_DIR / f"{prefix}_hunyuan3d_mv.glb"
    mesh.export(str(glb_path))
    print(f"Saved GLB: {glb_path}", flush=True)
    print(f"@@OUTPUT_FILE:{glb_path}", flush=True)


def main():
    for old in OUT_DIR.iterdir():
        if old.is_file():
            old.unlink()

    for r_path, b64_str in (CONFIG.get("embedded_files") or {}).items():
        dest = Path(r_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(base64.b64decode(b64_str))
        print(f"Prepared input image: {dest}", flush=True)

    engine = CONFIG["engine"]
    print(f"=== 3D Asset Studio Engine: {engine} ===", flush=True)
    if engine == "hunyuan3d-mv":
        run_hunyuan3d_mv()
    elif engine == "hunyuan3d":
        run_hunyuan3d()
    else:
        run_triposr()
    print("3D asset generation finished!", flush=True)


if __name__ == "__main__":
    main()
'''
    return template.replace("__CONFIG_JSON__", json.dumps(cfg_json, ensure_ascii=False))
