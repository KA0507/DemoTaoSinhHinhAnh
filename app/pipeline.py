"""Unified multi-model inference pipeline for Group 8 VTON Demo."""
from __future__ import annotations

import gc
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import (
    CATEGORY_INFO,
    MODEL_IDS,
    RUNS_OUTPUT_DIR,
    STD_HEIGHT,
    STD_WIDTH,
    write_json_atomic,
)
from .preprocessing import (
    colorize_densepose,
    colorize_parse,
    overlay_mask,
    prepare_all_inputs,
)
from .runners.catvton_runner import run_catvton
from .runners.fashn_runner import run_fashn
from .runners.gpvton_runner import run_gpvton

MODEL_LABELS = {
    "gpvton": "GP-VTON (Scratch)",
    "catvton": "CatVTON (LoRA v3)",
    "fashn": "FASHN VTON v1.5 (LoRA)",
}


def _make_comparison_strip(
    person_im: Image.Image,
    garment_im: Image.Image,
    model_outputs: dict[str, Image.Image],
    ordered_models: list[str],
    metrics_by_model: dict[str, dict],
) -> Image.Image:
    """Build a crisp horizontal comparison strip with column headers."""
    tile_w, tile_h = STD_WIDTH, STD_HEIGHT
    header_h = 52
    pad = 16
    cols: list[tuple[str, str, Image.Image]] = [
        ("Ảnh người gốc", "INPUT · 512×384", person_im),
        ("Trang phục thử", "FLAT-LAY GARMENT", garment_im),
    ]
    for mid in ordered_models:
        if mid in model_outputs:
            m = metrics_by_model.get(mid, {})
            sub = f"{m.get('elapsed_s', '?')}s · {m.get('peak_vram_gb', '?')} GB VRAM"
            cols.append((MODEL_LABELS[mid], sub, model_outputs[mid]))

    total_w = pad + len(cols) * (tile_w + pad)
    total_h = header_h + tile_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 28))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("segoeui.ttf", 18)
        font_sub = ImageFont.truetype("segoeui.ttf", 13)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    for idx, (title, sub, im) in enumerate(cols):
        x = pad + idx * (tile_w + pad)
        y = header_h + pad // 2
        draw.text((x + 4, 10), title, fill=(244, 245, 250), font=font_title)
        draw.text((x + 4, 34), sub, fill=(148, 163, 184), font=font_sub)
        tile = ImageOps.pad(im.convert("RGB"), (tile_w, tile_h), method=Image.Resampling.LANCZOS, color=(240, 240, 240))
        canvas.paste(tile, (x, y))

    return canvas


def execute_multi_model_run(
    run_id: str,
    person_path: Path,
    garment_path: Path,
    category: str,
    selected_models: list[str],
    status_path: Path,
    manual_mask_path: Optional[Path] = None,
    seed: int = 42,
    catvton_steps: int = 25,
    catvton_guidance: float = 2.5,
    catvton_lora_scale: Optional[float] = None,
    catvton_quality: str = "standard",
    fashn_steps: int = 20,
    fashn_guidance: float = 1.5,
) -> dict:
    """Run preprocessing once + selected models sequentially, streaming status JSON to disk."""
    import torch

    ordered_models = [m for m in MODEL_IDS if m in selected_models]
    if not ordered_models:
        raise ValueError("Chọn ít nhất 1 mô hình để chạy.")

    out_dir = RUNS_OUTPUT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    url_base = f"/outputs/runs/{run_id}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    t_total_start = time.perf_counter()

    state: dict = {
        "run_id": run_id,
        "status": "running",
        "phase": "preprocessing",
        "message": "Đang khởi tạo tiền xử lý...",
        "progress": 0.02,
        "category": category,
        "category_label": CATEGORY_INFO[category]["label"],
        "gpu": gpu_name,
        "seed": seed,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selected_models": ordered_models,
        "inputs": {},
        "artifacts": {},
        "models": {
            mid: {
                "id": mid,
                "name": MODEL_LABELS[mid],
                "status": "pending",
                "progress": 0.0,
                "message": "Đang chờ lượt...",
            }
            for mid in ordered_models
        },
        "comparison_url": None,
        "total_elapsed_s": None,
        "error": None,
    }

    def save_state():
        write_json_atomic(status_path, state)
        write_json_atomic(out_dir / "metadata.json", state)

    save_state()

    # Phase 1: Shared Preprocessing
    t_prep = time.perf_counter()
    prep_steps_seen = 0

    def prep_cb(msg: str):
        nonlocal prep_steps_seen
        prep_steps_seen += 1
        state["phase"] = "preprocessing"
        state["message"] = msg
        state["progress"] = min(0.18, 0.03 + prep_steps_seen * 0.03)
        save_state()

    prepared = prepare_all_inputs(
        person_path=person_path,
        garment_path=garment_path,
        category=category,
        selected_models=ordered_models,
        manual_mask_path=manual_mask_path,
        device=device,
        progress_cb=prep_cb,
    )
    prep_elapsed = round(time.perf_counter() - t_prep, 2)

    # Save standardized inputs and preprocessing artifacts for inspection
    prepared.person_std.save(out_dir / "person.png")
    prepared.garment_std.save(out_dir / "garment.png")
    prepared.agnostic_mask_std.save(out_dir / "agnostic_mask.png")
    overlay_mask(prepared.person_std, prepared.agnostic_mask_std).save(out_dir / "mask_overlay.png")
    Image.fromarray(prepared.cloth_mask_std, mode="L").save(out_dir / "cloth_mask.png")

    state["inputs"] = {
        "person": f"{url_base}/person.png",
        "garment": f"{url_base}/garment.png",
        "mask_source": prepared.mask_source,
        "prep_elapsed_s": prep_elapsed,
    }
    artifacts = {
        "mask_overlay": {"label": "Agnostic Mask (dùng chung)", "url": f"{url_base}/mask_overlay.png"},
        "agnostic_mask": {"label": "Binary Agnostic Mask", "url": f"{url_base}/agnostic_mask.png"},
        "cloth_mask": {"label": "Cloth Mask (tách nền)", "url": f"{url_base}/cloth_mask.png"},
    }
    if prepared.densepose_i_std is not None:
        colorize_densepose(prepared.densepose_i_std).save(out_dir / "densepose.png")
        artifacts["densepose"] = {"label": "DensePose I-map (GP-VTON)", "url": f"{url_base}/densepose.png"}
    if prepared.person_parse_29 is not None:
        colorize_parse(prepared.person_parse_29).save(out_dir / "person_parse.png")
        artifacts["person_parse"] = {"label": "Human Parsing 29 lớp (GP-VTON)", "url": f"{url_base}/person_parse.png"}
    if prepared.garment_parse_29 is not None:
        colorize_parse(prepared.garment_parse_29).save(out_dir / "garment_parse.png")
        artifacts["garment_parse"] = {"label": "Garment Parsing 3 phần (GP-VTON)", "url": f"{url_base}/garment_parse.png"}
    if prepared.dwpose_gray_std is not None:
        prepared.dwpose_gray_std.save(out_dir / "dwpose.png")
        artifacts["dwpose"] = {"label": "DWPose Skeleton (FASHN v1.5)", "url": f"{url_base}/dwpose.png"}

    state["artifacts"] = artifacts
    state["progress"] = 0.20
    state["message"] = f"Hoàn tất tiền xử lý ({prep_elapsed}s). Bắt đầu chạy {len(ordered_models)} mô hình..."
    save_state()

    # Phase 2: Sequential Model Inference (VRAM-safe on 12 GB RTX 3060)
    model_outputs: dict[str, Image.Image] = {}
    metrics_by_model: dict[str, dict] = {}
    n_models = len(ordered_models)

    for m_idx, mid in enumerate(ordered_models):
        base_prog = 0.20 + (m_idx / n_models) * 0.76
        span_prog = 0.76 / n_models

        state["phase"] = mid
        state["models"][mid]["status"] = "running"
        state["models"][mid]["progress"] = 0.05
        state["models"][mid]["message"] = f"Đang khởi chạy {MODEL_LABELS[mid]}..."
        state["message"] = f"Đang chạy {MODEL_LABELS[mid]} ({m_idx + 1}/{n_models})"
        save_state()

        def model_cb(step: int, total: int, msg: str, _mid=mid, _base=base_prog, _span=span_prog):
            frac = min(1.0, max(0.0, step / max(1, total)))
            state["models"][_mid]["progress"] = round(frac, 3)
            state["models"][_mid]["message"] = msg
            state["progress"] = round(_base + frac * _span, 3)
            state["message"] = msg
            save_state()

        try:
            if mid == "gpvton":
                res = run_gpvton(prepared, progress_cb=model_cb)
                if "warped_cloth" in res and res["warped_cloth"] is not None:
                    res["warped_cloth"].save(out_dir / "gpvton_warped.png")
                    state["artifacts"]["gpvton_warped"] = {
                        "label": "GP-VTON Warped Cloth (GĐ1)",
                        "url": f"{url_base}/gpvton_warped.png",
                    }
            elif mid == "catvton":
                res = run_catvton(
                    prepared,
                    steps=catvton_steps,
                    guidance=catvton_guidance,
                    seed=seed,
                    lora_scale=catvton_lora_scale,
                    quality=catvton_quality,
                    progress_cb=model_cb,
                )
            elif mid == "fashn":
                res = run_fashn(
                    prepared,
                    steps=fashn_steps,
                    guidance=fashn_guidance,
                    seed=seed,
                    use_lora=True,
                    progress_cb=model_cb,
                )
            else:
                raise ValueError(f"Unknown model id: {mid}")

            out_img: Image.Image = res["image"]
            out_img.save(out_dir / f"result_{mid}.png")
            model_outputs[mid] = out_img
            metrics_by_model[mid] = {
                "elapsed_s": res["elapsed_s"],
                "peak_vram_gb": res["peak_vram_gb"],
                "meta": res["meta"],
            }
            state["models"][mid].update(
                status="done",
                progress=1.0,
                message=f"Hoàn tất trong {res['elapsed_s']}s · Peak {res['peak_vram_gb']} GB VRAM",
                image_url=f"{url_base}/result_{mid}.png",
                elapsed_s=res["elapsed_s"],
                peak_vram_gb=res["peak_vram_gb"],
                meta=res["meta"],
            )
            save_state()
        except Exception as exc:
            tb = traceback.format_exc()
            state["models"][mid].update(
                status="error",
                progress=0.0,
                message=f"Lỗi: {exc}",
                error=str(exc),
                traceback=tb[-2000:],
            )
            save_state()
        finally:
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    # Phase 3: Combined comparison strip
    if model_outputs:
        strip = _make_comparison_strip(
            prepared.person_std,
            prepared.garment_std,
            model_outputs,
            ordered_models,
            metrics_by_model,
        )
        strip.save(out_dir / "comparison.png")
        state["comparison_url"] = f"{url_base}/comparison.png"

    all_failed = len(model_outputs) == 0
    state["total_elapsed_s"] = round(time.perf_counter() - t_total_start, 2)
    state["progress"] = 1.0
    state["phase"] = "completed" if not all_failed else "failed"
    state["status"] = "completed" if not all_failed else "failed"
    if all_failed:
        state["error"] = "Tất cả các mô hình đều gặp lỗi. Kiểm tra chi tiết từng mô hình."
        state["message"] = state["error"]
    else:
        state["message"] = f"Hoàn tất {len(model_outputs)}/{n_models} mô hình trong {state['total_elapsed_s']}s"
    save_state()
    return state
