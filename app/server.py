"""FastAPI server for Group 8 Multi-Model Virtual Try-On Demo."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    CATEGORIES,
    CATEGORY_INFO,
    JOBS_DIR,
    MODEL_IDS,
    OUTPUTS_DIR,
    PRESENTATION_METADATA,
    ROOT,
    RUNS_OUTPUT_DIR,
    SAMPLES_DIR,
    STATIC_DIR,
    UPLOADS_DIR,
    check_all_assets,
    read_json_safe,
    write_json_atomic,
)

app = FastAPI(title="Group 8 · Multi-Model VTON Studio", docs_url="/api/docs")

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

_job_lock = threading.Lock()
_active_job: Optional[dict] = None


def _gpu_summary() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "available": True,
                "name": props.name,
                "vram_gb": round(props.total_memory / 1e9, 1),
                "bf16": bool(torch.cuda.is_bf16_supported()),
            }
    except Exception:
        pass
    return {"available": False, "name": "CPU", "vram_gb": 0.0, "bf16": False}


def _discover_samples() -> list[dict]:
    """Discover curated demo sample pairs stored under samples/<category>/<id>_{person,garment}.png."""
    items = []
    manifest = SAMPLES_DIR / "samples.json"
    if manifest.is_file():
        data = read_json_safe(manifest, [])
        if isinstance(data, list):
            for entry in data:
                p_rel = entry.get("person", "")
                g_rel = entry.get("garment", "")
                if (SAMPLES_DIR / p_rel).is_file() and (SAMPLES_DIR / g_rel).is_file():
                    items.append(
                        {
                            **entry,
                            "person_url": f"/samples/{p_rel}",
                            "garment_url": f"/samples/{g_rel}",
                        }
                    )
    return items


def _list_history(limit: int = 20) -> list[dict]:
    runs = []
    for meta_path in sorted(RUNS_OUTPUT_DIR.glob("*/metadata.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        data = read_json_safe(meta_path)
        if not data or data.get("status") != "completed":
            continue
        runs.append(data)
        if len(runs) >= limit:
            break
    return runs


async def _save_upload(upload: UploadFile, dest: Path, is_mask: bool = False) -> None:
    raw = await upload.read(25 * 1024 * 1024 + 1)
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(400, "Mỗi ảnh phải nhỏ hơn 25 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im)
            if im.width * im.height > 25_000_000:
                raise HTTPException(400, "Độ phân giải ảnh tối đa 25 megapixel.")
            if is_mask:
                im.convert("L").save(dest, format="PNG")
            else:
                # Preserve alpha for garment if present (PNG)
                if "A" in im.getbands() or "transparency" in im.info:
                    im.convert("RGBA").save(dest, format="PNG")
                else:
                    im.convert("RGB").save(dest, format="PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Tệp tải lên không phải hình ảnh hợp lệ.") from exc


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
def api_info():
    running_job = None
    with _job_lock:
        if _active_job and _active_job["process"].poll() is None:
            running_job = _active_job["id"]
    return {
        "gpu": _gpu_summary(),
        "assets": check_all_assets(),
        "categories": [{"id": c, **CATEGORY_INFO[c]} for c in CATEGORIES],
        "presentation": PRESENTATION_METADATA,
        "samples": _discover_samples(),
        "history": _list_history(limit=12),
        "active_job_id": running_job,
    }


@app.get("/api/history")
def api_history():
    return {"runs": _list_history(limit=24)}


@app.delete("/api/history/{run_id}")
def api_delete_history(run_id: str):
    target = (RUNS_OUTPUT_DIR / run_id).resolve()
    if target.parent != RUNS_OUTPUT_DIR.resolve() or not target.is_dir():
        raise HTTPException(404, "Không tìm thấy phiên chạy này.")
    shutil.rmtree(target, ignore_errors=True)
    return {"deleted": run_id}


@app.post("/api/run")
async def api_run(
    category: str = Form("mens-upperwear"),
    models: str = Form("gpvton,catvton,fashn"),
    seed: int = Form(42),
    catvton_steps: int = Form(25),
    catvton_guidance: float = Form(2.5),
    catvton_lora_scale: Optional[float] = Form(None),
    catvton_quality: Literal["standard", "high"] = Form("standard"),
    fashn_steps: int = Form(20),
    fashn_guidance: float = Form(1.5),
    sample_id: str = Form(""),
    person: Optional[UploadFile] = File(None),
    garment: Optional[UploadFile] = File(None),
    mask: Optional[UploadFile] = File(None),
):
    global _active_job
    if category not in CATEGORIES:
        raise HTTPException(400, f"Danh mục không hợp lệ: {category}")
    selected = [m.strip() for m in models.split(",") if m.strip() in MODEL_IDS]
    if not selected:
        raise HTTPException(400, "Vui lòng chọn ít nhất 1 mô hình (gpvton, catvton, fashn).")

    assets = check_all_assets()
    missing = [m for m in selected if not assets["models"].get(m)]
    if missing:
        raise HTTPException(400, f"Các mô hình chưa đủ trọng số base/checkpoint: {', '.join(missing)}")

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    upload_dir = UPLOADS_DIR / run_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    sample_map = {s["id"]: s for s in _discover_samples()}
    sample_entry = sample_map.get(sample_id) if sample_id else None

    if person is not None:
        person_path = upload_dir / "person.png"
        await _save_upload(person, person_path, is_mask=False)
    elif sample_entry:
        person_path = SAMPLES_DIR / sample_entry["person"]
    else:
        raise HTTPException(400, "Vui lòng tải ảnh người mẫu hoặc chọn mẫu có sẵn.")

    if garment is not None:
        garment_path = upload_dir / "garment.png"
        await _save_upload(garment, garment_path, is_mask=False)
    elif sample_entry:
        garment_path = SAMPLES_DIR / sample_entry["garment"]
    else:
        raise HTTPException(400, "Vui lòng tải ảnh trang phục hoặc chọn mẫu có sẵn.")

    mask_path: Optional[Path] = None
    if mask is not None:
        mask_path = upload_dir / "mask.png"
        await _save_upload(mask, mask_path, is_mask=True)

    status_path = JOBS_DIR / f"{run_id}.json"
    log_path = JOBS_DIR / f"{run_id}.log"

    cmd = [
        sys.executable,
        "-m",
        "app.worker",
        "--run-id",
        run_id,
        "--person",
        str(person_path),
        "--garment",
        str(garment_path),
        "--category",
        category,
        "--models",
        ",".join(selected),
        "--status",
        str(status_path),
        "--seed",
        str(seed),
        "--catvton-steps",
        str(max(5, min(50, catvton_steps))),
        "--catvton-guidance",
        str(max(1.0, min(10.0, catvton_guidance))),
        "--catvton-quality",
        catvton_quality,
        "--fashn-steps",
        str(max(5, min(50, fashn_steps))),
        "--fashn-guidance",
        str(max(1.0, min(10.0, fashn_guidance))),
    ]
    if catvton_lora_scale is not None:
        cmd += ["--catvton-lora-scale", str(max(0.0, min(1.0, catvton_lora_scale)))]
    if mask_path is not None:
        cmd += ["--mask", str(mask_path)]

    with _job_lock:
        if _active_job and _active_job["process"].poll() is None:
            raise HTTPException(409, "GPU đang xử lý một tác vụ khác. Vui lòng đợi hoàn tất.")
        write_json_atomic(
            status_path,
            {
                "run_id": run_id,
                "status": "starting",
                "phase": "starting",
                "message": "Đang khởi động GPU worker...",
                "progress": 0.01,
                "selected_models": selected,
                "models": {m: {"id": m, "status": "pending", "progress": 0.0} for m in selected},
            },
        )
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        log_stream = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _active_job = {
            "id": run_id,
            "process": proc,
            "status_path": status_path,
            "log_path": log_path,
            "log_stream": log_stream,
        }

    return {"job_id": run_id}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str):
    status_path = JOBS_DIR / f"{job_id}.json"
    if not status_path.is_file():
        raise HTTPException(404, "Không tìm thấy tác vụ này.")
    data = read_json_safe(status_path, {"run_id": job_id, "status": "starting", "message": "Đang khởi động..."})
    with _job_lock:
        is_current = _active_job is not None and _active_job["id"] == job_id
        if is_current:
            code = _active_job["process"].poll()
            if code is not None:
                try:
                    _active_job["log_stream"].close()
                except Exception:
                    pass
                if data.get("status") not in ("completed", "failed"):
                    data["status"] = "failed"
                    data["error"] = f"Worker thoát bất thường (code={code})."
                    data["message"] = data["error"]
            elif data.get("status") == "completed":
                # Wait briefly until worker releases CUDA context before allowing next job
                data["releasing_gpu"] = True
            if data.get("status") == "failed" and _active_job["log_path"].is_file():
                data["log"] = _active_job["log_path"].read_text(encoding="utf-8", errors="replace")[-4000:]
    return JSONResponse(data)
