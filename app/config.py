"""Central configuration, model paths, and presentation metadata for Group 8 VTON Demo."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE overrides from a local .env file without extra dependencies."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv(ROOT / ".env")

# Keep all caches inside workspace so the system drive stays clean.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

VENDOR_DIR = ROOT / "vendor"
GPVTON_REPO = VENDOR_DIR / "GP-VTON"
FASHN_REPO = VENDOR_DIR / "fashn-vton-1.5"

MODELS_DIR = ROOT / "models"
SEGFORMER_DIR = MODELS_DIR / "segformer"
VITPOSE_DIR = MODELS_DIR / "vitpose"
CATVTON_DIR = MODELS_DIR / "catvton"
CATVTON_ATTENTION_PATH = CATVTON_DIR / "mix-48k-1024" / "attention" / "model.safetensors"
VAE_MSE_DIR = MODELS_DIR / "vae-mse"
SD15_INPAINT_DIR = MODELS_DIR / "sd15-inpainting"
FASHN_BASE_DIR = MODELS_DIR / "fashn-v15"
FASHN_BASE_WEIGHTS = FASHN_BASE_DIR / "model.safetensors"
DWPOSE_DIR = MODELS_DIR / "dwpose"
DENSEPOSE_DIR = MODELS_DIR / "densepose"
DENSEPOSE_SCRIPT_PATH = DENSEPOSE_DIR / "densepose_r50_fpn_dl.torchscript"

CHECKPOINTS_DIR = ROOT / "checkpoints"
_DOWNLOADS = Path.home() / "Downloads"


def _resolve_checkpoint_dir(env_key: str, candidates: list[Path], required_file: str) -> Path:
    """Resolve trained checkpoint directory: env var -> ./checkpoints/... -> ~/Downloads/..."""
    env_val = os.environ.get(env_key)
    if env_val:
        p = Path(env_val)
        if (p / required_file).is_file():
            return p
        # Handle nested extracted folder (e.g., zip root containing one inner folder)
        for child in sorted(p.glob("*")):
            if child.is_dir() and (child / required_file).is_file():
                return child
        return p
    for cand in candidates:
        if (cand / required_file).is_file():
            return cand
        if cand.is_dir():
            for child in sorted(cand.glob("*")):
                if child.is_dir() and (child / required_file).is_file():
                    return child
    return candidates[0]


# Portable trained checkpoint resolution (works on any machine via ./checkpoints/, .env, or ~/Downloads/).
GPVTON_CKPT_ROOT = _resolve_checkpoint_dir(
    "VTON_GPVTON_CKPT",
    [
        CHECKPOINTS_DIR / "gp_vton",
        CHECKPOINTS_DIR / "gp vton",
        _DOWNLOADS / "gp vton",
    ],
    required_file="warp_best.pth",
)

CATVTON_RUNS_ROOT = _resolve_checkpoint_dir(
    "VTON_CATVTON_RUNS",
    [
        CHECKPOINTS_DIR / "runs",
        CHECKPOINTS_DIR / "catvton",
        _DOWNLOADS / "runs",
    ],
    required_file="catvton-v3-womens-upperwear/best.json",
)

FASHN_ADAPTER_ROOT = _resolve_checkpoint_dir(
    "VTON_FASHN_ADAPTER",
    [
        CHECKPOINTS_DIR / "fashn_v15",
        CHECKPOINTS_DIR / "FASHN_v15_best_model_step37800",
        _DOWNLOADS / "FASHN_v15_best_model_step37800-20261226T185711Z-1-001" / "FASHN_v15_best_model_step37800",
        _DOWNLOADS / "FASHN_v15_best_model_step37800",
    ],
    required_file="best_adapter.safetensors",
)

OUTPUTS_DIR = ROOT / "outputs"
RUNS_OUTPUT_DIR = OUTPUTS_DIR / "runs"
UPLOADS_DIR = OUTPUTS_DIR / "uploads"
JOBS_DIR = OUTPUTS_DIR / "jobs"
SAMPLES_DIR = ROOT / "samples"
STATIC_DIR = ROOT / "static"

for _d in (OUTPUTS_DIR, RUNS_OUTPUT_DIR, UPLOADS_DIR, JOBS_DIR, SAMPLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Standard shared evaluation resolution from the presentation (512 x 384: H=512, W=384).
STD_WIDTH = 384
STD_HEIGHT = 512

CATEGORIES = (
    "mens-upperwear",
    "mens-lowerwear",
    "womens-upperwear",
    "womens-lowerwear",
)

CATEGORY_INFO = {
    "mens-upperwear": {
        "label": "Áo nam",
        "en": "Men's Upperwear",
        "gpvton_ctype": "upper",
        "fashn_category": "tops",
        "fashn_category_id": 1,
        "catvton_run": "catvton-v3-mens-upperwear",
    },
    "mens-lowerwear": {
        "label": "Quần nam",
        "en": "Men's Lowerwear",
        "gpvton_ctype": "lower",
        "fashn_category": "bottoms",
        "fashn_category_id": 2,
        "catvton_run": "catvton-v3-mens-lowerwear",
    },
    "womens-upperwear": {
        "label": "Áo nữ",
        "en": "Women's Upperwear",
        "gpvton_ctype": "upper",
        "fashn_category": "tops",
        "fashn_category_id": 1,
        "catvton_run": "catvton-v3-womens-upperwear",
    },
    "womens-lowerwear": {
        "label": "Quần nữ",
        "en": "Women's Lowerwear",
        "gpvton_ctype": "lower",
        "fashn_category": "bottoms",
        "fashn_category_id": 2,
        "catvton_run": "catvton-v3-womens-lowerwear",
    },
}

MODEL_IDS = ("gpvton", "catvton", "fashn")

# Ground-truth project & benchmark data extracted directly from the Canva presentation ("VTON - Final", Group 8).
PRESENTATION_METADATA = {
    "title": "Virtual Try-On Technology",
    "group": "Group 8",
    "dataset": "VTON-Synthetic-Pairs (10.800 train / 1.200 val / 1.200 test · 512×384)",
    "members": [
        {"name": "Bùi Kỳ Anh", "id": "20250793E", "role": "Tiền xử lý, so sánh mô hình, demo"},
        {"name": "Vũ Hải Đăng", "id": "20250747E", "role": "Finetune FASHN VTON v1.5"},
        {"name": "Nguyễn Sơn Long", "id": "20260265E", "role": "Huấn luyện HR-VITON"},
        {"name": "Nguyễn Quốc Tiến", "id": "20251242E", "role": "Finetune CatVTON bằng LoRA"},
        {"name": "Nguyễn Cảnh Toàn", "id": "20260267E", "role": "Huấn luyện GP-VTON"},
    ],
    "models": [
        {
            "id": "gpvton",
            "name": "GP-VTON (Scratch)",
            "family": "GAN 2 giai đoạn (Warper AFWM → ResUNet Generator)",
            "badge": "Tốc độ cực nhanh",
            "params": "125,3M tham số (train từ đầu, 1 bộ chung cho 4 nhóm)",
            "training": "GĐ1: 2.000 bước | GĐ2: 4.000 bước · 1× Tesla T4",
            "loss": "L1 + VGG + Edge + TV/2nd + CE (GĐ1) · L1 + VGG + Mask + LSGAN (GĐ2)",
            "checkpoint": str(GPVTON_CKPT_ROOT),
            "metrics": {
                "ssim": 0.8104,
                "lpips": 0.1643,
                "lpips_crop": 0.2616,
                "outside_l1": 0.02354,
                "fid_paired": 23.40,
                "fid_unpaired": 27.73,
                "kid_unpaired": 0.00864,
                "clip_i": 0.7364,
                "speed_t4_s": 0.67,
                "vram_gb": 6.50,
            },
            "strengths": "Tốc độ phần core cực nhanh (~0,67 s trên T4), tốt trên quần trơn.",
            "limitations": "Phụ thuộc SegFormer + DensePose; hay yếu vùng tay áo dài và có thể vẽ lại nền.",
        },
        {
            "id": "catvton",
            "name": "CatVTON (LoRA v3)",
            "family": "Latent Diffusion (SD 1.5 Inpainting + CatVTON Mix)",
            "badge": "Cân bằng & nhẹ VRAM",
            "params": "0,43M LoRA rank 8 (4 adapter chuyên biệt theo từng nhóm, scale 50%)",
            "training": "6–8 epoch (2.700–3.600 bước/nhóm) · RTX 3050 Ti 4 GB",
            "loss": "Weighted Latent Diffusion MSE (w = 1 + 4M)",
            "checkpoint": str(CATVTON_RUNS_ROOT),
            "metrics": {
                "ssim": 0.8135,
                "lpips": 0.1462,
                "lpips_crop": 0.2760,
                "outside_l1": 0.00001,
                "fid_paired": 13.53,
                "fid_unpaired": 18.86,
                "kid_unpaired": 0.00283,
                "clip_i": 0.7434,
                "speed_t4_s": 9.02,
                "vram_gb": 2.58,
            },
            "strengths": "Bảo toàn vùng ngoài gần như tuyệt đối (Outside L1 = 0,00001), rất nhẹ VRAM (2,58 GB).",
            "limitations": "Đi qua không gian nén VAE 8× nên chi tiết chữ nhỏ / họa tiết mảnh có thể hơi mịn.",
        },
        {
            "id": "fashn",
            "name": "FASHN VTON v1.5 (LoRA)",
            "family": "Pixel-Space MMDiT + Rectified Flow Matching",
            "badge": "Chất lượng tối đa",
            "params": "6,55M LoRA rank 16 / 972M base (1 adapter chung, step 37.800)",
            "training": "28 epoch (37.800 bước, patience 10) · Kaggle 2× T4 DDP (~68,4 giờ)",
            "loss": "Pixel-space Flow Matching MSE (v = x₁ − x₀, loại bỏ padding)",
            "checkpoint": str(FASHN_ADAPTER_ROOT),
            "metrics": {
                "ssim": 0.8565,
                "lpips": 0.0784,
                "lpips_crop": 0.1661,
                "outside_l1": 0.00065,
                "fid_paired": 8.56,
                "fid_unpaired": 15.59,
                "kid_unpaired": 0.00185,
                "clip_i": 0.7443,
                "speed_t4_s": 83.51,
                "vram_gb": 2.90,
            },
            "strengths": "Dẫn đầu toàn diện về chất lượng (SSIM 0,8565, LPIPS 0,0784, FID 8,56/15,59), giữ chữ & họa tiết cực sắc nét.",
            "limitations": "Chi phí suy luận cao hơn trên GPU cũ; tăng tốc rõ rệt trên GPU hỗ trợ native BF16 (RTX 30xx/40xx).",
        },
    ],
}


def write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(12):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.05 * (attempt + 1))


def read_json_safe(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, PermissionError):
        return default


def resolve_catvton_run(category: str) -> dict:
    """Resolve best checkpoint path and calibrated LoRA scale for a CatVTON v3 category."""
    run_name = CATEGORY_INFO[category]["catvton_run"]
    run_dir = CATVTON_RUNS_ROOT / run_name
    best_path = run_dir / "best.json"
    if not best_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {best_path}")
    best = json.loads(best_path.read_text(encoding="utf-8"))
    ckpt_dir = (run_dir / best["checkpoint_dir"]).resolve()
    lora_path = ckpt_dir / "unet_lora.safetensors"
    if not lora_path.is_file():
        raise FileNotFoundError(f"Thiếu trọng số CatVTON LoRA: {lora_path}")
    cal_scale = 1.0
    cal_path = run_dir / "calibration.json"
    if cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        if cal.get("checkpoint_dir") == best["checkpoint_dir"]:
            cal_scale = float(cal.get("lora_scale", 1.0))
    return {
        "run_name": run_name,
        "category": category,
        "rank": int(best["rank"]),
        "trained_steps": int(best["trained_steps"]),
        "completed_epochs": int(best.get("completed_epochs", 0)),
        "val_loss": best.get("val_loss"),
        "checkpoint_dir": best["checkpoint_dir"],
        "lora_path": lora_path,
        "calibrated_scale": cal_scale,
    }


def check_all_assets() -> dict:
    """Verify availability of base models and user-provided checkpoints."""
    gp_warp = GPVTON_CKPT_ROOT / "warp_best.pth"
    gp_gen = GPVTON_CKPT_ROOT / "gen_best.pth"
    fashn_lora = FASHN_ADAPTER_ROOT / "best_adapter.safetensors"
    catvton_ok = all(
        (CATVTON_RUNS_ROOT / CATEGORY_INFO[c]["catvton_run"] / "best.json").is_file()
        for c in CATEGORIES
    )
    return {
        "preprocessing": {
            "segformer": (SEGFORMER_DIR / "model.safetensors").is_file(),
            "vitpose": (VITPOSE_DIR / "model.safetensors").is_file(),
            "densepose": DENSEPOSE_SCRIPT_PATH.is_file(),
            "dwpose": (DWPOSE_DIR / "yolox_l.onnx").is_file() and (DWPOSE_DIR / "dw-ll_ucoco_384.onnx").is_file(),
        },
        "models": {
            "gpvton": gp_warp.is_file() and gp_gen.is_file() and (GPVTON_REPO / "models" / "afwm.py").is_file(),
            "catvton": (
                catvton_ok
                and (SD15_INPAINT_DIR / "unet" / "diffusion_pytorch_model.fp16.safetensors").is_file()
                and CATVTON_ATTENTION_PATH.is_file()
                and (VAE_MSE_DIR / "diffusion_pytorch_model.safetensors").is_file()
            ),
            "fashn": fashn_lora.is_file() and FASHN_BASE_WEIGHTS.is_file(),
        },
    }
