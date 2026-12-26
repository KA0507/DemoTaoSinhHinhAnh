"""FASHN VTON v1.5 + LoRA (Step 37,800) inference runner — faithful port of Group 8's MMDiT pipeline."""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F

from ..config import (
    CATEGORY_INFO,
    FASHN_ADAPTER_ROOT,
    FASHN_BASE_WEIGHTS,
    FASHN_REPO,
    STD_HEIGHT,
    STD_WIDTH,
)
from ..preprocessing import PreparedInputs

LORA_PATTERN = re.compile(
    r"^(double_blocks\.\d+\.(img_attn|txt_attn)\.(qkv|proj)|single_blocks\.\d+\.(linear1|linear2))$"
)

MODEL_H = 528
MODEL_W = 384


class _LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        update = F.linear(F.linear(self.dropout(x.to(self.lora_A.dtype)), self.lora_A), self.lora_B)
        return base_out + (update * self.scaling).to(base_out.dtype)


def _inject_lora(model: nn.Module, rank: int, alpha: int, dropout: float) -> None:
    matched = [(n, l) for n, l in model.named_modules() if isinstance(l, nn.Linear) and LORA_PATTERN.fullmatch(n)]
    for n, l in matched:
        parent, leaf = n.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, _LoRALinear(l, rank, alpha, dropout))


def _load_adapter(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    wanted = {n for n in params if n.endswith((".lora_A", ".lora_B"))}
    if set(state) != wanted:
        raise ValueError(
            f"FASHN LoRA keys không khớp! missing={len(wanted - set(state))} extra={len(set(state) - wanted)}"
        )
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v.to(device=params[n].device, dtype=params[n].dtype))


def _sym_pad(arr: np.ndarray, hw: tuple[int, int], val: int = 0) -> np.ndarray:
    h, w = arr.shape[:2]
    th, tw = hw
    t, l = (th - h) // 2, (tw - w) // 2
    out = np.full((th, tw) + arr.shape[2:], val, dtype=arr.dtype)
    out[t : t + h, l : l + w] = arr
    return out


def _norm_tensor(arr: np.ndarray) -> torch.Tensor:
    arr = _sym_pad(arr, (MODEL_H, MODEL_W), 0)
    if arr.ndim == 2:
        arr = arr[..., None]
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 127.5 - 1.0


def _unpad_pil(tensor: torch.Tensor) -> Image.Image:
    t, l = (MODEL_H - STD_HEIGHT) // 2, (MODEL_W - STD_WIDTH) // 2
    crop = tensor[..., t : t + STD_HEIGHT, l : l + STD_WIDTH]
    arr = (crop.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5
    return Image.fromarray(arr.permute(1, 2, 0).round().byte().numpy(), mode="RGB")


def run_fashn(
    prepared: PreparedInputs,
    steps: int = 20,
    guidance: float = 1.5,
    time_shift_mu: float = 1.5,
    seed: int = 42,
    use_lora: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """Run FASHN VTON v1.5 (+ best step 37,800 LoRA adapter) and return result + telemetry."""
    from safetensors.torch import load_file

    src_dir = FASHN_REPO / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from fashn_vton.tryon_mmdit import TryOnModel
    from fashn_vton.utils.sampling import get_rf_schedule

    adapter_path = FASHN_ADAPTER_ROOT / "best_adapter.safetensors"
    meta_path = FASHN_ADAPTER_ROOT / "best_adapter.json"
    if not FASHN_BASE_WEIGHTS.is_file():
        raise FileNotFoundError(f"Thiếu base weights FASHN v1.5 tại {FASHN_BASE_WEIGHTS}. Chạy scripts/download_models.py.")
    if use_lora and not adapter_path.is_file():
        raise FileNotFoundError(f"Thiếu FASHN LoRA adapter tại {adapter_path}")

    rank, alpha, dropout, best_step = 16, 16, 0.05, 37800
    if meta_path.is_file():
        meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
        best_step = int(meta_json.get("step", 37800))
        sc = meta_json.get("signature", {}).get("config", {})
        rank = int(sc.get("rank", rank))
        alpha = int(sc.get("alpha", alpha))
        dropout = float(sc.get("dropout", dropout))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )

    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb(0, steps, f"Nạp FASHN VTON v1.5 (MMDiT 972M + LoRA step {best_step})")

    # Build inputs matching training & evaluation protocol exactly
    edit = np.asarray(prepared.agnostic_mask_std) > 127
    ca = np.array(prepared.person_std).copy()
    ca[edit] = 127
    garment_pad = np.array(
        ImageOps.pad(prepared.garment_orig, (STD_WIDTH, STD_HEIGHT), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
    )
    if prepared.dwpose_gray_std is None:
        raise RuntimeError("Thiếu ảnh DWPose grayscale cho FASHN VTON v1.5.")
    pose = np.array(prepared.dwpose_gray_std.convert("L"))
    cat_id = CATEGORY_INFO[prepared.category]["fashn_category_id"]

    cond = {
        "ca_images": _norm_tensor(ca).unsqueeze(0).to(device),
        "garment_images": _norm_tensor(garment_pad).unsqueeze(0).to(device),
        "person_poses": _norm_tensor(pose).unsqueeze(0).to(device),
        "garment_poses": _norm_tensor(np.zeros_like(pose)).unsqueeze(0).to(device),
        "garment_categories": torch.tensor([cat_id], dtype=torch.long, device=device),
    }

    with torch.device("meta"):
        model = TryOnModel(input_shape=(MODEL_H, MODEL_W))
    model.load_state_dict(load_file(str(FASHN_BASE_WEIGHTS), device="cpu"), strict=True, assign=True)
    model.to(device=device, dtype=dtype)
    if use_lora:
        _inject_lora(model, rank=rank, alpha=alpha, dropout=dropout)
        _load_adapter(model, load_file(str(adapter_path), device="cpu"))
    model.eval()

    try:
        with torch.inference_mode():
            gen = torch.Generator(device=device).manual_seed(int(seed))
            x = torch.randn((1, 3, MODEL_H, MODEL_W), device=device, dtype=torch.float32, generator=gen)
            sched = get_rf_schedule(steps, mu=time_shift_mu)
            mc = torch.ones(1, device=device, dtype=torch.bool)
            mu_mask = torch.zeros(1, device=device, dtype=torch.bool)

            for i, (t_start, t_end) in enumerate(zip(sched[:-1], sched[1:])):
                t_tensor = torch.full((1,), t_start, device=device, dtype=torch.float32)
                with torch.autocast("cuda", dtype=dtype, enabled=use_cuda, cache_enabled=False):
                    vc = model(x, t_tensor, **cond, mask=mc)["x"]
                    if guidance == 1.0 or i == steps - 1:
                        vel = vc.float()
                    else:
                        vu = model(x, t_tensor, **cond, mask=mu_mask)["x"]
                        vel = vu.float() + guidance * (vc.float() - vu.float())
                x = x + (t_end - t_start) * vel
                if progress_cb:
                    progress_cb(i + 1, steps, f"FASHN v1.5 Flow bước {i + 1}/{steps}")

            result_im = _unpad_pil(x[0])

        if use_cuda:
            torch.cuda.synchronize(device)
        elapsed_s = time.perf_counter() - t0
        peak_vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if use_cuda else 0.0
    finally:
        del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return {
        "image": result_im,
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "meta": {
            "step": best_step if use_lora else 0,
            "lora_rank": rank if use_lora else 0,
            "steps": steps,
            "guidance": guidance,
            "working_size": [STD_WIDTH, STD_HEIGHT],
            "padded_size": [MODEL_W, MODEL_H],
            "dtype": str(dtype).replace("torch.", ""),
        },
    }
