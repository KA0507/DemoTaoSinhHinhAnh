"""GP-VTON (Scratch) inference runner — faithful in-memory port of Group 8's 2-stage GAN pipeline.

Reimplements AlignedDataset DressCode tensor construction cleanly in pure NumPy/OpenCV (no pycocotools
or Unix-path assumptions) and loads the exact trained AFWM_Dressescode_lrarms(opt, 51) +
ResUnetGenerator(36, 4, 5, ngf=64) checkpoints from warp_best.pth and gen_best.pth.
"""
from __future__ import annotations

import contextlib
import gc
import io
import math
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from ..config import CATEGORY_INFO, GPVTON_CKPT_ROOT, GPVTON_REPO, STD_HEIGHT, STD_WIDTH
from ..preprocessing import PreparedInputs

_GP_MODULES = None


def _import_gpvton_modules():
    """Import GP-VTON modules safely (TrainOptions().parse() executes at import time)."""
    global _GP_MODULES
    if _GP_MODULES is not None:
        return _GP_MODULES

    if str(GPVTON_REPO) not in sys.path:
        sys.path.insert(0, str(GPVTON_REPO))
    saved_argv = sys.argv
    sys.argv = [
        "gpvton",
        "--name",
        "gpvton_scratch_lr1_seed42",
        "--checkpoints_dir",
        str(GPVTON_REPO / "_opt"),
        "--dataroot",
        str(GPVTON_REPO),
        "--dataset",
        "dresscode",
        "--resolution",
        "512",
        "--resize_or_crop",
        "None",
        "--batchSize",
        "1",
        "--num_gpus",
        "1",
        "--image_pairs_txt",
        "train_pairs.txt",
        "--lr",
        "0.00005",
        "--lr_D",
        "0.00005",
        "--no_flip",
        "--gpu_ids",
        "0" if torch.cuda.is_available() else "-1",
    ]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from options.train_options import TrainOptions

            opt = TrainOptions().parse(save=False)
            import models.afwm as gpafwm
            import models.networks as gpnet
    finally:
        sys.argv = saved_argv

    _GP_MODULES = (opt, gpafwm, gpnet)
    return _GP_MODULES


def _fp32_forward(mod: nn.Module) -> None:
    orig_f = mod.forward

    def wrapped(*args):
        args = [a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args]
        with torch.autocast("cuda", enabled=False):
            return orig_f(*args)

    mod.forward = wrapped


def _force_fp32_flow_heads(warper: nn.Module) -> nn.Module:
    fl = warper.aflow_net
    for heads in (fl.netLeftMain, fl.netTorsoMain, fl.netRightMain):
        for level in heads:
            for sub in level:
                _fp32_forward(sub)
    return warper


def _load_ckpt(model: nn.Module, path: Path, device: torch.device) -> tuple[nn.Module, int]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    r = model.load_state_dict(ck["model"], strict=False)
    miss = [k for k in r.missing_keys if k != "aflow_net.weight"]
    if miss or r.unexpected_keys:
        raise RuntimeError(f"GP-VTON checkpoint mismatch ({path.name}): miss={miss[:5]} extra={r.unexpected_keys[:5]}")
    return model.to(device).eval(), int(ck.get("step", 0))


def _rect_poly_mask(a: float, b: float, c: float, d: float, h: int, w: int) -> np.ndarray:
    """Pure OpenCV equivalent of AlignedDataset.get_rectangle_mask (no pycocotools needed)."""
    x1, y1 = a + (b - d) / 4.0, b + (c - a) / 4.0
    x2, y2 = a - (b - d) / 4.0, b - (c - a) / 4.0
    x3, y3 = c + (b - d) / 4.0, d + (c - a) / 4.0
    x4, y4 = c - (b - d) / 4.0, d - (c - a) / 4.0

    v0_x, v0_y = c - a, d - b
    v1_x, v1_y = x3 - x1, y3 - y1
    v2_x, v2_y = x4 - x1, y4 - y1
    n0 = math.hypot(v0_x, v0_y)
    n1 = math.hypot(v1_x, v1_y)
    n2 = math.hypot(v2_x, v2_y)
    if n0 < 1e-6 or n1 < 1e-6 or n2 < 1e-6:
        return np.zeros((h, w, 1), dtype=np.float32)
    cos1 = (v0_x * v1_x + v0_y * v1_y) / (n0 * n1)
    cos2 = (v0_x * v2_x + v0_y * v2_y) / (n0 * n2)
    if cos1 < cos2:
        pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], dtype=np.int32)
    else:
        pts = np.array([[x1, y1], [x2, y2], [x4, y4], [x3, y3]], dtype=np.int32)
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(canvas, [pts], 255)
    return canvas[..., None].astype(np.float32)


def _get_hand_mask(hand_kps: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    s_x, s_y, s_c = hand_kps[0]
    e_x, e_y, e_c = hand_kps[1]
    w_x, w_y, w_c = hand_kps[2]
    up_mask = np.ones((h, w, 1), dtype=np.float32)
    bottom_mask = np.ones((h, w, 1), dtype=np.float32)
    if s_c > 0.1 and e_c > 0.1:
        up_mask = _rect_poly_mask(s_x, s_y, e_x, e_y, h, w)
        up_mask = cv2.dilate(up_mask, np.ones((50, 50), np.uint8), iterations=1)
        up_mask = (up_mask > 0).astype(np.float32)[..., None]
    if e_c > 0.1 and w_c > 0.1:
        bottom_mask = _rect_poly_mask(e_x, e_y, w_x, w_y, h, w)
        bottom_mask = cv2.dilate(bottom_mask, np.ones((30, 30), np.uint8), iterations=1)
        bottom_mask = (bottom_mask > 0).astype(np.float32)[..., None]
    return up_mask, bottom_mask


def _get_palm_mask(parsing_hw1: np.ndarray, kps_b25: np.ndarray) -> np.ndarray:
    h, w = parsing_hw1.shape[:2]
    l_up, l_bot = _get_hand_mask(kps_b25[[5, 6, 7], :].copy(), h, w)
    r_up, r_bot = _get_hand_mask(kps_b25[[2, 3, 4], :].copy(), h, w)

    def _sub(hand_m, up_m, bot_m):
        hand_m = hand_m - ((hand_m + up_m) == 2).astype(np.float32)
        return hand_m - ((hand_m + bot_m) == 2).astype(np.float32)

    l_palm = _sub((parsing_hw1 == 15).astype(np.float32), l_up, l_bot)
    r_palm = _sub((parsing_hw1 == 16).astype(np.float32), r_up, r_bot)
    return ((l_palm + r_palm) > 0).astype(np.uint8)


def _norm_rgb(im: Image.Image) -> torch.Tensor:
    arr = np.array(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _build_pose_tensor(kps_b25: np.ndarray, h: int = STD_HEIGHT, w: int = STD_WIDTH, r: int = 8) -> torch.Tensor:
    pose_map = torch.zeros((25, h, w), dtype=torch.float32)
    for i in range(25):
        one = Image.new("L", (w, h), 0)
        px, py = float(kps_b25[i, 0]), float(kps_b25[i, 1])
        if px > 1 and py > 1:
            draw = ImageDraw.Draw(one)
            draw.rectangle((px - r, py - r, px + r, py + r), fill=255, outline=255)
        pose_map[i] = torch.from_numpy(np.array(one, dtype=np.float32) / 127.5 - 1.0)
    return pose_map


def _preserve_mask3(parsing_hw1: np.ndarray, palm_hw1: np.ndarray, ctype: str, stage: str) -> torch.Tensor:
    if ctype == "upper":
        keep = [1, 2, 3, 4, 7, 8, 9, 10, 12, 13, 14, 17, 18, 19, 20, 23, 26, 27, 28]
        pm = np.isin(parsing_hw1, keep).astype(np.float32) + palm_hw1.astype(np.float32)
        pm = np.clip(pm, 0.0, 1.0)
    else:
        keep = [1, 2, 3, 4, 5, 6, 7, 11, 12, 14, 15, 16, 21, 22, 23, 24, 25, 26, 27, 28]
        if stage == "gen":
            keep = keep + [8, 19, 20]
        pm = np.isin(parsing_hw1, keep).astype(np.float32)
    return torch.from_numpy(pm.transpose(2, 0, 1)).float()


def _skin_color_tensor(person_np: np.ndarray, parsing_hw1: np.ndarray) -> torch.Tensor:
    skin_mask = np.isin(parsing_hw1, [14, 11, 15, 16, 17, 18]).astype(np.uint8)
    skin = skin_mask * person_np
    med = []
    for ch in range(3):
        vals = skin[..., ch].reshape(-1)
        valid = vals[vals > 0]
        med.append(float(np.median(valid)) if len(valid) > 0 else 127.5)
    h, w = parsing_hw1.shape[:2]
    arms = np.stack([np.full((h, w), v, dtype=np.float32) for v in med], axis=0)
    t = torch.from_numpy(arms) / 127.5 - 1.0
    return torch.nan_to_num(t, nan=0.0)


def run_gpvton(
    prepared: PreparedInputs,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """Run GP-VTON Stage 1 (Warper AFWM) + Stage 2 (ResUNet Generator) and return result + telemetry."""
    warp_ckpt = GPVTON_CKPT_ROOT / "warp_best.pth"
    gen_ckpt = GPVTON_CKPT_ROOT / "gen_best.pth"
    if not warp_ckpt.is_file() or not gen_ckpt.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint GP-VTON tại {GPVTON_CKPT_ROOT} (cần warp_best.pth và gen_best.pth).")

    if prepared.person_parse_29 is None or prepared.garment_parse_29 is None or prepared.densepose_i_std is None:
        raise RuntimeError("Thiếu dữ liệu tiền xử lý GP-VTON (DensePose / Parsing).")

    opt, gpafwm, gpnet = _import_gpvton_modules()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    ctype = CATEGORY_INFO[prepared.category]["gpvton_ctype"]

    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb(0, 2, "Nạp GP-VTON Warper (AFWM) & Generator (ResUNet)")

    # Build exact tensors in-memory
    P_tensor = _norm_rgb(prepared.person_std).unsqueeze(0).to(device)
    C_tensor = _norm_rgb(prepared.garment_std).unsqueeze(0).to(device)
    CM_tensor = torch.from_numpy((prepared.cloth_mask_std > 127).astype(np.float32))[None, None].to(device)
    agn_tensor = torch.from_numpy((np.asarray(prepared.agnostic_mask_std) > 127).astype(np.float32))[None, None].to(device)

    pose_tensor = _build_pose_tensor(prepared.kps_body25_std).unsqueeze(0).to(device)
    dpi = torch.from_numpy(prepared.densepose_i_std.astype(np.int64))[None, None].clamp(0, 24).to(device)
    densepose_oh = torch.zeros((1, 25, STD_HEIGHT, STD_WIDTH), device=device).scatter_(1, dpi, 1.0) * 2.0 - 1.0

    parsing_hw1 = prepared.person_parse_29[..., None]
    palm_hw1 = _get_palm_mask(parsing_hw1, prepared.kps_body25_std)
    pm3_warp = (_preserve_mask3(parsing_hw1, palm_hw1, ctype, "warp").unsqueeze(0).to(device)) * (1.0 - agn_tensor)

    g_parse = prepared.garment_parse_29[..., None].astype(int)
    if ctype == "upper":
        lm_np = (g_parse == 21).astype(np.float32)
        tm_np = ((g_parse == 5) | (g_parse == 24) | (g_parse == 13)).astype(np.float32)
        rm_np = (g_parse == 22).astype(np.float32)
        flabel_np = (lm_np * 1.0 + tm_np * 2.0 + rm_np * 3.0) / 6.0
        ctype_val = 1.0 / 3.0
    else:
        lm_np = (g_parse == 9).astype(np.float32)
        tm_np = (g_parse == 13).astype(np.float32)
        rm_np = (g_parse == 10).astype(np.float32)
        flabel_np = (lm_np * 4.0 + tm_np * 5.0 + rm_np * 6.0) / 6.0
        ctype_val = 2.0 / 3.0

    lm = torch.from_numpy(lm_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    tm = torch.from_numpy(tm_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    rm = torch.from_numpy(rm_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    flabel = torch.from_numpy(flabel_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    cloth_type_t = torch.full((1, 1, STD_HEIGHT, STD_WIDTH), ctype_val, dtype=torch.float32, device=device)

    warper = _force_fp32_flow_heads(gpafwm.AFWM_Dressescode_lrarms(opt, 51))
    warper, warp_step = _load_ckpt(warper, warp_ckpt, device)
    G = gpnet.ResUnetGenerator(36, 4, 5, ngf=64, norm_layer=nn.BatchNorm2d)
    G, gen_step = _load_ckpt(G, gen_ckpt, device)

    try:
        with torch.inference_mode():
            # Stage 1: LFGP Warping
            if progress_cb:
                progress_cb(1, 2, "GP-VTON GĐ1: Warping trang phục (AFWM)")
            clothes = C_tensor * CM_tensor
            concat = torch.cat([densepose_oh, pose_tensor, pm3_warp], dim=1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                out = warper(
                    concat,
                    clothes,
                    CM_tensor,
                    flabel,
                    clothes * lm,
                    clothes * tm,
                    clothes * rm,
                    lm,
                    tm,
                    rm,
                    pm3_warp,
                    cloth_type_t,
                )

            # Exact fuse_warp logic (FP32 grid_sample)
            last_flow, seg_list = out[0].float(), out[-1]
            lf, tf, rf = last_flow[0:1], last_flow[1:2], last_flow[2:3]
            gs = lambda inp, fl, mode: F.grid_sample(inp, fl.permute(0, 2, 3, 1), mode=mode, padding_mode="zeros")
            lw, tw, rw = gs(clothes * lm, lf, "bilinear"), gs(clothes * tm, tf, "bilinear"), gs(clothes * rm, rf, "bilinear")
            le, te, re_ = gs(lm, lf, "nearest"), gs(tm, tf, "nearest"), gs(rm, rf, "nearest")
            seg = seg_list[-1].float().argmax(1, keepdim=True).float()
            off = 0.0 if ctype in ("upper", "dresses") else 3.0
            lm_, tm_, rm_ = (seg == 1.0 + off).float(), (seg == 2.0 + off).float(), (seg == 3.0 + off).float()
            fusion = (lw * lm_ + tw * tm_ + rw * rm_) * (1.0 - pm3_warp)
            edge_map = (le * lm_ * (1.0 + off) + te * tm_ * (2.0 + off) + re_ * rm_ * (3.0 + off)) * (1.0 - pm3_warp)
            edge_map = edge_map + (seg == 7.0).float() * 7.0 + (seg == 8.0).float() * 8.0 + (seg == 9.0).float() * 9.0

            # Quantize exactly like PNG save/load between stage 1 & stage 2
            warped_rgb_u8 = ((fusion[0].clamp(-1, 1).permute(1, 2, 0).cpu().numpy() + 1.0) / 2.0 * 255.0).astype(np.uint8)
            warped_cloth_pil = Image.fromarray(warped_rgb_u8, mode="RGB")
            warped_parse_u8 = edge_map[0, 0].cpu().numpy().astype(np.uint8)

            WC_tensor = _norm_rgb(warped_cloth_pil).unsqueeze(0).to(device)
            WE_np = np.isin(warped_parse_u8, [1, 2, 3, 4, 5, 6]).astype(np.float32)
            WE_tensor = torch.from_numpy(WE_np)[None, None].to(device)
            ANL_np = (
                (warped_parse_u8 == 7).astype(np.float32) * 1.0
                + (warped_parse_u8 == 8).astype(np.float32) * 2.0
                + (warped_parse_u8 == 9).astype(np.float32) * 3.0
            ) / 3.0
            ANL_tensor = torch.from_numpy(ANL_np)[None, None].to(device)

            # Stage 2: ResUNet Generator (36 channels)
            if progress_cb:
                progress_cb(2, 2, "GP-VTON GĐ2: Tổng hợp ảnh thử đồ (ResUNet)")
            pm3_gen = (
                _preserve_mask3(parsing_hw1, palm_hw1, ctype, "gen").unsqueeze(0).to(device)
                * (1.0 - WE_tensor)
                * (1.0 - agn_tensor)
            )
            AMC_tensor = _skin_color_tensor(np.array(prepared.person_std), parsing_hw1).unsqueeze(0).to(device)
            gin = torch.cat([P_tensor * pm3_gen, WC_tensor, WE_tensor, ANL_tensor, AMC_tensor, pose_tensor], dim=1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                gout = G(gin)
                p_r, m = torch.split(gout, [3, 1], dim=1)
                p_r, m = torch.tanh(p_r), torch.sigmoid(m) * WE_tensor
                y = WC_tensor * m + p_r * (1.0 - m)

            out_u8 = ((y[0].float().clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
            result_im = Image.fromarray(out_u8, mode="RGB")

        if use_cuda:
            torch.cuda.synchronize(device)
        elapsed_s = time.perf_counter() - t0
        peak_vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if use_cuda else 0.0
    finally:
        del warper, G
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return {
        "image": result_im,
        "warped_cloth": warped_cloth_pil,
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "meta": {
            "warp_step": warp_step,
            "gen_step": gen_step,
            "working_size": [STD_WIDTH, STD_HEIGHT],
            "dtype": "fp16-amp" if use_cuda else "fp32",
        },
    }
