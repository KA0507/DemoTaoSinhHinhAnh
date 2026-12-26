"""Shared preprocessing pipeline for GP-VTON, CatVTON (LoRA v3), and FASHN VTON v1.5.

Given only a person image, a garment image, and a category (mens/womens x upperwear/lowerwear),
produces all conditioning artifacts required by the three models under the shared 512x384 protocol:
  - Standardized 384x512 person & garment RGB images
  - Shared binary agnostic mask (SegFormer-B2-clothes + ViTPose, or user-provided mask)
  - Garment binary mask (alpha-aware or 4-corner color-diff + morphological closing)
  - BODY_25 keypoints (derived from ViTPose COCO-17)
  - DensePose I-index map (0..24) via TorchScript R50-FPN (for GP-VTON)
  - 29-class GP-VTON human parsing & geometric garment parsing (for GP-VTON)
  - DWPose grayscale skeleton (for FASHN VTON v1.5)
"""
from __future__ import annotations

import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .config import (
    CATEGORIES,
    CATEGORY_INFO,
    DENSEPOSE_SCRIPT_PATH,
    DWPOSE_DIR,
    FASHN_REPO,
    SEGFORMER_DIR,
    STD_HEIGHT,
    STD_WIDTH,
    VITPOSE_DIR,
)

# --- DensePose part indices (I in 1..24) ---
DP_TORSO = [1, 2]
DP_L_ARM = [4, 15, 17, 19, 21]
DP_R_ARM = [3, 16, 18, 20, 22]
DP_L_LEG = [5, 8, 10, 12, 14]
DP_R_LEG = [6, 7, 9, 11, 13]

# COCO-17 -> OpenPose BODY_25 index mapping (from GP-VTON training pipeline)
_B25_FROM_COCO17 = {
    0: 0,
    2: 6,
    3: 8,
    4: 10,
    5: 5,
    6: 7,
    7: 9,
    9: 12,
    10: 14,
    11: 16,
    12: 11,
    13: 13,
    14: 15,
    15: 2,
    16: 1,
    17: 4,
    18: 3,
}

# Visualization palette for 29-class GP-VTON parsing
PARSE_COLORS = {
    0: (0, 0, 0),
    1: (128, 0, 0),
    2: (80, 40, 0),
    4: (0, 128, 128),
    5: (0, 200, 0),
    6: (0, 150, 0),
    9: (255, 60, 60),
    10: (60, 60, 255),
    11: (255, 255, 255),
    12: (128, 128, 0),
    13: (255, 220, 0),
    14: (255, 180, 150),
    15: (255, 0, 255),
    16: (0, 255, 255),
    17: (160, 80, 80),
    18: (80, 80, 160),
    19: (90, 90, 90),
    20: (60, 60, 60),
    21: (255, 0, 0),
    22: (0, 0, 255),
    23: (128, 0, 128),
    28: (200, 120, 0),
}


@dataclass
class PreparedInputs:
    category: str
    person_orig: Image.Image
    garment_orig: Image.Image
    person_std: Image.Image        # 384x512 RGB
    garment_std: Image.Image       # 384x512 RGB
    agnostic_mask_orig: Image.Image  # L binary at person_orig.size
    agnostic_mask_std: Image.Image   # L binary at 384x512
    mask_source: str               # "auto" | "manual"
    cloth_mask_std: np.ndarray     # (512, 384) uint8 0/255
    seg_atr18_std: Optional[np.ndarray] = None     # (512, 384) uint8
    seg_names: Optional[list[str]] = None
    kps_coco17_std: Optional[np.ndarray] = None    # (17, 3) float32 at 384x512
    kps_body25_std: Optional[np.ndarray] = None    # (25, 3) float32 at 384x512
    densepose_i_std: Optional[np.ndarray] = None   # (512, 384) uint8 0..24
    person_parse_29: Optional[np.ndarray] = None   # (512, 384) uint8
    garment_parse_29: Optional[np.ndarray] = None  # (512, 384) uint8
    dwpose_gray_std: Optional[Image.Image] = None  # L 384x512


def read_rgb_and_alpha(source: str | Path | Image.Image, background_color="white") -> tuple[Image.Image, Optional[np.ndarray]]:
    """Read image with EXIF orientation, returning RGB image and optional original alpha mask (0/255)."""
    def _convert(im: Image.Image) -> tuple[Image.Image, Optional[np.ndarray]]:
        im = ImageOps.exif_transpose(im)
        alpha_arr = None
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            a = np.array(rgba.getchannel("A"))
            if (a < 250).mean() > 0.02 and (a > 127).mean() > 0.02:
                alpha_arr = np.where(a > 127, 255, 0).astype(np.uint8)
            bg = Image.new("RGB", rgba.size, background_color)
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return bg, alpha_arr
        return im.convert("RGB"), None

    if isinstance(source, Image.Image):
        return _convert(source)
    with Image.open(source) as im:
        return _convert(im)


def _edge_median_color(im: Image.Image) -> tuple[int, int, int]:
    arr = np.array(im.convert("RGB"))
    border = np.concatenate(
        [arr[:4, :, :].reshape(-1, 3), arr[-4:, :, :].reshape(-1, 3), arr[:, :4, :].reshape(-1, 3), arr[:, -4:, :].reshape(-1, 3)],
        axis=0,
    )
    med = np.median(border, axis=0).astype(int)
    return int(med[0]), int(med[1]), int(med[2])


def to_standard_frame(image: Image.Image, target_size=(STD_WIDTH, STD_HEIGHT), bg_color=None, is_mask=False) -> Image.Image:
    """Convert arbitrary image to standard 384x512 frame without distortion.

    If aspect ratio is already close to 3:4 (within 8%), resize directly.
    Otherwise pad symmetrically with border color (or black for masks) to preserve proportions.
    """
    tw, th = target_size
    w, h = image.size
    target_ar = tw / th
    ar = w / max(1, h)
    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
    if abs(ar - target_ar) / target_ar <= 0.08:
        return image.resize((tw, th), resample)
    fill = 0 if is_mask else (bg_color if bg_color is not None else _edge_median_color(image))
    return ImageOps.pad(image, (tw, th), method=resample, color=fill)


def extract_cloth_mask(
    cloth_image: Image.Image,
    alpha_hint: Optional[np.ndarray] = None,
    bg_diff_thresh: int = 15,
    min_component_size: int = 150,
) -> np.ndarray:
    """Extract clean binary garment mask (0/255) from a flat-lay garment image."""
    if alpha_hint is not None:
        m = cv2.resize(alpha_hint, cloth_image.size, interpolation=cv2.INTER_NEAREST)
        return np.where(m > 127, 255, 0).astype(np.uint8)

    arr = np.array(cloth_image.convert("RGB"))
    corners = np.concatenate(
        [
            arr[:5, :5, :].reshape(-1, 3),
            arr[:5, -5:, :].reshape(-1, 3),
            arr[-5:, :5, :].reshape(-1, 3),
            arr[-5:, -5:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(corners, axis=0)
    diff = np.max(np.abs(arr.astype(np.float32) - bg_color.astype(np.float32)), axis=-1)
    binary = diff > bg_diff_thresh
    binary = ndimage.binary_closing(binary, structure=np.ones((5, 5)))
    binary = ndimage.binary_fill_holes(binary)
    labeled, num_features = ndimage.label(binary)
    if num_features > 0:
        sizes = ndimage.sum(binary, labeled, range(num_features + 1))
        keep = sizes >= min_component_size
        binary = keep[labeled]
    if binary.mean() < 0.01:
        # Fallback for unusual backgrounds: simple non-white threshold
        binary = (arr.astype(np.int16) < 240).any(axis=-1)
        binary = ndimage.binary_fill_holes(binary)
    return (binary.astype(np.uint8)) * 255


def _expand(active: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return active
    k = 2 * radius + 1
    u8 = active.astype(np.uint8)
    u8 = cv2.dilate(u8, np.ones((1, k), np.uint8), iterations=1)
    u8 = cv2.dilate(u8, np.ones((k, 1), np.uint8), iterations=1)
    return u8 > 0


def run_segformer(image: Image.Image, device: str = "cuda") -> tuple[np.ndarray, list[str]]:
    """Run SegFormer-B2-clothes with flip TTA; returns (ATR-18 uint8 labels, label names)."""
    import torch
    from torch.nn.functional import interpolate
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    if not (SEGFORMER_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(f"Thiếu SegFormer tại {SEGFORMER_DIR}. Hãy chạy scripts/download_models.py.")
    settings = json.loads((SEGFORMER_DIR / "preprocessor_config.json").read_text(encoding="utf-8"))
    processor = SegformerImageProcessor(
        **{k: v for k, v in settings.items() if k not in ("feature_extractor_type", "reduce_labels")}
    )
    model = SegformerForSemanticSegmentation.from_pretrained(str(SEGFORMER_DIR), local_files_only=True).eval().to(device)
    seg_names = [model.config.id2label[i].lower() for i in range(len(model.config.id2label))]
    small = ImageOps.contain(image.convert("RGB"), (1024, 1024))
    with torch.inference_mode():
        inputs = processor(images=small, return_tensors="pt").pixel_values.to(device)
        logits = model(inputs).logits
        flipped = model(inputs.flip(-1)).logits.flip(-1)
        # Swap left/right classes after horizontal mirror
        logits += flipped[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 9, 11, 13, 12, 15, 14, 16, 17]]
        labels = (
            interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
            .argmax(1)[0]
            .byte()
            .cpu()
            .numpy()
        )
    del model, logits, flipped, inputs
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return labels, seg_names


def run_vitpose(image: Image.Image, labels: np.ndarray, device: str = "cuda") -> Optional[np.ndarray]:
    """Run ViTPose-base-simple on person bounding box; returns (17, 3) COCO-17 keypoints in image coords."""
    import torch
    from transformers import VitPoseForPoseEstimation

    if not (VITPOSE_DIR / "model.safetensors").is_file() or not labels.any():
        return None
    ys, xs = np.nonzero(labels)
    x0, x1 = np.percentile(xs, [0.1, 99.9])
    y0, y1 = np.percentile(ys, [0.1, 99.9])
    height = max(y1 - y0, (x1 - x0) * 4 / 3, 1.0) * 1.25
    width = height * 0.75
    x0, y0 = (x0 + x1 - width) / 2.0, (y0 + y1 - height) / 2.0
    box = (x0, y0, x0 + width, y0 + height)
    frame = image.convert("RGB").transform((192, 256), Image.Transform.EXTENT, box, Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(frame, dtype=np.float32)) / 255.0
    pixels = (pixels - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    model = VitPoseForPoseEstimation.from_pretrained(str(VITPOSE_DIR), local_files_only=True).to(device).eval()
    with torch.inference_mode():
        maps = model(pixels.permute(2, 0, 1)[None].to(device)).heatmaps[0].cpu().numpy()
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    iy, ix = np.unravel_index(maps.reshape(len(maps), -1).argmax(1), maps.shape[1:])
    return np.stack(
        (
            x0 + width * ix / (maps.shape[2] - 1),
            y0 + height * iy / (maps.shape[1] - 1),
            maps.max(axis=(1, 2)),
        ),
        axis=1,
    ).astype(np.float32)


def _mid_kp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a[2] > 0 and b[2] > 0:
        return np.array([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, min(a[2], b[2])], dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


def coco17_to_body25(kps_17: Optional[np.ndarray], conf_thresh: float = 0.05) -> np.ndarray:
    """Convert (17, 3) COCO keypoints to (25, 3) BODY_25 format expected by GP-VTON."""
    out = np.zeros((25, 3), dtype=np.float32)
    if kps_17 is None:
        return out
    for b_idx, c_idx in _B25_FROM_COCO17.items():
        out[b_idx] = kps_17[c_idx]
    out[1] = _mid_kp(kps_17[5], kps_17[6])
    out[8] = _mid_kp(kps_17[11], kps_17[12])
    vis = out[:, 2] > conf_thresh
    out[~vis] = 0.0
    return out


def clothing_mask_from_parsing(
    labels: np.ndarray,
    category: str,
    flexible: bool = True,
    pose: Optional[np.ndarray] = None,
) -> Image.Image:
    """Build shared binary agnostic mask (255 = edit, 0 = keep) from ATR-18 labels + ViTPose."""
    if category not in CATEGORIES:
        raise ValueError(f"Danh mục không hợp lệ: {category}")
    upper = category.endswith("upperwear")
    active = (labels == 4) if upper else np.isin(labels, (5, 6))
    y, x = np.ogrid[: labels.shape[0], : labels.shape[1]]
    torso = 0.0
    if pose is not None and pose[[5, 6, 11, 12], 2].min() > 0.25:
        shoulders = float(pose[[5, 6], 1].mean())
        hips = float(pose[[11, 12], 1].mean())
        torso = hips - shoulders
        if torso > 0.1 * labels.shape[0]:
            waist = shoulders + torso * 0.74
            if upper:
                active |= (labels == 7) & (y <= waist)
                active &= y <= hips + 0.23 * torso
                if active.mean() < 0.003:
                    active |= np.isin(labels, (5, 6)) & (y < waist) & (y > shoulders - 0.25 * torso)
            else:
                active |= (labels == 7) & (y >= waist)
                active &= y >= shoulders + 0.72 * torso
        else:
            torso = 0.0
    if active.mean() < 0.003:
        # Fallback include dress label if pure upper/lower was empty
        active |= labels == 7
    if active.mean() < 0.002:
        item = "áo" if upper else "quần"
        raise ValueError(
            f"Không nhận diện được vùng {item} trên ảnh người. Hãy kiểm tra đúng danh mục (Áo/Quần) hoặc vẽ mask thủ công."
        )

    ys, xs = np.nonzero(active)
    top, bottom = np.percentile(ys, [0.5, 99.5])
    left, right = np.percentile(xs, [0.5, 99.5])
    extent = max(right - left, bottom - top)
    radius = max(1, round(extent * (0.045 if flexible else 0.006)))
    active &= (x >= left - radius * 2) & (x <= right + radius * 2)
    active &= (y >= top - radius * 2) & (y <= bottom + radius * 2)
    protected = np.isin(labels, (1, 2, 3, 9, 10, 11, 16, 17))
    arms = np.isin(labels, (14, 15))
    legs = np.isin(labels, (12, 13))
    if upper:
        protected |= legs
        if flexible:
            arm_zone = (y >= top) & (y < top + 0.68 * (bottom - top))
            if torso and pose is not None and pose[[9, 10], 2].min() > 0.35:
                arm_zone = (y >= top) & (y < min(hips + 0.22 * torso, float(pose[[9, 10], 1].max())))
            outer = (x < left + (right - left) * 0.25) | (x > right - (right - left) * 0.25)
            active |= arms & arm_zone & outer & _expand(active, max(4 * radius, round(0.7 * torso)))
            if torso and pose is not None:
                for wrist in (9, 10):
                    wx, wy, conf = pose[wrist]
                    if conf > 0.35:
                        protected |= arms & ((x - wx) ** 2 + (y - wy) ** 2 < (0.14 * torso) ** 2)
        protected |= arms & ~active
    else:
        protected |= arms
        if flexible:
            leg_area = legs & (y > top) & (x > left - extent * 0.6) & (x < right + extent * 0.6)
            if leg_area.any():
                ankle = np.percentile(np.nonzero(leg_area)[0], 98)
                if torso and pose is not None and pose[[15, 16], 2].min() > 0.3:
                    ankle = min(ankle, float(pose[[15, 16], 1].mean()) + radius * 0.6)
                active |= leg_area & (y < ankle - radius)
            if torso and pose is not None:
                for foot in (15, 16):
                    fx, fy, conf = pose[foot]
                    if conf > 0.3:
                        protected |= legs & (abs(x - fx) < torso * 0.3) & (y > fy + 0.04 * torso)
            active |= (labels == 8) & _expand(active, radius * 2)
        else:
            protected |= legs
    active = _expand(active, radius) & ~protected
    if torso and not upper:
        active &= y >= shoulders + 0.67 * torso
    return Image.fromarray((active.astype(np.uint8)) * 255, mode="L")


def run_densepose_index_map(person_rgb: Image.Image, device: str = "cuda") -> np.ndarray:
    """Run TorchScript DensePose R50-FPN (no Detectron2 compile needed) -> uint8 I-index map (0..24)."""
    import torch
    import torch.nn.functional as F
    import torchvision  # noqa: F401 - registers torchvision::nms & roi_align for TorchScript

    if not DENSEPOSE_SCRIPT_PATH.is_file():
        raise FileNotFoundError(f"Thiếu DensePose TorchScript tại {DENSEPOSE_SCRIPT_PATH}. Chạy scripts/download_models.py.")

    img_bgr = np.array(person_rgb.convert("RGB"))[..., ::-1].copy()
    h, w = img_bgr.shape[:2]
    I_map = np.zeros((h, w), dtype=np.uint8)

    model = torch.jit.load(str(DENSEPOSE_SCRIPT_PATH), map_location="cpu").to(device)
    model.eval()
    try:
        # Standard DensePose-TorchScript input: (3, H, W) uint8 BGR tensor
        inp = torch.from_numpy(img_bgr).permute(2, 0, 1).to(device)
        with torch.inference_mode():
            boxes, coarse_segm, fine_segm, _, _ = model(inp)
        boxes = boxes.detach().cpu()
        coarse_segm = coarse_segm.detach().cpu()
        fine_segm = fine_segm.detach().cpu()

        if len(boxes) > 0:
            areas = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
            k = int(areas.argmax().item())
            if float(areas[k].item()) > 100.0:
                x1, y1, x2, y2 = boxes[k].tolist()
                bx1 = max(0, int(round(x1)))
                by1 = max(0, int(round(y1)))
                bx2 = min(w, int(round(x2)))
                by2 = min(h, int(round(y2)))
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                fine_up = F.interpolate(fine_segm[k : k + 1].float(), size=(bh, bw), mode="bilinear", align_corners=False)
                coarse_up = F.interpolate(
                    coarse_segm[k : k + 1].float(), size=(bh, bw), mode="bilinear", align_corners=False
                )
                labels = fine_up.argmax(dim=1)[0].numpy().astype(np.uint8)
                fg = coarse_up.argmax(dim=1)[0].numpy() > 0
                labels = np.where(fg, labels, 0).astype(np.uint8)
                I_map[by1:by2, bx1:bx2] = labels
    finally:
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return I_map


def dp_side_maps(dp: np.ndarray, swap_lr: bool = False):
    la, ra = np.isin(dp, DP_L_ARM), np.isin(dp, DP_R_ARM)
    ll, rl = np.isin(dp, DP_L_LEG), np.isin(dp, DP_R_LEG)
    if swap_lr:
        la, ra, ll, rl = ra, la, rl, ll
    return la, ra, ll, rl


def dp_lr_vote(dp: np.ndarray, kps_b25: np.ndarray) -> int:
    """Return +1 if DP_L_ARM is closer to OpenPose left arm (5,6,7), -1 if closer to right arm (2,3,4)."""
    la = np.isin(dp, DP_L_ARM)
    if la.sum() < 50:
        return 0
    L = [kps_b25[i] for i in (5, 6, 7) if kps_b25[i, 2] > 0]
    R = [kps_b25[i] for i in (2, 3, 4) if kps_b25[i, 2] > 0]
    if not L or not R:
        return 0
    ys, xs = np.nonzero(la)
    c = np.array([xs.mean(), ys.mean()])
    dL = min(np.hypot(*(c - p[:2])) for p in L)
    dR = min(np.hypot(*(c - p[:2])) for p in R)
    return 1 if dL < dR else -1


def _nearest_label(target: np.ndarray, seeds: np.ndarray) -> Optional[np.ndarray]:
    if not target.any():
        return np.zeros(target.shape, dtype=np.uint8)
    if not (seeds > 0).any():
        return None
    _, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    return np.where(target, seeds[iy, ix], 0).astype(np.uint8)


def build_person_parse_29(
    seg: np.ndarray,
    seg_names: list[str],
    dp: np.ndarray,
    kps_b25: np.ndarray,
    ctype: str,
    swap_lr: bool = False,
    neck_frac: float = 0.55,
) -> np.ndarray:
    """Exact 29-class GP-VTON human parsing builder from GP-VTON training pipeline."""
    lab = {n: i for i, n in enumerate(seg_names)}
    S = lambda n: seg == lab[n]
    P = np.zeros(seg.shape, dtype=np.uint8)
    for n, v in [
        ("hat", 1),
        ("hair", 2),
        ("sunglasses", 4),
        ("scarf", 12),
        ("bag", 23),
        ("belt", 28),
        ("left-shoe", 19),
        ("right-shoe", 20),
    ]:
        if n in lab:
            P[S(n)] = v
    la, ra, ll, rl = dp_side_maps(dp, swap_lr)
    torso_dp = np.isin(dp, DP_TORSO)
    up_seed = np.zeros(seg.shape, dtype=np.uint8)
    up_seed[torso_dp] = 3
    up_seed[la] = 1
    up_seed[ra] = 2
    arm_seed = np.where(up_seed == 3, 0, up_seed).astype(np.uint8)
    leg_seed = np.zeros(seg.shape, dtype=np.uint8)
    leg_seed[ll] = 1
    leg_seed[rl] = 2
    H_, W_ = seg.shape
    yy, xx = np.mgrid[0:H_, 0:W_]
    mid_x = kps_b25[8, 0] if kps_b25[8, 2] > 0 else (kps_b25[1, 0] if kps_b25[1, 2] > 0 else W_ / 2.0)

    def split_lr(mask, seeds, left_v, right_v, other_v=None):
        if not mask.any():
            return
        r = _nearest_label(mask, seeds)
        if r is None:
            if other_v is not None:
                P[mask] = other_v
            else:
                P[mask & (xx >= mid_x)] = left_v
                P[mask & (xx < mid_x)] = right_v
            return
        P[mask & (r == 1)] = left_v
        P[mask & (r == 2)] = right_v
        if other_v is not None:
            P[mask & (r == 3)] = other_v

    upper = S("upper-clothes")
    dress = S("dress")
    if ctype == "upper":
        upper = upper | dress
    else:
        hip_y = kps_b25[8, 1] if kps_b25[8, 2] > 0 else H_ * 0.5
        below = yy >= hip_y
        P[dress & below] = 13
        upper = upper | (dress & ~below)
    split_lr(upper, up_seed, 21, 22, 5)
    split_lr(S("pants"), leg_seed, 9, 10, None)
    P[S("skirt")] = 13
    split_lr(S("left-leg") | S("right-leg"), leg_seed, 17, 18, None)
    split_lr(S("left-arm") | S("right-arm"), arm_seed, 15, 16, None)
    face = S("face")
    P[face] = 14
    if kps_b25[0, 2] > 0 and kps_b25[1, 2] > 0 and kps_b25[1, 1] > kps_b25[0, 1]:
        chin = kps_b25[0, 1] + neck_frac * (kps_b25[1, 1] - kps_b25[0, 1])
        P[face & (yy > chin)] = 11
    return P


def _runs(row: np.ndarray):
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0] - 1


def garment_parse_upper_geometric(m: np.ndarray, lo: float = 0.45, hi: float = 0.95, margin_frac: float = 0.04) -> np.ndarray:
    """Exact geometric upper garment parsing from GP-VTON training pipeline (5=torso, 21=L sleeve, 22=R sleeve)."""
    G = np.zeros(m.shape, dtype=np.uint8)
    if m.sum() < 50:
        return G
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h = y1 - y0 + 1
    cx = (x0 + x1) / 2.0
    L, R = [], []
    for y in range(int(y0 + lo * h), int(y0 + hi * h) + 1):
        s, e = _runs(m[y])
        if len(s) == 0:
            continue
        dist = [0 if a <= cx <= b else min(abs(a - cx), abs(b - cx)) for a, b in zip(s, e)]
        j = int(np.argmin(dist))
        L.append(s[j])
        R.append(e[j])
    if not L:
        G[m] = 5
        return G
    xl, xr = np.percentile(L, 20), np.percentile(R, 80)
    mg = margin_frac * (x1 - x0 + 1)
    X = np.arange(m.shape[1])[None, :]
    torso = m & (X >= xl - mg) & (X <= xr + mg)
    G[torso] = 5
    G[m & ~torso & (X > cx)] = 21
    G[m & ~torso & (X <= cx)] = 22
    return G


def garment_parse_lower_geometric(m: np.ndarray, is_skirt: bool) -> np.ndarray:
    """Exact geometric lower garment parsing from GP-VTON training pipeline (9=L pants, 10=R pants, 13=skirt)."""
    G = np.zeros(m.shape, dtype=np.uint8)
    if m.sum() < 50:
        return G
    if is_skirt:
        G[m] = 13
        return G
    xs = np.nonzero(m)[1]
    cx = (xs.min() + xs.max()) / 2.0
    X = np.arange(m.shape[1])[None, :]
    G[m & (X > cx)] = 9
    G[m & (X <= cx)] = 10
    return G


def run_dwpose_grayscale(person_rgb: Image.Image, target_hw=(STD_HEIGHT, STD_WIDTH)) -> Image.Image:
    """Run FASHN DWPose ONNX detector -> grayscale skeleton PIL image at (W, H)."""
    import onnxruntime as ort

    src_dir = FASHN_REPO / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from fashn_vton.dwpose import DWposeDetector, draw_pose

    if not (DWPOSE_DIR / "yolox_l.onnx").is_file() or not (DWPOSE_DIR / "dw-ll_ucoco_384.onnx").is_file():
        raise FileNotFoundError(f"Thiếu trọng số DWPose tại {DWPOSE_DIR}. Chạy scripts/download_models.py.")

    # Run DWPose on CPU (~0.3s/image) to avoid ORT CUDA-13 DLL mismatch warnings on CUDA 12.x drivers
    detector = DWposeDetector(checkpoints_dir=str(DWPOSE_DIR), device="cpu")

    th, tw = target_hw
    p = person_rgb.convert("RGB").copy()
    p.thumbnail((max(528, th, tw),) * 2, Image.Resampling.LANCZOS)
    arr = np.array(p)
    pose = detector(arr[..., ::-1].copy())
    canvas = draw_pose(pose, arr.shape[0], arr.shape[1], grayscale=True)
    del detector
    return Image.fromarray(canvas).convert("L").resize((tw, th), Image.Resampling.NEAREST)


def colorize_parse(lbl: np.ndarray) -> Image.Image:
    out = np.zeros(lbl.shape + (3,), dtype=np.uint8)
    for k, c in PARSE_COLORS.items():
        out[lbl == k] = c
    return Image.fromarray(out, mode="RGB")


def colorize_densepose(dp: np.ndarray) -> Image.Image:
    v = (dp.astype(np.float32) * (255.0 / 24.0)).astype(np.uint8)
    col = cv2.applyColorMap(v, cv2.COLORMAP_JET)[..., ::-1].copy()
    col[dp == 0] = 0
    return Image.fromarray(col, mode="RGB")


def overlay_mask(person: Image.Image, mask: Image.Image) -> Image.Image:
    p = np.array(person.convert("RGB")).astype(np.float32)
    m = (np.array(mask.convert("L").resize(person.size, Image.Resampling.NEAREST)) > 127)[..., None]
    tint = np.array([99, 102, 241], dtype=np.float32)
    out = np.where(m, p * 0.45 + tint * 0.55, p)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


def prepare_all_inputs(
    person_path: str | Path,
    garment_path: str | Path,
    category: str,
    selected_models: list[str],
    manual_mask_path: Optional[str | Path] = None,
    device: str = "cuda",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> PreparedInputs:
    """Run shared preprocessing once for all selected models."""
    import torch

    def notify(msg: str):
        if progress_cb:
            progress_cb(msg)

    notify("Đọc và chuẩn hóa ảnh đầu vào (512×384)")
    person_orig, _ = read_rgb_and_alpha(person_path, background_color="white")
    garment_orig, garment_alpha = read_rgb_and_alpha(garment_path, background_color="white")

    person_std = to_standard_frame(person_orig, (STD_WIDTH, STD_HEIGHT))
    garment_std = to_standard_frame(garment_orig, (STD_WIDTH, STD_HEIGHT), bg_color="white")

    # Cloth mask (for GP-VTON and visualization)
    cloth_mask_std = extract_cloth_mask(
        garment_std,
        alpha_hint=np.array(
            to_standard_frame(Image.fromarray(garment_alpha, mode="L"), (STD_WIDTH, STD_HEIGHT), is_mask=True)
        )
        if garment_alpha is not None
        else None,
    )

    need_seg_pose = (manual_mask_path is None) or ("gpvton" in selected_models)
    seg_atr18_std = None
    seg_names = None
    kps_coco17_std = None
    kps_body25_std = None

    if need_seg_pose:
        notify("Phân vùng cơ thể (SegFormer-B2-clothes)")
        seg_atr18_std, seg_names = run_segformer(person_std, device=device)
        notify("Trích xuất khung xương người (ViTPose COCO-17)")
        kps_coco17_std = run_vitpose(person_std, seg_atr18_std, device=device)
        kps_body25_std = coco17_to_body25(kps_coco17_std, conf_thresh=0.05)

    if manual_mask_path is not None:
        notify("Nạp vùng thay trang phục thủ công")
        with Image.open(manual_mask_path) as raw_m:
            raw_m = ImageOps.exif_transpose(raw_m).convert("L")
        mask_orig = Image.fromarray(
            np.where(np.asarray(raw_m.resize(person_orig.size, Image.Resampling.NEAREST)) >= 128, 255, 0).astype(
                np.uint8
            ),
            mode="L",
        )
        mask_std = to_standard_frame(mask_orig, (STD_WIDTH, STD_HEIGHT), is_mask=True)
        mask_std = Image.fromarray(np.where(np.asarray(mask_std) >= 128, 255, 0).astype(np.uint8), mode="L")
        mask_source = "manual"
    else:
        notify("Tạo Agnostic Mask tự động dùng chung cho cả 3 mô hình")
        assert seg_atr18_std is not None
        mask_std = clothing_mask_from_parsing(seg_atr18_std, category, flexible=True, pose=kps_coco17_std)
        mask_orig = mask_std.resize(person_orig.size, Image.Resampling.NEAREST)
        mask_source = "auto"

    prepared = PreparedInputs(
        category=category,
        person_orig=person_orig,
        garment_orig=garment_orig,
        person_std=person_std,
        garment_std=garment_std,
        agnostic_mask_orig=mask_orig,
        agnostic_mask_std=mask_std,
        mask_source=mask_source,
        cloth_mask_std=cloth_mask_std,
        seg_atr18_std=seg_atr18_std,
        seg_names=seg_names,
        kps_coco17_std=kps_coco17_std,
        kps_body25_std=kps_body25_std,
    )

    if "gpvton" in selected_models:
        notify("Chạy DensePose R50-FPN & dựng Human/Garment Parsing cho GP-VTON")
        dp_i = run_densepose_index_map(person_std, device=device)
        # Note: training DP_LR_CALIBRATION had swap=False (agree=387, disagree=13).
        # Still check vote on current image only if TorchScript convention ever inverted globally;
        # we verify TorchScript convention explicitly during test.
        ctype = CATEGORY_INFO[category]["gpvton_ctype"]
        assert seg_atr18_std is not None and seg_names is not None and kps_body25_std is not None
        person_parse_29 = build_person_parse_29(
            seg_atr18_std, seg_names, dp_i, kps_body25_std, ctype=ctype, swap_lr=False
        )
        cm_bool = cloth_mask_std > 127
        if ctype == "upper":
            garment_parse_29 = garment_parse_upper_geometric(cm_bool)
        else:
            is_skirt = bool((person_parse_29 == 13).sum() > ((person_parse_29 == 9) | (person_parse_29 == 10)).sum())
            garment_parse_29 = garment_parse_lower_geometric(cm_bool, is_skirt=is_skirt)
        prepared.densepose_i_std = dp_i
        prepared.person_parse_29 = person_parse_29
        prepared.garment_parse_29 = garment_parse_29

    if "fashn" in selected_models:
        notify("Trích xuất DWPose grayscale cho FASHN VTON v1.5")
        prepared.dwpose_gray_std = run_dwpose_grayscale(person_std, target_hw=(STD_HEIGHT, STD_WIDTH))

    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return prepared
