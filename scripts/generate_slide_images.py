"""Generate exact GP-VTON (Scratch) and CatVTON (LoRA v3) evaluation images for Canva slides 39-42.

Uses the preprocessed evaluation dataset directory configured via VTON_PREPROCESSED_ROOT
and matches the group's evaluation notebooks (gpvton_infer.py & CatVTON_v3_Test_Eval_GPVTON_Subset.ipynb) verbatim.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageChops, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (
    CATEGORY_INFO,
    SD15_INPAINT_DIR,
    SEGFORMER_DIR,
    STD_HEIGHT,
    STD_WIDTH,
    VAE_MSE_DIR,
    resolve_catvton_run,
)
from app.preprocessing import (
    PreparedInputs,
    build_person_parse_29,
    garment_parse_lower_geometric,
    garment_parse_upper_geometric,
    run_densepose_index_map,
)
from app.runners.catvton_runner import (
    _load_catvton_unet,
    _make_condition,
    _tensor_image,
)
from app.runners.gpvton_runner import run_gpvton

DATA_ROOT = Path(os.environ.get("VTON_PREPROCESSED_ROOT", str(ROOT / "data")))
DATA_PROC = DATA_ROOT / "processed" / "native_hd"
DATA_ART = DATA_ROOT / "artifacts"
OUT_DIR = ROOT / "outputs" / "slide_39_42"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SLIDE_CASES = [
    {"slide": 39, "group": "mens-upperwear", "person_id": "00007_00", "cloth_id": "00316_00"},
    {"slide": 40, "group": "mens-lowerwear", "person_id": "00019_00", "cloth_id": "00374_00"},
    {"slide": 41, "group": "womens-upperwear", "person_id": "00013_00", "cloth_id": "03881_00"},
    {"slide": 42, "group": "womens-lowerwear", "person_id": "00008_00", "cloth_id": "02392_00"},
]

_B25_FROM_COCO18 = [0, 1, 2, 3, 4, 5, 6, 7, None, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
_B25_FROM_COCO17 = {
    0: 0, 2: 6, 3: 8, 4: 10, 5: 5, 6: 7, 7: 9,
    9: 12, 10: 14, 11: 16, 12: 11, 13: 13, 14: 15,
    15: 2, 16: 1, 17: 4, 18: 3,
}


def _mid(a, b):
    if a[2] > 0 and b[2] > 0:
        return np.array([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2])], np.float32)
    return np.zeros(3, np.float32)


def load_openpose_b25(path: Path, orig_h: int, orig_w: int, out_h=STD_HEIGHT, out_w=STD_WIDTH, conf_thresh=0.05):
    """Exact port of load_openpose from gpvton_train.py."""
    js = json.loads(path.read_text(encoding="utf-8"))
    people = js.get("people", []) if isinstance(js, dict) else js
    out = np.zeros((25, 3), np.float32)
    if not people:
        return out
    arrs = []
    for p in people:
        v = p.get("pose_keypoints_2d", p.get("pose_keypoints", [])) if isinstance(p, dict) else p
        arrs.append(np.asarray(v, np.float32).reshape(-1, 3))
    k = max(arrs, key=lambda a: float(np.clip(a[:, 2], 0, None).sum()))
    n = k.shape[0]
    if n == 25:
        out = k.copy()
    elif n == 18:
        for b, c in enumerate(_B25_FROM_COCO18):
            if c is not None:
                out[b] = k[c]
        out[8] = _mid(k[8], k[11])
    elif n == 17:
        for b, c in _B25_FROM_COCO17.items():
            out[b] = k[c]
        out[1] = _mid(k[5], k[6])
        out[8] = _mid(k[11], k[12])
    else:
        raise ValueError(f"Unexpected keypoint count: {n} in {path}")
    vis = out[:, 2] > conf_thresh
    if vis.any() and out[vis, :2].max() <= 1.5:
        out[:, 0] *= orig_w
        out[:, 1] *= orig_h
    out[:, 0] *= out_w / orig_w
    out[:, 1] *= out_h / orig_h
    out[~vis] = 0
    return out


def run_segformer_gpvton_exact(person_512_rgb: Image.Image, device="cuda"):
    """Exact SegFormer inference matching gpvton_train.py Cell 41."""
    from torch.nn.functional import interpolate
    from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

    settings = json.loads((SEGFORMER_DIR / "preprocessor_config.json").read_text(encoding="utf-8"))
    proc = SegformerImageProcessor(
        **{k: v for k, v in settings.items() if k not in ("feature_extractor_type", "reduce_labels")}
    )
    model = AutoModelForSemanticSegmentation.from_pretrained(str(SEGFORMER_DIR), local_files_only=True).to(device).eval()
    seg_names = [model.config.id2label[i].lower() for i in range(len(model.config.id2label))]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        px = proc(images=np.array(person_512_rgb), return_tensors="pt")["pixel_values"].to(device)
        logits = model(pixel_values=px).logits
    seg = interpolate(logits.float(), size=(STD_HEIGHT, STD_WIDTH), mode="bilinear", align_corners=False).argmax(1)[0].byte().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return seg, seg_names


def frame_person_exact(person: Image.Image, mask: Image.Image, size=(STD_WIDTH, STD_HEIGHT)):
    """Exact port of frame_person from CatVTON_v3_Test_Eval_GPVTON_Subset.ipynb."""
    bbox = mask.getbbox()
    if bbox is None:
        return (
            ImageOps.pad(person, size, Image.Resampling.LANCZOS, color=(235, 235, 235)),
            Image.new("L", size, 0),
            (0, 0, person.width, person.height),
            (0, 0, size[0], size[1]),
        )
    left, top, right, bottom = bbox
    width, height = person.size
    span = min(width, max(right - left + height // 8, round(height * size[0] / size[1])))
    start = max(0, min(width - span, (left + right - span) // 2))
    crop = (start, 0, start + span, height)
    resized = ImageOps.contain(person.crop(crop), size, Image.Resampling.LANCZOS)
    x, y = (size[0] - resized.width) // 2, (size[1] - resized.height) // 2
    box = (x, y, x + resized.width, y + resized.height)
    canvas = Image.new("RGB", size, (235, 235, 235))
    canvas.paste(resized, box)
    region = Image.new("L", size, 0)
    region.paste(mask.crop(crop).resize(resized.size, Image.Resampling.NEAREST), box)
    return canvas, region, crop, box


def restore_person_exact(person: Image.Image, generated: Image.Image, mask: Image.Image, crop, box) -> Image.Image:
    """Exact port of restore_person from CatVTON_v3_Test_Eval_GPVTON_Subset.ipynb."""
    patch = generated.crop(box).resize((crop[2] - crop[0], crop[3] - crop[1]), Image.Resampling.LANCZOS)
    full = person.copy()
    full.paste(patch, crop)
    blurred = mask.filter(ImageFilter.GaussianBlur(max(1, min(person.size) / 220)))
    alpha = ImageChops.multiply(mask, blurred.point(lambda p: max(0, 2 * p - 255)))
    return Image.composite(full.convert("RGB"), person.convert("RGB"), alpha.convert("L"))


def run_catvton_eval_exact(group: str, person_path: Path, cloth_path: Path, mask_path: Path, person_id: str) -> Image.Image:
    """Exact port of CatVTON_v3_Test_Eval_GPVTON_Subset.ipynb (seed, working_size=512x384, dataset mask, scale=0.5)."""
    from diffusers import AutoencoderKL, DDIMScheduler

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    w_size = (STD_WIDTH, STD_HEIGHT)
    eval_size = (STD_WIDTH, STD_HEIGHT)

    person_orig = ImageOps.exif_transpose(Image.open(person_path)).convert("RGB")
    mask_raw = ImageOps.exif_transpose(Image.open(mask_path)).convert("L").resize(person_orig.size, Image.Resampling.NEAREST)
    mask_orig = Image.fromarray(np.where(np.asarray(mask_raw) > 127, 255, 0).astype(np.uint8), mode="L")
    garment_im = ImageOps.exif_transpose(Image.open(cloth_path)).convert("RGB")

    canvas, region, crop, box = frame_person_exact(person_orig, mask_orig, w_size)
    cloth = ImageOps.pad(garment_im, w_size, Image.Resampling.LANCZOS, color="white")

    row_id = f"test/{group}/{person_id}"
    seed = int(hashlib.sha256(f"42:unpaired:{row_id}".encode()).hexdigest()[:8], 16)

    run_meta = resolve_catvton_run(group)
    vae = AutoencoderKL.from_pretrained(str(VAE_MSE_DIR), torch_dtype=dtype, local_files_only=True).to(device).eval()
    scheduler = DDIMScheduler.from_pretrained(str(SD15_INPAINT_DIR), subfolder="scheduler", local_files_only=True)
    unet = _load_catvton_unet(str(run_meta["lora_path"]), run_meta["calibrated_scale"], dtype, device)

    try:
        with torch.inference_mode():
            person_t = _tensor_image(canvas).unsqueeze(0).to(device, dtype)
            cloth_t = _tensor_image(cloth).unsqueeze(0).to(device, dtype)
            pmask_t = torch.from_numpy((np.asarray(region) > 127).astype(np.float32))[None, None].to(device, dtype)

            masked_lat = vae.encode(person_t * (1.0 - pmask_t)).latent_dist.mode() * vae.config.scaling_factor
            cloth_lat = vae.encode(cloth_t).latent_dist.mode() * vae.config.scaling_factor
            region_lat = torch.nn.functional.interpolate(pmask_t, size=masked_lat.shape[2:], mode="nearest")

            pos_cond = _make_condition(masked_lat, cloth_lat, region_lat)
            neg_cond = _make_condition(masked_lat, torch.zeros_like(cloth_lat), region_lat)

            gen = torch.Generator(device=device).manual_seed(seed)
            latent = torch.randn((1, 4, *pos_cond.shape[2:]), generator=gen, device=device, dtype=dtype)
            scheduler.set_timesteps(25, device=device)

            for t in scheduler.timesteps:
                noisy = scheduler.scale_model_input(latent, t)
                both_in = torch.cat((torch.cat((noisy, neg_cond), 1), torch.cat((noisy, pos_cond), 1)), dim=0)
                eps_n, eps_p = unet(both_in, t, encoder_hidden_states=None).sample.chunk(2, dim=0)
                eps = eps_n + (eps_p - eps_n) * 2.5
                latent = scheduler.step(eps.float(), t, latent.float(), eta=1.0, generator=gen).prev_sample.to(dtype)

            person_lat = latent.chunk(2, dim=2)[0] / vae.config.scaling_factor
            decoded = vae.decode(person_lat).sample[0]
            rgb = ((decoded.float() + 1.0) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            gen_im = Image.fromarray(rgb, mode="RGB")

        restored = restore_person_exact(person_orig, gen_im, mask_orig, crop, box)
        if restored.size != eval_size:
            restored = restored.resize(eval_size, Image.Resampling.LANCZOS)
        return restored
    finally:
        del unet, vae
        gc.collect()
        torch.cuda.empty_cache()


def main():
    # First verify all required dataset files exist
    for c in SLIDE_CASES:
        g, pid, cid = c["group"], c["person_id"], c["cloth_id"]
        paths = {
            "person": DATA_PROC / g / "test" / "image" / f"{pid}.png",
            "mask": DATA_PROC / g / "test" / "agnostic-mask" / f"{pid}.png",
            "cloth": DATA_PROC / g / "test" / "cloth" / f"{cid}.png",
            "cloth_mask": DATA_ART / g / "test" / "cloth_mask" / f"{cid}.png",
            "openpose": DATA_ART / g / "test" / "openpose_json" / f"{pid}_keypoints.json",
        }
        missing = [k for k, p in paths.items() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Slide {c['slide']} ({g} {pid}->{cid}) missing: {missing} -> {paths}")
        c["paths"] = paths
        print(f"[VERIFIED] Slide {c['slide']} ({g}): {pid} -> {cid}")

    rows_vis = []
    for c in SLIDE_CASES:
        slide = c["slide"]
        g, pid, cid = c["group"], c["person_id"], c["cloth_id"]
        paths = c["paths"]
        t0 = time.perf_counter()

        # 1. Exact GP-VTON preprocessing from dataset artifacts
        img_bgr = cv2.imread(str(paths["person"]), cv2.IMREAD_COLOR)
        oh, ow = img_bgr.shape[:2]
        img_512_bgr = cv2.resize(img_bgr, (STD_WIDTH, STD_HEIGHT), interpolation=cv2.INTER_AREA)
        person_std = Image.fromarray(img_512_bgr[..., ::-1].copy(), mode="RGB")

        cloth_bgr = cv2.imread(str(paths["cloth"]), cv2.IMREAD_COLOR)
        cloth_512_bgr = cv2.resize(cloth_bgr, (STD_WIDTH, STD_HEIGHT), interpolation=cv2.INTER_AREA)
        garment_std = Image.fromarray(cloth_512_bgr[..., ::-1].copy(), mode="RGB")

        cm_raw = cv2.imread(str(paths["cloth_mask"]), cv2.IMREAD_GRAYSCALE)
        cloth_mask_std = cv2.resize(((cm_raw > 127).astype(np.uint8) * 255), (STD_WIDTH, STD_HEIGHT), interpolation=cv2.INTER_NEAREST)

        agn_raw = cv2.imread(str(paths["mask"]), cv2.IMREAD_GRAYSCALE)
        agn_512 = cv2.resize(((agn_raw > 127).astype(np.uint8) * 255), (STD_WIDTH, STD_HEIGHT), interpolation=cv2.INTER_NEAREST)
        agn_pil = Image.fromarray(agn_512, mode="L")

        kps_b25 = load_openpose_b25(paths["openpose"], oh, ow, STD_HEIGHT, STD_WIDTH, conf_thresh=0.05)

        # DensePose on original full-res person image -> NEAREST to 512x384 (matching gpvton_train.py Cell 36)
        person_orig_pil = Image.fromarray(img_bgr[..., ::-1].copy(), mode="RGB")
        dp_orig = run_densepose_index_map(person_orig_pil, device="cuda")
        dp_512 = cv2.resize(dp_orig, (STD_WIDTH, STD_HEIGHT), interpolation=cv2.INTER_NEAREST)

        seg_512, seg_names = run_segformer_gpvton_exact(person_std, device="cuda")
        ctype = CATEGORY_INFO[g]["gpvton_ctype"]
        person_parse_29 = build_person_parse_29(seg_512, seg_names, dp_512, kps_b25, ctype=ctype, swap_lr=False)
        cm_bool = cloth_mask_std > 127
        if ctype == "upper":
            garment_parse_29 = garment_parse_upper_geometric(cm_bool)
        else:
            is_skirt = bool((person_parse_29 == 13).sum() > ((person_parse_29 == 9) | (person_parse_29 == 10)).sum())
            garment_parse_29 = garment_parse_lower_geometric(cm_bool, is_skirt=is_skirt)

        prepared = PreparedInputs(
            category=g,
            person_orig=person_orig_pil,
            garment_orig=Image.fromarray(cloth_bgr[..., ::-1].copy(), mode="RGB"),
            person_std=person_std,
            garment_std=garment_std,
            agnostic_mask_orig=Image.fromarray(agn_raw, mode="L"),
            agnostic_mask_std=agn_pil,
            mask_source="dataset",
            cloth_mask_std=cloth_mask_std,
            seg_atr18_std=seg_512,
            seg_names=seg_names,
            kps_body25_std=kps_b25,
            densepose_i_std=dp_512,
            person_parse_29=person_parse_29,
            garment_parse_29=garment_parse_29,
        )

        # Run GP-VTON (Scratch)
        gp_res = run_gpvton(prepared)
        gp_out_path = OUT_DIR / f"slide{slide}_{g}_gpvton_{pid}_to_{cid}.png"
        gp_res["image"].save(gp_out_path)

        # Run CatVTON (LoRA v3) with exact evaluation seed & dataset mask
        cat_img = run_catvton_eval_exact(g, paths["person"], paths["cloth"], paths["mask"], pid)
        cat_out_path = OUT_DIR / f"slide{slide}_{g}_catvton_{pid}_to_{cid}.png"
        cat_img.save(cat_out_path)

        dt = time.perf_counter() - t0
        print(f"[DONE] Slide {slide} ({g} {pid}->{cid}) in {dt:.1f}s -> {gp_out_path.name} & {cat_out_path.name}", flush=True)

        # Build a 4-column visual QC row: Person | Garment | GP-VTON | CatVTON
        row_strip = Image.new("RGB", (STD_WIDTH * 4 + 30, STD_HEIGHT), (255, 255, 255))
        for idx, im in enumerate([person_std, garment_std, gp_res["image"], cat_img]):
            row_strip.paste(im.resize((STD_WIDTH, STD_HEIGHT), Image.Resampling.LANCZOS), (idx * (STD_WIDTH + 10), 0))
        rows_vis.append(row_strip)

    # Save combined 4-slide QC grid
    grid = Image.new("RGB", (rows_vis[0].width, rows_vis[0].height * 4 + 30), (240, 240, 240))
    for i, r_im in enumerate(rows_vis):
        grid.paste(r_im, (0, i * (STD_HEIGHT + 10)))
    grid_path = OUT_DIR / "qc_grid_all_4_slides.png"
    grid.save(grid_path)
    print(f"\nALL 8 SLIDE IMAGES GENERATED! QC grid: {grid_path}", flush=True)


if __name__ == "__main__":
    main()
