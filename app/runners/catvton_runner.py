"""CatVTON (LoRA v3) inference runner — faithful port of Group 8's trained 4-specialist LoRA pipeline."""
from __future__ import annotations

import gc
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops, ImageFilter, ImageOps

from ..config import (
    CATVTON_ATTENTION_PATH,
    SD15_INPAINT_DIR,
    STD_HEIGHT,
    STD_WIDTH,
    VAE_MSE_DIR,
    resolve_catvton_run,
)
from ..preprocessing import PreparedInputs, _expand


class _PassThrough:
    def __call__(self, attn, hidden_states, **kwargs):
        return hidden_states


def _tensor_image(im: Image.Image) -> torch.Tensor:
    arr = np.array(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _make_condition(masked: torch.Tensor, garment: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    paired_mask = torch.cat((mask, torch.zeros_like(mask)), dim=2)
    return torch.cat((paired_mask, torch.cat((masked, garment), dim=2)), dim=1)


def _condition_margin(mask: Image.Image) -> Image.Image:
    radius = max(2, round(min(mask.size) * 0.016))
    return Image.fromarray(_expand(np.asarray(mask) > 127, radius).astype(np.uint8) * 255, mode="L")


def _restore_outside_mask(person: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    gen_resized = generated.resize(person.size, Image.Resampling.LANCZOS)
    mask_bin = mask.convert("L").resize(person.size, Image.Resampling.NEAREST)
    blurred = mask_bin.filter(ImageFilter.GaussianBlur(max(1, min(person.size) / 220)))
    alpha = ImageChops.multiply(mask_bin, blurred.point(lambda p: max(0, 2 * p - 255)))
    return Image.composite(gen_resized.convert("RGB"), person.convert("RGB"), alpha.convert("L"))


def _load_catvton_unet(lora_path: str, lora_scale: float, dtype: torch.dtype, device: torch.device):
    from diffusers import UNet2DConditionModel
    from safetensors.torch import load_file

    unet = UNet2DConditionModel.from_pretrained(
        str(SD15_INPAINT_DIR),
        subfolder="unet",
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    weights = load_file(str(CATVTON_ATTENTION_PATH))
    layers = [m for n, m in unet.named_modules() if n.endswith(".attn1")]
    for idx, layer in enumerate(layers):
        prefix = f"{idx * 8}."
        layer.load_state_dict(
            {k[len(prefix) :]: weights.pop(k) for k in list(weights) if k.startswith(prefix)},
            strict=True,
        )
    if weights or len(layers) != 16:
        raise ValueError("CatVTON attention và SD 1.5 Inpainting UNet không khớp phiên bản.")
    for name, module in unet.named_modules():
        if name.endswith(".attn2"):
            module.set_processor(_PassThrough())

    # Exact FP32 LoRA fusion (identical to peft fuse_lora since lora_alpha == rank)
    if lora_path and lora_scale != 0.0:
        state = load_file(str(lora_path), device="cpu")
        modules = dict(unet.named_modules())
        lora_a_keys = [k for k in state if k.endswith(".lora_A.weight")]
        used = set()
        with torch.no_grad():
            for ak in lora_a_keys:
                mod_name = ak[: -len(".lora_A.weight")]
                bk = mod_name + ".lora_B.weight"
                if bk not in state or mod_name not in modules:
                    raise ValueError(f"CatVTON LoRA key không khớp UNet: {ak}")
                A = state[ak].float()
                B = state[bk].float()
                delta = (B @ A) * float(lora_scale)
                w = modules[mod_name].weight
                w.data = (w.data.float() + delta.to(w.device)).to(w.dtype)
                used.add(ak)
                used.add(bk)
        extra = set(state.keys()) - used
        if extra or not lora_a_keys:
            raise ValueError(f"CatVTON LoRA keys thừa hoặc rỗng: {sorted(extra)[:5]}")

    unet.requires_grad_(False)
    return unet.to(device=device, dtype=dtype).eval()


def run_catvton(
    prepared: PreparedInputs,
    steps: int = 25,
    guidance: float = 2.5,
    seed: int = 42,
    lora_scale: Optional[float] = None,
    quality: str = "standard",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """Run CatVTON (LoRA v3) for the prepared inputs and return result image + telemetry."""
    from diffusers import AutoencoderKL, DDIMScheduler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    cap_major = torch.cuda.get_device_capability(device)[0] if use_cuda else 0
    dtype = (
        torch.bfloat16
        if (use_cuda and cap_major >= 8 and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )

    run_meta = resolve_catvton_run(prepared.category)
    used_scale = run_meta["calibrated_scale"] if lora_scale is None else float(lora_scale)

    size_map = {
        "standard": (STD_WIDTH, STD_HEIGHT),   # 384 x 512 (shared evaluation protocol)
        "high": (768, 1024),                   # native CatVTON HD mode
    }
    work_w, work_h = size_map.get(quality, (STD_WIDTH, STD_HEIGHT))

    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb(0, steps, f"Nạp CatVTON Mix + LoRA ({run_meta['run_name']}, scale={used_scale})")

    person_work = prepared.person_std.resize((work_w, work_h), Image.Resampling.LANCZOS)
    mask_work = prepared.agnostic_mask_std.resize((work_w, work_h), Image.Resampling.NEAREST)
    if prepared.mask_source == "auto" and prepared.category.endswith("upperwear"):
        cond_mask = _condition_margin(mask_work)
    else:
        cond_mask = mask_work
    cloth_work = ImageOps.pad(prepared.garment_orig, (work_w, work_h), Image.Resampling.LANCZOS, color="white")

    vae = AutoencoderKL.from_pretrained(str(VAE_MSE_DIR), torch_dtype=dtype, local_files_only=True).to(device).eval()
    scheduler = DDIMScheduler.from_pretrained(str(SD15_INPAINT_DIR), subfolder="scheduler", local_files_only=True)
    unet = _load_catvton_unet(str(run_meta["lora_path"]), used_scale, dtype, device)

    try:
        with torch.inference_mode():
            person_t = _tensor_image(person_work).unsqueeze(0).to(device, dtype)
            cloth_t = _tensor_image(cloth_work).unsqueeze(0).to(device, dtype)
            pmask_t = (
                torch.from_numpy((np.asarray(cond_mask) > 127).astype(np.float32))
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device, dtype)
            )
            masked_lat = vae.encode(person_t * (1.0 - pmask_t)).latent_dist.mode() * vae.config.scaling_factor
            cloth_lat = vae.encode(cloth_t).latent_dist.mode() * vae.config.scaling_factor
            region_lat = F.interpolate(pmask_t, size=masked_lat.shape[2:], mode="nearest")

            pos_cond = _make_condition(masked_lat, cloth_lat, region_lat)
            neg_cond = _make_condition(masked_lat, torch.zeros_like(cloth_lat), region_lat)

            gen = torch.Generator(device=device).manual_seed(int(seed))
            latent = torch.randn((1, 4, *pos_cond.shape[2:]), generator=gen, device=device, dtype=dtype)
            scheduler.set_timesteps(steps, device=device)

            for idx, t in enumerate(scheduler.timesteps):
                noisy = scheduler.scale_model_input(latent, t)
                if guidance > 1.0:
                    both_in = torch.cat((torch.cat((noisy, neg_cond), 1), torch.cat((noisy, pos_cond), 1)), dim=0)
                    eps_n, eps_p = unet(both_in, t, encoder_hidden_states=None).sample.chunk(2, dim=0)
                    eps = eps_n + (eps_p - eps_n) * guidance
                else:
                    eps = unet(torch.cat((noisy, pos_cond), 1), t, encoder_hidden_states=None).sample
                latent = scheduler.step(eps.float(), t, latent.float(), eta=1.0, generator=gen).prev_sample.to(dtype)
                if progress_cb:
                    progress_cb(idx + 1, steps, f"CatVTON bước {idx + 1}/{steps}")

            person_lat = latent.chunk(2, dim=2)[0] / vae.config.scaling_factor
            decoded = vae.decode(person_lat).sample[0]
            if not torch.isfinite(decoded).all():
                raise FloatingPointError("CatVTON sinh ảnh NaN/Inf. Hãy thử giảm guidance.")
            rgb = ((decoded.float() + 1.0) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            gen_im = Image.fromarray(rgb, mode="RGB")

        result_im = _restore_outside_mask(prepared.person_std, gen_im, prepared.agnostic_mask_std)
        if use_cuda:
            torch.cuda.synchronize(device)
        elapsed_s = time.perf_counter() - t0
        peak_vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if use_cuda else 0.0
    finally:
        del unet, vae
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return {
        "image": result_im,
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "meta": {
            "run_name": run_meta["run_name"],
            "checkpoint": run_meta["checkpoint_dir"],
            "lora_scale": used_scale,
            "steps": steps,
            "guidance": guidance,
            "working_size": [work_w, work_h],
            "dtype": str(dtype).replace("torch.", ""),
        },
    }
