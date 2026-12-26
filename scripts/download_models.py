"""Download pinned base weights for all 3 VTON models and shared preprocessors."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (
    CATVTON_DIR,
    DENSEPOSE_DIR,
    DWPOSE_DIR,
    FASHN_BASE_DIR,
    SD15_INPAINT_DIR,
    SEGFORMER_DIR,
    VAE_MSE_DIR,
    VITPOSE_DIR,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_verify(repo: str, revision: str | None, target: Path, allow_patterns: list[str],
                        verify_rel: str | None = None, expected_sha256: str | None = None) -> None:
    from huggingface_hub import snapshot_download

    if verify_rel and (target / verify_rel).is_file():
        if not expected_sha256 or sha256_file(target / verify_rel) == expected_sha256:
            print(f"[SKIP] Already verified: {repo} -> {target}", flush=True)
            return

    print(f"[DOWNLOAD] {repo} -> {target}", flush=True)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo,
        revision=revision,
        local_dir=str(target),
        allow_patterns=allow_patterns,
    )
    if verify_rel:
        wpath = target / verify_rel
        if not wpath.is_file():
            raise FileNotFoundError(f"Expected file missing after download: {wpath}")
        if expected_sha256:
            got = sha256_file(wpath)
            if got != expected_sha256:
                raise ValueError(f"SHA-256 mismatch for {repo}/{verify_rel}: {got} != {expected_sha256}")
    print(f"[OK] {repo}", flush=True)


def main() -> None:
    from huggingface_hub import configure_http_backend
    from requests import Session
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    def backend():
        session = Session()
        session.mount(
            "https://",
            HTTPAdapter(max_retries=Retry(total=8, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))),
        )
        return session

    configure_http_backend(backend_factory=backend)

    # 1. SegFormer-B2-clothes (Human parsing ATR-18, shared across all models)
    download_and_verify(
        "mattmdjaga/segformer_b2_clothes",
        "584abc1e1d260e23c0fc627c5217a09b2b461046",
        SEGFORMER_DIR,
        ["config.json", "preprocessor_config.json", "model.safetensors"],
        verify_rel="model.safetensors",
        expected_sha256="8f86fd90c567afd4370b3cc3a7e81ed767a632b2832a738331af660acc0c4c68",
    )

    # 2. ViTPose-base-simple (COCO-17 keypoints for auto-masking & GP-VTON BODY_25)
    download_and_verify(
        "usyd-community/vitpose-base-simple",
        "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45",
        VITPOSE_DIR,
        ["config.json", "preprocessor_config.json", "model.safetensors"],
        verify_rel="model.safetensors",
        expected_sha256="85375373893ddd3641f3912821073e53f5435f9e966e1dca59d004454bfe4fdf",
    )

    # 3. CatVTON Mix attention weights
    download_and_verify(
        "zhengchong/CatVTON",
        "2969fcf85fe62f2036605716f0b56f0b81d01d79",
        CATVTON_DIR,
        ["mix-48k-1024/attention/model.safetensors"],
        verify_rel="mix-48k-1024/attention/model.safetensors",
        expected_sha256="a1fc093f1b6744623079e6f4e7313411f524e388c4b7467df1e0e7f577cba23a",
    )

    # 4. SD VAE ft-MSE (for CatVTON)
    download_and_verify(
        "stabilityai/sd-vae-ft-mse",
        "31f26fdeee1355a5c34592e401dd41e45d25a493",
        VAE_MSE_DIR,
        ["config.json", "diffusion_pytorch_model.safetensors"],
        verify_rel="diffusion_pytorch_model.safetensors",
        expected_sha256="a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
    )

    # 5. SD 1.5 Inpainting UNet fp16 + scheduler (for CatVTON)
    download_and_verify(
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        None,
        SD15_INPAINT_DIR,
        ["model_index.json", "scheduler/*", "unet/config.json", "unet/*.fp16.safetensors"],
        verify_rel="unet/diffusion_pytorch_model.fp16.safetensors",
    )

    # 6. FASHN VTON v1.5 base MMDiT weights (exact training revision)
    download_and_verify(
        "fashn-ai/fashn-vton-1.5",
        "7720683168567eb5a2a4c67f15116c6e29c83ded",
        FASHN_BASE_DIR,
        ["model.safetensors"],
        verify_rel="model.safetensors",
        expected_sha256="d6cd38286885bc29fa487ea9383f80ffeb95862e7747c630d42c5d3c05bdd35a",
    )

    # 7. FASHN DWPose ONNX weights
    download_and_verify(
        "fashn-ai/DWPose",
        "548b5df25b84d9f4aac0611dfa1c2a7a12f15571",
        DWPOSE_DIR,
        ["yolox_l.onnx", "dw-ll_ucoco_384.onnx"],
        verify_rel="dw-ll_ucoco_384.onnx",
    )

    # 8. DensePose R50-FPN TorchScript (for GP-VTON without Detectron2 compile on Windows)
    download_and_verify(
        "LayerNorm/DensePose-TorchScript-with-hint-image",
        None,
        DENSEPOSE_DIR,
        ["densepose_r50_fpn_dl.torchscript"],
        verify_rel="densepose_r50_fpn_dl.torchscript",
    )

    print("\nALL PINNED MODELS DOWNLOADED & VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
