"""Clone and patch third-party vendor repositories (FASHN VTON v1.5 and GP-VTON) idempotently."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = ROOT / "vendor"
FASHN_DIR = VENDOR_DIR / "fashn-vton-1.5"
GPVTON_DIR = VENDOR_DIR / "GP-VTON"

FASHN_REPO = "https://github.com/fashn-AI/fashn-vton-1.5.git"
FASHN_COMMIT = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"
GPVTON_REPO = "https://github.com/xiezhy6/GP-VTON.git"

PURE_TORCH_CORRELATION = '''import torch
import torch.nn.functional as F


def FunctionCorrelation(tenFirst, tenSecond, intStride=1):
    if intStride != 1:
        raise NotImplementedError("Pure-PyTorch correlation only supports intStride=1 (as used by GP-VTON).")
    # Always compute in FP32 even under AMP: 256-channel dot product can overflow FP16 (65504).
    with torch.autocast("cuda", enabled=False):
        tenFirst, tenSecond = tenFirst.float(), tenSecond.float()
        B, C, H, W = tenFirst.shape
        padded = F.pad(tenSecond, (3, 3, 3, 3))
        out = []
        for dy in range(7):
            for dx in range(7):
                out.append((tenFirst * padded[:, :, dy : dy + H, dx : dx + W]).mean(dim=1, keepdim=True))
        return torch.cat(out, dim=1)


class ModuleCorrelation(torch.nn.Module):
    def forward(self, tenFirst, tenSecond, intStride=1):
        return FunctionCorrelation(tenFirst, tenSecond, intStride)
'''


def _patch_text(path: Path, old: str, new: str) -> str:
    content = path.read_text(encoding="utf-8")
    if new in content:
        return "already-patched"
    if old not in content:
        raise RuntimeError(f"Expected snippet not found in {path}: {old!r}")
    path.write_text(content.replace(old, new), encoding="utf-8")
    return "patched"


def setup_fashn() -> None:
    if not (FASHN_DIR / ".git").is_dir():
        print(f"[CLONE] {FASHN_REPO} -> {FASHN_DIR}", flush=True)
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", FASHN_REPO, str(FASHN_DIR)],
            check=True,
        )
    subprocess.run(["git", "-C", str(FASHN_DIR), "checkout", "--detach", FASHN_COMMIT], check=True)
    print(f"[OK] fashn-vton-1.5 pinned at {FASHN_COMMIT[:10]}", flush=True)


def setup_gpvton() -> None:
    if not (GPVTON_DIR / ".git").is_dir():
        print(f"[CLONE] {GPVTON_REPO} -> {GPVTON_DIR}", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", GPVTON_REPO, str(GPVTON_DIR)], check=True)

    # Apply PyTorch 2.x + Windows compatibility patches (no CuPy compilation required)
    corr_path = GPVTON_DIR / "models" / "correlation" / "correlation.py"
    corr_path.write_text(PURE_TORCH_CORRELATION, encoding="utf-8")
    s1 = _patch_text(
        GPVTON_DIR / "models" / "networks.py",
        "models.vgg19(pretrained=True)",
        "models.vgg19(weights='IMAGENET1K_V1')",
    )
    s2 = _patch_text(
        GPVTON_DIR / "models" / "networks.py",
        "self.vgg.cuda()",
        'self.vgg.to("cuda" if torch.cuda.is_available() else "cpu")',
    )
    s3 = _patch_text(
        GPVTON_DIR / "models" / "afwm.py",
        "torch.cuda.FloatTensor(weight_array)",
        "torch.as_tensor(weight_array, dtype=torch.float32, device=x_warps[0].device)",
    )
    print(f"[OK] GP-VTON patched (networks: {s1}/{s2}, afwm: {s3}, correlation: pure-pytorch)", flush=True)


def main() -> None:
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    setup_fashn()
    setup_gpvton()
    print("\nALL VENDOR REPOS READY!", flush=True)


if __name__ == "__main__":
    main()
