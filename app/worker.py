"""Isolated GPU worker CLI executed per try-on job."""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import write_json_atomic
from app.pipeline import execute_multi_model_run


def main() -> None:
    ap = argparse.ArgumentParser(description="Run multi-model VTON inference job")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--person", required=True)
    ap.add_argument("--garment", required=True)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--category", required=True)
    ap.add_argument("--models", required=True, help="Comma-separated model ids (gpvton,catvton,fashn)")
    ap.add_argument("--status", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--catvton-steps", type=int, default=25)
    ap.add_argument("--catvton-guidance", type=float, default=2.5)
    ap.add_argument("--catvton-lora-scale", type=float, default=None)
    ap.add_argument("--catvton-quality", default="standard")
    ap.add_argument("--fashn-steps", type=int, default=20)
    ap.add_argument("--fashn-guidance", type=float, default=1.5)
    args = ap.parse_args()

    status_path = Path(args.status)
    selected = [m.strip() for m in args.models.split(",") if m.strip()]

    try:
        execute_multi_model_run(
            run_id=args.run_id,
            person_path=Path(args.person),
            garment_path=Path(args.garment),
            category=args.category,
            selected_models=selected,
            status_path=status_path,
            manual_mask_path=Path(args.mask) if args.mask else None,
            seed=args.seed,
            catvton_steps=args.catvton_steps,
            catvton_guidance=args.catvton_guidance,
            catvton_lora_scale=args.catvton_lora_scale,
            catvton_quality=args.catvton_quality,
            fashn_steps=args.fashn_steps,
            fashn_guidance=args.fashn_guidance,
        )
    except Exception as exc:
        write_json_atomic(
            status_path,
            {
                "run_id": args.run_id,
                "status": "failed",
                "phase": "failed",
                "message": f"Lỗi: {exc}",
                "error": str(exc),
                "traceback": traceback.format_exc()[-3000:],
            },
        )
        raise


if __name__ == "__main__":
    main()
