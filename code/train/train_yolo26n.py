#!/usr/bin/env python3
"""Train Ultralytics YOLO26n (COCO-pretrained) baseline on TFL train clips.

Project rules: imgsz=1280; device auto (cuda on Colab, mps on Apple).
Augs ON: rotation, color, fliplr, shear.
Augs OFF: mosaic, translate, scale, mixup (also cutmix/copy_paste/flipud/perspective/erasing/auto_augment).
Train-only: dataset must exclude the held-out Pexels eval clip.
≥0.5M params OK for this baseline (YOLO26n ~2.57M).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

_TRAIN_DIR = Path(__file__).resolve().parent
if str(_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAIN_DIR))

from paths import default_device, is_colab, project_root

ROOT = project_root()
DEFAULT_DATA = ROOT / "datasets" / "yolo26n_baseline" / "data.yaml"
DEFAULT_WEIGHTS = ROOT / "weights" / "yolo26n.pt"
DEFAULT_PROJECT = ROOT / "runs" / "detect"
RUN_NAME = "yolo26n_baseline"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=None, help="Default 8 local / 16 Colab")
    ap.add_argument(
        "--device",
        default=None,
        help="auto | 0 (CUDA) | mps | cpu — default auto-detects",
    )
    ap.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    ap.add_argument("--name", default=RUN_NAME)
    ap.add_argument("--workers", type=int, default=None, help="Default 2 local / 2 Colab")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early-stop patience on train-held-out val (not brief eval clip)",
    )
    ap.add_argument(
        "--prepare",
        action="store_true",
        help="Run prepare_dataset.py first with defaults (interim labels)",
    )
    ap.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="If --prepare: override interim labels root (CVAT drop-in)",
    )
    ap.add_argument(
        "--frames",
        type=Path,
        default=None,
        help=(
            "If --prepare: frames root (for cvat_corrected: frames_fullfps, "
            "frames_2fps_cvat, or frames_2fps; auto-picks first existing if omitted)"
        ),
    )
    args = ap.parse_args()

    device = args.device or default_device()
    if device.lower() == "auto":
        device = default_device()
    batch = args.batch if args.batch is not None else (16 if is_colab() else 8)
    workers = args.workers if args.workers is not None else 2

    if args.prepare or not args.data.is_file():
        prep = Path(__file__).resolve().parent / "prepare_dataset.py"
        cmd = [sys.executable, str(prep), "--force"]
        if args.labels is not None:
            cmd += ["--labels", str(args.labels)]
        labels_parts = Path(args.labels).parts if args.labels is not None else ()
        cvat = args.labels is not None and (
            "cvat_corrected" in labels_parts or Path(args.labels).name == "cvat_corrected"
        )
        if args.frames is not None:
            cmd += ["--frames", str(args.frames)]
        elif cvat:
            # Prefer fullfps; then stem-matched 2fps_cvat; then frames_2fps.
            for cand in (
                ROOT / "frames_fullfps",
                ROOT / "frames_2fps_cvat",
                ROOT / "frames_2fps",
            ):
                if cand.is_dir():
                    cmd += ["--frames", str(cand)]
                    break
            else:
                cmd += ["--frames", str(ROOT / "frames_fullfps")]
        if cvat:
            cmd += ["--require-labels"]
        print(f"Preparing dataset: {' '.join(cmd)}")
        import subprocess

        r = subprocess.run(cmd, check=False)
        if r.returncode != 0:
            return r.returncode

    if not args.data.is_file():
        print(f"Missing data yaml: {args.data}", file=sys.stderr)
        print("Run: python code/train/prepare_dataset.py", file=sys.stderr)
        return 1

    weights = args.weights
    if not weights.is_file():
        # Ultralytics will fetch COCO YOLO26n if local file missing
        weights = Path("yolo26n.pt")
        print(f"Local weights missing; using Ultralytics download name: {weights}")

    from ultralytics import YOLO

    args.project.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = logs / f"yolo26n_baseline_train_{stamp}.json"

    model = YOLO(str(weights))
    n_params = sum(p.numel() for p in model.model.parameters())
    meta = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "model": "yolo26n",
        "weights": str(weights),
        "params": n_params,
        "data": str(args.data),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": batch,
        "device": device,
        "colab": is_colab(),
        "project_root": str(ROOT),
        "seed": args.seed,
        "patience": args.patience,
        "project": str(args.project),
        "name": args.name,
        "note": (
            "Baseline fine-tune; train clips only; val is stratified holdout "
            "from train (not Pexels eval). Train imgsz=1280. Augs ON: "
            "rotation+color+fliplr+shear; OFF: mosaic/translate/scale/mixup "
            "(+ cutmix/copy_paste/flipud/perspective/erasing/auto_augment). "
            "CVAT: --prepare --labels labels/cvat_corrected."
        ),
        "augs": {
            "on": {
                "degrees": 10.0,
                "hsv_h": 0.015,
                "hsv_s": 0.7,
                "hsv_v": 0.4,
                "fliplr": 0.5,
                "shear": 2.0,
            },
            "off": [
                "mosaic",
                "translate",
                "scale",
                "mixup",
                "cutmix",
                "copy_paste",
                "flipud",
                "perspective",
                "erasing",
                "auto_augment",
            ],
        },
    }
    run_log.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

    # ON: rotation, color, fliplr, shear.
    # OFF: mosaic, translate, scale, mixup (+ cutmix/copy_paste/flipud/perspective/erasing/AA).
    results = model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=batch,
        device=device,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        workers=workers,
        seed=args.seed,
        patience=args.patience,
        pretrained=True,
        plots=True,
        verbose=True,
        degrees=10.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        fliplr=0.5,
        flipud=0.0,
        translate=0.0,
        scale=0.0,
        shear=2.0,
        perspective=0.0,
        erasing=0.0,
        auto_augment=None,
    )

    save_dir = Path(getattr(results, "save_dir", args.project / args.name))
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    done = {
        **meta,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "save_dir": str(save_dir),
        "best": str(best) if best.is_file() else None,
        "last": str(last) if last.is_file() else None,
    }
    run_log.write_text(json.dumps(done, indent=2) + "\n")
    print(json.dumps({"best": done["best"], "last": done["last"], "save_dir": done["save_dir"]}, indent=2))
    print(f"Logged {run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
