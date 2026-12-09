#!/usr/bin/env python3
"""Fine-tune a model produced by shrink_baseline.py (surgery.pt or pruned.pt).

Why not `YOLO(x.pt).train()`: that rebuilds the net from its yaml and copies weights by
name/shape. A channel-pruned net no longer matches its yaml, so weights would be silently
skipped. Here the already-built model object is handed straight to DetectionTrainer.

Train-only: --data must be the train dataset (never the held-out eval clip). Checkpoint
selection uses train-holdout val only (brief rule 1).

Augmentations differ from the earlier 'locked' set on purpose (see README of this change):
scale/flipud/translate on, mosaic off by default. Use --locked-augs to reproduce the old set.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_TRAIN_DIR = Path(__file__).resolve().parent
if str(_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAIN_DIR))

from paths import default_device, is_colab, project_root

ROOT = project_root()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="surgery.pt / pruned.pt / earlier best.pt")
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "yolo26n_baseline" / "data.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", type=Path, default=ROOT / "runs" / "detect")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--lr0", type=float, default=5e-4, help="AdamW; low so inherited weights are refined, not erased")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=2, help="dataloader workers (A100 Colab: 8)")
    ap.add_argument("--cache", default="False", help="False | ram | disk  (ram: decode each image once)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scale", type=float, default=0.3)
    ap.add_argument("--flipud", type=float, default=0.5)
    ap.add_argument("--translate", type=float, default=0.1)
    ap.add_argument("--mosaic", type=float, default=0.0)
    ap.add_argument("--locked-augs", action="store_true", help="old set: scale/translate/flipud/mosaic all off")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer

    device = a.device or default_device()
    batch = a.batch or (16 if is_colab() else 8)
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float()
    for p in model.parameters():
        p.requires_grad_(True)

    aug = dict(scale=a.scale, flipud=a.flipud, translate=a.translate, mosaic=a.mosaic)
    if a.locked_augs:
        aug = dict(scale=0.0, flipud=0.0, translate=0.0, mosaic=0.0)
    overrides = dict(
        model=str(a.model), data=str(a.data), epochs=a.epochs, patience=a.patience, batch=batch,
        imgsz=a.imgsz, device=device, workers=a.workers,
        cache=(False if a.cache.lower() == "false" else a.cache), seed=a.seed, project=str(a.project), name=a.name,
        optimizer="AdamW", lr0=a.lr0, lrf=0.1, warmup_epochs=1.0,
        nbs=batch,  # step every batch: ~240 imgs/batch 16 = 15 steps/epoch, don't accumulate to 64
        pretrained=False, cos_lr=False, close_mosaic=0,
        degrees=10.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, fliplr=0.5, shear=2.0,
        mixup=0.0, cutmix=0.0, copy_paste=0.0, perspective=0.0, erasing=0.0, auto_augment=None,
        plots=not a.no_plots, **aug,
    )
    trainer = DetectionTrainer(overrides=overrides)
    trainer.model = model  # already-built nn.Module -> trainer skips its yaml rebuild
    print(f"fine-tuning {a.model.name}: train params {sum(p.numel() for p in model.parameters()):,}, aug={aug}")
    trainer.train()
    print("best:", trainer.best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
