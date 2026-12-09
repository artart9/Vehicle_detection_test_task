#!/usr/bin/env python3
"""Evaluate a detection checkpoint with the locked full metric suite.

Default suite (``tfl-eval-v1`` JSON — same schema for every model):
  overall: map50, map50_95, precision, recall, f1, param_count, inference_ms_per_img
  bands_100m: detection_rate, precision, FA/min, TTFD, map50, map50_95
  bands_coarse: 0–200 / 200–400 aggregates

F1 / param_count / latency are retrospective extras locked into the schema
for cross-model comparison.

Default split: datasets/... val (train_A–D holdout). Does NOT use the Pexels
eval clip unless ``--allow-eval-clip`` (measurement only — never model selection).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_TRAIN_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TRAIN_DIR.parent
for _p in (_TRAIN_DIR, _CODE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from paths import default_device, project_root
except ImportError:  # local Mac tree without paths.py

    def project_root() -> Path:
        return Path("/Users/artart9/tfl-vehicle-data")

    def default_device() -> str:
        try:
            import torch

            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"


from banded_metrics import (  # noqa: E402
    compute_banded_metrics,
    list_image_files,
    resolve_split_dirs,
)
from distance.estimate import (  # noqa: E402
    DEFAULT_BAND_WIDTH_M,
    DEFAULT_FOV_DIAG_DEG,
    DEFAULT_MAX_BAND_M,
)
from eval_report import (  # noqa: E402
    SCHEMA_ID,
    build_eval_summary,
    count_parameters,
    measure_inference_latency,
)

ROOT = project_root()
DEFAULT_DATA = ROOT / "datasets" / "yolo26n_baseline" / "data.yaml"
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "yolo26n_baseline" / "weights" / "best.pt"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default=None, help="auto | 0 | mps | cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument(
        "--split",
        default="val",
        choices=("val", "train"),
        help="Ultralytics split inside --data yaml (val = train holdout)",
    )
    ap.add_argument(
        "--allow-eval-clip",
        action="store_true",
        help="Opt-in: score a separate eval yaml that includes Pexels eval (measurement only)",
    )
    ap.add_argument(
        "--eval-data",
        type=Path,
        default=None,
        help="Optional yaml for --allow-eval-clip measurement runs",
    )
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Assumed sampling rate for FA/min and TTFD (CVAT 2 fps default)",
    )
    ap.add_argument("--band-width-m", type=float, default=DEFAULT_BAND_WIDTH_M)
    ap.add_argument("--max-band-m", type=float, default=DEFAULT_MAX_BAND_M)
    ap.add_argument("--fov-diag-deg", type=float, default=DEFAULT_FOV_DIAG_DEG)
    ap.add_argument(
        "--latency-warmup",
        type=int,
        default=3,
        help="Warmup images excluded from latency average",
    )
    ap.add_argument(
        "--latency-max-images",
        type=int,
        default=None,
        help="Cap timed latency images (default: all split images after warmup)",
    )
    ap.add_argument(
        "--model-name",
        default=None,
        help="Label in JSON model.name (default: weights stem)",
    )
    ap.add_argument(
        "--skip-ultralytics-val",
        action="store_true",
        help="Skip model.val (banded pass still fills mAP; P/R may come from banded only if set)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit JSON path (default: logs/<stem>_eval_<stamp>.json)",
    )
    args = ap.parse_args()

    device = args.device or default_device()
    if device.lower() == "auto":
        device = default_device()

    data = args.data
    split_name = args.split
    if args.allow_eval_clip:
        if args.eval_data is None or not args.eval_data.is_file():
            print(
                "ERROR: --allow-eval-clip requires an existing --eval-data yaml "
                "(measurement-only; do not use for checkpoint selection).",
                file=sys.stderr,
            )
            return 2
        data = args.eval_data
        split_name = "val"
        print(
            "WARNING: scoring held-out eval clip — measurement only, not for training choices",
            file=sys.stderr,
        )
    else:
        text = data.read_text() if data.is_file() else ""
        if "eval" in text.lower() and "eval_clip_excluded" not in text:
            for line in text.splitlines():
                if "eval" in line.lower() and not line.strip().startswith("#"):
                    if "/eval" in line or "images/eval" in line or (
                        "frames" in line and "eval" in line
                    ):
                        print(
                            "Refusing yaml that appears to include eval split without --allow-eval-clip",
                            file=sys.stderr,
                        )
                        return 2

    if not args.weights.is_file():
        print(f"Missing weights: {args.weights}", file=sys.stderr)
        print("Train first: python code/train/train_yolo26n.py --prepare", file=sys.stderr)
        return 1
    if not data.is_file():
        print(f"Missing data yaml: {data}", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    param_count = count_parameters(model)

    ultra = None
    if not args.skip_ultralytics_val:
        metrics = model.val(
            data=str(data),
            split=split_name,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            conf=args.conf,
            iou=args.iou,
            plots=True,
        )
        box = getattr(metrics, "box", None)
        ultra = {
            "map50": float(box.map50) if box is not None else None,
            "map50_95": float(box.map) if box is not None else None,
            "precision": float(box.mp) if box is not None else None,
            "recall": float(box.mr) if box is not None else None,
        }

    banded = compute_banded_metrics(
        model,
        data_yaml=data,
        split=split_name,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        fps=args.fps,
        band_width_m=args.band_width_m,
        max_band_m=args.max_band_m,
        fov_diag_deg=args.fov_diag_deg,
        batch=args.batch,
    )

    images_dir, _ = resolve_split_dirs(data, split_name)
    images = list_image_files(images_dir)
    latency = measure_inference_latency(
        model,
        images,
        imgsz=args.imgsz,
        device=device,
        conf=args.conf,
        iou=args.iou,
        warmup=args.latency_warmup,
        max_images=args.latency_max_images,
    )

    # Prefer Ultralytics val for overall mAP/P/R when present; else banded pass.
    map50 = (ultra or {}).get("map50")
    if map50 is None:
        map50 = banded.get("map50")
    map50_95 = (ultra or {}).get("map50_95")
    if map50_95 is None:
        map50_95 = banded.get("map50_95")
    precision = (ultra or {}).get("precision")
    if precision is None:
        precision = banded.get("precision")
    recall = (ultra or {}).get("recall")
    if recall is None:
        recall = banded.get("recall")

    banded_meta = {
        k: banded[k]
        for k in (
            "n_images",
            "fps_assumed",
            "conf",
            "iou",
            "imgsz",
            "band_width_m",
            "max_band_m",
            "fov_diag_deg",
            "w_car_m",
            "l_car_m",
            "note",
        )
        if k in banded
    }

    summary = build_eval_summary(
        weights=args.weights,
        data=data,
        split=split_name if not args.allow_eval_clip else "eval_measurement",
        imgsz=args.imgsz,
        device=device,
        conf=args.conf,
        iou=args.iou,
        batch=args.batch,
        fps_assumed=args.fps,
        param_count=param_count,
        overall_map50=map50,
        overall_map50_95=map50_95,
        precision=precision,
        recall=recall,
        latency=latency,
        bands_100m=banded.get("bands_100m") or {},
        bands_coarse=banded.get("bands_coarse") or {},
        banded_meta=banded_meta,
        ultralytics_val=ultra,
        model_name=args.model_name,
    )

    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(args.weights).stem
    out = args.out or (logs / f"{stem}_eval_{SCHEMA_ID}_{stamp}.json")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Logged {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
