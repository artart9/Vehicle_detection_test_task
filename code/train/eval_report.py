"""Standardized eval JSON schema for every model comparison run.

Full suite (always emitted):
  overall: map50, map50_95, precision, recall, f1, inference_ms_per_img, param_count
  bands_100m / bands_coarse: detection_rate, precision, FA/min, TTFD, map50, map50_95

F1, param_count, and inference latency are **retrospective extras** (not in the
original brief table) but are part of the locked comparison schema so every
model eval is apples-to-apples.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA_VERSION = "1.0"
SCHEMA_ID = "tfl-eval-v1"

# Keys every overall block must carry (comparisons / README).
OVERALL_KEYS = (
    "map50",
    "map50_95",
    "precision",
    "recall",
    "f1",
    "param_count",
    "inference_ms_per_img",
)

# Keys every distance-band block must carry.
BAND_KEYS = (
    "detection_rate",
    "precision",
    "false_alarms_per_min",
    "time_to_first_detection_s",
    "map50",
    "map50_95",
)

EXTRAS_NOTE = (
    "Retrospective extras (locked into schema for cross-model comparison): "
    "f1, param_count, inference_ms_per_img. Core brief metrics remain "
    "map50/map50_95/P/R and per-100m detection_rate/precision/FA/min/TTFD/mAP."
)


def f1_score(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    denom = precision + recall
    if denom <= 0:
        return 0.0
    return float(2.0 * precision * recall / denom)


def count_parameters(model) -> int:
    """Trainable + frozen parameter count for an Ultralytics YOLO model."""
    nn = getattr(model, "model", None)
    if nn is None:
        raise AttributeError("model.model missing — expected Ultralytics YOLO")
    return int(sum(p.numel() for p in nn.parameters()))


def measure_inference_latency(
    model,
    image_paths: Sequence[Path | str],
    *,
    imgsz: int = 1280,
    device: str | None = None,
    conf: float = 0.25,
    iou: float = 0.5,
    warmup: int = 3,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Time batch=1 predict; return mean/median/std ms per image.

    Warmup frames are excluded from the average. Uses wall clock around
    ``model.predict`` (includes preprocess + inference + postprocess).
    """
    paths = [str(p) for p in image_paths]
    if max_images is not None:
        paths = paths[: max(0, int(max_images))]
    if not paths:
        return {
            "inference_ms_per_img": None,
            "inference_ms_per_img_median": None,
            "inference_ms_per_img_std": None,
            "n_latency_images": 0,
            "n_warmup": 0,
            "batch": 1,
        }

    predict_kw: dict[str, Any] = {
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "verbose": False,
        "stream": False,
    }
    if device is not None:
        predict_kw["device"] = device

    n_warm = min(warmup, len(paths))
    for p in paths[:n_warm]:
        model.predict(p, **predict_kw)

    timed = paths[n_warm:] if n_warm < len(paths) else paths
    # If everything was warmup, re-time the last image once for a sample.
    if not timed:
        timed = paths[-1:]

    samples_ms: list[float] = []
    for p in timed:
        t0 = time.perf_counter()
        model.predict(p, **predict_kw)
        # Sync GPU/MPS if available so timing includes device work.
        try:
            import torch

            if device is not None and str(device) not in {"cpu", "CPU"}:
                if str(device) in {"0", "cuda", "cuda:0"} and torch.cuda.is_available():
                    torch.cuda.synchronize()
                elif str(device) == "mps" and getattr(torch, "mps", None):
                    torch.mps.synchronize()
        except Exception:
            pass
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "inference_ms_per_img": float(arr.mean()) if arr.size else None,
        "inference_ms_per_img_median": float(np.median(arr)) if arr.size else None,
        "inference_ms_per_img_std": float(arr.std(ddof=0)) if arr.size else None,
        "n_latency_images": int(arr.size),
        "n_warmup": n_warm,
        "batch": 1,
    }


def _band_view(stats: dict[str, Any]) -> dict[str, Any]:
    """Project a band dict onto the locked comparison keys (+ keep extras)."""
    out = {k: stats.get(k) for k in BAND_KEYS}
    # Useful context kept for debugging / tables
    for k in (
        "band",
        "n_gt",
        "n_pred",
        "tp",
        "fp",
        "fn",
        "gt_distance_min_m",
        "gt_distance_max_m",
        "gt_distance_mean_m",
    ):
        if k in stats:
            out[k] = stats[k]
    return out


def build_eval_summary(
    *,
    weights: Path | str,
    data: Path | str,
    split: str,
    imgsz: int,
    device: str,
    conf: float,
    iou: float,
    batch: int,
    fps_assumed: float,
    param_count: int,
    overall_map50: float | None,
    overall_map50_95: float | None,
    precision: float | None,
    recall: float | None,
    latency: dict[str, Any],
    bands_100m: dict[str, dict[str, Any]],
    bands_coarse: dict[str, dict[str, Any]],
    banded_meta: dict[str, Any] | None = None,
    ultralytics_val: dict[str, Any] | None = None,
    model_name: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Assemble the locked ``tfl-eval-v1`` JSON object."""
    f1 = f1_score(precision, recall)
    overall = {
        "map50": overall_map50,
        "map50_95": overall_map50_95,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "param_count": int(param_count),
        "param_count_m": round(param_count / 1e6, 4),
        "inference_ms_per_img": latency.get("inference_ms_per_img"),
        "inference_ms_per_img_median": latency.get("inference_ms_per_img_median"),
        "inference_ms_per_img_std": latency.get("inference_ms_per_img_std"),
        "n_latency_images": latency.get("n_latency_images"),
        "latency_batch": latency.get("batch", 1),
        "latency_warmup": latency.get("n_warmup"),
    }

    summary: dict[str, Any] = {
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "model": {
            "name": model_name or Path(weights).stem,
            "weights": str(weights),
            "param_count": int(param_count),
            "param_count_m": round(param_count / 1e6, 4),
        },
        "run": {
            "data": str(data),
            "split": split,
            "imgsz": imgsz,
            "device": device,
            "conf": conf,
            "iou": iou,
            "batch": batch,
            "fps_assumed": fps_assumed,
        },
        # Flat aliases for quick grepping / older consumers
        "map50": overall_map50,
        "map50_95": overall_map50_95,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "param_count": int(param_count),
        "inference_ms_per_img": latency.get("inference_ms_per_img"),
        "overall": overall,
        "bands_100m": {k: _band_view(v) for k, v in bands_100m.items()},
        "bands_coarse": {k: _band_view(v) for k, v in bands_coarse.items()},
        "extras": {
            "note": EXTRAS_NOTE,
            "keys": ["f1", "param_count", "inference_ms_per_img"],
        },
        "ultralytics_val": ultralytics_val,
        "banded_meta": banded_meta,
        "note": note
        or (
            "Standardized tfl-eval-v1: overall mAP/P/R/F1 + params + latency; "
            "100 m FOV bands (detection_rate/precision/FA/min/TTFD/mAP). "
            "Train-holdout val by default — not for checkpoint selection on eval clip."
        ),
    }
    return summary
