"""Distance-banded detection metrics using the FOV distance estimator.

Overall mAP@0.5 / mAP@0.5:0.95 come from Ultralytics ``model.val``.
Per-band metrics (100 m bins by default) use GT box distance for band
membership, greedy IoU matching, and ``ap_per_class`` for banded mAP.

Reporting / eval only — distances are never training features.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from distance.boxes import load_yolo_boxes
from distance.estimate import (
    DEFAULT_BAND_WIDTH_M,
    DEFAULT_FOV_DIAG_DEG,
    DEFAULT_L_CAR_M,
    DEFAULT_MAX_BAND_M,
    DEFAULT_W_CAR_M,
    coarse_band_for_distance,
    band_for_distance,
    estimate_box_distance,
    iter_distance_bands,
)

# Prefer Ultralytics helpers when present.
try:
    from ultralytics.utils.metrics import ap_per_class, box_iou
except ImportError:  # pragma: no cover
    ap_per_class = None  # type: ignore[assignment]
    box_iou = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


@dataclass
class BandStats:
    band: str
    n_gt: int = 0
    n_pred: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    detection_rate: float | None = None
    precision: float | None = None
    false_alarms_per_min: float | None = None
    time_to_first_detection_s: float | None = None
    map50: float | None = None
    map50_95: float | None = None
    gt_distances_m: list[float] = field(default_factory=list)

    def finalize(self, *, n_frames: int, fps: float) -> None:
        denom_dr = self.tp + self.fn
        self.detection_rate = (self.tp / denom_dr) if denom_dr else None
        denom_p = self.tp + self.fp
        self.precision = (self.tp / denom_p) if denom_p else None
        if n_frames > 0 and fps > 0:
            minutes = n_frames / fps / 60.0
            self.false_alarms_per_min = (self.fp / minutes) if minutes > 0 else None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep JSON light: summarize distances.
        dists = d.pop("gt_distances_m")
        d["gt_distance_min_m"] = min(dists) if dists else None
        d["gt_distance_max_m"] = max(dists) if dists else None
        d["gt_distance_mean_m"] = (sum(dists) / len(dists)) if dists else None
        return d


def _iou_matrix(pred_xyxy: np.ndarray, gt_xyxy: np.ndarray) -> np.ndarray:
    """NxM IoU. Uses Ultralytics when available."""
    if pred_xyxy.size == 0 or gt_xyxy.size == 0:
        return np.zeros((pred_xyxy.shape[0], gt_xyxy.shape[0]), dtype=np.float32)
    if box_iou is not None and torch is not None:
        return box_iou(torch.as_tensor(pred_xyxy), torch.as_tensor(gt_xyxy)).cpu().numpy()
    # Fallback pure numpy
    ious = np.zeros((pred_xyxy.shape[0], gt_xyxy.shape[0]), dtype=np.float32)
    for i, p in enumerate(pred_xyxy):
        px1, py1, px2, py2 = p
        pa = max(0.0, px2 - px1) * max(0.0, py2 - py1)
        for j, g in enumerate(gt_xyxy):
            gx1, gy1, gx2, gy2 = g
            ix1, iy1 = max(px1, gx1), max(py1, gy1)
            ix2, iy2 = min(px2, gx2), min(py2, gy2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            ga = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
            union = pa + ga - inter
            ious[i, j] = inter / union if union > 0 else 0.0
    return ious


def _match_tp_matrix(
    pred_xyxy: np.ndarray,
    pred_cls: np.ndarray,
    gt_xyxy: np.ndarray,
    gt_cls: np.ndarray,
) -> np.ndarray:
    """Boolean TP matrix shape (N_pred, 10) for IoU 0.5:0.95."""
    n = pred_xyxy.shape[0]
    tp = np.zeros((n, len(IOU_THRESHOLDS)), dtype=bool)
    if n == 0 or gt_xyxy.shape[0] == 0:
        return tp
    ious = _iou_matrix(pred_xyxy, gt_xyxy)
    for t_idx, thr in enumerate(IOU_THRESHOLDS):
        matched_gt: set[int] = set()
        # Greedy by confidence order assumed already sorted; still sort by IoU locally.
        order = np.argsort(-ious.max(axis=1)) if ious.size else np.arange(n)
        for pi in order:
            best_j = -1
            best_iou = thr
            for gj in range(gt_xyxy.shape[0]):
                if gj in matched_gt:
                    continue
                if int(pred_cls[pi]) != int(gt_cls[gj]):
                    continue
                iou = float(ious[pi, gj])
                if iou >= best_iou:
                    best_iou = iou
                    best_j = gj
            if best_j >= 0:
                tp[pi, t_idx] = True
                matched_gt.add(best_j)
    return tp


def _operating_match(
    pred_xyxy: np.ndarray,
    pred_cls: np.ndarray,
    gt_xyxy: np.ndarray,
    gt_cls: np.ndarray,
    iou_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred_matched bool[N], gt_matched bool[M]) at one IoU threshold."""
    n, m = pred_xyxy.shape[0], gt_xyxy.shape[0]
    pred_matched = np.zeros(n, dtype=bool)
    gt_matched = np.zeros(m, dtype=bool)
    if n == 0 or m == 0:
        return pred_matched, gt_matched
    ious = _iou_matrix(pred_xyxy, gt_xyxy)
    # Preds assumed conf-sorted descending.
    for pi in range(n):
        best_j = -1
        best_iou = iou_thr
        for gj in range(m):
            if gt_matched[gj]:
                continue
            if int(pred_cls[pi]) != int(gt_cls[gj]):
                continue
            iou = float(ious[pi, gj])
            if iou >= best_iou:
                best_iou = iou
                best_j = gj
        if best_j >= 0:
            pred_matched[pi] = True
            gt_matched[best_j] = True
    return pred_matched, gt_matched


def _ap_summary(tp: np.ndarray, conf: np.ndarray, pred_cls: np.ndarray, target_cls: np.ndarray) -> tuple[float | None, float | None]:
    """Return (mAP50, mAP50-95) for a single-class pool."""
    if ap_per_class is None:
        return None, None
    if target_cls.size == 0:
        return None, None
    if tp.size == 0:
        # No predictions → AP = 0 when GT exists.
        return 0.0, 0.0
    result = ap_per_class(tp, conf, pred_cls, target_cls, plot=False)
    # Ultralytics returns a long tuple; indices for AP: see docs — ap shape (nc, 10)
    # Typical: tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values
    ap = result[5]
    if ap is None or len(ap) == 0:
        return 0.0, 0.0
    ap = np.asarray(ap)
    map50 = float(ap[:, 0].mean()) if ap.ndim == 2 else float(ap[0])
    map5095 = float(ap.mean())
    return map50, map5095


def _load_data_yaml(data_yaml: Path) -> dict[str, Any]:
    """Load YOLO data.yaml (PyYAML if present, else Ultralytics / minimal parser)."""
    try:
        import yaml

        return yaml.safe_load(data_yaml.read_text()) or {}
    except ImportError:
        pass
    try:
        from ultralytics.utils import YAML

        return YAML.load(data_yaml) or {}
    except Exception:
        pass
    # Minimal key: value parser for our generated data.yaml
    cfg: dict[str, Any] = {}
    for line in data_yaml.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip().strip("'\"")
        if key == "names":
            continue
        if key and val:
            cfg[key] = val
    return cfg


def resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    """Return (images_dir, labels_dir) for a YOLO data.yaml split."""
    cfg = _load_data_yaml(data_yaml)
    root = Path(cfg.get("path") or data_yaml.parent)
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    rel = cfg.get(split) or cfg.get("val")
    if rel is None:
        raise FileNotFoundError(f"split {split!r} missing in {data_yaml}")
    images = Path(rel)
    if not images.is_absolute():
        images = (root / images).resolve()
    # Ultralytics convention: labels parallel to images/
    labels = Path(str(images).replace("/images/", "/labels/"))
    if labels == images:
        labels = images.parent.parent / "labels" / images.name
    return images, labels


def list_image_files(images_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [p for p in sorted(images_dir.rglob("*")) if p.suffix.lower() in exts]
    return files


def _label_path_for_image(image_path: Path, labels_dir: Path, images_dir: Path) -> Path:
    rel = image_path.relative_to(images_dir)
    return (labels_dir / rel).with_suffix(".txt")


def _xyxy_from_yolo_boxes(boxes) -> tuple[np.ndarray, np.ndarray]:
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    xyxy = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes], dtype=np.float32)
    cls = np.array([b.cls for b in boxes], dtype=np.int32)
    return xyxy, cls


def compute_banded_metrics(
    model,
    *,
    data_yaml: Path,
    split: str = "val",
    imgsz: int = 1280,
    conf: float = 0.25,
    iou: float = 0.5,
    device: str | None = None,
    fps: float = 2.0,
    band_width_m: float = DEFAULT_BAND_WIDTH_M,
    max_band_m: float = DEFAULT_MAX_BAND_M,
    fov_diag_deg: float = DEFAULT_FOV_DIAG_DEG,
    w_car_m: float = DEFAULT_W_CAR_M,
    l_car_m: float = DEFAULT_L_CAR_M,
    batch: int = 8,
) -> dict[str, Any]:
    """Run predictions + FOV banding; return overall + per-band metric dict."""
    images_dir, labels_dir = resolve_split_dirs(data_yaml, split)
    images = list_image_files(images_dir)
    if not images:
        raise FileNotFoundError(f"no images under {images_dir}")

    band_names = iter_distance_bands(band_width_m=band_width_m, max_m=max_band_m)
    bands: dict[str, BandStats] = {b: BandStats(band=b) for b in band_names}
    bands["out_of_scope"] = BandStats(band="out_of_scope")
    coarse: dict[str, BandStats] = {
        "0-200": BandStats(band="0-200"),
        "200-400": BandStats(band="200-400"),
        "out_of_scope": BandStats(band="out_of_scope"),
    }

    # Accumulators for AP: global + per band (100 m) + coarse
    pools: dict[str, dict[str, list]] = defaultdict(lambda: {"tp": [], "conf": [], "pred_cls": [], "target_cls": []})

    first_tp_frame_idx: dict[str, int | None] = {b: None for b in bands}
    first_tp_frame_idx_coarse: dict[str, int | None] = {b: None for b in coarse}

    predict_kw: dict[str, Any] = {
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "verbose": False,
        "stream": False,
    }
    if device is not None:
        predict_kw["device"] = device

    # Batch predict for speed
    for start in range(0, len(images), batch):
        chunk = images[start : start + batch]
        results = model.predict([str(p) for p in chunk], **predict_kw)
        for offset, (img_path, result) in enumerate(zip(chunk, results)):
            frame_idx = start + offset
            h, w = int(result.orig_shape[0]), int(result.orig_shape[1])
            label_path = _label_path_for_image(img_path, labels_dir, images_dir)
            gt_boxes = load_yolo_boxes(label_path, w, h) if label_path.is_file() else []
            gt_xyxy, gt_cls = _xyxy_from_yolo_boxes(gt_boxes)

            gt_bands: list[str] = []
            gt_coarse: list[str] = []
            for box in gt_boxes:
                est = estimate_box_distance(
                    box.w_px,
                    box.h_px,
                    float(w),
                    float(h),
                    fov_diag_deg=fov_diag_deg,
                    w_car_m=w_car_m,
                    l_car_m=l_car_m,
                )
                # band from THIS call's band width / max (eb uses the module defaults)
                eb = band_for_distance(est.d_meters, band_width_m=band_width_m, max_m=max_band_m)
                gt_bands.append(eb)
                gt_coarse.append(coarse_band_for_distance(est.d_meters))
                if eb not in bands:
                    bands[eb] = BandStats(band=eb)
                    first_tp_frame_idx.setdefault(eb, None)
                bands[eb].n_gt += 1
                if est.d_meters is not None:
                    bands[eb].gt_distances_m.append(float(est.d_meters))
                coarse[gt_coarse[-1]].n_gt += 1
                if est.d_meters is not None:
                    coarse[gt_coarse[-1]].gt_distances_m.append(float(est.d_meters))

            if result.boxes is not None and len(result.boxes):
                pred_xyxy = result.boxes.xyxy.cpu().numpy().astype(np.float32)
                pred_cls = result.boxes.cls.cpu().numpy().astype(np.int32)
                pred_conf = result.boxes.conf.cpu().numpy().astype(np.float32)
                # Sort by confidence descending (Ultralytics usually already does).
                order = np.argsort(-pred_conf)
                pred_xyxy, pred_cls, pred_conf = pred_xyxy[order], pred_cls[order], pred_conf[order]
            else:
                pred_xyxy = np.zeros((0, 4), dtype=np.float32)
                pred_cls = np.zeros((0,), dtype=np.int32)
                pred_conf = np.zeros((0,), dtype=np.float32)

            # Pred band from FOV estimate (for FP attribution).
            pred_bands: list[str] = []
            pred_coarse: list[str] = []
            for row in pred_xyxy:
                x1, y1, x2, y2 = map(float, row)
                est = estimate_box_distance(
                    abs(x2 - x1),
                    abs(y2 - y1),
                    float(w),
                    float(h),
                    fov_diag_deg=fov_diag_deg,
                    w_car_m=w_car_m,
                    l_car_m=l_car_m,
                )
                # band from THIS call's band width / max (eb uses the module defaults)
                eb = band_for_distance(est.d_meters, band_width_m=band_width_m, max_m=max_band_m)
                if eb not in bands:
                    bands[eb] = BandStats(band=eb)
                pred_bands.append(eb)
                pred_coarse.append(coarse_band_for_distance(est.d_meters))
                bands[eb].n_pred += 1
                coarse[pred_coarse[-1]].n_pred += 1

            # Operating-point match at --iou
            pred_matched, gt_matched = _operating_match(
                pred_xyxy, pred_cls, gt_xyxy, gt_cls, iou
            )
            for gi, ok in enumerate(gt_matched):
                b = gt_bands[gi]
                cb = gt_coarse[gi]
                if ok:
                    bands[b].tp += 1
                    coarse[cb].tp += 1
                    if first_tp_frame_idx[b] is None:
                        first_tp_frame_idx[b] = frame_idx
                    if first_tp_frame_idx_coarse[cb] is None:
                        first_tp_frame_idx_coarse[cb] = frame_idx
                else:
                    bands[b].fn += 1
                    coarse[cb].fn += 1
            for pi, ok in enumerate(pred_matched):
                if not ok:
                    b = pred_bands[pi]
                    cb = pred_coarse[pi]
                    bands[b].fp += 1
                    coarse[cb].fp += 1

            # AP pools — global
            tp_mat = _match_tp_matrix(pred_xyxy, pred_cls, gt_xyxy, gt_cls)
            pools["overall"]["tp"].append(tp_mat)
            pools["overall"]["conf"].append(pred_conf)
            pools["overall"]["pred_cls"].append(pred_cls)
            pools["overall"]["target_cls"].append(gt_cls)

            # Per-band AP: GT + preds restricted to the same FOV distance band
            # (matches operating-point FP attribution by pred distance).
            for bname in set(gt_bands) | set(pred_bands) | set(band_names):
                gt_mask = np.array([gb == bname for gb in gt_bands], dtype=bool)
                pred_mask = np.array([pb == bname for pb in pred_bands], dtype=bool)
                if gt_mask.size == 0:
                    gt_mask = np.zeros((0,), dtype=bool)
                if pred_mask.size == 0:
                    pred_mask = np.zeros((0,), dtype=bool)
                gt_xyxy_b = gt_xyxy[gt_mask] if gt_mask.size else np.zeros((0, 4), dtype=np.float32)
                gt_cls_b = gt_cls[gt_mask] if gt_mask.size else np.zeros((0,), dtype=np.int32)
                pred_xyxy_b = pred_xyxy[pred_mask] if pred_mask.size else np.zeros((0, 4), dtype=np.float32)
                pred_cls_b = pred_cls[pred_mask] if pred_mask.size else np.zeros((0,), dtype=np.int32)
                pred_conf_b = pred_conf[pred_mask] if pred_mask.size else np.zeros((0,), dtype=np.float32)
                tp_b = _match_tp_matrix(pred_xyxy_b, pred_cls_b, gt_xyxy_b, gt_cls_b)
                pools[f"band:{bname}"]["tp"].append(tp_b)
                pools[f"band:{bname}"]["conf"].append(pred_conf_b)
                pools[f"band:{bname}"]["pred_cls"].append(pred_cls_b)
                pools[f"band:{bname}"]["target_cls"].append(gt_cls_b)

            for bname in ("0-200", "200-400", "out_of_scope"):
                gt_mask = np.array([gb == bname for gb in gt_coarse], dtype=bool)
                pred_mask = np.array([pb == bname for pb in pred_coarse], dtype=bool)
                if gt_mask.size == 0:
                    gt_mask = np.zeros((0,), dtype=bool)
                if pred_mask.size == 0:
                    pred_mask = np.zeros((0,), dtype=bool)
                gt_xyxy_b = gt_xyxy[gt_mask] if gt_mask.size else np.zeros((0, 4), dtype=np.float32)
                gt_cls_b = gt_cls[gt_mask] if gt_mask.size else np.zeros((0,), dtype=np.int32)
                pred_xyxy_b = pred_xyxy[pred_mask] if pred_mask.size else np.zeros((0, 4), dtype=np.float32)
                pred_cls_b = pred_cls[pred_mask] if pred_mask.size else np.zeros((0,), dtype=np.int32)
                pred_conf_b = pred_conf[pred_mask] if pred_mask.size else np.zeros((0,), dtype=np.float32)
                tp_b = _match_tp_matrix(pred_xyxy_b, pred_cls_b, gt_xyxy_b, gt_cls_b)
                pools[f"coarse:{bname}"]["tp"].append(tp_b)
                pools[f"coarse:{bname}"]["conf"].append(pred_conf_b)
                pools[f"coarse:{bname}"]["pred_cls"].append(pred_cls_b)
                pools[f"coarse:{bname}"]["target_cls"].append(gt_cls_b)

    n_frames = len(images)
    for stats in bands.values():
        stats.finalize(n_frames=n_frames, fps=fps)
        idx = first_tp_frame_idx.get(stats.band)
        stats.time_to_first_detection_s = (
            (idx / fps) if idx is not None and fps > 0 else None
        )
    for stats in coarse.values():
        stats.finalize(n_frames=n_frames, fps=fps)
        idx = first_tp_frame_idx_coarse.get(stats.band)
        stats.time_to_first_detection_s = (
            (idx / fps) if idx is not None and fps > 0 else None
        )

    def _concat_pool(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = pools[key]
        tp = np.concatenate(p["tp"], axis=0) if p["tp"] else np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
        conf_a = np.concatenate(p["conf"], axis=0) if p["conf"] else np.zeros((0,), dtype=np.float32)
        pred_c = np.concatenate(p["pred_cls"], axis=0) if p["pred_cls"] else np.zeros((0,), dtype=np.int32)
        tgt_c = np.concatenate(p["target_cls"], axis=0) if p["target_cls"] else np.zeros((0,), dtype=np.int32)
        return tp, conf_a, pred_c, tgt_c

    overall_map50, overall_map5095 = _ap_summary(*_concat_pool("overall"))

    for bname, stats in bands.items():
        map50, map5095 = _ap_summary(*_concat_pool(f"band:{bname}"))
        stats.map50 = map50
        stats.map50_95 = map5095
    for bname, stats in coarse.items():
        map50, map5095 = _ap_summary(*_concat_pool(f"coarse:{bname}"))
        stats.map50 = map50
        stats.map50_95 = map5095

    ordered_bands = [b for b in band_names if b in bands] + [
        b for b in bands if b not in band_names
    ]

    # Operating-point totals across all bands (each GT/pred counted once).
    tp_all = sum(s.tp for s in bands.values())
    fp_all = sum(s.fp for s in bands.values())
    fn_all = sum(s.fn for s in bands.values())
    precision_op = (tp_all / (tp_all + fp_all)) if (tp_all + fp_all) else None
    recall_op = (tp_all / (tp_all + fn_all)) if (tp_all + fn_all) else None

    return {
        "n_images": n_frames,
        "fps_assumed": fps,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "band_width_m": band_width_m,
        "max_band_m": max_band_m,
        "fov_diag_deg": fov_diag_deg,
        "w_car_m": w_car_m,
        "l_car_m": l_car_m,
        "map50": overall_map50,
        "map50_95": overall_map5095,
        "precision": precision_op,
        "recall": recall_op,
        "tp": tp_all,
        "fp": fp_all,
        "fn": fn_all,
        "bands_100m": {b: bands[b].to_dict() for b in ordered_bands},
        "bands_coarse": {b: coarse[b].to_dict() for b in ("0-200", "200-400", "out_of_scope")},
        "note": (
            "Band membership from FOV distance on GT boxes; FP and banded-mAP "
            "preds filtered by pred FOV distance. mAP@0.5:0.95 via IoU "
            "thresholds 0.50:0.05:0.95."
        ),
    }
