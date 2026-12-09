#!/usr/bin/env python3
"""Render the detector on the held-out eval clip: sample frames (prediction vs ground truth) and a video.

Measurement / presentation only: nothing here feeds back into training (brief rule 1).

  Ground truth : green boxes
  Predictions  : red boxes with confidence and estimated distance (diag FOV 70 deg, 1.8x4.5 m car)

Examples
  # a few eval frames with predictions + GT (writes PNGs)
  python code/train/render_predictions.py --weights best.pt \\
      --frames $PROJECT_ROOT/frames_2fps_cvat/eval --labels $PROJECT_ROOT/labels/cvat_corrected/eval \\
      --out assets/eval_frames --n-frames 4

  # video: from the original eval MP4 (full frame rate) ...
  python code/train/render_predictions.py --weights best.pt --video-source eval.mp4 --video assets/eval_clip.mp4
  # ... or from the labeled 2 fps frames (GT drawn too)
  python code/train/render_predictions.py --weights best.pt --frames .../eval --labels .../eval \\
      --video assets/eval_clip.mp4 --video-fps 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_CODE = Path(__file__).resolve().parents[1]
for p in (_CODE, _CODE / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from distance.estimate import DEFAULT_FOV_DIAG_DEG, estimate_box_distance  # noqa: E402
from paths import default_device  # noqa: E402

GREEN, RED = (60, 200, 60), (40, 40, 230)


def read_gt(label: Path | None, w: int, h: int) -> list[tuple[float, float, float, float]]:
    if label is None or not label.is_file():
        return []
    out = []
    for ln in label.read_text().splitlines():
        p = ln.split()
        if len(p) >= 5:
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def dist_m(x1, y1, x2, y2, w, h, fov) -> float | None:
    try:
        est = estimate_box_distance(x2 - x1, y2 - y1, w, h, fov_diag_deg=fov)
        return est.d_meters
    except Exception:
        return None


def draw(img: np.ndarray, gt, preds, fov: float, title: str) -> np.ndarray:
    h, w = img.shape[:2]
    t = max(1, round(min(w, h) / 600))
    fs = 0.45 * t
    for x1, y1, x2, y2 in gt:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, t)
    for x1, y1, x2, y2, c in preds:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), RED, t)
        d = dist_m(x1, y1, x2, y2, w, h, fov)
        lab = f"{c:.2f}" + (f" {d:.0f}m" if d is not None else "")
        cv2.putText(img, lab, (int(x1), max(0, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, RED, t)
    legend = f"{title}   pred={len(preds)} (red)" + (f"   GT={len(gt)} (green)" if gt else "")
    cv2.rectangle(img, (0, 0), (w, int(28 * t)), (0, 0, 0), -1)
    cv2.putText(img, legend, (8, int(20 * t)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (255, 255, 255), t)
    return img


def predict(model, img, imgsz, conf, device):
    r = model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    b = r.boxes
    if b is None or len(b) == 0:
        return []
    xyxy, cf = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
    return [(*map(float, xyxy[i]), float(cf[i])) for i in range(len(cf))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", type=Path, help="dir of eval frames (.jpg)")
    ap.add_argument("--labels", type=Path, help="dir of YOLO GT .txt for those frames (optional)")
    ap.add_argument("--out", type=Path, help="dir for sample PNGs")
    ap.add_argument("--n-frames", type=int, default=4, help="sample frames, evenly spaced over the clip")
    ap.add_argument("--video", type=Path, help="output .mp4")
    ap.add_argument("--video-source", type=Path, help="original eval video; else the --frames are used")
    ap.add_argument("--video-fps", type=float, default=2.0, help="fps when the video is built from --frames")
    ap.add_argument("--max-width", type=int, default=1280, help="downscale video frames to this width")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--fov-diag-deg", type=float, default=DEFAULT_FOV_DIAG_DEG)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if not (a.out or a.video):
        ap.error("give --out (sample frames) and/or --video")
    if (a.out or not a.video_source) and not a.frames:
        ap.error("--frames is required for --out, and for --video without --video-source")

    from ultralytics import YOLO

    model = YOLO(a.weights)
    device = a.device or default_device()
    name = Path(a.weights).parent.parent.name or Path(a.weights).stem
    frames = sorted(a.frames.glob("*.jpg")) if a.frames else []

    def render(path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        gt = read_gt(a.labels / f"{path.stem}.txt" if a.labels else None, w, h)
        return draw(img, gt, predict(model, img, a.imgsz, a.conf, device), a.fov_diag_deg,
                    f"{name}  {path.stem}  conf>={a.conf}")

    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        idx = np.linspace(0, len(frames) - 1, min(a.n_frames, len(frames))).round().astype(int)
        for i in sorted(set(idx.tolist())):
            dst = a.out / f"{frames[i].stem}_pred_vs_gt.jpg"
            cv2.imwrite(str(dst), render(frames[i]), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print("wrote", dst)

    if a.video:
        a.video.parent.mkdir(parents=True, exist_ok=True)
        writer = None

        def put(img):
            nonlocal writer
            h, w = img.shape[:2]
            if w > a.max_width:
                img = cv2.resize(img, (a.max_width, round(h * a.max_width / w)))
            if writer is None:
                writer = cv2.VideoWriter(str(a.video), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)

        if a.video_source:
            cap = cv2.VideoCapture(str(a.video_source))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            k = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                h, w = img.shape[:2]
                put(draw(img, [], predict(model, img, a.imgsz, a.conf, device), a.fov_diag_deg,
                         f"{name}  t={k / fps:5.1f}s  conf>={a.conf}"))
                k += 1
            cap.release()
        else:
            fps = a.video_fps
            for f in frames:
                put(render(f))
        if writer is not None:
            writer.release()
            print("wrote", a.video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
