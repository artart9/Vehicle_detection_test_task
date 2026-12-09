#!/usr/bin/env python3
"""Test run of the shipped detector on the held-out eval clip. Everything it needs is in this repo.

    pip install -r requirements.txt
    python test.py

Uses weights/shrink_best.pt and eval_data/ (images/*.jpg + labels/*.txt, YOLO format) and writes to results/:
  1. parameter count (deployed = Conv+BN fused, training-only head dropped)
  2. results/eval_metrics.json: mAP@0.5, mAP@0.5:0.95, precision, recall, and per distance band (0-200 m,
     200-400 m) detection rate, precision, false alarms/min, time to first detection, mAP@0.5
     (imgsz 1280, conf 0.25, IoU 0.5, 2 fps; distance from box size, 70 deg diagonal FOV, 1.8 x 4.5 m car)
  3. results/eval_frames/*.jpg: eval frames with predictions (red) and ground truth (green)
  4. results/eval_clip.mp4: the detector running on the eval clip
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
TRAIN = REPO / "code" / "train"


def run(cmd: list) -> None:
    cmd = [str(c) for c in cmd]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=REPO / "weights" / "shrink_best.pt")
    ap.add_argument("--data", type=Path, default=REPO / "eval_data", help="folder with images/ and labels/")
    ap.add_argument("--out", type=Path, default=REPO / "results")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default=None, help="0 | mps | cpu (default: auto)")
    a = ap.parse_args()

    images, labels = a.data / "images", a.data / "labels"
    n_img = len(list(images.glob("*.jpg"))) if images.is_dir() else 0
    n_lab = len(list(labels.glob("*.txt"))) if labels.is_dir() else 0
    if not a.weights.is_file() or n_img == 0 or n_lab == 0:
        raise SystemExit(f"need {a.weights} and {images}/*.jpg + {labels}/*.txt (found {n_img} images, {n_lab} labels)")
    print(f"eval clip: {n_img} frames, {n_lab} label files")

    a.out.mkdir(parents=True, exist_ok=True)
    data_yaml = a.out / "eval_data.yaml"
    data_yaml.write_text(f"path: {a.data.resolve()}\ntrain: images\nval: images\nnames:\n  0: vehicle\n")
    dev = ["--device", a.device] if a.device else []

    run([sys.executable, TRAIN / "shrink_baseline.py", "count", "--weights", a.weights])
    metrics = a.out / "eval_metrics.json"
    run([sys.executable, TRAIN / "eval_yolo26n.py", "--weights", a.weights, "--allow-eval-clip",
         "--eval-data", data_yaml, "--fps", "2.0", "--imgsz", a.imgsz, "--out", metrics, *dev])
    run([sys.executable, TRAIN / "render_predictions.py", "--weights", a.weights, "--frames", images,
         "--labels", labels, "--out", a.out / "eval_frames", "--n-frames", "4",
         "--video", a.out / "eval_clip.mp4", "--video-fps", "2", "--imgsz", a.imgsz, *dev])

    d = json.loads(metrics.read_text())
    f = lambda x, n=3: "-" if x is None else f"{x:.{n}f}"
    o = d["overall"]
    print("\n==== held-out eval clip ====")
    print(f"mAP@0.5 {f(o['map50'])}   mAP@0.5:0.95 {f(o['map50_95'])}   "
          f"precision {f(o['precision'])}   recall {f(o['recall'])}")
    print(f"{'band':10s} {'GT':>4s} {'det.rate':>9s} {'precision':>9s} {'FA/min':>8s} {'TTFD s':>7s} {'mAP@0.5':>8s}")
    for b in ("0-200", "200-400"):
        r = d["bands_coarse"].get(b, {})
        print(f"{b + ' m':10s} {r.get('n_gt', 0):4d} {f(r.get('detection_rate')):>9s} {f(r.get('precision')):>9s} "
              f"{f(r.get('false_alarms_per_min'), 1):>8s} {f(r.get('time_to_first_detection_s'), 1):>7s} "
              f"{f(r.get('map50')):>8s}")
    print(f"\nfull metrics: {metrics}\nframes: {a.out / 'eval_frames'}\nvideo: {a.out / 'eval_clip.mp4'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
