#!/usr/bin/env python3
"""Try the shipped detector on an image from your computer.

    python test.py              # a file dialog opens: pick an image, the result opens in your image viewer
    %run test.py                # in Google Colab / Jupyter: a "Choose files" button, the result is shown below
    python test.py photo.jpg    # or pass the image path directly

The result is saved to predictions/<name>_pred.jpg: red boxes with confidence and estimated distance
(from box size, assuming a 70 deg diagonal FOV and a 1.8 x 4.5 m car). The detector was trained on aerial
highway footage, so it works best on similar drone views. Options: --conf 0.4 (stricter), --device cpu.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for p in (REPO / "code", REPO / "code" / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from render_predictions import dist_m, draw, predict  # noqa: E402
from paths import default_device  # noqa: E402

IMAGE_TYPES = "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"


def in_colab_kernel() -> bool:
    """True when run with %run inside a Colab notebook (file upload + inline display possible)."""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        return ip is not None and "google.colab" in sys.modules
    except Exception:
        return False


def pick_images(colab: bool) -> list[Path]:
    if colab:
        from google.colab import files

        uploaded = files.upload()  # shows a "Choose files" button under the cell
        return [Path(name).resolve() for name in uploaded]
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.update()
        name = filedialog.askopenfilename(title="Pick an image", filetypes=[("Images", IMAGE_TYPES)])
        root.destroy()
    except Exception as e:  # no screen (server) or Python built without tkinter
        raise SystemExit(f"No file dialog available here ({type(e).__name__}). "
                         "Pass the image instead: python test.py photo.jpg")
    return [Path(name)] if name else []


def show(path: Path, colab: bool) -> None:
    if colab:
        from IPython.display import Image, display

        display(Image(str(path), width=900))
    else:
        from PIL import Image

        Image.open(path).show()  # default image viewer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path, nargs="?", default=None, help="image path (omit to pick one)")
    ap.add_argument("--weights", type=Path, default=REPO / "weights" / "shrink_best.pt")
    ap.add_argument("--out", type=Path, default=REPO / "predictions")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--fov-diag-deg", type=float, default=70.0)
    ap.add_argument("--device", default=None, help="0 | mps | cpu (default: auto)")
    a = ap.parse_args(argv)

    colab = in_colab_kernel()
    picked = a.image is None
    images = [a.image] if a.image else pick_images(colab)
    if not images:
        print("no image selected")
        return 0

    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    device = a.device or default_device()
    a.out.mkdir(parents=True, exist_ok=True)
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"not an image: {path}")
            continue
        h, w = img.shape[:2]
        preds = predict(model, img, a.imgsz, a.conf, device)
        dst = a.out / f"{path.stem}_pred.jpg"
        cv2.imwrite(str(dst), draw(img, [], preds, a.fov_diag_deg, f"{path.name}  conf>={a.conf}"))
        print(f"{path.name}: {len(preds)} vehicles detected -> {dst}")
        for x1, y1, x2, y2, c in preds:
            d = dist_m(x1, y1, x2, y2, w, h, a.fov_diag_deg)
            print(f"   conf {c:.2f}  box ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})" + (f"  ~{d:.0f} m" if d else ""))
        if picked or colab:
            show(dst, colab)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        raise SystemExit(code)
