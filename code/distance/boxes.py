"""YOLO-format box helpers (normalized cx cy w h → pixel xyxy / wh)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class YoloBox:
    """One YOLO detection / GT box in both normalized and pixel coords."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float
    # pixel AABB
    x1: float
    y1: float
    x2: float
    y2: float
    w_px: float
    h_px: float


def yolo_line_to_box(parts: list[str], image_w: int, image_h: int) -> YoloBox:
    cls = int(float(parts[0]))
    cx, cy, w, h = map(float, parts[1:5])
    w_px = w * image_w
    h_px = h * image_h
    x1 = (cx - w / 2.0) * image_w
    y1 = (cy - h / 2.0) * image_h
    x2 = (cx + w / 2.0) * image_w
    y2 = (cy + h / 2.0) * image_h
    return YoloBox(
        cls=cls,
        cx=cx,
        cy=cy,
        w=w,
        h=h,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        w_px=w_px,
        h_px=h_px,
    )


def load_yolo_boxes(label_path: Path, image_w: int, image_h: int) -> list[YoloBox]:
    """Load YOLO .txt (class cx cy w h, normalized to native W×H)."""
    text = label_path.read_text().strip()
    if not text:
        return []
    boxes: list[YoloBox] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        boxes.append(yolo_line_to_box(parts, image_w, image_h))
    return boxes
