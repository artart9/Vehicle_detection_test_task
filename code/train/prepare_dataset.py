#!/usr/bin/env python3
"""Build Ultralytics YOLO dataset layout for TFL YOLO26n baseline.

Train clips only (train_A–D). Val = stratified holdout from train.
Held-out Pexels eval clip is never included (brief eval isolation).

Interim labels default: labels/yolo26x_conf015/ with frames_native/
CVAT drop-in: labels/cvat_corrected/ — stems are fullfps indices
(2 fps subsample kept original fullfps names). prepare auto-selects
frames_fullfps or frames_2fps (first that exists) and pairs only labeled
stems when --labels is cvat_corrected.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

_TRAIN_DIR = Path(__file__).resolve().parent
if str(_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAIN_DIR))

from paths import project_root

ROOT = project_root()
TRAIN_CLIPS = ["train_A", "train_B", "train_C", "train_D"]
EVAL_CLIP = "eval"  # never used here
DEFAULT_FRAMES_NATIVE = ROOT / "frames_native"
DEFAULT_FRAMES_FULLFPS = ROOT / "frames_fullfps"
DEFAULT_FRAMES_2FPS_CVAT = ROOT / "frames_2fps_cvat"  # labeled-only, fullfps stems
DEFAULT_FRAMES_2FPS = ROOT / "frames_2fps"  # may be renumbered 0001…N — last resort
# Prefer fullfps, then stem-matched 2fps_cvat, then frames_2fps if stems match.
CVAT_FRAMES_CANDIDATES = (
    DEFAULT_FRAMES_FULLFPS,
    DEFAULT_FRAMES_2FPS_CVAT,
    DEFAULT_FRAMES_2FPS,
)
DEFAULT_LABELS_INTERIM = ROOT / "labels" / "yolo26x_conf015"
CVAT_LABELS_NAME = "cvat_corrected"
# Folder names that are valid for stem-paired CVAT labels (fullfps indices).
CVAT_FRAMES_DIR_NAMES = frozenset({"frames_fullfps", "frames_2fps_cvat", "frames_2fps"})


Pair = tuple[Path, Path | None]


def same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


def is_cvat_corrected(labels_root: Path) -> bool:
    try:
        parts = labels_root.resolve().parts
    except OSError:
        parts = labels_root.parts
    return CVAT_LABELS_NAME in parts or labels_root.name == CVAT_LABELS_NAME


def resolve_cvat_frames(frames: Path) -> Path:
    """If frames still points at default native, pick fullfps / 2fps_cvat / 2fps."""
    if not same_path(frames, DEFAULT_FRAMES_NATIVE):
        return frames
    for cand in CVAT_FRAMES_CANDIDATES:
        if cand.is_dir():
            return cand
    # None present — keep fullfps path so collect_pairs errors clearly.
    return DEFAULT_FRAMES_FULLFPS


def is_cvat_compatible_frames(frames: Path) -> bool:
    if frames.name in CVAT_FRAMES_DIR_NAMES:
        return True
    return any(same_path(frames, cand) for cand in CVAT_FRAMES_CANDIDATES)


def collect_pairs(
    frames_root: Path,
    labels_root: Path,
    *,
    require_labels: bool = False,
    clips: list[str] | None = None,
) -> dict[str, list[Pair]]:
    by_clip: dict[str, list[Pair]] = {}
    for clip in (clips or TRAIN_CLIPS):
        img_dir = frames_root / clip
        lab_dir = labels_root / clip
        if not img_dir.is_dir():
            raise SystemExit(f"Missing frames dir: {img_dir}")
        if not lab_dir.is_dir():
            raise SystemExit(f"Missing labels dir: {lab_dir}")
        pairs: list[Pair] = []
        if require_labels:
            # CVAT: only stems present as .txt; pair by exact stem under --frames
            for lab in sorted(lab_dir.glob("*.txt")):
                img = img_dir / f"{lab.stem}.jpg"
                if not img.is_file():
                    hint = (
                        "pair by stem under --frames; cvat_corrected keeps fullfps "
                        "indices (e.g. train_A_0046). Renumbered frames_2fps "
                        "0001…N will not match — use frames_fullfps or a 2fps tree "
                        "that kept original fullfps names."
                    )
                    raise SystemExit(f"Missing frame for CVAT label: {img} ({hint})")
                pairs.append((img, lab))
        else:
            for img in sorted(img_dir.glob("*.jpg")):
                lab = lab_dir / f"{img.stem}.txt"
                # Missing source label → None; write empty only into dataset out/
                pairs.append((img, lab if lab.is_file() else None))
        if not pairs:
            raise SystemExit(f"No image/label pairs for clip {clip} under {frames_root}")
        by_clip[clip] = pairs
    return by_clip


def stratified_split(
    by_clip: dict[str, list[Pair]],
    val_frac: float,
    seed: int,
) -> tuple[list[Pair], list[Pair]]:
    rng = random.Random(seed)
    train: list[Pair] = []
    val: list[Pair] = []
    for clip, pairs in by_clip.items():
        items = list(pairs)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac))) if len(items) > 1 else 0
        # keep at least one train example per clip when possible
        if len(items) - n_val < 1 and len(items) > 1:
            n_val = len(items) - 1
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    return train, val


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def write_split(
    pairs: list[Pair],
    images_dir: Path,
    labels_dir: Path,
    mode: str,
) -> list[str]:
    names: list[str] = []
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img, lab in pairs:
        # flat unique names already clip-prefixed (train_A_0001.jpg)
        link_or_copy(img, images_dir / img.name, mode)
        dst_lab = labels_dir / f"{img.stem}.txt"
        if lab is None:
            dst_lab.write_text("")
        else:
            link_or_copy(lab, dst_lab, mode)
        names.append(img.name)
    return names


def build_eval_set(frames_root: Path, labels_root: Path, clip: str, out: Path) -> Path:
    """datasets/yolo26n_eval_clip from <frames>/<clip> + <labels>/<clip> (labeled frames only)."""
    if out.exists():
        shutil.rmtree(out)
    imgs, labs = out / "images" / "val", out / "labels" / "val"
    imgs.mkdir(parents=True)
    labs.mkdir(parents=True)
    n = 0
    for lab in sorted((labels_root / clip).glob("*.txt")):
        img = frames_root / clip / f"{lab.stem}.jpg"
        if not img.is_file():
            raise SystemExit(f"eval label without frame: {img}")
        shutil.copy2(img, imgs / img.name)
        shutil.copy2(lab, labs / lab.name)
        n += 1
    if n == 0:
        raise SystemExit(f"no labels in {labels_root / clip}")
    yml = out / "data.yaml"
    yml.write_text(f"path: {out.resolve()}\ntrain: images/val\nval: images/val\nnames:\n  0: vehicle\n")
    print(f"held-out clip {clip!r}: {n} frames -> {yml}")
    return yml


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--frames",
        type=Path,
        default=DEFAULT_FRAMES_NATIVE,
        help=(
            "Frames root. Default frames_native for interim labels; "
            "for cvat_corrected auto-picks frames_fullfps, frames_2fps_cvat, "
            "or frames_2fps (first that exists) unless you pass --frames"
        ),
    )
    ap.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_INTERIM,
        help="YOLO txt root {clip}/{stem}.txt — interim auto-labels or CVAT export",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "datasets" / "yolo26n_baseline",
        help="Output Ultralytics dataset root",
    )
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--mode",
        choices=("symlink", "copy"),
        default="symlink",
        help="How to place images/labels into the dataset tree",
    )
    ap.add_argument("--force", action="store_true", help="Wipe existing --out first")
    ap.add_argument(
        "--require-labels",
        action="store_true",
        help="Only keep frames that have a .txt (forced on for cvat_corrected)",
    )
    ap.add_argument("--train-clips", default=",".join(TRAIN_CLIPS),
                    help="comma-separated clip folders to train on (default train_A..D)")
    ap.add_argument("--eval-clip", default=EVAL_CLIP,
                    help="held-out clip folder; must not be in --train-clips (default eval)")
    ap.add_argument("--eval-set", action="store_true",
                    help="ALSO build datasets/yolo26n_eval_clip from the held-out clip "
                         "(measurement only: never used for training or checkpoint selection)")
    args = ap.parse_args()
    train_clips = [c.strip() for c in args.train_clips.split(",") if c.strip()]
    eval_clip = args.eval_clip

    if eval_clip in train_clips:
        raise SystemExit(f"held-out clip {eval_clip!r} must not be in --train-clips {train_clips}")

    cvat = is_cvat_corrected(args.labels)
    if cvat:
        chosen = resolve_cvat_frames(args.frames)
        if not same_path(chosen, args.frames):
            args.frames = chosen
            print(
                f"CVAT labels detected → using frames={args.frames} "
                "(cvat_corrected stems are fullfps indices; "
                "frames_fullfps or stem-matched frames_2fps OK)"
            )
        require_labels = True
        if same_path(args.frames, DEFAULT_FRAMES_NATIVE) or args.frames.name == "frames_native":
            print(
                f"WARNING: cvat_corrected with frames={args.frames}; "
                "frames_native uses a different numbering — prefer "
                f"{DEFAULT_FRAMES_FULLFPS} / {DEFAULT_FRAMES_2FPS_CVAT} "
                f"(or stem-matched {DEFAULT_FRAMES_2FPS})",
                flush=True,
            )
        elif not is_cvat_compatible_frames(args.frames):
            # Custom path is fine if stems match; note only, do not require fullfps.
            print(
                f"NOTE: cvat_corrected with frames={args.frames}; "
                "pairing by exact stem (.txt ↔ .jpg). "
                "Ensure this tree kept fullfps index names.",
                flush=True,
            )
    else:
        require_labels = bool(args.require_labels)

    if args.out.exists() and args.force:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    by_clip = collect_pairs(args.frames, args.labels, require_labels=require_labels, clips=train_clips)
    train_pairs, val_pairs = stratified_split(by_clip, args.val_frac, args.seed)

    # Colab / non-POSIX: prefer copy when symlink may fail across Drive mounts
    mode = args.mode
    if mode == "symlink":
        try:
            probe = args.out / ".symlink_probe"
            probe.symlink_to(Path(__file__).resolve())
            probe.unlink()
        except OSError:
            mode = "copy"
            print("symlink unavailable → using --mode copy")

    train_names = write_split(
        train_pairs, args.out / "images" / "train", args.out / "labels" / "train", mode
    )
    val_names = write_split(
        val_pairs, args.out / "images" / "val", args.out / "labels" / "val", mode
    )

    data_yaml = args.out / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"# Auto-generated {datetime.now().strftime('%Y-%m-%d %H:%M')} Europe/Kiev",
                f"# frames={args.frames}",
                f"# labels={args.labels}",
                f"# require_labels={require_labels} cvat={cvat}",
                f"# train clips: {','.join(train_clips)}; held-out clip excluded: {eval_clip}",
                f"path: {args.out.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: vehicle",
                "",
            ]
        )
    )

    # also drop a copy under configs/ for quick discovery
    cfg_copy = ROOT / "configs" / "yolo26n_baseline_data.yaml"
    cfg_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data_yaml, cfg_copy)

    per_clip = {c: len(v) for c, v in by_clip.items()}
    n_labeled = sum(
        1 for pairs in by_clip.values() for _, lab in pairs if lab is not None
    )
    frame_note = (
        "CVAT: fullfps-index stems; pair by stem under frames_fullfps, "
        "frames_2fps_cvat, or stem-matched frames_2fps (not renumbered 0001…N); "
        "labeled stems only."
        if cvat
        else "Source stills are the project 5 fps extract (frames_native)."
    )
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "frames": str(args.frames),
        "labels": str(args.labels),
        "out": str(args.out),
        "val_frac": args.val_frac,
        "seed": args.seed,
        "mode": mode,
        "cvat_corrected": cvat,
        "require_labels": require_labels,
        "train_clips": train_clips,
        "eval_clip_excluded": eval_clip,
        "n_train": len(train_names),
        "n_val": len(val_names),
        "n_labeled_pairs": n_labeled,
        "per_clip_total": per_clip,
        "frame_note": frame_note,
        "imgsz_train": 1280,
        "cvat_dropin": (
            "Pass --labels labels/cvat_corrected; prepare auto-uses "
            "frames_fullfps, frames_2fps_cvat, or frames_2fps (first existing) "
            "and pairs only {train_A..D}/{stem}.txt that exist as .jpg there."
        ),
    }
    (args.out / "prepare_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(json.dumps(meta, indent=2))
    print(f"Wrote {data_yaml}")
    print(f"Copied {cfg_copy}")
    if args.eval_set:
        build_eval_set(args.frames, args.labels, eval_clip, ROOT / "datasets" / "yolo26n_eval_clip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
