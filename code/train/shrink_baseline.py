#!/usr/bin/env python3
"""Shrink the trained YOLO26n baseline under 500k params WITHOUT losing its weights.

  count     deployed-parameter count of any .pt (fused, one-to-many head dropped)
  surgery   baseline best.pt -> P5-free model, all surviving weights inherited
  prune     structured channel pruning of a model until deployed params <= budget

Why: the earlier nop5/p5thin runs trained from (almost) scratch on ~240 frames.
Here every layer starts from the trained baseline instead.

Deployed count = what actually runs on the aircraft: Conv+BN folded and the
training-only one-to-many Detect branch removed (Detect.fuse). Say so in the README.

Typical Colab use:
  python code/train/shrink_baseline.py count   --weights base.pt
  python code/train/shrink_baseline.py surgery --weights base.pt --out surgery.pt
  # fine-tune surgery.pt with train_shrunk.py, then:
  python code/train/shrink_baseline.py prune   --weights runs/.../best.pt --out pruned.pt --budget 480000
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
KEEP_YAML = REPO / "configs" / "models" / "yolo26n-nop5-keep.yaml"

# dst layer -> stock yolo26 layer it inherits from (stock Detect is L23)
LAYER_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 13, 10: 16, 11: 17, 13: 19, 14: 23}
KEEP_SCALES = {"0", "1"}  # Detect scales P3,P4 (P5 = "2" dropped)


def deployed_params(model: nn.Module) -> int:
    m = copy.deepcopy(model).float().eval()
    m.fuse(verbose=False)
    return sum(p.numel() for p in m.parameters())


def train_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_det_model(path: str) -> nn.Module:
    from ultralytics import YOLO

    return YOLO(path).model.float()


def save_model(model: nn.Module, out: Path, note: str) -> None:
    """Save as an Ultralytics-loadable checkpoint (whole model object pickled)."""
    model = copy.deepcopy(model).float().cpu()
    for p in model.parameters():
        p.requires_grad_(True)
    torch.save({"model": model, "train_args": {}, "note": note}, out)
    print(f"saved {out}  train={train_params(model):,}  deployed={deployed_params(model):,}")


# ----------------------------------------------------------------------------- surgery
def surgery(src: nn.Module) -> nn.Module:
    from ultralytics.nn.tasks import DetectionModel

    if len(src.model) != 24:
        raise SystemExit(
            f"surgery expects the stock 24-layer yolo26n baseline (got {len(src.model)} layers). "
            "Pass the trained BASELINE best.pt, not an already-shrunk model."
        )
    nc = src.model[-1].nc
    dst = DetectionModel(str(KEEP_YAML), nc=nc, verbose=False)
    dst.names = src.names
    # The Detect head's hidden widths depend on how the checkpoint was made (a COCO-initialised,
    # class-remapped baseline has a wider cls branch than a model built fresh with nc=1), so copy the
    # P3/P4 Detect branches as modules from the source instead of rebuilding them from the yaml.
    det_s, det_d = src.model[-1], dst.model[-1]
    for name in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
        branch = getattr(det_s, name, None)
        if branch is not None:
            setattr(det_d, name, nn.ModuleList([copy.deepcopy(branch[int(i)]) for i in sorted(KEEP_SCALES)]))
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    new_sd, used = {}, set()
    for k, v in dst_sd.items():
        parts = k.split(".")  # model.<i>.<...>
        di = int(parts[1])
        if di not in LAYER_MAP:
            raise KeyError(f"unexpected params in dst layer {di}: {k}")
        if di == 14:  # Detect: already copied from the source above (scale idx 0,1 keep their indices)
            new_sd[k] = v
            used.add(".".join([parts[0], "23"] + parts[2:]))
            continue
        sk = ".".join([parts[0], str(LAYER_MAP[di])] + parts[2:])
        if sk not in src_sd:
            raise KeyError(f"{k} -> {sk} missing in source")
        w = src_sd[sk]
        if w.shape != v.shape:
            # only legal mismatch: P4-neck cv1 input; drop the P5 channels (they come first in the cat)
            if di == 7 and parts[2] == "cv1" and w.ndim == 4 and w.shape[0] == v.shape[0] \
                    and w.shape[2:] == v.shape[2:]:
                w = w[:, w.shape[1] - v.shape[1]:]
            else:
                raise ValueError(f"shape mismatch {k}{tuple(v.shape)} <- {sk}{tuple(w.shape)}")
        new_sd[k] = w.clone()
        used.add(sk)
    dst.load_state_dict(new_sd, strict=True)
    dropped = [k for k in src_sd if k not in used]
    print(f"inherited {len(used)} tensors; dropped {len(dropped)} (P5 path / P5 Detect branch)")
    return dst


@torch.no_grad()
def check_surgery(src: nn.Module, dst: nn.Module, imgsz: int = 320) -> None:
    """With the P5 contribution zeroed in the source, P3/P4 features must match exactly."""
    src = copy.deepcopy(src).eval()
    dst = copy.deepcopy(dst).eval()
    x = torch.randn(1, 3, imgsz, imgsz)
    feats = {}
    # zero the upsampled-P5 input of stock L13 (output of stock L11), capture P3/P4 head outputs
    src.model[11].register_forward_hook(lambda m, i, o: torch.zeros_like(o))
    src.model[16].register_forward_hook(lambda m, i, o: feats.__setitem__("s_p3", o))
    src.model[19].register_forward_hook(lambda m, i, o: feats.__setitem__("s_p4", o))
    dst.model[10].register_forward_hook(lambda m, i, o: feats.__setitem__("d_p3", o))
    dst.model[13].register_forward_hook(lambda m, i, o: feats.__setitem__("d_p4", o))
    src(x), dst(x)
    for s, d in (("s_p3", "d_p3"), ("s_p4", "d_p4")):
        err = (feats[s] - feats[d]).abs().max().item()
        print(f"  surgery check {s} vs {d}: max abs err {err:.2e}")
        assert err < 1e-4, "surgery changed the P3/P4 features"


# ----------------------------------------------------------------------------- pruning
def _RootL2(tp):
    """L2 norm of each prunable channel of the group's root conv (robust to concat/chunk groups;
    torch-pruning's own group importances index out of range on this graph)."""

    class RootL2(tp.importance.Importance):
        @torch.no_grad()
        def __call__(self, group):
            dep, idxs = group[0]
            layer = dep.layer
            idxs = torch.as_tensor(idxs, dtype=torch.long)
            w = layer.weight.data
            if "out_channels" in getattr(dep.pruning_fn, "__name__", str(dep.pruning_fn)):
                w = w[idxs]
            else:  # root is an input-channel node
                w = w.transpose(0, 1)[idxs]
            return w.flatten(1).norm(p=2, dim=1)

    return RootL2()


def prune_ratio(model: nn.Module, ratio: float, imgsz: int = 640) -> nn.Module:
    import torch_pruning as tp

    m = copy.deepcopy(model).float().train()
    for p in m.parameters():
        p.requires_grad_(True)
    det = m.model[-1]
    ignored = []
    for name in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
        branch = getattr(det, name, None)
        if branch is None:
            continue
        for seq in branch:
            ignored.append(seq[-1])  # final 1x1 conv: output = box/cls channels, must not shrink

    # C2f/C3k2 split cv1's output in two halves and feed one into a Bottleneck chain; torch-pruning
    # does not keep that split consistent, so those hidden channels stay (everything else shrinks).
    from ultralytics.nn.modules import C2f

    for mod in m.modules():
        if isinstance(mod, C2f):
            ignored.append(mod.cv1.conv)

    class Wrap(nn.Module):  # tracing needs tensor outputs, Detect(train) returns a dict
        def __init__(self, mm):
            super().__init__()
            self.m = mm

        def forward(self, x):
            out = self.m(x)
            outs = []
            for v in (out.values() if isinstance(out, dict) else [out]):
                outs += list(v) if isinstance(v, (list, tuple)) else [v]
            return tuple(outs) if not isinstance(out, dict) else tuple(outs)

    wrapped = Wrap(m)
    ex = torch.randn(1, 3, imgsz, imgsz)
    imp = _RootL2(tp)
    pruner = tp.pruner.BasePruner(
        wrapped, ex, importance=imp, pruning_ratio=ratio, ignored_layers=ignored, round_to=None,
        iterative_steps=1,
    )
    pruner.step()
    m.eval()
    return m


def prune_to_budget(model: nn.Module, budget: int, imgsz: int = 640) -> nn.Module:
    lo, hi = 0.0, 0.6
    best = None
    for _ in range(12):
        mid = (lo + hi) / 2
        cand = prune_ratio(model, mid, imgsz)
        n = deployed_params(cand)
        print(f"  ratio={mid:.3f} -> deployed {n:,}")
        if n <= budget:
            best, hi = (mid, cand, n), mid
        else:
            lo = mid
    if best is None:
        raise RuntimeError("budget not reachable with ratio <= 0.6")
    print(f"chosen channel pruning ratio {best[0]:.3f}: deployed {best[2]:,} <= {budget:,}")
    return best[1]


@torch.no_grad()
def check_forward(model: nn.Module, imgsz: int = 640) -> None:
    m = copy.deepcopy(model).eval()
    y = m(torch.randn(1, 3, imgsz, imgsz))
    print("  forward ok:", type(y).__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("count", "surgery", "prune"):
        p = sub.add_parser(name)
        p.add_argument("--weights", required=True, type=str)
        if name != "count":
            p.add_argument("--out", required=True, type=Path)
        if name == "prune":
            p.add_argument("--budget", type=int, default=480_000, help="deployed-param target (<500k)")
            p.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    model = load_det_model(a.weights)
    if a.cmd == "count":
        print(f"train params   : {train_params(model):,}")
        print(f"deployed params: {deployed_params(model):,}  (fused, one-to-many head dropped)")
    elif a.cmd == "surgery":
        print(f"source: train={train_params(model):,} deployed={deployed_params(model):,}")
        dst = surgery(model)
        check_surgery(model, dst)
        save_model(dst, a.out, "P5-free surgery from baseline")
    else:
        print(f"input: train={train_params(model):,} deployed={deployed_params(model):,}")
        out = prune_to_budget(model, a.budget, a.imgsz)
        check_forward(out, a.imgsz)
        save_model(out, a.out, f"channel-pruned to deployed<={a.budget}")


if __name__ == "__main__":
    main()
