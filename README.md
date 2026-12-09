# TFL aerial vehicle detection

## 1. Data

I used 5 Pexels clips: 4 for training/validation, and the 5th kept as a held-out eval (no replacement).

| Clip | Pexels ID | Scene | Resolution | Length |
| --- | --- | --- | --- | ---: |
| train_A | 8968356 | highway interchange | 1920×1080 | ~19 s |
| train_B | 5382494 | rural highway | 3840×2160 | ~31 s |
| train_C | 8457857 | highway, top-down | 3840×2160 | ~17 s |
| train_D | 3405804 | urban intersection | 3840×2160 | ~24 s |
| eval | 32179597 | city highway (vertical) | 2160×3840 | ~30 s |

Given the time constraint for manual labeling, frames were sampled at 2 fps. This gave a small set: 185 labeled train frames. For validation I set aside 15% of each train clip's frames (27 frames), leaving 158 for training. These frames came from the same clips as the training frames, so the validation score is optimistic.
The lack of data was partially compensated with augmentation:
- rotation (degrees=10)
- HSV jitter (0.015/0.7/0.4)
- horizontal flip (0.5)
- shear=2.0

Some vehicles are tiny relative to the frame, so all data was kept at imgsz=1280 to preserve low-level features.

Data (train and eval): [images](https://drive.google.com/drive/folders/1so_Z1ANv4t1m6pgrdwUA6Z85uRJJKZEG?usp=sharing) · [labels](https://drive.google.com/drive/folders/19x_EpHqklYsnjTLcayEWFcMDjY2YDz08?usp=sharing)

## 2. Labels

I used YOLO26x pretrained on COCO (yolo26x.pt) for initial labeling, mapping car/truck/bus → vehicle. RT-DETR-x was also tested as a labeling model, but gave way too many false positives.
I tried various confidence thresholds (0.3 / 0.15 / 0.07) to maximize true positives and minimize false positives, to cut down manual editing. I settled on confidence = 0.15 as a tradeoff.
For manual annotation I used CVAT. For fast review I used linear interpolation where possible.
I checked every frame of every video, going frame by frame or track by track depending on the situation. The most complicated cases were partially hidden cars.
As a result, out of 4,510 initial boxes, 1,394 were deleted and 998 added or edited (net −396 → 4,114 boxes).

Annotation rules:
- no minimum size; keep small/far vehicles when they are clearly car-like
- overlapping boxes left as-is

## 3. Training

I trained on Google Colab with an NVIDIA A100. The first four runs got 100 epochs at imgsz=1280, batch 16, and took ~8–10 min each. The best checkpoint on the train run was used as the final model.

Over the course of training, I tried the following models:
- **Baseline** — YOLO26n trained from COCO weights: 2,533,886 params.
- **nop5** — YOLO26n with the whole P5 stage removed (backbone /32 block, P5 neck and P5 detect head); detects on P3/P4 only, widths unchanged. Backbone up to P4 starts from COCO weights, the rest from scratch: 590,452 params.
- **p5thin** — YOLO26n keeping all three detect heads, with P4 narrowed from 128 to 80 channels (−37.5%) and P5 from 256 to 16 (−94%). Stem and P3 start from COCO weights, the narrowed stages from scratch: 488,598 params.
- **p5thin distill** — the p5thin model (same COCO start), trained with the baseline as a teacher: Ultralytics feature distillation, where the student also learns to mimic the teacher's neck feature maps (dis=6.0): 488,598 params.
- **shrink** (final model) — the trained baseline, made smaller instead of rebuilt. First the P5 path was cut out by weight surgery: its layers were deleted and every other layer was copied over unchanged, so the P3/P4 outputs stayed identical to the baseline. After training, the 14% least important channels were pruned to get under 500k, and the model was trained again: 475,632 params deployed (525,087 during training).

The general idea behind these models was to cut capacity where it matters least for tiny vehicles: the deep, low-resolution stages closer to the head (P5, and partly P4), which capture large objects. At the same time, given the small amount of training data, I tried to limit overfitting and keep as much pretrained knowledge as possible.

## 4. Eval setup

All models are scored on the held-out eval clip only (62 frames, 169 GT boxes). It was never used for training, thresholds or checkpoint selection.
Inference: imgsz=1280, conf=0.25 (Ultralytics default), IoU=0.5.
Reported metrics:
- overall, for each run: mAP@0.5, mAP@0.5:0.95, precision and recall
- per distance band (0–200 m and 200–400 m): detection rate, precision, false alarms per minute, time to first detection and mAP@0.5

Distance is estimated from the diagonal box size of an average car (1.8×4.5 m) and the diagonal field of view (70°). I use the box diagonal instead of length to account for cars moving along the diagonals of the frame, where neither the height nor the width of the box reflects the car's length. The diagonal FOV was used instead of horizontal to at least partially account for the varying aspect ratios of the videos.

For the distance analysis: the eval clip had no vehicles beyond 200 m (all were under 100 m), so the 200–400 m band could not be measured on it. To save time, I swapped the eval video and the final model (shrink) was retrained: train_C was used as the eval set and the eval clip was moved into training. train_C was chosen because it has both close and far vehicles.

## 5. Results

Held-out eval clip:

| Metric | Baseline | nop5 | p5thin | p5thin distill | shrink |
| --- | ---: | ---: | ---: | ---: | ---: |
| Params, training (M) | 2.534 | 0.590 | 0.489 | 0.489 | 0.525 |
| Params, deployed (M) | 2.390 | — | — | — | **0.476** |
| mAP@0.5 | **0.625** | 0.001 | 0.003 | 0.002 | 0.310 |
| mAP@0.5:0.95 | **0.273** | 0.000 | 0.001 | 0.001 | 0.144 |
| Precision | **0.709** | 0.015 | 0.014 | 0.025 | 0.444 |
| Recall | **0.728** | 0.030 | 0.012 | 0.065 | 0.538 |

Train holdout (training log, best checkpoint):

| Metric | Baseline | nop5 | p5thin | p5thin distill | shrink |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP@0.5 | **0.853** | 0.597 | 0.610 | 0.582 | 0.826 |
| mAP@0.5:0.95 | **0.538** | 0.277 | 0.278 | 0.258 | 0.496 |
| Precision | **0.895** | 0.704 | 0.748 | 0.641 | 0.880 |
| Recall | **0.810** | 0.580 | 0.571 | 0.594 | 0.784 |

nop5, p5thin and p5thin distill performed badly on the eval clip, but had reasonable metrics on the train holdout. This means they overfit to the training clips without learning features that generalize. This is likely because they lost much of their pretraining and could not generalize from so little data. Pretrained weights can only be copied into a layer that keeps its original shape and position, so every narrowed or moved layer started from random weights. Only 49% of nop5's weights (the backbone up to P4) and 34% of p5thin's came from COCO.
In contrast, shrink kept the trained baseline's weights and, with a similar training setup, reached mAP@0.5 of 0.310 on the eval clip.

Final model (shrink) evaluated on train_C for distance measurement (34 frames, 830 GT boxes; median distance 144 m), conf=0.35 picked on the train holdout:

| Metric | 0–200 m | 200–400 m |
| --- | ---: | ---: |
| GT boxes | 503 | 319 |
| Detection rate | 0.304 | 0.179 |
| Precision | 0.845 | 0.983 |
| False alarms / min | 98.8 | 3.5 |
| Time to first detection (s) | 0.0 | 2.0 |
| mAP@0.5 | 0.581 | 0.800 |

At 200–400 m the detection rate drops significantly, while precision stays high and false alarms drop. This means a lower confidence threshold for far vehicles, chosen on training data, would capture more of them without losing much precision. mAP@0.5 does not depend on the threshold, since it is computed from all predictions. It is higher at 200–400 m because, before any cutoff, the model's boxes cover more far vehicles (86% vs 62%) and its false far boxes score lower than the correct ones. The low far detection rate therefore comes from the threshold being too strict.

## 6. What next

With more time, I would have gathered more data, since it was clearly the bottleneck. I would also add:
- camera-specific assumptions (the real FOV of the target camera) for distance estimation
- a second labeling pass with iterative labeling: retrain the labeling model on the corrected labels as I go, instead of relying only on pretrained weights
- heavier initial labeling models, e.g. Grounding DINO, OWLv2, YOLO-World, Co-DETR
- a confidence threshold that depends on distance, since far detections stay precise even at low confidence
- more training experimentation (learning rates, loss function, optimizer)
- different pretrained weights, e.g. Objects365 instead of COCO (more vehicle variety)

---

**AI use:** most of the code was written by AI; every decision was taken by me.

Artem Tartakovskyi
