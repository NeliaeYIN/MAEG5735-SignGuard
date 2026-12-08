# SignGuard — Robust and Real-Time Traffic Sign Recognition for Autonomous Driving

Course project for **MAEG5735 Applied Computational Intelligence** (CUHK, 2026–27 Term 1).

A small CNN (198 k parameters, 0.79 MB) that recognises 43 German traffic-sign classes from
48×48 crops, trained with physics-inspired degradations, and wrapped in a calibrated
decision layer that can reject uncertain frames instead of guessing.

---

## Headline results (GTSRB, 12,630 test images)

| Model | clean acc. | mean acc. over 6 corruptions × 5 severities | stress set (sev. 3) | params | size | latency (1 CPU thread) |
|---|---|---|---|---|---|---|
| MLP baseline (3.68 M) | 90.1 % | 79.3 % | 79.4 % | 3.68 M | 14.7 MB | 0.22 ms |
| SGNet, no augmentation | 98.1 % | 84.8 % | 87.3 % | 198 k | 0.79 MB | 1.15 ms |
| **SignGuard (SGNet + degradation aug.)** | **99.0 %** | **95.0 %** | **96.9 %** | 198 k | **0.79 MB** | **1.14 ms** |
| Wide SGNet + aug. | 99.4 % | 96.3 % | 97.7 % | 561 k | 2.24 MB | 1.96 ms |

- macro-F1 **98.7 %**, top-3 **99.9 %**
- calibration: ECE **9.93 % → 0.38 %** after temperature scaling (T = 0.35)
- safety at a **2 % error budget**: **98.0 %** of frames answered automatically,
  critical-class recall **98.2 %**, stop-sign recall **99.6 %**
- temporal voting over 3 frames: accuracy **96.2 % → 98.1 %**, flicker **4.9 % → 0.6 %**

---

## Repository layout

```
Project_TrafficSign_CNN/
├── src/
│   ├── config.py            paths, 43 class names, safety-critical class list
│   ├── data.py              GTSRB parsing, ROI crop, 48×48 cache, 90/10 split
│   ├── degrade.py           6 corruption families × 5 severities (fog, blur, …)
│   ├── augment.py           geometry + photometry + random degradation (no h-flip)
│   ├── models.py            SGNet / Wide SGNet / MLP baseline
│   ├── train.py             AdamW + OneCycle + label smoothing + class weights
│   ├── evaluate.py          accuracy, robustness sweep, ECE, risk–coverage, latency
│   ├── gradcam.py           Grad-CAM on the last conv stage
│   ├── temporal_eval.py     single-frame vs 3-/5-frame voting under flicker
│   ├── pipeline.py          ROI proposal + classifier + voting + ACCEPT/CHECK
│   ├── make_demo_video.py   renders the demo video with live inference HUD
│   └── figures.py           every figure used in the report (16:9, 200 dpi)
├── models/                  SGNet weights, 0.79 MB / 2.24 MB (the 15 MB MLP baseline is not committed)
├── results/                 metrics (json/csv), probability dumps, training logs
├── figures/                 report figures (fig01 … fig14)
├── demo/                    signguard_demo.mp4 + per-frame log
├── docs/
│   ├── PPT_Slide_Content_EN.md     slide-by-slide text + speaker notes + timing
│   ├── Presentation_Script_EN.docx 3-minute script (EN + 中文对照 + 发音提示)
│   ├── Presentation_Guide_CN.md    评分点拆解、录屏步骤、Q&A 预案
│   └── References.md               verified reference list
└── tools/                   dataset downloader, docx builder
```

## How to reproduce

```bash
pip install -r requirements.txt          # torch, numpy, matplotlib, opencv, imageio

python src/data.py                       # build the 48×48 cache from data/gtsrb/
python src/train.py --model sgnet --aug degrade --epochs 25 --batch 256 --tag sgnet_degrade
python src/evaluate.py --tag sgnet_degrade
python src/temporal_eval.py sgnet_degrade
python src/gradcam.py --tag sgnet_degrade
python src/make_demo_video.py --tag sgnet_degrade
python src/figures.py --part all
```

### Dataset (not stored in this repo)

GTSRB — German Traffic Sign Recognition Benchmark (Stallkamp et al., 2012), 43 classes,
39,209 training / 12,630 test images. The archives total about 1.2 GB, so they are **not**
committed here.

1. Download the three archives from the official page:
   <https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html>
   (`GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip`)
2. Unzip them so that these paths exist:

```
data/gtsrb/GTSRB/Final_Training/Images/00000/*.ppm
data/gtsrb/GTSRB/Final_Test/Images/*.ppm
data/gtsrb/GT-final_test.csv
```

3. Then run `python src/data.py` — it writes the 48x48 cache and the 35,289 / 3,920 / 12,630 split.

Training on an RTX 5060 Ti takes about 6 minutes per model (CPU: about 15 s/epoch with the
full degradation pipeline).

`models/mlp_basic.pt` (15 MB) is not included in this repository. Reproduce it with `python src/train.py --model mlp --aug basic --tag mlp_basic`.

## Method in one paragraph

A 4-stage CNN (`3→24→48→96→160`, max-pooling, global average pooling, dropout 0.2,
linear 160→43) is trained on ROI-cropped 48×48 signs with label smoothing 0.05,
class-balanced weights, AdamW and a one-cycle schedule. During training each image is
randomly hit by one of six physically motivated degradations (defocus blur, motion blur,
atmospheric fog, low-light gamma, sensor noise, JPEG compression) at severity 1–3.
At test time the softmax is calibrated with a single temperature fitted on the validation
split; a threshold chosen for a ≤2 % selective error budget routes uncertain frames to a
`CHECK` state, and a 3-frame majority vote removes flicker.

## Known limits

- Detection is treated as upstream; the demo uses dataset ROIs (the HSV proposal in
  `pipeline.py` is a fallback, not a trained detector).
- Signs smaller than ~20 px are rejected rather than classified — deliberate, not a bug.
- The demo scene is synthesised (procedurally rendered road + real GTSRB sign crops),
  because GTSRB provides still images rather than video.
- Latency measured with PyTorch on one CPU thread; INT8/ONNX deployment would be faster.

## Links (fill in before submission)

- Demo video: `[YouTube unlisted link]`
- Code: `[GitHub / Drive link]`
- Slides: `[Drive link]`
