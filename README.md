# SAR Ship Detection

Detecting small ships in noisy Synthetic Aperture Radar (SAR) imagery with Detectron2.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Detectron2](https://img.shields.io/badge/Detectron2-0.6-232F3E)](https://github.com/facebookresearch/detectron2)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baveshraam/SAR-Ship-Detection/blob/main/SAR_Ship_Detection.ipynb)

---

## Why this is hard

SAR satellites see through clouds and darkness, which makes them the sensor of choice for maritime
surveillance. The catch:

| Problem | What it looks like |
|---|---|
| **Tiny objects** | A ship can be 8–20 px wide in a 800 px sub-image — a few dozen pixels total. |
| **Speckle noise** | SAR's multiplicative noise looks a lot like a small bright vessel. |
| **Inshore clutter** | Docks, cranes and buildings backscatter as strongly as hulls. |
| **Class imbalance** | Most sub-images of open ocean contain *zero* ships. |

Standard COCO-pretrained detectors are tuned for large, high-contrast objects and degrade badly here.
This project fine-tunes them for the SAR regime and measures exactly how much that buys you.

---

## What's in the repo

```
SAR_Ship_Detection.ipynb    End-to-end notebook: download → convert → register → train → evaluate
README.md
```

Everything runs top-to-bottom in Google Colab on a single T4. No local setup required.

---

## Pipeline

```
Kaggle (LS-SSDD-v1.0)
        │
        ▼
 Pascal VOC XML  ──►  COCO JSON          (voc_to_coco_filtered)
        │              80/20 train/val split, seeded at 42
        ▼
 Detectron2 DatasetCatalog                (sar_ships_train / _val / _test)
        │
        ├──►  R-50-FPN, stock augmentation      ──►  baseline metrics        [6] [7]
        ├──►  R-50-FPN + speckle/contrast aug    ──►  heavy model            [8]
        ├──►  R-18-FPN + speckle/contrast aug    ──►  light model            [9]
        │                                              │
        ▼                                              ▼
 Laplacian clutter score  ────────────────────►  scene-complexity router     [10]
                                                       │
                                                       ▼
                                          COCOEvaluator + latency table      [11]
```

### 1. Dataset

[LS-SSDD-v1.0](https://www.kaggle.com/datasets/petrarodriguez/ls-ssdd-v1-0) — Large-Scale SAR Ship
Detection Dataset, Sentinel-1 imagery sliced into 800×800 sub-images.

| Split | Sub-images | Source |
|---|---|---|
| Train | 4,800 | 80% of `JPEGImages_sub_train` |
| Val | 1,200 | 20% of `JPEGImages_sub_train` |
| Test | 3,000 | `JPEGImages_sub_test` |

Single class: `ship`. Annotations live in one shared `Annotations_sub` folder and are matched to
images by filename.

> **Note on empty tiles.** Detectron2 drops images with no annotations by default, so ~3.9k of the
> 4,800 training tiles are filtered out and ~892 ship-bearing tiles (≈2,900 instances) actually
> reach the model. Set `cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False` if you want the model to
> learn from background-only ocean as hard negatives.

### 2. Label conversion

`voc_to_coco_filtered()` walks the VOC XML files, keeps only the images in the requested split, and
emits COCO-format JSON: `[xmin, ymin, w, h]` boxes, `area`, `iscrowd=0`, one category.

### 3. Training

All three models share one config (`base_cfg()`); only the backbone and output directory change, so
the comparison is clean:

| Setting | Value |
|---|---|
| Config | `COCO-Detection/faster_rcnn_R_50_FPN_3x` |
| Backbones | R-50-FPN (COCO weights) · R-18-FPN (torchvision ImageNet weights, ported) |
| Images per batch | 2 |
| Base LR | 2.5e-4, decayed at 70% / 90% of schedule |
| Max iterations | 1,500 |
| ROI batch size / image | 128 |
| Num classes | 1 (`ship`) |
| Stock augmentation | `ResizeShortestEdge(640–800)` + `RandomFlip` |
| SAR augmentation | `+ SpeckleContrastTransform` (p = 0.5) |

Detectron2 ships no ResNet-18 checkpoint, so `convert_torchvision_r18()` remaps torchvision's
ImageNet weights into Detectron2's backbone naming (`stem` / `res2…res5`, `BasicBlock`, FrozenBN)
and switches the input to RGB + ImageNet normalization to match them.

Checkpoints and metrics go to `./output/{baseline,r50_aug,r18}/`.

### 4. Evaluation

`COCOEvaluator` on `sar_ships_test` at `SCORE_THRESH_TEST = 0.5`, reporting standard COCO metrics
(AP, AP50, AP75, APs/APm/APl). `APs` is the number that matters here — nearly every ship is a
"small" object by COCO's definition.

---

## Quickstart

**Colab (recommended)** — click the badge above and run all cells. The Kaggle download is handled by
`kagglehub`; no API token juggling.

**Local**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision                          # match your CUDA version
pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install kaggle kagglehub pycocotools opencv-python matplotlib scikit-image pandas tqdm
jupyter lab SAR_Ship_Detection.ipynb
```

Two Colab-only lines to swap when running locally:

- `from google.colab.patches import cv2_imshow` → use `matplotlib.pyplot.imshow`
- `output_dir = "/content"` → any writable path

---

## Results

Reported on the held-out test split with COCO metrics:

| Model | mAP@0.5 | Latency / image | Notebook cell |
|---|---|---|---|
| Faster R-CNN baseline (stock resize + flip) | 0.61 | 98 ms | `[6]` `[7]` |
| ResNet-50-FPN + speckle/contrast augmentation | **0.73** | 98 ms | `[8]` |
| ResNet-18-FPN (light path) | 0.66 | 30 ms | `[9]` |
| Scene-complexity router (R-50 ↔ R-18) | 0.71 | **51 ms** (2.3× faster) | `[10]` |

**Fixing the failure modes (0.61 → 0.73).** The baseline's misses cluster in two places:
low-contrast hulls it never fires on, and speckle blobs it fires on by mistake. Both are
augmentation problems, not capacity problems. `SpeckleContrastTransform` models SAR speckle the way
it actually behaves — *multiplicatively*, `I_obs = I_true · n` with `n ~ Gamma(mean 1)` — and jitters
tile contrast around its own mean. Bounding boxes are untouched, so it drops straight into the stock
`DatasetMapper` pipeline.

**The latency trade-off (0.73 → 0.71 at half the cost).** Most SAR tiles are empty ocean and easy.
The router scores clutter with a Laplacian variance (~0.5 ms/tile), sends the cluttered top 30% to
R-50-FPN and everything else to ResNet-18-FPN. Giving up 0.02 mAP halves inference cost — the right
call when you're processing a full Sentinel-1 swath.

> Every number above is measured and printed by cell `[11]` of the notebook. Run it top to bottom to
> reproduce; exact values shift a little with the GPU you get.

---

## Roadmap

- [ ] Train with empty tiles retained as hard negatives, compare false-positive rate
- [ ] Anchor sizes tuned for 8–20 px objects (defaults start at 32 px)
- [ ] Export to TorchScript / ONNX for deployment

---

## Acknowledgements

- **LS-SSDD-v1.0** — Zhang et al., *LS-SSDD-v1.0: A Deep Learning Dataset Dedicated to Small Ship
  Detection from Large-Scale Sentinel-1 SAR Images*, Remote Sensing, 2020.
- **Detectron2** — Facebook AI Research.
- Kaggle mirror by [petrarodriguez](https://www.kaggle.com/datasets/petrarodriguez/ls-ssdd-v1-0).

## License

MIT.
