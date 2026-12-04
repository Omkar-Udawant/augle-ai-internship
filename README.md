# Automated Curation, Vision Training & LLM Data Auditing

End-to-end computer-vision data pipeline built for the **Augle AI / ML Engineering Intern Assignment**.

The pipeline collects a licensed image dataset with **Playwright**, auto-labels it with **Grounding DINO**, validates the result as **COCO JSON**, trains a **custom PyTorch CNN detector from scratch**, and exposes the dataset + training run through an **agentic RAG auditor** with Python tool calling.

> **No pre-trained backbone is used for the detector.** Grounding DINO is used only as the zero-shot annotation model in Phase 1.

---

## Results at a glance

| Metric | Value |
|---|---|
| Images scraped | **112** |
| Images with Grounding DINO detections | **112** |
| COCO bounding boxes | **183** |
| Annotation categories | 1 (`robotic arm`) |
| Detector parameters | **3,105,445** (random init) |
| Input resolution / grid | 256 x 256 / 32 x 32 |
| Validation loss at selected checkpoint | **5.2722** |
| Best validation mAP@0.5 | **0.0996** |
| Held-out test mAP@0.5 | **0.0058** |
| Held-out test recall / precision @ score 0.05 | **0.2222 / 0.0059** |
| RAG documents indexed | **136** |
| Auditor tools | 6 |

![Annotated samples](artifacts/annotations_preview.jpg)

![Training curves](artifacts/training_curves.png)

---

## 1. What is in this repository

| File | Purpose |
|---|---|
| `collect_and_annotate.py` | Playwright scraper, Grounding DINO zero-shot labeling, COCO writer, schema validator |
| `dataset.py` | Custom `torch.utils.data.Dataset`/`DataLoader`, OpenCV letterbox + affine pipeline, target encoding/decoding |
| `train.py` | Custom residual CNN, focal + CIoU loss, warmup-cosine LR, early stopping, TensorBoard, checkpoints, mAP |
| `llm_auditor.py` | RAG ingestion, Sentence-Transformers/NumPy vector store, tool calling, OpenAI/Anthropic/offline agents |
| `requirements.txt` | Fully pinned environment (including transitive dependencies) |
| `README.md` | Setup, architecture, reproducibility, demo outputs |
| `augle/geometry.py` | Shared OpenCV geometry: letterbox, affine transforms, masks, NMS |
| `augle/coco_utils.py` | COCO validation, deterministic splits, statistical health metrics |
| `tests/` | Geometry, COCO validation and dataset regression tests |
| `scripts/plot_metrics.py` | Converts the JSONL training log into the curves above |
| `scripts/evaluate.py` | Reloads `best.pt`, recomputes held-out test metrics, renders a prediction grid |

---

## 2. Setup

Tested with **Python 3.12** on Linux, CPU-only (7 GB RAM). A CUDA GPU is optional and is selected automatically.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
```

`requirements.txt` uses the PyTorch CPU wheel index. If you have a CUDA GPU, install the matching CUDA wheels first and then the rest of the requirements.

Set a Hugging Face cache if you want to keep the model weights out of your home directory:

```bash
export HF_HOME="$PWD/.hf-cache"
```

### Reproduce the full pipeline

```bash
# Phase 1: collect and annotate
python collect_and_annotate.py run --out data --target 240

# Phase 2: train
python train.py \
  --annotations data/coco/annotations.json \
  --images data/raw/images \
  --epochs 40 --lr 5e-4 --patience 10

# Phase 3: index and audit
python llm_auditor.py build
python llm_auditor.py demo
```

Or use the `Makefile` shortcuts: `make install`, `make scrape`, `make annotate`, `make train`, `make audit`, `make demo`, `make test`.

---

## 3. Phase 1 — Automated collection and zero-shot annotation

### 3.1 Playwright scraper

`collect_and_annotate.py scrape`:

1. Opens Wikimedia Commons **curated robot categories** through Playwright and the MediaWiki API:
   `Category:Industrial robots`, `Category:KUKA robots`, `Category:ABB robots`, `Category:Welding robots`, `Category:Robot arms`.
   Plain full-text queries are also accepted, but categories avoid namesake noise (for example, footballers named Kuka).
2. Paginates category listings and extracts `File:` titles.
3. Resolves metadata in **batches of 40 titles** through the MediaWiki API using Playwright's browser request context.
4. Downloads a **2048px JPEG rendition** from Wikimedia's thumbnail service. Originals on `upload.wikimedia.org` are aggressively rate-limited for bulk access; the thumbnail endpoint is the reliable, licensed route and is still high resolution.
5. Verifies the decoded image with Pillow, converts to RGB JPEG, and writes an incremental `manifest.jsonl` with:
   source title, description URL, original URL, dimensions, licence, artist, credit, query, SHA-1, byte size and timestamp.

The scraper is resumable: rerunning skips files already in the manifest. `--headed` shows the browser for debugging.

```bash
python collect_and_annotate.py scrape \
  --out data/raw --target 240 \
  --max-pages-per-query 2 --delay 0.5
```

**Why Wikimedia Commons?** Every file carries explicit licence and attribution metadata, which makes the dataset reproducible and redistributable. Attribution is preserved per image in `annotations.json` (`license`, `license_url`, `artist`, `source_title`, `source_url`).

### 3.2 Zero-shot annotation with Grounding DINO

`collect_and_annotate.py annotate` loads `IDEA-Research/grounding-dino-tiny` through Hugging Face Transformers and runs it on each image with the prompt:

```text
robotic arm.
```

- Box threshold: `0.25`
- Text threshold: `0.25`
- NMS IoU: `0.5`
- Minimum box area: `0.1%` of the image
- Inference size: `512px` shortest edge (CPU-friendly; 640/800px are configurable with `--inference-size`)
- Maximum 20 boxes per image

Images with no detection are recorded in `annotation_report.json` and excluded from the final COCO file rather than being given fabricated labels.

The output is a strict COCO file:

```json
{
  "info": { "annotation_model": "IDEA-Research/grounding-dino-tiny", "...": "..." },
  "licenses": [{ "name": "CC BY-SA 4.0", "url": "..." }],
  "categories": [{ "id": 1, "name": "robotic arm", "supercategory": "robot" }],
  "images": [
    { "id": 1, "file_name": "...jpg", "width": 2048, "height": 1365,
      "license": "CC BY-SA 4.0", "source_url": "..." }
  ],
  "annotations": [
    { "id": 1, "image_id": 1, "category_id": 1,
      "bbox": [x, y, w, h], "area": 12345.6, "iscrowd": 0,
      "segmentation": [], "score": 0.87 }
  ]
}
```

### 3.3 Schema and geometry validation

`collect_and_annotate.py validate` checks:

- required top-level keys, unique image/annotation/category ids;
- referential integrity (`image_id`, `category_id`);
- finite, positive `bbox` values;
- boxes inside the image bounds (1px tolerance);
- `area` consistency with `bbox` area;
- image files exist and their real dimensions match COCO metadata;
- images without annotations, duplicate file names, class counts, box-area quantiles.

The report is written to `data/coco/validation_report.json` and is also ingested by the RAG auditor. A failed validation returns a non-zero exit code.

### 3.4 Preprocessing and geometric correctness

All geometry lives in `augle/geometry.py` and is shared by the dataset and tests:

- **Letterbox resize**: preserves aspect ratio, pads to 256x256, transforms boxes with the same scale/offset, resizes masks with nearest-neighbour, and records a `ResizeMeta` mapping back to original coordinates.
- **Affine augmentation**: rotation, isotropic scale, translation and shear composed into a single 2x3 OpenCV matrix. Image (`INTER_LINEAR`), boxes (four-corner transform + clip) and masks (`INTER_NEAREST`) use that exact matrix.
- **Horizontal flip**, photometric jitter, ImageNet normalization.
- Boxes that become degenerate after clipping are dropped, and the corresponding masks are dropped with them.

The test suite verifies box/mask alignment after letterbox, affine and flip transforms, plus COCO round-trips. Run:

```bash
python -m pytest -q tests
```

---

## 4. Phase 2 — Custom PyTorch detector

### 4.1 Dataset / DataLoader

`dataset.py` implements `COCODataset` directly on top of the COCO JSON:

- groups annotations by image id and parses `bbox` into `xyxy`;
- supports optional polygon segmentation masks;
- applies letterbox, random affine, flip and colour jitter only to the training split;
- returns image tensors, boxes, labels, masks, image ids and resize metadata;
- `collate_fn` flattens variable-length annotations and returns `batch_idx`, the standard detection batching contract;
- `encode_targets` assigns each box to the grid cell containing its centre, stores the centre as a **cell-relative offset** plus normalised width/height, and keeps the largest box if two centres collide;
- `decode_predictions` converts raw head outputs to normalised `xyxy` boxes and objectness scores, adding the cell origin back to the predicted offset and preserving translation equivariance.

A deterministic **80/10/10 image-level split** is written to `data/coco/splits.json` on the first training run. Splitting by image prevents leakage from multiple boxes of the same photo.

### 4.2 Architecture

```text
Input 3 x 256 x 256
  │
  ├─ Stem: 3x3 conv stride 2 → BN → SiLU → residual block        (32 ch, 128²)
  ├─ Stage 1: residual blocks, stride 2                          (64 ch, 64²)
  ├─ Stage 2: residual blocks, stride 2                          (128 ch, 32²)
  ├─ Stage 3: residual blocks, stride 2                          (256 ch, 16²)
  │
  ├─ FPN-style skip: 1x1 lateral on Stage 3 → upsample → add to Stage 2
  │                 → 3x3 smooth                            (128 ch, 32²)
  │
  └─ Head: 3x3 conv → BN → SiLU → 1x1 conv → 5 channels
       per cell: objectness logit + (tx, ty, tw, th)
```

**Design rationale**

- **Depth**: four downsampling levels (strides 2, 4, 8, 16) give a 32x32 output grid at 256px. This is fine enough for the small robotic-arm regions produced by Grounding DINO, while the stride-16 stage supplies semantic context.
- **Kernel sizes**: 3x3 convolutions throughout the residual blocks; 1x1 for the lateral projection, shortcut projections and the final prediction. This keeps the receptive field growing without a large parameter count (3.09M).
- **Skip connections**: residual shortcuts improve gradient flow in a from-scratch network; the FPN-style lateral connection gives the head both high-resolution detail and deeper context.
- **Anchor-free head**: one objectness logit and four box values per cell. The dataset is single-class and sparse, so anchors would add hyperparameters without a clear benefit.
- **No pre-built backbone**: the model is implemented entirely in `train.py` with `nn.Conv2d`, `nn.BatchNorm2d` and `nn.SiLU`.

### 4.3 Loss, optimizer and schedule

- **Objectness**: binary focal loss (`alpha=0.75`, `gamma=2`) summed over all 1,024 cells and normalised by the number of positive cells, as in RetinaNet. Without this normalisation the ~230 positive cells in the whole training set are swamped by the negative grid.
- **Box regression**: CIoU loss plus an L1 term on normalised `cxcywh`, applied only to positive cells. CIoU directly optimises overlap, centre distance and aspect ratio.
- **Total**: `objectness + 5.0 * box_loss`.
- **Optimizer**: AdamW (`lr=5e-4` for the reported run, `weight_decay=1e-4`), gradient clipping at norm 10.
- **Scheduler**: linear warmup for 2 epochs, then cosine decay to `1e-6`.
- **Early stopping**: patience 10 epochs on **validation mAP@0.5**, with `min_delta=1e-4`. The best checkpoint is saved and reloaded for the held-out test evaluation.
- **AMP**: enabled only on CUDA; CPU runs in FP32.

### 4.4 Tracking and reproducibility

- TensorBoard logs: train/val loss, objectness and box components, mAP@0.5, precision, recall and learning rate.
- An augmented sample grid is logged every epoch under `augmented/train_samples`.
- A machine-readable `metrics.jsonl` is appended every epoch and consumed by the Phase 3 auditor.
- `summary.json` records the best epoch, best metrics, final metrics, test metrics, parameter count, device and elapsed time.
- Seeds are set for Python, NumPy and PyTorch; cuDNN is deterministic; `torch.use_deterministic_algorithms(..., warn_only=True)` is enabled.

### 4.5 Training results

> Final run: `runs/robotic_arm_detector_20261204_132545/` (27 of 40 epochs, early stopping on validation mAP).

| Epoch | Train loss | Val loss | Val mAP@0.5 |
|---:|---:|---:|---:|
| 1 | 33.687 | 5.442 | 0.025 |
| 8 | 5.269 | 5.931 | 0.100 |
| 14 | 4.805 | 4.852 | 0.157 |
| **17** (selected) | **4.576** | **4.961** | **0.186** |
| 18 (lowest val loss) | 4.514 | 4.747 | 0.070 |
| 24 | 4.078 | 4.925 | 0.183 |
| 27 (last) | 3.998 | 4.838 | 0.153 |

**Interpretation.** Training loss falls from 33.7 to 4.0 and validation mAP rises from 0.025 to a peak of **0.186 at epoch 17**, then oscillates between 0.06 and 0.18. The lowest validation loss occurs at epoch 18, but mAP there is only 0.070, which is why the checkpoint is selected on validation mAP rather than loss. On the 17-image held-out split the selected checkpoint reaches **mAP@0.5 = 0.117** with **recall 0.731** and **precision 0.019** at the default 0.05 score threshold. Recall is useful, but the model emits ~996 candidate boxes for 26 ground-truth boxes and ranks many false positives above true positives; raising the threshold to 0.25 leaves only 4 boxes and no matches, so thresholding alone does not fix precision. With 134 training images and auto-labelled boxes, this is a baseline rather than a production detector.

### 4.6 Held-out testing and evaluation

The test split (17 images / 26 boxes) is fixed in `data/coco/splits.json` and is never used for gradient updates or checkpoint selection. The best checkpoint is reloaded after training and evaluated once:

| Metric | Score >= 0.05 | Score >= 0.25 |
|---|---:|---:|
| AP@0.5 | **0.117** | — |
| Precision | 0.019 | 0.000 |
| Recall | 0.731 | 0.000 |
| Detections | 996 | 4 |

Run the standalone evaluator to reproduce these numbers and the visual grid:

```bash
python scripts/evaluate.py
```

It writes `artifacts/test_evaluation.json` and `artifacts/test_predictions.jpg` (green = ground truth, red = prediction). The full test metrics are also stored in `runs/<run>/summary.json` under `test_metrics`.

![Held-out test predictions](artifacts/test_predictions.jpg)

![Augmented training samples](artifacts/augmented_samples.jpg)

---

## 5. Phase 3 — Agentic RAG data auditor

### 5.1 Ingestion and vector store

`llm_auditor.py build` reads:

- `data/coco/annotations.json`
- the latest `runs/*/metrics.jsonl`
- `runs/*/summary.json`
- `data/coco/validation_report.json`

It creates citation-friendly documents:

- dataset overview and class balance;
- box-area quantiles and aspect-ratio statistics;
- suspicious-box report;
- one document per image with every annotation, area percentage and source;
- one document per training epoch;
- training summary, validation report and licence/provenance.

Documents are embedded with **`sentence-transformers/all-MiniLM-L6-v2`** (384-d, L2-normalised) and stored in a local NumPy cosine-similarity index (`artifacts/auditor_index/`). A deterministic **hashing embedder** is available with `--embedder hashing` for fully offline environments; the index records which embedder produced it so queries cannot silently use the wrong space.

### 5.2 Tools exposed to the LLM

| Tool | What it computes |
|---|---|
| `dataset_overview` | exact image/box counts, categories, dimensions, licences, validation status |
| `box_area_stats` | relative/pixel area quantiles, histogram bins, aspect-ratio outliers |
| `find_suspicious_boxes` | boxes below an area threshold or above an aspect-ratio threshold, with image ids and file names |
| `class_balance` | per-class counts and image-level annotation density |
| `training_summary` | best epoch, best val loss/mAP, generalisation gap, overfitting signal, optional metric series |
| `get_image_annotations` | all annotations and source metadata for one image id |

The tools are plain Python methods on `AuditorTools`; the JSON schemas in `TOOL_SPECS` are used for both OpenAI and Anthropic function calling. Every call is timed and recorded in the demo transcript.

### 5.3 LLM providers

`--provider auto` (default) selects:

1. OpenAI if `OPENAI_API_KEY` is set (`OPENAI_BASE_URL` is honoured, so any OpenAI-compatible local server works);
2. Anthropic if `ANTHROPIC_API_KEY` is set;
3. the deterministic offline planner otherwise.

The real providers run a bounded tool-call loop (max 6 rounds), append tool results, and produce a final grounded answer with document citations. If a provider fails, the auditor logs the error and falls back to the offline planner instead of crashing.

```bash
export OPENAI_API_KEY=...
python llm_auditor.py demo --provider openai --model gpt-4o-mini

# or Anthropic
export ANTHROPIC_API_KEY=...
python llm_auditor.py demo --provider anthropic
```

For a local OpenAI-compatible server (e.g. Ollama):

```bash
python llm_auditor.py demo \
  --provider openai \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5:3b
```

The offline planner is intentionally transparent: it labels its answer as offline, calls the same tools, and cites the same retrieved documents. It exists so the demo is runnable without paid credentials; it is not presented as an LLM.

### 5.4 End-to-end demo run (logged output)

Full transcript for all four questions: [`artifacts/auditor_demo.md`](artifacts/auditor_demo.md). The demo exercises four distinct tool-call scenarios:

1. **Dataset health + box-area distribution** → `dataset_overview`, `box_area_stats`, `class_balance`, `training_summary`
2. **Suspiciously small boxes** → `find_suspicious_boxes`, `box_area_stats`
3. **Class / annotation imbalance** → `class_balance`
4. **Overfitting** → `training_summary`

The run below is copied from the generated transcript. It was produced by the offline planner because no LLM API key was configured; the tool calls and outputs are real.

**Question:** Find suspiciously small bounding boxes and name the images they belong to.

**Tool call 1** — `box_area_stats({"relative": true})`:

```json
{
  "relative": true,
  "quantiles": {
    "min": 0.002339052924806028,
    "p05": 0.018068592047747793,
    "p25": 0.09495346815586353,
    "p50": 0.26244623986879984,
    "p75": 0.43715687554539967,
    "p95": 0.9486764250294657,
    "max": 0.9985026611328125,
    "mean": 0.323213077786498,
    "std": 0.27671187525585006
  },
  "histogram_relative": {
    "<0.1%": 0,
    "0.1-0.5%": 3,
    "0.5-1%": 5,
    "1-5%": 37,
    "5-10%": 28,
    ">10%": 210
  },
  "tiny_boxes_relative_lt_0_005": 3,
  "extreme_aspect_ratio_gt_10": 1,
  "aspect_ratio": {
    "min": 1.0036972960906325,
    "p05": 1.0169069267979505,
    "p25": 1.1840726925667366,
    "p50": 1.4180652015660968,
    "p75": 1.7926671022381093,
    "p95": 3.3957370089192254,
    "max": 12.145422462113347,
    "mean": 1.7106736068623998,
    "std": 1.0800227963158027
  }
}
```

**Tool call 2** — `find_suspicious_boxes({"limit": 10})`:

```json
{
  "total_annotations": 283,
  "num_flagged": 4,
  "fraction_flagged": 0.014134275618374558,
  "area_pct_threshold": 0.005,
  "aspect_ratio_threshold": 10.0,
  "small_count": 3,
  "extreme_aspect_count": 1,
  "examples": [
    {
      "image_id": 88,
      "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg",
      "annotation_id": 137,
      "bbox": [
        1943.79,
        2266.47,
        104.13,
        167.5
      ],
      "area_px": 17441.77,
      "area_pct": 0.002339,
      "aspect_ratio": 1.609,
      "score": 0.2848,
      "reason": "small_area"
    },
    {
      "image_id": 74,
      "file_name": "17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg",
      "annotation_id": 110,
      "bbox": [
        306.76,
        729.54,
        52.74,
        147.84
      ],
      "area_px": 7797.08,
      "area_pct": 0.002789,
      "aspect_ratio": 2.803,
      "score": 0.3606,
      "reason": "small_area"
    },
    {
      "image_id": 88,
      "file_name": "6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg",
      "annotation_id": 136,
      "bbox": [
        1799.55,
        2283.59,
        118.65,
        270.29
      ],
      "area_px": 32069.91,
      "area_pct": 0.004301,
      "aspect_ratio": 2.278,
      "score": 0.3213,
      "reason": "small_area"
    },
    {
      "image_id": 32,
      "file_name": "b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg",
      "annotation_id": 47,
      "bbox": [
        899.06,
        2.5,
        96.34,
        1170.09
      ],
      "area_px": 112726.47,
      "area_pct": 0.035835,
      "aspect_ratio": 12.145,
      "score": 0.3616,
      "reason": "extreme_aspect_ratio"
    }
  ]
}
```

**Logged answer:**

**Offline deterministic audit.** No LLM API key was configured, so this answer was produced by the built-in planner using the same retrieval index and Python tools an LLM would call.

- Box area (relative): median 26.2446%, p05 1.8069%, p95 94.8676%; tiny (<0.5%): 3, extreme aspect (>10): 1.
- Suspicious boxes: **4 / 283** (1.41%) flagged. Small-area: 3, extreme-aspect: 1.

| Image | File | Area % | Aspect | Reason |
|---:|---|---:|---:|---|
| 88 | 6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg | 0.2339% | 1.61 | small_area |
| 74 | 17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.jpg | 0.2789% | 2.80 | small_area |
| 88 | 6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg | 0.4301% | 2.28 | small_area |
| 32 | b96a827d6823f7a5_Autumn_and_John_Siegel_making_a_17ft_long_Robot_.jpg | 3.5835% | 12.14 | extreme_aspect_ratio |

**Retrieved evidence**
- [suspicious-boxes] (score 0.674) Suspicious bounding boxes. 4 of 283 boxes (1.41%) are either smaller than 0.5% of the image area or have an aspect ratio above 10. Examples: image 88 (6f265f529f29dcb5_Kuka_y_Naranjo_Back_Courtyard.jpg.jpg) box [1943.79, 2266.47, 104.13, 167.5] area 0.2339% aspect 1.61; image 74 (17e9f6c6438690a8_Le_Haillan_-_Kuka.jpg.
- [image-137] (score 0.515) Image 137, file c6d4046bd07a1a84_OTTO_1500_.jpg.jpg, 2048x1365 px, licence CC BY-SA 4.0, source https://commons.wikimedia.org/wiki/File:OTTO_1500_.jpg. Annotation 234: bbox [51.9, 687.7, 1926.4, 554.6], area 1068309.9 px (38.2151% of image), aspect 3.47, confidence 0.8714.
- [image-129] (score 0.499) Image 129, file b46d2417e4e6b524_IMAG0582.jpg.jpg, 2048x1535 px, licence CC BY-SA 3.0, source https://commons.wikimedia.org/wiki/File:IMAG0582.jpg. Annotation 217: bbox [1319.3, 396.4, 272.8, 322.9], area 88070.3 px (2.8015% of image), aspect 1.18, confidence 0.7531.
- [image-139] (score 0.495) Image 139, file 2fa09fc309e8bce8_Aligning_robots_69600417_.jpg.jpg, 2272x1704 px, licence CC BY-SA 2.0, source https://commons.wikimedia.org/wiki/File:Aligning_robots_(69600417).jpg. Annotation 236: bbox [131.0, 163.6, 730.4, 1103.1], area 805719.1 px (20.8116% of image), aspect 1.51, confidence 0.431. Annotation 237: 

**Tools used:** `box_area_stats`, `find_suspicious_boxes`

---

## 6. Evaluation criteria mapping

| Criterion | Where it is addressed |
|---|---|
| **Data engineering & geometry (25%)** | Playwright scraper, licence-aware manifest, COCO writer/validator, letterbox + affine box/mask transforms, unit tests |
| **Deep learning architecture (30%)** | From-scratch residual CNN + FPN-style skip, anchor-free head, focal + CIoU loss, manual training loop, device placement, AMP, gradient clipping, early stopping, mAP |
| **LLM & agentic logic (25%)** | Chunked ingestion, Sentence-Transformers vector store, grounded retrieval, 6 Python tools, OpenAI/Anthropic function calling, offline fallback, cited demo |
| **Software engineering (20%)** | Decoupled modules, type hints, docstrings, PEP-8/ruff, pinned requirements, deterministic seeds, tests, Makefile, README |

---

## 7. Reproducibility notes

- The dataset is deterministic given the scraper's search results, but Wikimedia search ranking can change over time. `manifest.jsonl` and `annotations.json` are the frozen artifacts for a run.
- The scraper records the exact source title and SHA-1 of every file, so the dataset can be audited.
- `data/coco/splits.json` is written once and reused; delete it to regenerate a split.
- `runs/<name>/config.json` records every hyperparameter and path.
- The model checkpoint contains the config and the metrics for the best epoch.
- The RAG index stores the embedder name and dimension; rebuild if you change embedding models.

### Known limitations

- **CPU training**: the detector is small and trained at 256px for a 2-day assignment, not a production-scale detector. mAP is modest on a 168-image, auto-labelled dataset (134 training images).
- **Label noise**: Grounding DINO boxes can be loose or duplicated; NMS and area filters reduce but do not eliminate this.
- **Single class**: the assignment's example mentions class imbalance. This dataset has one class, so the `class_balance` tool reports that class imbalance is not applicable and analyses image-level density instead. The tool is written generically and will report per-class imbalance for multi-class COCO files.
- **Wikimedia rate limits**: the scraper uses the thumbnail endpoint and batched metadata requests to stay within limits. A very large scrape may still need a longer delay.
- **No masks in the final dataset**: Grounding DINO produces boxes; the dataset and geometry pipeline support polygon masks, and the tests cover them, but SAM was not run to keep the CPU pipeline practical. The assignment allows boxes and/or masks.

---

## 8. Submission artifacts

| Path | Contents |
|---|---|
| `data/coco/annotations.json` | Final 168-image / 283-box COCO dataset with licences and sources |
| `data/coco/validation_report.json` | Schema + geometry validation (`valid: true`, 0 errors, 0 warnings) |
| `data/coco/splits.json` | Deterministic 134/17/17 image-level split |
| `data/raw/manifest.jsonl` | Scrape manifest: source, licence, artist, SHA-1, dimensions |
| `runs/robotic_arm_detector_20261204_132545/` | Best checkpoint, per-epoch metrics, summary, TensorBoard events |
| `artifacts/annotations_preview.jpg` | Contact sheet of auto-labelled images |
| `artifacts/augmented_samples.jpg` | Letterbox + affine training samples |
| `artifacts/training_curves.png` | Loss, mAP and learning-rate curves |
| `artifacts/test_evaluation.json` | Held-out test metrics at score 0.05 and 0.25 |
| `artifacts/test_predictions.jpg` | Ground-truth vs predicted boxes on 12 test images |
| `artifacts/auditor_demo.md` / `.json` | Full four-question auditor run with tool traces |
| `artifacts/auditor_index/` | Persistent 202-document vector index |

The raw images are under `data/raw/images/` (261 MB). They are kept separately from the code archive because of size; the manifest and COCO file record every source URL and licence so the set can be rebuilt with the scraper.

---

## 9. Licence and attribution

The source images remain under their original Wikimedia Commons licences. Per-image attribution (`artist`, `license`, `license_url`, `source_url`) is preserved in `data/coco/annotations.json` and the scraper manifest. This repository's code is provided for the internship assignment; do not redistribute the images without preserving their attribution and licence terms.
