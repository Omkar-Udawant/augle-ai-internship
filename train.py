#!/usr/bin/env python3
"""Phase 2: train a custom CNN object detector from scratch.

The model is a small residual CNN with a feature-pyramid style skip path and a
single-scale anchor-free detection head.  It is deliberately *not* a
pre-trained ResNet: every weight starts from random initialisation.

Run:
    python train.py --annotations data/coco/annotations.json \
        --images data/raw/images --epochs 30

The script writes checkpoints, a JSONL metrics log (consumed by the Phase 3
auditor), TensorBoard event files, and a summary suitable for the README.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from augle.coco_utils import load_json, save_json, split_annotations
from augle.geometry import draw_boxes
from dataset import COCODataset, collate_fn, decode_predictions, encode_targets

cv2.setNumThreads(0)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    """Pre-activation residual block with a projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.SiLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(inputs)
        outputs = self.activation(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.activation(outputs + residual)


class RoboticArmDetector(nn.Module):
    """Custom anchor-free detector for a single object class.

    Architecture rationale
    ----------------------
    * Three residual stages (strides 2, 4, 8) keep the feature map at 32x32
      for a 256x256 input, which is important for the small arm regions that
      Grounding DINO occasionally produces.
    * A fourth stage at stride 16 provides semantic context.  It is upsampled
      and fused with the stride-8 features (a lightweight FPN), so the head
      sees both fine detail and context without an off-the-shelf backbone.
    * One prediction per cell (objectness + four box parameters) is enough for
      a single-class, relatively sparse dataset and avoids anchor tuning.
    """

    def __init__(self, num_classes: int = 1) -> None:
        super().__init__()
        if num_classes != 1:
            raise ValueError("This assignment detector supports one class")
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            ResidualBlock(32, 32),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
        )
        self.lateral = nn.Conv2d(256, 128, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 5, 1),
        )
        self._initialise_weights()

    def _initialise_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # Start with a low objectness prior; focal loss handles the rest.
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = -2.0
            self.head[-1].bias[3] = -0.5
            self.head[-1].bias[4] = -0.5

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.stem(images)  # stride 2
        features = self.stage1(features)  # stride 4
        stride8 = self.stage2(features)  # stride 8
        stride16 = self.stage3(stride8)  # stride 16

        upsampled = F.interpolate(stride16, size=stride8.shape[-2:], mode="nearest")
        fused = stride8 + self.lateral(upsampled)
        fused = self.smooth(fused)
        raw = self.head(fused)  # (B, 5, H/8, W/8)
        raw = raw.permute(0, 2, 3, 1).contiguous()
        objectness_logits = raw[..., 0]
        box_predictions = raw[..., 1:5]
        return objectness_logits, box_predictions


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Binary focal loss normalised by the number of positive cells.

    Summing over every grid cell and then dividing by the number of positives
    (as in RetinaNet) keeps the rare positive cells from being drowned out by
    the ~137k negative cells of a 32x32 grid.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    pt = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - pt).pow(gamma) * bce
    num_positives = targets.sum().clamp(min=1.0)
    return loss.sum() / num_positives


def ciou_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Complete IoU loss for ``xyxy`` boxes in normalised coordinates."""
    eps = 1e-7
    pred_w = (predicted[:, 2] - predicted[:, 0]).clamp(min=eps)
    pred_h = (predicted[:, 3] - predicted[:, 1]).clamp(min=eps)
    target_w = (target[:, 2] - target[:, 0]).clamp(min=eps)
    target_h = (target[:, 3] - target[:, 1]).clamp(min=eps)

    inter_x1 = torch.maximum(predicted[:, 0], target[:, 0])
    inter_y1 = torch.maximum(predicted[:, 1], target[:, 1])
    inter_x2 = torch.minimum(predicted[:, 2], target[:, 2])
    inter_y2 = torch.minimum(predicted[:, 3], target[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    union = pred_w * pred_h + target_w * target_h - inter + eps
    iou = inter / union

    pred_cx = (predicted[:, 0] + predicted[:, 2]) / 2.0
    pred_cy = (predicted[:, 1] + predicted[:, 3]) / 2.0
    target_cx = (target[:, 0] + target[:, 2]) / 2.0
    target_cy = (target[:, 1] + target[:, 3]) / 2.0
    centre_distance = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2

    enclosing_w = torch.maximum(predicted[:, 2], target[:, 2]) - torch.minimum(
        predicted[:, 0], target[:, 0]
    )
    enclosing_h = torch.maximum(predicted[:, 3], target[:, 3]) - torch.minimum(
        predicted[:, 1], target[:, 1]
    )
    diagonal = enclosing_w**2 + enclosing_h**2 + eps

    aspect = (4.0 / math.pi**2) * (
        torch.atan(target_w / (target_h + eps)) - torch.atan(pred_w / (pred_h + eps))
    ) ** 2
    tradeoff = aspect / (1.0 - iou + aspect + eps)
    ciou = iou - centre_distance / diagonal - tradeoff * aspect
    return (1.0 - ciou).mean()


def xyxy_to_cxcywh_torch(boxes: torch.Tensor) -> torch.Tensor:
    """Vectorised xyxy -> cxcywh conversion for loss bookkeeping."""
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    return torch.stack(
        [
            (boxes[:, 0] + boxes[:, 2]) / 2.0,
            (boxes[:, 1] + boxes[:, 3]) / 2.0,
            widths,
            heights,
        ],
        dim=1,
    )


def decode_boxes_per_cell(
    box_predictions: torch.Tensor, grid_size: int
) -> torch.Tensor:
    """Decode ``(B, G, G, 4)`` head outputs to normalised ``xyxy`` boxes.

    ``tx, ty`` are sigmoid offsets inside the cell and ``tw, th`` are sigmoid
    fractions of the image, matching ``encode_targets``.
    """
    device = box_predictions.device
    yy, xx = torch.meshgrid(
        torch.arange(grid_size, device=device, dtype=torch.float32),
        torch.arange(grid_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    tx = torch.sigmoid(box_predictions[..., 0])
    ty = torch.sigmoid(box_predictions[..., 1])
    tw = torch.sigmoid(box_predictions[..., 2]).clamp(min=1e-4)
    th = torch.sigmoid(box_predictions[..., 3]).clamp(min=1e-4)
    cx = (xx + tx) / grid_size
    cy = (yy + ty) / grid_size
    return torch.stack(
        [
            (cx - tw / 2.0).clamp(0.0, 1.0),
            (cy - th / 2.0).clamp(0.0, 1.0),
            (cx + tw / 2.0).clamp(0.0, 1.0),
            (cy + th / 2.0).clamp(0.0, 1.0),
        ],
        dim=-1,
    )


class DetectionLoss(nn.Module):
    """Focal objectness loss plus CIoU/L1 box regression on positives."""

    def __init__(self, box_weight: float = 5.0) -> None:
        super().__init__()
        self.box_weight = float(box_weight)

    def forward(
        self,
        objectness_logits: torch.Tensor,
        box_predictions: torch.Tensor,
        objectness_target: torch.Tensor,
        box_target: torch.Tensor,
        positive_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        objectness_loss = focal_loss(objectness_logits, objectness_target)
        grid_size = objectness_logits.shape[-1]
        predicted_boxes = decode_boxes_per_cell(box_predictions, grid_size)

        if positive_mask.any():
            # ``box_target`` holds cell-relative centre offsets plus normalised
            # width/height; reconstruct absolute cxcywh for the regression loss.
            device = box_target.device
            yy, xx = torch.meshgrid(
                torch.arange(grid_size, device=device, dtype=torch.float32),
                torch.arange(grid_size, device=device, dtype=torch.float32),
                indexing="ij",
            )
            absolute_cx = (xx + box_target[..., 0]) / grid_size
            absolute_cy = (yy + box_target[..., 1]) / grid_size
            absolute_targets = torch.stack(
                [absolute_cx, absolute_cy, box_target[..., 2], box_target[..., 3]],
                dim=-1,
            )
            predicted_positive = predicted_boxes[positive_mask]
            target_positive = absolute_targets[positive_mask]
            target_xyxy = torch.stack(
                [
                    target_positive[:, 0] - target_positive[:, 2] / 2.0,
                    target_positive[:, 1] - target_positive[:, 3] / 2.0,
                    target_positive[:, 0] + target_positive[:, 2] / 2.0,
                    target_positive[:, 1] + target_positive[:, 3] / 2.0,
                ],
                dim=1,
            ).clamp(0.0, 1.0)
            box_loss = ciou_loss(predicted_positive, target_xyxy)
            box_loss = box_loss + 2.0 * F.l1_loss(
                xyxy_to_cxcywh_torch(predicted_positive),
                target_positive,
                reduction="mean",
            )
        else:
            box_loss = predicted_boxes.sum() * 0.0

        total = objectness_loss + self.box_weight * box_loss
        return {
            "total": total,
            "objectness": objectness_loss,
            "box": box_loss,
            "num_positives": positive_mask.sum(),
        }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def box_iou_torch(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """IoU between one ``(4,)`` box and an ``(N, 4)`` tensor."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0,))
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_box = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_boxes = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
        boxes[:, 3] - boxes[:, 1]
    ).clamp(min=0)
    union = area_box + area_boxes - inter
    return inter / union.clamp(min=1e-7)


def nms_torch(
    boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float
) -> torch.Tensor:
    """Greedy NMS; returns indices into the input tensors."""
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel():
        index = int(order[0])
        keep.append(index)
        if order.numel() == 1:
            break
        ious = box_iou_torch(boxes[index], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long)


def average_precision(
    predictions: list[tuple[int, torch.Tensor, torch.Tensor]],
    targets: dict[int, torch.Tensor],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Single-class AP@IoU using all-point interpolation.

    ``predictions`` contains ``(image_id, boxes_xyxy_normalised, scores)``.
    """
    detections: list[tuple[float, int, torch.Tensor]] = []
    for image_id, boxes, scores in predictions:
        for index in range(len(boxes)):
            detections.append((float(scores[index]), image_id, boxes[index]))
    detections.sort(key=lambda item: item[0], reverse=True)

    used = {
        image_id: torch.zeros(len(boxes), dtype=torch.bool)
        for image_id, boxes in targets.items()
    }
    true_positive: list[int] = []
    false_positive: list[int] = []
    num_ground_truth = int(sum(len(boxes) for boxes in targets.values()))

    for _, image_id, box in detections:
        gt_boxes = targets.get(image_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            true_positive.append(0)
            false_positive.append(1)
            continue
        ious = box_iou_torch(box, gt_boxes)
        best_index = int(ious.argmax())
        if float(ious[best_index]) >= iou_threshold and not used[image_id][best_index]:
            true_positive.append(1)
            false_positive.append(0)
            used[image_id][best_index] = True
        else:
            true_positive.append(0)
            false_positive.append(1)

    if not detections or num_ground_truth == 0:
        return {
            "ap50": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "num_detections": len(detections),
            "num_ground_truth": num_ground_truth,
        }

    tp = torch.tensor(true_positive, dtype=torch.float32)
    fp = torch.tensor(false_positive, dtype=torch.float32)
    cumulative_tp = torch.cumsum(tp, dim=0)
    cumulative_fp = torch.cumsum(fp, dim=0)
    recall = cumulative_tp / max(1, num_ground_truth)
    precision = cumulative_tp / (cumulative_tp + cumulative_fp).clamp(min=1e-7)

    mrec = torch.cat([torch.tensor([0.0]), recall, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precision, torch.tensor([0.0])])
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = torch.maximum(mpre[index], mpre[index + 1])
    changes = torch.nonzero(mrec[1:] != mrec[:-1]).flatten()
    ap = float(torch.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))
    return {
        "ap50": ap,
        "precision": float(precision[-1]),
        "recall": float(recall[-1]),
        "num_detections": len(detections),
        "num_ground_truth": num_ground_truth,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: DetectionLoss,
    device: torch.device,
    image_size: int,
    score_threshold: float = 0.05,
    nms_threshold: float = 0.5,
    max_detections: int = 100,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Compute validation loss and single-class mAP@0.5."""
    model.eval()
    total_loss = 0.0
    total_images = 0
    predictions: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    targets: dict[int, torch.Tensor] = {}

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = batch["images"].to(device, non_blocking=True)
        objectness_target, box_target, positive_mask = encode_targets(
            batch["boxes"],
            batch["batch_idx"],
            images.shape[0],
            image_size // 8,
            image_size,
        )
        objectness_target = objectness_target.to(device)
        box_target = box_target.to(device)
        positive_mask = positive_mask.to(device)

        objectness_logits, box_predictions = model(images)
        losses = criterion(
            objectness_logits,
            box_predictions,
            objectness_target,
            box_target,
            positive_mask,
        )
        total_loss += float(losses["total"]) * images.shape[0]
        total_images += images.shape[0]

        boxes, scores = decode_predictions(
            objectness_logits, box_predictions, image_size // 8
        )
        boxes = boxes.cpu()
        scores = scores.cpu()
        for item_index, image_id in enumerate(batch["image_ids"].tolist()):
            image_boxes = boxes[item_index]
            image_scores = scores[item_index]
            keep = image_scores >= score_threshold
            image_boxes = image_boxes[keep]
            image_scores = image_scores[keep]
            if len(image_boxes):
                keep_indices = nms_torch(image_boxes, image_scores, nms_threshold)[
                    :max_detections
                ]
                image_boxes = image_boxes[keep_indices]
                image_scores = image_scores[keep_indices]
            predictions.append((int(image_id), image_boxes, image_scores))
            gt_mask = batch["batch_idx"] == item_index
            targets[int(image_id)] = batch["boxes"][gt_mask].float() / float(image_size)

    metrics = average_precision(predictions, targets)
    metrics["loss"] = total_loss / max(1, total_images)
    metrics["num_images"] = total_images
    return metrics


# ---------------------------------------------------------------------------
# Scheduler and training utilities
# ---------------------------------------------------------------------------
class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay, stepped once per epoch."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        total_epochs: int,
        warmup_epochs: int = 2,
        min_lr: float = 1e-6,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.total_epochs = max(1, int(total_epochs))
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.min_lr = float(min_lr)

    def step(self, epoch: int) -> float:
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            learning_rate = self.base_lr * float(epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            progress = min(1.0, max(0.0, progress))
            learning_rate = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_augmented_grid(
    batch: dict[str, Any],
    mean: Sequence[float],
    std: Sequence[float],
    max_images: int = 4,
) -> torch.Tensor:
    """Render a horizontal grid of denormalised training samples."""
    images = batch["images"][:max_images].cpu().numpy()
    boxes = batch["boxes"]
    batch_idx = batch["batch_idx"]
    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    tiles: list[np.ndarray] = []

    for item_index in range(len(images)):
        rgb = np.transpose(images[item_index], (1, 2, 0)) * std_array + mean_array
        bgr = cv2.cvtColor(
            np.clip(rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        item_boxes = boxes[batch_idx == item_index].numpy()
        annotated = draw_boxes(bgr, item_boxes, thickness=2)
        tiles.append(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

    while len(tiles) < max_images:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate(tiles, axis=1)
    return torch.from_numpy(grid).permute(2, 0, 1).contiguous()


# ---------------------------------------------------------------------------
# Training configuration / loop
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    annotations: str
    images: str
    output_root: str = "runs"
    run_name: str = "robotic_arm_detector"
    epochs: int = 30
    batch_size: int = 8
    image_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    patience: int = 8
    min_delta: float = 1e-4
    box_weight: float = 5.0
    workers: int = 4
    device: str = "auto"
    seed: int = 42
    score_threshold: float = 0.05
    max_train_batches: int | None = None
    max_val_batches: int | None = None


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32) + worker_id
    np.random.seed(seed)
    random.seed(seed)
    cv2.setNumThreads(0)


def _create_run_dir(root: Path, name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / name
    if candidate.exists() and any(candidate.iterdir()):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = root / f"{name}_{stamp}"
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def train(config: TrainConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    run_dir = _create_run_dir(Path(config.output_root), config.run_name)
    writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
    metrics_path = run_dir / "metrics.jsonl"
    config_path = run_dir / "config.json"
    save_json(asdict(config), config_path)

    annotations = load_json(config.annotations)
    splits_path = Path(config.annotations).parent / "splits.json"
    if splits_path.exists():
        splits = load_json(splits_path)
        print(f"Using existing split: {splits_path}")
    else:
        splits = split_annotations(annotations, seed=config.seed)
        save_json(splits, splits_path)
        print(f"Wrote reproducible split: {splits_path}")

    train_dataset = COCODataset(
        annotations_file=config.annotations,
        images_dir=config.images,
        split_ids=splits["train"],
        input_size=(config.image_size, config.image_size),
        train=True,
        seed=config.seed,
    )
    val_dataset = COCODataset(
        annotations_file=config.annotations,
        images_dir=config.images,
        split_ids=splits["val"],
        input_size=(config.image_size, config.image_size),
        train=False,
        seed=config.seed + 1,
    )
    test_dataset = COCODataset(
        annotations_file=config.annotations,
        images_dir=config.images,
        split_ids=splits["test"],
        input_size=(config.image_size, config.image_size),
        train=False,
        seed=config.seed + 2,
    )
    preview_dataset = COCODataset(
        annotations_file=config.annotations,
        images_dir=config.images,
        split_ids=splits["train"],
        input_size=(config.image_size, config.image_size),
        train=True,
        seed=config.seed + 3,
    )

    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.workers,
        "collate_fn": collate_fn,
        "pin_memory": device.type == "cuda",
        "persistent_workers": False,
        "worker_init_fn": _worker_init,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, drop_last=False, **loader_kwargs
    )
    val_loader = DataLoader(
        val_dataset, shuffle=False, drop_last=False, **loader_kwargs
    )
    test_loader = DataLoader(
        test_dataset, shuffle=False, drop_last=False, **loader_kwargs
    )
    preview_loader = DataLoader(
        preview_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = RoboticArmDetector().to(device)
    criterion = DetectionLoss(box_weight=config.box_weight).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        base_lr=config.learning_rate,
        total_epochs=config.epochs,
        warmup_epochs=config.warmup_epochs,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print(
        f"Device: {device} | params: {parameter_count:,} | "
        f"train/val/test: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}"
    )

    best_val_loss = float("inf")
    best_val_map = -1.0
    best_epoch = -1
    best_metrics: dict[str, float] = {}
    patience_counter = 0
    history: list[dict[str, Any]] = []
    started = time.time()

    for epoch in range(config.epochs):
        epoch_started = time.time()
        learning_rate = scheduler.step(epoch)
        train_dataset.set_epoch(epoch)
        preview_dataset.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        running_objectness = 0.0
        running_box = 0.0
        running_positives = 0.0
        seen_images = 0

        progress = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{config.epochs}",
            unit="batch",
            leave=False,
        )
        for batch_index, batch in enumerate(progress):
            if (
                config.max_train_batches is not None
                and batch_index >= config.max_train_batches
            ):
                break
            images = batch["images"].to(device, non_blocking=True)
            objectness_target, box_target, positive_mask = encode_targets(
                batch["boxes"],
                batch["batch_idx"],
                images.shape[0],
                config.image_size // 8,
                config.image_size,
            )
            objectness_target = objectness_target.to(device)
            box_target = box_target.to(device)
            positive_mask = positive_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                objectness_logits, box_predictions = model(images)
                losses = criterion(
                    objectness_logits,
                    box_predictions,
                    objectness_target,
                    box_target,
                    positive_mask,
                )
                loss = losses["total"]

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch}, batch {batch_index}: {loss}"
                )
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()

            batch_size = images.shape[0]
            seen_images += batch_size
            running_loss += float(loss.detach()) * batch_size
            running_objectness += float(losses["objectness"]) * batch_size
            running_box += float(losses["box"]) * batch_size
            running_positives += float(losses["num_positives"])
            progress.set_postfix(
                loss=f"{running_loss / max(1, seen_images):.4f}",
                lr=f"{learning_rate:.2e}",
            )

        train_loss = running_loss / max(1, seen_images)
        train_objectness = running_objectness / max(1, seen_images)
        train_box = running_box / max(1, seen_images)

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            config.image_size,
            score_threshold=config.score_threshold,
            max_batches=config.max_val_batches,
        )
        epoch_metrics = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "train_objectness": train_objectness,
            "train_box": train_box,
            "train_positives": running_positives,
            "val_loss": val_metrics["loss"],
            "val_map50": val_metrics["ap50"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_detections": val_metrics["num_detections"],
            "val_ground_truth": val_metrics["num_ground_truth"],
            "epoch_seconds": time.time() - epoch_started,
        }
        history.append(epoch_metrics)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_metrics) + "\n")

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/train_objectness", train_objectness, epoch)
        writer.add_scalar("loss/train_box", train_box, epoch)
        writer.add_scalar("loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("metrics/mAP50", val_metrics["ap50"], epoch)
        writer.add_scalar("metrics/precision", val_metrics["precision"], epoch)
        writer.add_scalar("metrics/recall", val_metrics["recall"], epoch)
        writer.add_scalar("optimisation/lr", learning_rate, epoch)

        preview_batch = next(iter(preview_loader))
        writer.add_image(
            "augmented/train_samples",
            make_augmented_grid(preview_batch, train_dataset.mean, train_dataset.std),
            epoch,
        )
        writer.flush()

        print(
            f"epoch {epoch + 1:02d} | train {train_loss:.4f} "
            f"(obj {train_objectness:.4f}, box {train_box:.4f}) | "
            f"val {val_metrics['loss']:.4f} | mAP@0.5 {val_metrics['ap50']:.4f} | "
            f"{epoch_metrics['epoch_seconds']:.1f}s"
        )

        improved = val_metrics["ap50"] > best_val_map + config.min_delta
        if improved:
            best_val_map = val_metrics["ap50"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_metrics = epoch_metrics
            patience_counter = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "metrics": epoch_metrics,
                    "config": asdict(config),
                    "parameter_count": parameter_count,
                },
                run_dir / "best.pt",
            )
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(
                    f"Early stopping at epoch {epoch + 1} (best epoch {best_epoch + 1})"
                )
                break

    writer.close()

    best_checkpoint = torch.load(
        run_dir / "best.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(best_checkpoint["model_state"])
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
        config.image_size,
        score_threshold=config.score_threshold,
        max_batches=config.max_val_batches,
    )
    elapsed = time.time() - started
    summary = {
        "run_dir": str(run_dir),
        "device": str(device),
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_map50": best_val_map,
        "best_metrics": best_metrics,
        "final_metrics": history[-1] if history else {},
        "test_metrics": test_metrics,
        "epochs_completed": len(history),
        "elapsed_seconds": elapsed,
        "config": asdict(config),
        "splits_path": str(splits_path),
    }
    save_json(summary, run_dir / "summary.json")
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(config),
            "summary": summary,
        },
        run_dir / "last.pt",
    )
    print(
        f"Best epoch {best_epoch + 1} | val mAP@0.5 {best_val_map:.4f} | "
        f"val loss {best_val_loss:.4f} | test mAP@0.5 {test_metrics['ap50']:.4f}"
    )
    print(f"Artifacts: {run_dir}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the custom robotic-arm detector",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/coco/annotations.json")
    )
    parser.add_argument("--images", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-name", default="robotic_arm_detector")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--box-weight", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Two tiny epochs for a fast end-to-end check",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = TrainConfig(
        annotations=str(args.annotations),
        images=str(args.images),
        output_root=str(args.output_root),
        run_name="smoke" if args.smoke_test else args.run_name,
        epochs=2 if args.smoke_test else args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        box_weight=args.box_weight,
        workers=0 if args.smoke_test else args.workers,
        device=args.device,
        seed=args.seed,
        score_threshold=args.score_threshold,
        max_train_batches=3 if args.smoke_test else args.max_train_batches,
        max_val_batches=2 if args.smoke_test else args.max_val_batches,
    )
    summary = train(config)
    print(json.dumps(summary, indent=2)[:2000])


if __name__ == "__main__":
    main()
