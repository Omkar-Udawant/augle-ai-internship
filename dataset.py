#!/usr/bin/env python3
"""Phase 2 data layer: a COCO dataset and OpenCV preprocessing pipeline.

The dataset is intentionally framework-light: it reads COCO JSON directly,
performs every geometric operation with OpenCV/NumPy, and returns plain
PyTorch tensors.  It can be imported by ``train.py`` or exercised standalone:

    python dataset.py --annotations data/coco/annotations.json \
        --images data/raw/images --preview artifacts/dataset_preview.jpg
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from augle.coco_utils import annotations_by_image, load_json
from augle.geometry import (
    AffineMeta,
    as_boxes,
    color_jitter,
    draw_boxes,
    horizontal_flip,
    letterbox,
    normalize_image,
    polygons_to_mask,
    random_affine,
)

cv2.setNumThreads(0)

DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


class COCODataset(Dataset):
    """PyTorch dataset backed by a single COCO JSON annotation file.

    Parameters
    ----------
    annotations_file:
        Path to the COCO JSON file.
    images_dir:
        Directory containing the files named in ``images[].file_name``.
    split_ids:
        Optional list of image ids.  When omitted every image is used.
    input_size:
        ``(width, height)`` after letterboxing.
    train:
        Enables random affine, horizontal flip and photometric jitter.
    seed:
        Seed used by the per-item augmentation RNG.
    load_masks:
        Rasterise COCO polygon segmentations when present.  Grounding DINO
        produces boxes only, but mask support is implemented for datasets that
        include polygons.
    """

    def __init__(
        self,
        annotations_file: str | Path,
        images_dir: str | Path,
        split_ids: Sequence[int] | None = None,
        input_size: tuple[int, int] = (256, 256),
        train: bool = False,
        seed: int = 42,
        load_masks: bool = False,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        self.annotations_file = Path(annotations_file)
        self.images_dir = Path(images_dir)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.train = bool(train)
        self.seed = int(seed)
        self.load_masks = bool(load_masks)
        self.mean = tuple(float(value) for value in mean)
        self.std = tuple(float(value) for value in std)

        coco = load_json(self.annotations_file)
        self.coco = coco
        self.categories = {
            int(category["id"]): str(category.get("name", category["id"]))
            for category in coco.get("categories", [])
        }
        allowed = set(int(image_id) for image_id in split_ids) if split_ids else None
        images = [
            image
            for image in coco.get("images", [])
            if allowed is None or int(image["id"]) in allowed
        ]
        images.sort(key=lambda image: int(image["id"]))
        self.images = images
        self.annotations = annotations_by_image(coco)
        self._epoch = 0

        if not self.images:
            raise ValueError(
                f"No images selected from {self.annotations_file}. "
                "Check split_ids and the COCO file."
            )

    # -- Dataset protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self.images)

    def set_epoch(self, epoch: int) -> None:
        """Advance the augmentation stream between epochs."""
        self._epoch = int(epoch)

    def _item_seed(self, index: int) -> int:
        return self.seed + index * 1_000_003 + self._epoch * 7_919

    def _load_image(self, image_info: dict[str, Any]) -> np.ndarray:
        path = self.images_dir / image_info["file_name"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return image

    def _load_boxes_and_masks(
        self, image_id: int, height: int, width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        annotations = self.annotations.get(image_id, [])
        boxes: list[list[float]] = []
        masks: list[np.ndarray] = []
        has_any_mask = any(annotation.get("segmentation") for annotation in annotations)
        for annotation in annotations:
            x, y, w, h = (float(value) for value in annotation["bbox"])
            boxes.append([x, y, x + w, y + h])
            if self.load_masks and has_any_mask:
                segmentation = annotation.get("segmentation")
                if segmentation:
                    masks.append(polygons_to_mask(segmentation, height, width))
                else:
                    masks.append(np.zeros((height, width), dtype=np.uint8))
        box_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        mask_array = (
            np.stack(masks, axis=0)
            if masks
            else np.zeros((0, height, width), dtype=np.uint8)
        )
        return box_array, mask_array

    def _augment(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        masks: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, AffineMeta]:
        """Apply geometry first, then photometric jitter."""
        transformed_image, transformed_boxes, transformed_masks, meta = random_affine(
            image,
            boxes,
            masks,
            rng,
            max_rotation=10.0,
            scale_range=(0.9, 1.1),
            max_translation=0.05,
            max_shear=5.0,
        )
        if rng.random() < 0.5:
            transformed_image, transformed_boxes, transformed_masks = horizontal_flip(
                transformed_image, transformed_boxes, transformed_masks
            )
        transformed_image = color_jitter(transformed_image, rng)
        return transformed_image, transformed_boxes, transformed_masks, meta

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_info = self.images[index]
        image_id = int(image_info["id"])
        image = self._load_image(image_info)
        height, width = image.shape[:2]
        boxes, masks = self._load_boxes_and_masks(image_id, height, width)

        image, boxes, masks, resize_meta = letterbox(
            image, boxes, masks, self.input_size
        )

        if self.train:
            rng = np.random.default_rng(self._item_seed(index))
            # Retry if an aggressive affine removes every object.  Falling
            # back to the unaugmented letterboxed sample keeps the batch
            # useful without fabricating labels.
            for _ in range(3):
                aug_image, aug_boxes, aug_masks, meta = self._augment(
                    image, boxes, masks, rng
                )
                if len(aug_boxes) == len(boxes) or len(aug_boxes) > 0:
                    image, boxes, masks = aug_image, aug_boxes, aug_masks
                    break
                if len(boxes) == 0:
                    image, boxes, masks = aug_image, aug_boxes, aug_masks
                    break
            else:
                # Keep the unaugmented sample if all retries failed.
                pass

        normalized = normalize_image(image, self.mean, self.std)
        tensor_image = torch.from_numpy(normalized.transpose(2, 0, 1))
        tensor_boxes = torch.from_numpy(as_boxes(boxes)).float()
        tensor_labels = torch.zeros((len(tensor_boxes),), dtype=torch.long)
        tensor_masks = (
            torch.from_numpy(masks).bool()
            if len(masks)
            else torch.zeros((0, *self.input_size[::-1]), dtype=torch.bool)
        )

        return {
            "image": tensor_image,
            "boxes": tensor_boxes,
            "labels": tensor_labels,
            "masks": tensor_masks,
            "image_id": image_id,
            "file_name": str(image_info["file_name"]),
            "original_size": torch.tensor([height, width], dtype=torch.int64),
            "resize_scale": float(resize_meta.scale),
            "resize_pad": torch.tensor(
                [resize_meta.pad_x, resize_meta.pad_y], dtype=torch.int64
            ),
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack images and flatten variable-length annotations per batch."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    boxes = torch.cat([item["boxes"] for item in batch], dim=0)
    labels = torch.cat([item["labels"] for item in batch], dim=0)
    batch_idx = torch.cat(
        [
            torch.full((len(item["boxes"]),), index, dtype=torch.long)
            for index, item in enumerate(batch)
        ],
        dim=0,
    )
    masks = (
        torch.cat([item["masks"] for item in batch], dim=0)
        if any(len(item["masks"]) for item in batch)
        else torch.zeros((0, *batch[0]["image"].shape[-2:]), dtype=torch.bool)
    )
    return {
        "images": images,
        "boxes": boxes,
        "labels": labels,
        "masks": masks,
        "batch_idx": batch_idx,
        "image_ids": torch.tensor(
            [item["image_id"] for item in batch], dtype=torch.int64
        ),
        "file_names": [item["file_name"] for item in batch],
        "original_sizes": torch.stack([item["original_size"] for item in batch]),
        "resize_scales": torch.tensor(
            [item["resize_scale"] for item in batch], dtype=torch.float32
        ),
        "resize_pads": torch.stack([item["resize_pad"] for item in batch]),
    }


# ---------------------------------------------------------------------------
# Detection target encoding / decoding
# ---------------------------------------------------------------------------
def encode_targets(
    boxes: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_size: int,
    grid_size: int,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign GT boxes to grid cells and build training targets.

    Returns
    -------
    objectness:
        ``(B, G, G)`` float target in ``{0, 1}``.
    box_targets:
        ``(B, G, G, 4)`` normalised ``cxcywh`` targets (only valid on positives).
    positive_mask:
        ``(B, G, G)`` bool mask of cells with an assigned object.
    """
    objectness = torch.zeros((batch_size, grid_size, grid_size), dtype=torch.float32)
    box_targets = torch.zeros(
        (batch_size, grid_size, grid_size, 4), dtype=torch.float32
    )
    positive_mask = torch.zeros((batch_size, grid_size, grid_size), dtype=torch.bool)
    if len(boxes) == 0:
        return objectness, box_targets, positive_mask

    boxes = boxes.detach().cpu().float()
    batch_idx = batch_idx.detach().cpu().long()
    normalised = boxes / float(image_size)
    centres = torch.stack(
        [
            (normalised[:, 0] + normalised[:, 2]) / 2.0,
            (normalised[:, 1] + normalised[:, 3]) / 2.0,
        ],
        dim=1,
    ).clamp(0.0, 1.0 - 1e-6)
    sizes = torch.stack(
        [
            normalised[:, 2] - normalised[:, 0],
            normalised[:, 3] - normalised[:, 1],
        ],
        dim=1,
    ).clamp(min=1e-6)
    areas = sizes[:, 0] * sizes[:, 1]

    cell_x = (centres[:, 0] * grid_size).floor().long()
    cell_y = (centres[:, 1] * grid_size).floor().long()
    cell_x = cell_x.clamp(0, grid_size - 1)
    cell_y = cell_y.clamp(0, grid_size - 1)

    # One prediction per cell: if two boxes share a cell, keep the larger one.
    cell_linear = batch_idx * grid_size * grid_size + cell_y * grid_size + cell_x
    keep = torch.ones_like(areas, dtype=torch.bool)
    order = torch.argsort(areas, descending=True)
    occupied: set[int] = set()
    for index in order.tolist():
        key = int(cell_linear[index])
        if key in occupied:
            keep[index] = False
        else:
            occupied.add(key)

    for index in torch.nonzero(keep, as_tuple=False).flatten().tolist():
        batch = int(batch_idx[index])
        x = int(cell_x[index])
        y = int(cell_y[index])
        objectness[batch, y, x] = 1.0
        positive_mask[batch, y, x] = True
        # Store the centre as an offset inside the assigned cell.  A shared
        # convolutional head cannot know its absolute grid position, so
        # absolute-centre targets would break translation equivariance.
        box_targets[batch, y, x, 0] = centres[index, 0] * grid_size - x
        box_targets[batch, y, x, 1] = centres[index, 1] * grid_size - y
        box_targets[batch, y, x, 2] = sizes[index, 0]
        box_targets[batch, y, x, 3] = sizes[index, 1]

    return objectness, box_targets, positive_mask


def decode_predictions(
    objectness_logits: torch.Tensor,
    box_predictions: torch.Tensor,
    grid_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode raw head outputs into ``(boxes_xyxy, scores)`` per image.

    The head predicts, for every cell, an objectness logit and four values
    ``(tx, ty, tw, th)``.  Centres are offsets inside the assigned cell
    (sigmoid) and sizes are fractions of the image (sigmoid), which keeps all
    predictions in a valid range without anchor boxes and preserves
    translation equivariance.
    """
    batch_size = objectness_logits.shape[0]
    device = objectness_logits.device
    yy, xx = torch.meshgrid(
        torch.arange(grid_size, device=device, dtype=torch.float32),
        torch.arange(grid_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    scores = torch.sigmoid(objectness_logits)
    tx = torch.sigmoid(box_predictions[..., 0])
    ty = torch.sigmoid(box_predictions[..., 1])
    tw = torch.sigmoid(box_predictions[..., 2]).clamp(min=1e-4)
    th = torch.sigmoid(box_predictions[..., 3]).clamp(min=1e-4)

    cx = (xx[None, :, :] + tx) / grid_size
    cy = (yy[None, :, :] + ty) / grid_size
    boxes = torch.stack(
        [
            (cx - tw / 2.0).clamp(0.0, 1.0),
            (cy - th / 2.0).clamp(0.0, 1.0),
            (cx + tw / 2.0).clamp(0.0, 1.0),
            (cy + th / 2.0).clamp(0.0, 1.0),
        ],
        dim=-1,
    )
    return boxes.reshape(batch_size, -1, 4), scores.reshape(batch_size, -1)


# ---------------------------------------------------------------------------
# Standalone preview / smoke check
# ---------------------------------------------------------------------------
def _preview(
    dataset: COCODataset,
    output: Path,
    count: int = 8,
    seed: int = 7,
) -> None:
    """Render a grid of augmented samples with their transformed boxes."""
    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), min(count, len(dataset)))
    thumb_w, thumb_h = 320, 320
    cols = 4
    rows = math.ceil(len(indices) / cols)
    sheet = np.full((rows * thumb_h, cols * thumb_w, 3), 30, dtype=np.uint8)

    for position, index in enumerate(indices):
        item = dataset[index]
        image = item["image"].numpy()
        mean = np.asarray(dataset.mean, dtype=np.float32)
        std = np.asarray(dataset.std, dtype=np.float32)
        rgb = np.transpose(image, (1, 2, 0)) * std + mean
        bgr = cv2.cvtColor(
            np.clip(rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        boxes = item["boxes"].numpy()
        annotated = draw_boxes(bgr, boxes, thickness=1)
        annotated = cv2.resize(annotated, (thumb_w, thumb_h))
        row, col = divmod(position, cols)
        sheet[
            row * thumb_h : (row + 1) * thumb_h,
            col * thumb_w : (col + 1) * thumb_w,
        ] = annotated

    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)
    print(f"Wrote preview to {output}")


def build_dataloaders(
    annotations_file: str | Path,
    images_dir: str | Path,
    splits_file: str | Path | None = None,
    input_size: tuple[int, int] = (256, 256),
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Convenience factory used by ``train.py`` and notebooks."""
    splits = load_json(splits_file) if splits_file else None
    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        split_ids = splits.get(split) if splits else None
        if split_ids is not None and not split_ids:
            continue
        dataset = COCODataset(
            annotations_file=annotations_file,
            images_dir=images_dir,
            split_ids=split_ids,
            input_size=input_size,
            train=split == "train",
            seed=seed,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            persistent_workers=num_workers > 0,
        )
    return loaders


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the COCO dataset")
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/coco/annotations.json")
    )
    parser.add_argument("--images", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument(
        "--preview", type=Path, default=Path("artifacts/dataset_preview.jpg")
    )
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    split_ids = None
    if args.split_file:
        split_ids = load_json(args.split_file).get(args.split)
    dataset = COCODataset(
        annotations_file=args.annotations,
        images_dir=args.images,
        split_ids=split_ids,
        input_size=(args.size, args.size),
        train=not args.no_augment,
    )
    print(f"Dataset: {len(dataset)} images")
    sample = dataset[0]
    print(
        "First sample:",
        {
            key: tuple(value.shape) if torch.is_tensor(value) else value
            for key, value in sample.items()
        },
    )
    _preview(dataset, args.preview)


if __name__ == "__main__":
    main()
