#!/usr/bin/env python3
"""Dataset smoke test: loads COCO dataset and inspects a sample."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from dataset import COCODataset, collate_fn


def _write_tiny_coco(tmp: Path) -> tuple[Path, Path]:
    images_dir = tmp / "images"
    images_dir.mkdir()
    # create two small images with one box each
    for name, wh in (("a.jpg", (64, 64)), ("b.jpg", (128, 96))):
        img = np.zeros((wh[1], wh[0], 3), dtype=np.uint8)
        cv2.imwrite(str(images_dir / name), img)
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 64, "height": 64},
            {"id": 2, "file_name": "b.jpg", "width": 128, "height": 96},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0]},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [30.0, 30.0, 40.0, 40.0]},
        ],
        "categories": [{"id": 1, "name": "robotic arm"}],
    }
    ann_path = tmp / "annotations.json"
    with open(ann_path, "w") as f:
        json.dump(coco, f)
    return ann_path, images_dir


def test_dataset_len_and_sample_keys():
    with tempfile.TemporaryDirectory() as tmp:
        ann_path, images_dir = _write_tiny_coco(Path(tmp))
        ds = COCODataset(ann_path, images_dir, input_size=(64, 64), train=False)
        assert len(ds) == 2
        sample = ds[0]
        assert set(sample.keys()) >= {
            "image", "boxes", "labels", "masks", "image_id", "file_name",
            "original_size", "resize_scale", "resize_pad",
        }
        assert sample["image"].shape == (3, 64, 64)
        assert sample["boxes"].shape[1] == 4


def test_collate_fn_batch():
    with tempfile.TemporaryDirectory() as tmp:
        ann_path, images_dir = _write_tiny_coco(Path(tmp))
        ds = COCODataset(ann_path, images_dir, input_size=(64, 64), train=False)
        batch = collate_fn([ds[0], ds[1]])
        assert batch["images"].shape == (2, 3, 64, 64)
        assert "batch_idx" in batch
        assert "masks" in batch
