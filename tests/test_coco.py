#!/usr/bin/env python3
"""COCO utils regression tests: stats, validation, splits."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from augle.coco_utils import (
    annotations_by_image,
    dataset_stats,
    load_json,
    save_json,
    split_annotations,
    validate_coco,
)


def _tiny_coco() -> dict:
    return {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0]},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [30.0, 30.0, 40.0, 40.0]},
        ],
        "categories": [{"id": 1, "name": "robotic arm"}],
    }


def test_dataset_stats_shapes():
    coco = _tiny_coco()
    stats = dataset_stats(coco)
    assert stats["num_images"] == 2
    assert stats["num_annotations"] == 2
    assert stats["num_categories"] == 1
    assert "box_area_relative" in stats
    assert "aspect_ratio" in stats


def test_validate_coco_valid():
    coco = _tiny_coco()
    report = validate_coco(coco, min_images=1)
    assert report["valid"] is True
    assert report["errors"] == []


def test_validate_coco_duplicate_image_ids():
    coco = _tiny_coco()
    coco["images"].append({"id": 1, "file_name": "c.jpg", "width": 10, "height": 10})
    report = validate_coco(coco, min_images=1)
    assert report["valid"] is False
    assert any("Duplicate image ids" in e for e in report["errors"])


def test_validate_coco_bad_bbox():
    coco = _tiny_coco()
    coco["annotations"][0]["bbox"] = [0.0, 0.0, -5.0, 10.0]
    report = validate_coco(coco, min_images=1)
    assert report["valid"] is False


def test_split_annotations_deterministic():
    coco = _tiny_coco()
    s1 = split_annotations(coco, seed=42)
    s2 = split_annotations(coco, seed=42)
    assert s1 == s2
    assert set(s1["train"]) | set(s1["val"]) | set(s1["test"]) == {1, 2}


def test_annotations_by_image():
    coco = _tiny_coco()
    grouped = annotations_by_image(coco)
    assert len(grouped[1]) == 2
    assert grouped.get(2, []) == []


def test_save_and_load_json_roundtrip():
    data = {"a": 1, "b": [1, 2, 3]}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "data.json"
        save_json(data, p)
        loaded = load_json(p)
        assert loaded == data
