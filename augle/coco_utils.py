#!/usr/bin/env python3
"""COCO utilities: loading, saving, validation, statistics, and splits."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: Any, path: str | Path) -> None:
    """Save data to a JSON file, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def annotations_by_image(coco: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """Group COCO annotations by image id."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for annotation in coco.get("annotations", []):
        grouped.setdefault(int(annotation["image_id"]), []).append(annotation)
    return grouped


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "min": 0.0,
            "p05": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
        }
    s = sorted(values)
    n = len(s)

    def q(p: float) -> float:
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        frac = idx - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac

    mean = sum(s) / n
    var = sum((v - mean) ** 2 for v in s) / n
    return {
        "min": float(s[0]),
        "p05": float(q(0.05)),
        "p25": float(q(0.25)),
        "p50": float(q(0.5)),
        "p75": float(q(0.75)),
        "p95": float(q(0.95)),
        "max": float(s[-1]),
        "mean": float(mean),
        "std": float(math.sqrt(var)),
    }


def dataset_stats(annotations: dict[str, Any]) -> dict[str, Any]:
    """Compute dataset health statistics from a COCO dict."""
    images = annotations.get("images", [])
    anns = annotations.get("annotations", [])
    categories = annotations.get("categories", [])

    class_counts: dict[str, int] = {}
    for ann in anns:
        key = str(ann.get("category_id", 0))
        class_counts[key] = class_counts.get(key, 0) + 1

    annotations_per_image: dict[str, int] = {}
    images_without = 0
    for image in images:
        iid = int(image["id"])
        count = sum(1 for ann in anns if int(ann["image_id"]) == iid)
        annotations_per_image[str(iid)] = count
        if count == 0:
            images_without += 1

    relative_areas: list[float] = []
    pixel_areas: list[float] = []
    aspects: list[float] = []
    image_by_id = {int(im["id"]): im for im in images}
    for ann in anns:
        x, y, w, h = (float(v) for v in ann["bbox"])
        pixel_areas.append(w * h)
        image = image_by_id.get(int(ann["image_id"]))
        if image is not None:
            area = max(1.0, float(image["width"]) * float(image["height"]))
            relative_areas.append((w * h) / area)
            aspects.append(max(w / max(h, 1e-6), h / max(w, 1e-6)))
        else:
            relative_areas.append(0.0)
            aspects.append(1.0)

    tiny = sum(1 for v in relative_areas if v < 0.005)
    extreme = sum(1 for v in aspects if v > 10.0)

    counts = list(class_counts.values())
    imbalance = (max(counts) / max(1, min(counts))) if counts else 0.0

    return {
        "num_images": len(images),
        "num_annotations": len(anns),
        "num_categories": len(categories),
        "class_counts": class_counts,
        "class_imbalance_ratio": float(imbalance),
        "images_without_annotations": images_without,
        "annotations_per_image": annotations_per_image,
        "box_area_relative": _quantiles(relative_areas),
        "box_area_pixels": _quantiles(pixel_areas),
        "aspect_ratio": _quantiles(aspects),
        "extreme_aspect_ratio_gt_10": extreme,
        "tiny_boxes_relative_lt_0_005": tiny,
    }


def split_annotations(annotations: dict[str, Any], seed: int = 42) -> dict[str, list[int]]:
    """Deterministic 80/10/10 image-level split."""
    images = sorted(annotations.get("images", []), key=lambda im: int(im["id"]))
    rng = random.Random(seed)
    ids = [int(im["id"]) for im in images]
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(0.8 * n))
    n_val = int(round(0.1 * n))
    train = ids[:n_train]
    val = ids[n_train : n_train + n_val]
    test = ids[n_train + n_val :]
    return {"train": train, "val": val, "test": test}


def validate_coco(
    annotations: dict[str, Any],
    images_dir: str | Path | None = None,
    min_images: int = 150,
    check_images: bool = False,
) -> dict[str, Any]:
    """Validate COCO schema, referential integrity, bboxes, and (optionally) images."""
    errors: list[str] = []
    warnings: list[str] = []

    images = annotations.get("images", [])
    anns = annotations.get("annotations", [])
    categories = annotations.get("categories", [])

    for key in ("images", "annotations", "categories"):
        if key not in annotations:
            errors.append(f"Missing top-level key: {key}")

    image_ids = [int(im["id"]) for im in images if "id" in im]
    if len(image_ids) != len(set(image_ids)):
        errors.append("Duplicate image ids")

    ann_ids = [int(a["id"]) for a in anns if "id" in a]
    if len(ann_ids) != len(set(ann_ids)):
        errors.append("Duplicate annotation ids")

    cat_ids = [int(c["id"]) for c in categories if "id" in c]
    if len(cat_ids) != len(set(cat_ids)):
        errors.append("Duplicate category ids")

    image_id_set = set(image_ids)
    cat_id_set = set(cat_ids)

    for ann in anns:
        if int(ann.get("image_id", -1)) not in image_id_set:
            errors.append(
                f"Annotation {ann.get('id')} references unknown image {ann.get('image_id')}"
            )
        if int(ann.get("category_id", -1)) not in cat_id_set:
            errors.append(
                f"Annotation {ann.get('id')} references unknown category {ann.get('category_id')}"
            )

    for ann in anns:
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            errors.append(f"Annotation {ann.get('id')} has invalid bbox length")
            continue
        x, y, w, h = bbox
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in (x, y, w, h)):
            errors.append(f"Annotation {ann.get('id')} has non-finite bbox")
            continue
        if w <= 0 or h <= 0:
            errors.append(f"Annotation {ann.get('id')} has non-positive bbox")

    if check_images and images_dir is not None:
        images_dir = Path(images_dir)
        seen_names: set[str] = set()
        for image in images:
            fname = image.get("file_name", "")
            path = images_dir / fname
            if not path.exists():
                errors.append(f"Image file missing: {path}")
                continue
            if fname in seen_names:
                errors.append(f"Duplicate file name: {fname}")
            seen_names.add(fname)
            try:
                from PIL import Image

                with Image.open(path) as img:
                    real_w, real_h = img.size
                if abs(real_w - int(image.get("width", 0))) > 1 or abs(
                    real_h - int(image.get("height", 0))
                ) > 1:
                    warnings.append(
                        f"Dimension mismatch for {fname}: COCO {image.get('width')}x{image.get('height')} vs real {real_w}x{real_h}"
                    )
            except Exception as exc:
                warnings.append(f"Could not read image {path}: {exc}")

    stats = dataset_stats(annotations)
    if len(images) < min_images:
        warnings.append(f"Only {len(images)} images; minimum {min_images} recommended")

    valid = len(errors) == 0
    return {
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }
