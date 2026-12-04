#!/usr/bin/env python3
"""Shared OpenCV geometry utilities: letterbox, affine, masks, NMS, drawing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass
class AffineMeta:
    scale: float
    pad_x: int
    pad_y: int


@dataclass
class ResizeMeta:
    scale: float
    pad_x: int
    pad_y: int


def draw_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes (and optional scores/labels) on a BGR image."""
    overlay = image.copy()
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    for i in range(len(boxes)):
        x1, y1, x2, y2 = (int(round(v)) for v in boxes[i])
        color = (0, 255, 0)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
        label = ""
        if scores is not None:
            label += f"{float(scores[i]):.2f}"
        if labels is not None:
            if label:
                label += " "
            label += str(labels[i])
        if label:
            cv2.putText(
                overlay,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return overlay


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression; returns indices into the input arrays."""
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1e-7)
        order = order[1:][iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def letterbox(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray,
    input_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, AffineMeta]:
    """Letterbox resize to ``input_size`` preserving aspect ratio.

    Pads with 114, transforms boxes by the same scale/offset, resizes masks with
    nearest neighbour, and returns an :class:`AffineMeta` mapping back to
    original coordinates.
    """
    target_w, target_h = int(input_size[0]), int(input_size[1])
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    if len(boxes) > 0:
        boxes = boxes.copy().astype(np.float32)
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, target_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, target_h)

    if len(masks) > 0:
        new_masks: list[np.ndarray] = []
        for mask in masks:
            m = cv2.resize(
                mask.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_NEAREST
            )
            pm = np.zeros((target_h, target_w), dtype=np.float32)
            pm[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = m
            new_masks.append((pm > 0.5).astype(np.uint8))
        if new_masks:
            masks = np.stack(new_masks, axis=0).astype(np.uint8)
        else:
            masks = np.zeros((0, target_h, target_w), dtype=np.uint8)

    return padded, boxes, masks, AffineMeta(scale=float(scale), pad_x=int(pad_x), pad_y=int(pad_y))


def random_affine(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray,
    rng: np.random.Generator,
    max_rotation: float = 10.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
    max_translation: float = 0.05,
    max_shear: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, AffineMeta]:
    """Apply a random affine transform to image, boxes and masks together."""
    h, w = image.shape[:2]
    angle = float(rng.uniform(-max_rotation, max_rotation))
    scale = float(rng.uniform(*scale_range))
    tx = float(rng.uniform(-max_translation, max_translation)) * w
    ty = float(rng.uniform(-max_translation, max_translation)) * h
    shear = float(rng.uniform(-max_shear, max_shear))

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    shear_matrix = np.array(
        [[1.0, np.tan(np.deg2rad(shear)), 0.0],
         [0.0, 1.0, 0.0],
         [0.0, 0.0, 1.0]], dtype=np.float32
    )
    affine_3x3 = np.vstack([matrix, [0.0, 0.0, 1.0]])
    matrix = (shear_matrix @ affine_3x3)[:2]

    out_image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=114)
    if len(masks) > 0:
        out_masks = []
        for mask in masks:
            out_masks.append(
                cv2.warpAffine(
                    mask.astype(np.float32),
                    matrix,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderValue=0,
                )
            )
        out_masks = np.stack(out_masks, axis=0).astype(np.uint8)
    else:
        out_masks = np.zeros((0, h, w), dtype=np.uint8)

    if len(boxes) > 0:
        boxes = boxes.copy().astype(np.float32)
        new_boxes: list[list[float]] = []
        for box in boxes:
            x1, y1, x2, y2 = box
            corners = np.array(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
            )
            ones = np.ones((4, 1), dtype=np.float32)
            corners_h = np.hstack([corners, ones])
            transformed = corners_h @ matrix.T
            xs = transformed[:, 0]
            ys = transformed[:, 1]
            nx1 = float(np.clip(xs.min(), 0, w))
            ny1 = float(np.clip(ys.min(), 0, h))
            nx2 = float(np.clip(xs.max(), 0, w))
            ny2 = float(np.clip(ys.max(), 0, h))
            if nx2 > nx1 and ny2 > ny1:
                new_boxes.append([nx1, ny1, nx2, ny2])
        boxes = (
            np.asarray(new_boxes, dtype=np.float32).reshape(-1, 4)
            if new_boxes
            else np.zeros((0, 4), dtype=np.float32)
        )

    return out_image, boxes, out_masks, AffineMeta(scale=scale, pad_x=0, pad_y=0)


def horizontal_flip(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontally flip image, boxes and masks together."""
    h, w = image.shape[:2]
    out_image = cv2.flip(image, 1)
    if len(masks) > 0:
        out_masks = cv2.flip(masks, 1)
    else:
        out_masks = masks
    if len(boxes) > 0:
        boxes = boxes.copy().astype(np.float32)
        new_boxes: list[list[float]] = []
        for box in boxes:
            x1, y1, x2, y2 = box
            nx1 = float(w - x2)
            nx2 = float(w - x1)
            new_boxes.append([nx1, y1, nx2, y2])
        boxes = np.asarray(new_boxes, dtype=np.float32).reshape(-1, 4)
    return out_image, boxes, out_masks


def color_jitter(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Photometric jitter: brightness, contrast, saturation, hue."""
    out = image.astype(np.float32)
    out = out * float(rng.uniform(0.8, 1.2))
    mean = out.mean()
    out = (out - mean) * float(rng.uniform(0.8, 1.2)) + mean
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.8, 1.2)), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + int(rng.integers(-10, 10))) % 180
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def normalize_image(image: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """ImageNet-style normalization: (x / 255 - mean) / std."""
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (image.astype(np.float32) / 255.0 - mean_arr) / std_arr


def polygons_to_mask(segmentation: Any, height: int, width: int) -> np.ndarray:
    """Rasterise COCO polygon segmentation into a binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not segmentation:
        return mask
    polygons = segmentation if isinstance(segmentation, list) else [segmentation]
    for poly in polygons:
        if not poly or len(poly) < 6:
            continue
        points = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        cv2.fillPoly(mask, [points.astype(np.int32)], 1)
    return mask


def as_boxes(boxes: np.ndarray) -> np.ndarray:
    """Ensure boxes are an ``(N, 4)`` float32 array."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return boxes.reshape(-1, 4)
