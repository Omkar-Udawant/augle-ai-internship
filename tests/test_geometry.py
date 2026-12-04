#!/usr/bin/env python3
"""Geometry regression tests: letterbox, affine, flip, NMS, masks."""

from __future__ import annotations

import numpy as np

from augle.geometry import (
    AffineMeta,
    as_boxes,
    color_jitter,
    draw_boxes,
    horizontal_flip,
    letterbox,
    normalize_image,
    nms,
    polygons_to_mask,
    random_affine,
)


def test_letterbox_preserves_aspect_and_transforms_boxes():
    image = np.zeros((400, 600, 3), dtype=np.uint8)
    boxes = np.array([[100.0, 100.0, 300.0, 200.0]], dtype=np.float32)
    masks = np.zeros((1, 400, 600), dtype=np.uint8)
    masks[0, 150:180, 150:250] = 1

    out_img, out_boxes, out_masks, meta = letterbox(image, boxes, masks, (256, 256))
    assert out_img.shape == (256, 256, 3)
    assert isinstance(meta, AffineMeta)
    # Box should remain inside image bounds after letterbox.
    assert np.all(out_boxes >= 0) and np.all(out_boxes <= 256)
    assert out_masks.shape == (1, 256, 256)


def test_random_affine_keeps_boxes_in_bounds():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    boxes = np.array([[50.0, 50.0, 200.0, 150.0]], dtype=np.float32)
    masks = np.zeros((1, 256, 256), dtype=np.uint8)
    rng = np.random.default_rng(0)

    out_img, out_boxes, out_masks, meta = random_affine(image, boxes, masks, rng)
    assert out_img.shape == image.shape
    assert out_masks.shape == masks.shape
    if len(out_boxes) > 0:
        assert np.all(out_boxes[:, [0, 2]] >= 0)
        assert np.all(out_boxes[:, [0, 2]] <= 256)


def test_horizontal_flip_mirrors_boxes():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    boxes = np.array([[10.0, 20.0, 40.0, 60.0]], dtype=np.float32)
    masks = np.zeros((1, 100, 200), dtype=np.uint8)

    out_img, out_boxes, out_masks = horizontal_flip(image, boxes, masks)
    assert out_img.shape == image.shape
    assert len(out_boxes) == 1
    x1, y1, x2, y2 = out_boxes[0]
    assert x1 == 200 - 40
    assert x2 == 200 - 10


def test_nms_removes_overlapping_boxes():
    boxes = np.array(
        [
            [0.0, 0.0, 100.0, 100.0],
            [10.0, 10.0, 110.0, 110.0],
            [200.0, 200.0, 300.0, 300.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, 0.5)
    assert len(keep) == 2  # first two overlap heavily, third is separate


def test_polygons_to_mask():
    poly = [[10.0, 10.0, 90.0, 10.0, 90.0, 90.0, 10.0, 90.0]]
    mask = polygons_to_mask(poly, 100, 100)
    assert mask.shape == (100, 100)
    assert mask[50, 50] == 1
    assert mask[5, 5] == 0


def test_as_boxes_empty_and_flat():
    assert as_boxes(np.zeros((0, 4))).shape == (0, 4)
    flat = np.array([0.0, 0.0, 10.0, 10.0])
    assert as_boxes(flat).shape == (1, 4)


def test_normalize_image_range():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    norm = normalize_image(image, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert norm.shape == (8, 8, 3)
    assert np.allclose(norm, -1.0)


def test_color_jitter_returns_same_shape():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    rng = np.random.default_rng(1)
    out = color_jitter(image, rng)
    assert out.shape == image.shape
    assert out.dtype == np.uint8


def test_draw_boxes_returns_same_shape():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes = np.array([[10.0, 10.0, 30.0, 30.0]], dtype=np.float32)
    out = draw_boxes(image, boxes, scores=[0.9], labels=["obj"])
    assert out.shape == image.shape
