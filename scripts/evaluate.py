#!/usr/bin/env python3
"""Reload best.pt and evaluate held-out test metrics + prediction grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from augle.coco_utils import load_json, save_json
from augle.geometry import draw_boxes
from dataset import COCODataset, collate_fn
from train import RoboticArmDetector, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate best checkpoint on the test split")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/robotic_arm_detector"))
    parser.add_argument("--annotations", type=Path, default=Path("data/coco/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/test_evaluation.json"))
    parser.add_argument("--grid-out", type=Path, default=Path("artifacts/test_predictions.jpg"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    args = parser.parse_args()

    run_dir = args.run_dir
    checkpoints = sorted(run_dir.glob("best.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No best.pt found in {run_dir}")
    ckpt_path = checkpoints[0]
    summary_path = run_dir / "summary.json"
    summary = load_json(summary_path) if summary_path.exists() else {}
    config = summary.get("config", {})

    device = torch.device("cpu")
    model = RoboticArmDetector().to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    annotations = load_json(args.annotations)
    splits_path = Path(config.get("splits_path", args.annotations.parent / "splits.json"))
    splits = load_json(splits_path) if splits_path.exists() else None
    test_ids = splits.get("test") if splits else None

    test_dataset = COCODataset(
        annotations_file=args.annotations,
        images_dir=args.images,
        split_ids=test_ids,
        input_size=(args.image_size, args.image_size),
        train=False,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    from train import DetectionLoss

    criterion = DetectionLoss().to(device)
    metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
        args.image_size,
        score_threshold=args.score_threshold,
    )

    result = {
        "test_metrics": metrics,
        "checkpoint": str(ckpt_path),
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(result, args.out)
    print(f"Wrote {args.out}")
    print(json.dumps(metrics, indent=2))

    # prediction grid
    model.eval()
    grid_images = []
    count = 0
    with torch.no_grad():
        for batch in test_loader:
            images = batch["images"]
            objectness_target, box_target, positive_mask = __import__("train").encode_targets(
                batch["boxes"],
                batch["batch_idx"],
                images.shape[0],
                args.image_size // 8,
                args.image_size,
            )
            objectness_logits, box_predictions = model(images)
            from train import decode_predictions, nms_torch

            boxes, scores = decode_predictions(objectness_logits, box_predictions, args.image_size // 8)
            boxes = boxes.cpu()
            scores = scores.cpu()
            for item_index in range(min(images.shape[0], 12 - count)):
                image_id = int(batch["image_ids"][item_index])
                image_boxes = boxes[item_index]
                image_scores = scores[item_index]
                keep = image_scores >= args.score_threshold
                image_boxes = image_boxes[keep]
                image_scores = image_scores[keep]
                if len(image_boxes):
                    keep_idx = nms_torch(image_boxes, image_scores, 0.5)[:100]
                    image_boxes = image_boxes[keep_idx]
                    image_scores = image_scores[keep_idx]

                # original image
                img_info = [im for im in annotations["images"] if int(im["id"]) == image_id][0]
                img_path = args.images / img_info["file_name"]
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                # scale predicted boxes back to original size
                scale = min(args.image_size / img.shape[1], args.image_size / img.shape[0])
                new_w = max(1, int(round(img.shape[1] * scale)))
                new_h = max(1, int(round(img.shape[0] * scale)))
                pad_x = (args.image_size - new_w) // 2
                pad_y = (args.image_size - new_h) // 2
                pred_xyxy = image_boxes.numpy() * args.image_size
                pred_xyxy[:, [0, 2]] = (pred_xyxy[:, [0, 2]] - pad_x) / scale
                pred_xyxy[:, [1, 3]] = (pred_xyxy[:, [1, 3]] - pad_y) / scale
                pred_xyxy[:, [0, 2]] = np.clip(pred_xyxy[:, [0, 2]], 0, img.shape[1])
                pred_xyxy[:, [1, 3]] = np.clip(pred_xyxy[:, [1, 3]], 0, img.shape[0])

                # ground truth
                gt_mask = batch["batch_idx"] == item_index
                gt_boxes = batch["boxes"][gt_mask].numpy() * args.image_size
                gt_boxes[:, [0, 2]] = (gt_boxes[:, [0, 2]] - pad_x) / scale
                gt_boxes[:, [1, 3]] = (gt_boxes[:, [1, 3]] - pad_y) / scale
                gt_boxes[:, [0, 2]] = np.clip(gt_boxes[:, [0, 2]], 0, img.shape[1])
                gt_boxes[:, [1, 3]] = np.clip(gt_boxes[:, [1, 3]], 0, img.shape[0])

                # draw GT green, predictions red
                annotated = draw_boxes(img, gt_boxes, thickness=2)
                annotated = draw_boxes(annotated, pred_xyxy, scores=image_scores.numpy(), thickness=2)
                annotated = cv2.resize(annotated, (320, 320))
                grid_images.append(annotated)
                count += 1
                if count >= 12:
                    break
            if count >= 12:
                break

    while len(grid_images) < 12:
        grid_images.append(np.zeros((320, 320, 3), dtype=np.uint8))
    rows = [np.concatenate(grid_images[i * 4 : (i + 1) * 4], axis=1) for i in range(3)]
    sheet = np.concatenate(rows, axis=0)
    args.grid_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.grid_out), sheet)
    print(f"Wrote {args.grid_out}")


if __name__ == "__main__":
    main()
