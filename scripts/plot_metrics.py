#!/usr/bin/env python3
"""Plot training curves (loss, mAP@0.5, learning rate) from metrics.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training curves from metrics.jsonl")
    parser.add_argument("--metrics", type=Path, required=True, help="Path to metrics.jsonl")
    parser.add_argument("--out", type=Path, default=Path("artifacts/training_curves.png"))
    args = parser.parse_args()

    epochs, train_loss, val_loss, map50, lrs = [], [], [], [], []
    with args.metrics.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            epochs.append(int(m["epoch"]) + 1)
            train_loss.append(float(m["train_loss"]))
            val_loss.append(float(m["val_loss"]))
            map50.append(float(m["val_map50"]))
            lrs.append(float(m["learning_rate"]))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, label="train", marker="o")
    axes[0].plot(epochs, val_loss, label="val", marker="o")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].set_title("Loss")

    axes[1].plot(epochs, map50, marker="o")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("mAP@0.5")
    axes[1].set_title("Validation mAP@0.5")

    axes[2].plot(epochs, lrs, marker="o")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("learning rate")
    axes[2].set_title("Learning rate")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
