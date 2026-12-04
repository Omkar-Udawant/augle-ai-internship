#!/usr/bin/env python3
"""Phase 3: an agentic RAG auditor for the COCO dataset and training run.

The auditor has three layers:

1. **Ingestion** - COCO annotations, the JSONL training log and the run summary
   are turned into small, citation-friendly documents.
2. **Retrieval** - documents are embedded with Sentence-Transformers (or a
   deterministic hashing fallback) and stored in a local NumPy vector store.
3. **Agent** - an LLM (OpenAI or Anthropic) can call Python tools that compute
   exact statistics from the JSON.  An offline deterministic planner is
   included so the demo still runs in a fresh environment without API keys;
   it exercises the exact same retrieval and tool-calling code paths.

Examples
--------
    python llm_auditor.py build
    python llm_auditor.py ask "Find suspiciously small boxes"
    python llm_auditor.py demo --provider auto
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from tqdm import tqdm

from augle.coco_utils import dataset_stats, load_json, save_json

LOGGER = logging.getLogger("augle.auditor")
EMBEDDING_DIM = 384


# ---------------------------------------------------------------------------
# Document model and ingestion
# ---------------------------------------------------------------------------
@dataclass
class Document:
    """A retrievable chunk with provenance metadata."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedDocument:
    """A search hit with its cosine similarity."""

    document: Document
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.document.doc_id,
            "score": round(float(self.score), 6),
            "metadata": self.document.metadata,
            "text": self.document.text,
        }


def chunk_text(text: str, max_words: int = 170, overlap: int = 30) -> list[str]:
    """Split long text into overlapping word chunks."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _format_number(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def build_documents(
    annotations: dict[str, Any],
    metrics: list[dict[str, Any]] | None = None,
    summary: dict[str, Any] | None = None,
    validation: dict[str, Any] | None = None,
) -> list[Document]:
    """Create the RAG corpus from structured artifacts."""
    stats = dataset_stats(annotations)
    images = annotations.get("images", [])
    grouped: dict[int, list[dict[str, Any]]] = {}
    for annotation in annotations.get("annotations", []):
        grouped.setdefault(int(annotation["image_id"]), []).append(annotation)

    documents: list[Document] = []

    # 1. Dataset overview.
    licences: dict[str, int] = {}
    for image in images:
        licence = str(image.get("license", "Unknown"))
        licences[licence] = licences.get(licence, 0) + 1
    width_values = [float(image.get("width", 0)) for image in images]
    height_values = [float(image.get("height", 0)) for image in images]
    overview_text = (
        f"Dataset overview. The COCO file contains {stats['num_images']} images, "
        f"{stats['num_annotations']} bounding-box annotations and "
        f"{stats['num_categories']} categories. "
        f"Class counts: {stats['class_counts']}. "
        f"Images without annotations: {stats['images_without_annotations']}. "
        f"Annotations per image: {json.dumps(stats['annotations_per_image'])}. "
        f"Relative box area quantiles: {json.dumps(stats['box_area_relative'])}. "
        f"Extreme aspect-ratio boxes (>10): {stats['extreme_aspect_ratio_gt_10']}. "
        f"Tiny boxes (<0.5% of image area): {stats['tiny_boxes_relative_lt_0_005']}. "
        f"Image width range: {min(width_values):.0f}-{max(width_values):.0f} px; "
        f"height range: {min(height_values):.0f}-{max(height_values):.0f} px. "
        f"Licences: {json.dumps(licences)}. "
        "Annotations were produced zero-shot with Grounding DINO and converted to "
        "COCO xywh boxes."
    )
    documents.append(
        Document(
            doc_id="overview",
            text=overview_text,
            metadata={"type": "overview", "source": "annotations.json"},
        )
    )

    # 2. Class balance / annotation density.
    balance_text = (
        f"Class balance. Categories: {stats['class_counts']}. "
        f"Class imbalance ratio: {stats['class_imbalance_ratio']}. "
        f"Annotation density per image: {json.dumps(stats['annotations_per_image'])}. "
        "The dataset is single-class, so class imbalance is not applicable; "
        "image-level density is the relevant balance signal."
    )
    documents.append(
        Document(
            doc_id="class-balance",
            text=balance_text,
            metadata={"type": "class_balance"},
        )
    )

    # 3. Box-area distribution.
    area_text = (
        "Box-area statistics. "
        f"Relative area (fraction of image): {json.dumps(stats['box_area_relative'])}. "
        f"Pixel area: {json.dumps(stats['box_area_pixels'])}. "
        f"Aspect ratio: {json.dumps(stats['aspect_ratio'])}. "
        f"Count below 0.5% relative area: {stats['tiny_boxes_relative_lt_0_005']}. "
        f"Count with aspect ratio above 10: {stats['extreme_aspect_ratio_gt_10']}."
    )
    documents.append(
        Document(
            doc_id="box-area-stats",
            text=area_text,
            metadata={"type": "box_stats"},
        )
    )

    # 4. Suspicious boxes (the same logic as the tool, precomputed for RAG).
    suspicious = _collect_suspicious(annotations, 0.005, 10.0, limit=25)
    suspicious_text = (
        "Suspicious bounding boxes. "
        f"{suspicious['num_flagged']} of {suspicious['total_annotations']} boxes "
        f"({suspicious['fraction_flagged']:.2%}) are either smaller than 0.5% of "
        "the image area or have an aspect ratio above 10. Examples: "
        + "; ".join(
            f"image {item['image_id']} ({item['file_name']}) box "
            f"{item['bbox']} area {item['area_pct']:.4%} aspect "
            f"{item['aspect_ratio']:.2f}"
            for item in suspicious["examples"][:12]
        )
    )
    documents.append(
        Document(
            doc_id="suspicious-boxes",
            text=suspicious_text,
            metadata={"type": "suspicious_boxes"},
        )
    )

    # 5. Per-image documents (small, exact, and useful for image queries).
    for image in images:
        image_id = int(image["id"])
        image_annotations = grouped.get(image_id, [])
        parts = [
            f"Image {image_id}, file {image.get('file_name')}, "
            f"{image.get('width')}x{image.get('height')} px, "
            f"licence {image.get('license', 'Unknown')}, "
            f"source {image.get('source_url', '')}."
        ]
        if not image_annotations:
            parts.append("No annotations.")
        for annotation in image_annotations:
            x, y, width, height = (float(v) for v in annotation["bbox"])
            image_area = max(
                1.0, float(image.get("width", 1)) * float(image.get("height", 1))
            )
            area_pct = (width * height) / image_area
            aspect = max(width / max(height, 1e-6), height / max(width, 1e-6))
            parts.append(
                f"Annotation {annotation.get('id')}: bbox [{x:.1f}, {y:.1f}, "
                f"{width:.1f}, {height:.1f}], area {width * height:.1f} px "
                f"({area_pct:.4%} of image), aspect {aspect:.2f}, "
                f"confidence {annotation.get('score', 'n/a')}."
            )
        documents.append(
            Document(
                doc_id=f"image-{image_id}",
                text=" ".join(parts),
                metadata={
                    "type": "image",
                    "image_id": image_id,
                    "file_name": image.get("file_name"),
                },
            )
        )

    # 6. Training logs.
    if metrics:
        for entry in metrics:
            epoch = entry.get("epoch", len(documents))
            text = (
                f"Training epoch {int(epoch) + 1}. "
                f"Train loss {entry.get('train_loss')}, "
                f"objectness loss {entry.get('train_objectness')}, "
                f"box loss {entry.get('train_box')}, "
                f"validation loss {entry.get('val_loss')}, "
                f"validation mAP@0.5 {entry.get('val_map50')}, "
                f"precision {entry.get('val_precision')}, "
                f"recall {entry.get('val_recall')}, "
                f"learning rate {entry.get('learning_rate')}, "
                f"epoch time {entry.get('epoch_seconds')} s."
            )
            for index, chunk in enumerate(chunk_text(text)):
                documents.append(
                    Document(
                        doc_id=f"training-epoch-{int(epoch)}"
                        + (f"-{index}" if index else ""),
                        text=chunk,
                        metadata={"type": "training_epoch", "epoch": int(epoch)},
                    )
                )

    if summary:
        best = summary.get("best_metrics", {})
        test = summary.get("test_metrics", {})
        summary_text = (
            "Training run summary. "
            f"Device {summary.get('device')}, parameters {summary.get('parameter_count')}. "
            f"Best epoch {int(summary.get('best_epoch', -1)) + 1}, "
            f"best validation loss {summary.get('best_val_loss')}. "
            f"Best metrics: {json.dumps(best)}. "
            f"Final metrics: {json.dumps(summary.get('final_metrics', {}))}. "
            f"Held-out test metrics: {json.dumps(test)}. "
            f"Epochs completed {summary.get('epochs_completed')}, "
            f"elapsed {summary.get('elapsed_seconds')} s."
        )
        documents.append(
            Document(
                doc_id="training-summary",
                text=summary_text,
                metadata={"type": "training_summary"},
            )
        )

    # 7. Validation / quality report.
    if validation:
        validation_text = (
            "COCO validation report. "
            f"Valid: {validation.get('valid')}. "
            f"Errors: {json.dumps(validation.get('errors', [])[:20])}. "
            f"Warnings: {json.dumps(validation.get('warnings', [])[:20])}. "
            f"Statistics: {json.dumps(validation.get('stats', {}))}."
        )
        documents.append(
            Document(
                doc_id="validation-report",
                text=validation_text,
                metadata={"type": "validation"},
            )
        )

    # 8. Licence / provenance document.
    provenance_text = (
        "Dataset provenance and licences. Images were collected from Wikimedia "
        "Commons through a Playwright scraper. Each image retains its source "
        "title, description URL, artist and licence in annotations.json. "
        f"Licence counts: {json.dumps(licences)}. "
        "Users must preserve attribution when redistributing the images."
    )
    documents.append(
        Document(
            doc_id="provenance",
            text=provenance_text,
            metadata={"type": "provenance"},
        )
    )

    return documents


def _collect_suspicious(
    annotations: dict[str, Any],
    area_pct_threshold: float,
    aspect_ratio_threshold: float,
    limit: int = 20,
) -> dict[str, Any]:
    """Shared implementation for the tool and the precomputed RAG document."""
    image_by_id = {int(image["id"]): image for image in annotations.get("images", [])}
    flagged: list[dict[str, Any]] = []
    for annotation in annotations.get("annotations", []):
        image = image_by_id.get(int(annotation["image_id"]))
        if image is None:
            continue
        x, y, width, height = (float(value) for value in annotation["bbox"])
        image_area = max(1.0, float(image["width"]) * float(image["height"]))
        area_px = width * height
        area_pct = area_px / image_area
        aspect = max(width / max(height, 1e-6), height / max(width, 1e-6))
        if area_pct < area_pct_threshold or aspect > aspect_ratio_threshold:
            flagged.append(
                {
                    "image_id": int(annotation["image_id"]),
                    "file_name": image.get("file_name"),
                    "annotation_id": int(annotation["id"]),
                    "bbox": [round(value, 2) for value in annotation["bbox"]],
                    "area_px": round(area_px, 2),
                    "area_pct": round(area_pct, 6),
                    "aspect_ratio": round(aspect, 3),
                    "score": annotation.get("score"),
                    "reason": (
                        "small_area"
                        if area_pct < area_pct_threshold
                        else "extreme_aspect_ratio"
                    ),
                }
            )
    flagged.sort(key=lambda item: (item["area_pct"], -item["aspect_ratio"]))
    total = max(1, len(annotations.get("annotations", [])))
    return {
        "total_annotations": len(annotations.get("annotations", [])),
        "num_flagged": len(flagged),
        "fraction_flagged": len(flagged) / total,
        "area_pct_threshold": area_pct_threshold,
        "aspect_ratio_threshold": aspect_ratio_threshold,
        "small_count": sum(1 for item in flagged if item["reason"] == "small_area"),
        "extreme_aspect_count": sum(
            1 for item in flagged if item["reason"] == "extreme_aspect_ratio"
        ),
        "examples": flagged[: max(1, int(limit))],
    }


# ---------------------------------------------------------------------------
# Embeddings and vector store
# ---------------------------------------------------------------------------
class HashingEmbedder:
    """Deterministic offline fallback: signed hashing of word/char n-grams."""

    name = "hashing"

    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        self.dimension = int(dimension)

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"[a-z0-9_.%/-]+", text.lower())
        features = list(words)
        features.extend(
            f"{words[index]}::{words[index + 1]}" for index in range(len(words) - 1)
        )
        for word in words:
            padded = f"^{word}$"
            features.extend(
                padded[index : index + 3] for index in range(max(1, len(padded) - 2))
            )
        return features

    def encode(
        self, texts: Sequence[str], show_progress_bar: bool = False
    ) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        iterator = tqdm(texts, disable=not show_progress_bar, desc="embed")
        for row, text in enumerate(iterator):
            for feature in self._features(text):
                digest = hashlib.blake2b(
                    feature.encode("utf-8"), digest_size=8
                ).digest()
                value = int.from_bytes(digest, "little")
                index = value % self.dimension
                sign = 1.0 if (value >> 63) & 1 else -1.0
                vectors[row, index] += sign
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-8)


class SentenceTransformerEmbedder:
    """Dense semantic embeddings with all-MiniLM-L6-v2."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = f"sentence-transformer:{model_name}"
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def encode(
        self, texts: Sequence[str], show_progress_bar: bool = False
    ) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=32,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )


def make_embedder(name: str = "auto", device: str | None = None):
    """Instantiate an embedder, falling back to hashing if necessary."""
    if name == "hashing":
        return HashingEmbedder()
    if name in {"auto", "sentence-transformer"}:
        try:
            return SentenceTransformerEmbedder(device=device)
        except Exception as exc:
            if name == "sentence-transformer":
                raise
            LOGGER.warning(
                "Sentence-Transformer unavailable (%s); using hashing fallback", exc
            )
            return HashingEmbedder()
    raise ValueError(f"Unknown embedder: {name}")


@dataclass
class VectorStore:
    """Persistent cosine-similarity vector store backed by NumPy."""

    documents: list[Document]
    embeddings: np.ndarray
    meta: dict[str, Any]

    def __post_init__(self) -> None:
        if len(self.documents) != len(self.embeddings):
            raise ValueError("Document and embedding counts do not match")
        if self.embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2-D array")

    def search(
        self, query_embedding: np.ndarray, top_k: int = 6
    ) -> list[RetrievedDocument]:
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                f"Query dimension {query.shape[0]} does not match index "
                f"dimension {self.embeddings.shape[1]}"
            )
        scores = self.embeddings @ query
        top_k = max(1, min(int(top_k), len(scores)))
        indices = np.argpartition(-scores, top_k - 1)[:top_k]
        indices = indices[np.argsort(-scores[indices])]
        return [
            RetrievedDocument(self.documents[int(index)], float(scores[index]))
            for index in indices
        ]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings.astype(np.float32))
        with (directory / "documents.jsonl").open("w", encoding="utf-8") as handle:
            for document in self.documents:
                handle.write(json.dumps(document.to_dict(), ensure_ascii=False) + "\n")
        save_json(self.meta, directory / "meta.json")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        meta = load_json(directory / "meta.json")
        embeddings = np.load(directory / "embeddings.npy")
        documents: list[Document] = []
        with (directory / "documents.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    payload = json.loads(line)
                    documents.append(
                        Document(
                            doc_id=payload["doc_id"],
                            text=payload["text"],
                            metadata=payload.get("metadata", {}),
                        )
                    )
        return cls(documents=documents, embeddings=embeddings, meta=meta)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "dataset_overview",
            "description": (
                "Return exact dataset counts, categories, image dimensions, "
                "annotation density and licence information."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "box_area_stats",
            "description": (
                "Compute box-area quantiles, aspect-ratio statistics and "
                "histogram bins from the COCO annotations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "relative": {
                        "type": "boolean",
                        "description": "Use area as a fraction of image area.",
                        "default": True,
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_suspicious_boxes",
            "description": (
                "Find bounding boxes that are unusually small or have an "
                "extreme aspect ratio. Returns image ids, file names and "
                "the exact area percentages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "area_pct_threshold": {
                        "type": "number",
                        "description": "Flag boxes below this fraction of image area.",
                        "default": 0.005,
                    },
                    "aspect_ratio_threshold": {
                        "type": "number",
                        "description": "Flag boxes above this width/height ratio.",
                        "default": 10.0,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of examples to return.",
                        "default": 20,
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "class_balance",
            "description": (
                "Return per-class counts and image-level annotation-density "
                "balance statistics."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "training_summary",
            "description": (
                "Summarise training convergence, best epoch, overfitting gap "
                "and optionally return a metric time series."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": [
                            "train_loss",
                            "val_loss",
                            "val_map50",
                            "learning_rate",
                            "val_precision",
                            "val_recall",
                        ],
                        "description": "Optional metric series to return.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_image_annotations",
            "description": "Return all annotations and source metadata for one image id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_id": {
                        "type": "integer",
                        "description": "COCO image id.",
                    }
                },
                "required": ["image_id"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_NAMES = {spec["function"]["name"] for spec in TOOL_SPECS}


class AuditorTools:
    """Python functions exposed to the LLM as tools."""

    def __init__(
        self,
        annotations: dict[str, Any],
        metrics: list[dict[str, Any]],
        summary: dict[str, Any] | None = None,
        validation: dict[str, Any] | None = None,
    ) -> None:
        self.annotations = annotations
        self.metrics = metrics
        self.summary = summary or {}
        self.validation = validation or {}
        self.image_by_id = {
            int(image["id"]): image for image in annotations.get("images", [])
        }
        self.grouped: dict[int, list[dict[str, Any]]] = {}
        for annotation in annotations.get("annotations", []):
            self.grouped.setdefault(int(annotation["image_id"]), []).append(annotation)

    # -- individual tools -------------------------------------------------
    def dataset_overview(self) -> dict[str, Any]:
        stats = dataset_stats(self.annotations)
        images = self.annotations.get("images", [])
        licences: dict[str, int] = {}
        for image in images:
            licence = str(image.get("license", "Unknown"))
            licences[licence] = licences.get(licence, 0) + 1
        widths = [float(image.get("width", 0)) for image in images]
        heights = [float(image.get("height", 0)) for image in images]
        return {
            "num_images": stats["num_images"],
            "num_annotations": stats["num_annotations"],
            "categories": stats["class_counts"],
            "images_without_annotations": stats["images_without_annotations"],
            "annotations_per_image": stats["annotations_per_image"],
            "image_width": {
                "min": min(widths) if widths else 0,
                "max": max(widths) if widths else 0,
                "mean": float(np.mean(widths)) if widths else 0,
            },
            "image_height": {
                "min": min(heights) if heights else 0,
                "max": max(heights) if heights else 0,
                "mean": float(np.mean(heights)) if heights else 0,
            },
            "licences": licences,
            "validation_valid": self.validation.get("valid"),
            "validation_errors": self.validation.get("errors", [])[:10],
            "validation_warnings": self.validation.get("warnings", [])[:10],
        }

    def box_area_stats(self, relative: bool = True) -> dict[str, Any]:
        stats = dataset_stats(self.annotations)
        key = "box_area_relative" if relative else "box_area_pixels"
        quantiles = stats[key]
        bins = [0.0, 0.001, 0.005, 0.01, 0.05, 0.10, math.inf]
        labels = ["<0.1%", "0.1-0.5%", "0.5-1%", "1-5%", "5-10%", ">10%"]
        histogram = {label: 0 for label in labels}
        image_by_id = self.image_by_id
        for annotation in self.annotations.get("annotations", []):
            image = image_by_id.get(int(annotation["image_id"]))
            if image is None:
                continue
            x, y, width, height = (float(v) for v in annotation["bbox"])
            area_pct = (width * height) / max(
                1.0, float(image["width"]) * float(image["height"])
            )
            for index in range(len(bins) - 1):
                if bins[index] <= area_pct < bins[index + 1]:
                    histogram[labels[index]] += 1
                    break
        return {
            "relative": relative,
            "quantiles": quantiles,
            "histogram_relative": histogram,
            "tiny_boxes_relative_lt_0_005": stats["tiny_boxes_relative_lt_0_005"],
            "extreme_aspect_ratio_gt_10": stats["extreme_aspect_ratio_gt_10"],
            "aspect_ratio": stats["aspect_ratio"],
        }

    def find_suspicious_boxes(
        self,
        area_pct_threshold: float = 0.005,
        aspect_ratio_threshold: float = 10.0,
        limit: int = 20,
    ) -> dict[str, Any]:
        return _collect_suspicious(
            self.annotations,
            float(area_pct_threshold),
            float(aspect_ratio_threshold),
            int(limit),
        )

    def class_balance(self) -> dict[str, Any]:
        stats = dataset_stats(self.annotations)
        counts = {
            int(image["id"]): len(self.grouped.get(int(image["id"]), []))
            for image in self.annotations.get("images", [])
        }
        sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        return {
            "class_counts": stats["class_counts"],
            "class_imbalance_ratio": stats["class_imbalance_ratio"],
            "single_class": len(stats["class_counts"]) <= 1,
            "note": (
                "Only one class is present, so class imbalance is not "
                "applicable. Image-level density is reported instead."
                if len(stats["class_counts"]) <= 1
                else "Per-class counts are reported above."
            ),
            "annotation_density": stats["annotations_per_image"],
            "images_without_annotations": stats["images_without_annotations"],
            "densest_images": [
                {"image_id": image_id, "annotations": count}
                for image_id, count in sorted_counts[:5]
            ],
            "sparsest_images": [
                {"image_id": image_id, "annotations": count}
                for image_id, count in sorted_counts[-5:]
            ],
        }

    def training_summary(self, metric: str | None = None) -> dict[str, Any]:
        if not self.metrics:
            return {"error": "No training metrics were loaded."}
        best = min(self.metrics, key=lambda item: item.get("val_loss", math.inf))
        best_map = max(self.metrics, key=lambda item: item.get("val_map50", -math.inf))
        final = self.metrics[-1]
        first = self.metrics[0]
        train_drop = first.get("train_loss", 0.0) - final.get("train_loss", 0.0)
        val_drop = first.get("val_loss", 0.0) - final.get("val_loss", 0.0)
        gap = final.get("val_loss", 0.0) - final.get("train_loss", 0.0)
        best_val = best.get("val_loss", math.inf)
        overfitting = bool(
            final.get("val_loss", math.inf) > best_val + 0.01
            and final.get("train_loss", math.inf) < best.get("train_loss", math.inf)
        )
        response: dict[str, Any] = {
            "epochs": len(self.metrics),
            "best_epoch": (
                int((self.summary.get("best_metrics") or {}).get("epoch", -1)) + 1
                if self.summary.get("best_metrics")
                else int(best_map.get("epoch", -1)) + 1
            ),
            "best_val_loss": (self.summary.get("best_metrics") or {}).get(
                "val_loss", best.get("val_loss")
            ),
            "best_loss_epoch": int(best.get("epoch", -1)) + 1,
            "best_val_map50": best_map.get("val_map50"),
            "best_map_epoch": int(best_map.get("epoch", -1)) + 1,
            "final": final,
            "train_loss_drop": train_drop,
            "val_loss_drop": val_drop,
            "final_generalisation_gap": gap,
            "overfitting_signal": overfitting,
            "interpretation": (
                "Validation loss has started to rise while training loss "
                "continues to fall; early stopping should retain the best "
                "checkpoint."
                if overfitting
                else "Validation loss is not clearly diverging from training "
                "loss in the logged epochs."
            ),
        }
        if metric:
            if metric not in {
                "train_loss",
                "val_loss",
                "val_map50",
                "learning_rate",
                "val_precision",
                "val_recall",
            }:
                return {"error": f"Unknown metric: {metric}"}
            response["series"] = [
                {
                    "epoch": int(entry.get("epoch", index)) + 1,
                    "value": entry.get(metric),
                }
                for index, entry in enumerate(self.metrics)
            ]
        return response

    def get_image_annotations(self, image_id: int) -> dict[str, Any]:
        image = self.image_by_id.get(int(image_id))
        if image is None:
            return {"error": f"Image {image_id} not found."}
        annotations = self.grouped.get(int(image_id), [])
        image_area = max(1.0, float(image["width"]) * float(image["height"]))
        formatted = []
        for annotation in annotations[:50]:
            x, y, width, height = (float(v) for v in annotation["bbox"])
            formatted.append(
                {
                    "annotation_id": annotation.get("id"),
                    "bbox": annotation.get("bbox"),
                    "area_px": round(width * height, 2),
                    "area_pct": round(width * height / image_area, 6),
                    "aspect_ratio": round(
                        max(width / max(height, 1e-6), height / max(width, 1e-6)),
                        3,
                    ),
                    "score": annotation.get("score"),
                }
            )
        return {
            "image_id": int(image_id),
            "file_name": image.get("file_name"),
            "width": image.get("width"),
            "height": image.get("height"),
            "license": image.get("license"),
            "source_url": image.get("source_url"),
            "num_annotations": len(annotations),
            "annotations": formatted,
        }

    # -- dispatch ---------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        if name not in TOOL_NAMES:
            raise ValueError(f"Unknown tool: {name}")
        arguments = arguments or {}
        method: Callable[..., Any] = getattr(self, name)
        return method(**arguments)


# ---------------------------------------------------------------------------
# RAG agent
# ---------------------------------------------------------------------------
@dataclass
class AuditAnswer:
    question: str
    answer: str
    provider: str
    model: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Auditor:
    """Retrieval + tool-calling agent."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Any,
        tools: AuditorTools,
        provider: str = "auto",
        model: str | None = None,
        base_url: str | None = None,
        max_tool_rounds: int = 6,
        top_k: int = 6,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.tools = tools
        self.provider = self._resolve_provider(provider)
        self.model = model or os.getenv("AUGLE_LLM_MODEL") or self._default_model()
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.max_tool_rounds = int(max_tool_rounds)
        self.top_k = int(top_k)

    def _resolve_provider(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
            return "anthropic"
        return "offline"

    def _default_model(self) -> str:
        if self.provider == "openai":
            return os.getenv("AUGLE_OPENAI_MODEL", "gpt-4o-mini")
        if self.provider == "anthropic":
            return os.getenv("AUGLE_ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        return "deterministic-offline-planner"

    def retrieve(self, query: str) -> list[RetrievedDocument]:
        embedding = self.embedder.encode([query], show_progress_bar=False)[0]
        return self.store.search(embedding, top_k=self.top_k)

    def _context(self, retrieved: list[RetrievedDocument]) -> str:
        blocks = []
        for hit in retrieved:
            blocks.append(
                f"[{hit.document.doc_id}] (score {hit.score:.3f}) {hit.document.text}"
            )
        return "\n\n".join(blocks)

    def _system_prompt(self) -> str:
        return (
            "You are an expert ML data auditor for a computer-vision project. "
            "The project scraped robotic-arm images, auto-labelled them with "
            "Grounding DINO, and trained a custom PyTorch detector. "
            "Answer questions about dataset statistical health and training "
            "metrics.\n\n"
            "Rules:\n"
            "1. Use the provided tools for every exact count, area, ratio or "
            "metric. Never invent numbers.\n"
            "2. Use the retrieved context for qualitative evidence and cite "
            "document ids in square brackets, e.g. [overview].\n"
            "3. Call tools when they would make the answer more precise. "
            "Multiple tool calls are encouraged.\n"
            "4. Be concise and structured. State limitations honestly.\n"
            "5. If the data cannot answer the question, say so."
        )

    def _execute_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[Any, dict[str, Any]]:
        started = time.perf_counter()
        try:
            result = self.tools.call(name, arguments)
            error = None
        except Exception as exc:
            result = {"error": str(exc)}
            error = str(exc)
        trace = {
            "tool": name,
            "arguments": arguments,
            "result": result,
            "error": error,
            "seconds": round(time.perf_counter() - started, 4),
        }
        return result, trace

    # -- real LLM providers ----------------------------------------------
    def _answer_openai(
        self, question: str, retrieved: list[RetrievedDocument]
    ) -> AuditAnswer:
        from openai import OpenAI

        client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=self.base_url,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt()},
            {
                "role": "user",
                "content": (
                    f"Retrieved context:\n{self._context(retrieved)}\n\n"
                    f"Question: {question}"
                ),
            },
        ]
        traces: list[dict[str, Any]] = []
        for _ in range(self.max_tool_rounds):
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_SPECS,
                tool_choice="auto",
                temperature=0.0,
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return AuditAnswer(
                    question=question,
                    answer=message.content or "",
                    provider="openai",
                    model=self.model,
                    tool_calls=traces,
                    retrieved=[hit.to_dict() for hit in retrieved],
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in message.tool_calls
                    ],
                }
            )
            for call in message.tool_calls:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result, trace = self._execute_tool(call.function.name, arguments)
                traces.append(trace)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, default=str)[:12000],
                    }
                )
        return AuditAnswer(
            question=question,
            answer="The tool-call budget was exhausted before a final answer.",
            provider="openai",
            model=self.model,
            tool_calls=traces,
            retrieved=[hit.to_dict() for hit in retrieved],
        )

    def _answer_anthropic(
        self, question: str, retrieved: list[RetrievedDocument]
    ) -> AuditAnswer:
        import anthropic

        client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            auth_token=(
                os.getenv("ANTHROPIC_AUTH_TOKEN")
                if not os.getenv("ANTHROPIC_API_KEY")
                else None
            ),
            base_url=os.getenv("ANTHROPIC_BASE_URL") or None,
        )
        anthropic_tools = [
            {
                "name": spec["function"]["name"],
                "description": spec["function"]["description"],
                "input_schema": spec["function"]["parameters"],
            }
            for spec in TOOL_SPECS
        ]
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"Retrieved context:\n{self._context(retrieved)}\n\n"
                    f"Question: {question}"
                ),
            }
        ]
        traces: list[dict[str, Any]] = []
        for _ in range(self.max_tool_rounds):
            response = client.messages.create(
                model=self.model,
                max_tokens=1200,
                system=self._system_prompt(),
                messages=messages,
                tools=anthropic_tools,
            )
            assistant_blocks: list[dict[str, Any]] = []
            tool_uses = []
            text_parts = []
            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
                    assistant_blocks.append({"type": "text", "text": block.text})
                elif block.type == "tool_use":
                    tool_uses.append(block)
                    assistant_blocks.append(
                        {
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            "input": block.input,
                        }
                    )
            if not tool_uses:
                return AuditAnswer(
                    question=question,
                    answer="\n".join(text_parts),
                    provider="anthropic",
                    model=self.model,
                    tool_calls=traces,
                    retrieved=[hit.to_dict() for hit in retrieved],
                )
            messages.append({"role": "assistant", "content": assistant_blocks})
            tool_results = []
            for tool_use in tool_uses:
                result, trace = self._execute_tool(
                    tool_use.name, dict(tool_use.input or {})
                )
                traces.append(trace)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": json.dumps(result, default=str)[:12000],
                    }
                )
            messages.append({"role": "user", "content": tool_results})
        return AuditAnswer(
            question=question,
            answer="The tool-call budget was exhausted before a final answer.",
            provider="anthropic",
            model=self.model,
            tool_calls=traces,
            retrieved=[hit.to_dict() for hit in retrieved],
        )

    # -- deterministic fallback ------------------------------------------
    def _answer_offline(
        self, question: str, retrieved: list[RetrievedDocument]
    ) -> AuditAnswer:
        lower = question.lower()
        traces: list[dict[str, Any]] = []
        results: dict[str, Any] = {}

        def run(name: str, arguments: dict[str, Any] | None = None) -> Any:
            result, trace = self._execute_tool(name, arguments or {})
            traces.append(trace)
            results[name] = result
            return result

        wants_small = any(
            keyword in lower
            for keyword in [
                "small",
                "tiny",
                "suspicious",
                "outlier",
                "box area",
                "area distribution",
                "boxes",
            ]
        )
        wants_balance = any(
            keyword in lower
            for keyword in ["imbalance", "class", "category", "balance", "density"]
        )
        wants_training = any(
            keyword in lower
            for keyword in [
                "overfit",
                "training",
                "loss",
                "epoch",
                "converge",
                "map",
                "precision",
                "recall",
                "accuracy",
                "model",
            ]
        )
        wants_overview = any(
            keyword in lower
            for keyword in [
                "health",
                "overview",
                "summary",
                "dataset",
                "how many",
                "statistics",
                "stats",
            ]
        )
        image_match = re.search(r"\bimage\s+(\d+)\b", lower)
        if image_match:
            run("get_image_annotations", {"image_id": int(image_match.group(1))})

        if wants_small or wants_overview:
            run("box_area_stats", {"relative": True})
            run("find_suspicious_boxes", {"limit": 10})
        if wants_balance or wants_overview:
            run("class_balance")
        if wants_training or wants_overview:
            run("training_summary")
        if not results:
            run("dataset_overview")
            run("box_area_stats", {"relative": True})

        if "dataset_overview" not in results and wants_overview:
            run("dataset_overview")

        lines = [
            "**Offline deterministic audit.** No LLM API key was configured, so "
            "this answer was produced by the built-in planner using the same "
            "retrieval index and Python tools an LLM would call.",
            "",
        ]

        if "dataset_overview" in results:
            overview = results["dataset_overview"]
            lines.append(
                f"- Dataset: **{overview['num_images']} images**, "
                f"**{overview['num_annotations']} boxes**, "
                f"categories {overview['categories']}, "
                f"{overview['images_without_annotations']} images without boxes."
            )
            lines.append(
                f"- Image sizes: width {overview['image_width']['min']:.0f}-"
                f"{overview['image_width']['max']:.0f} px, height "
                f"{overview['image_height']['min']:.0f}-"
                f"{overview['image_height']['max']:.0f} px."
            )
        if "box_area_stats" in results:
            stats = results["box_area_stats"]
            quantiles = stats["quantiles"]
            lines.append(
                f"- Box area (relative): median "
                f"{quantiles.get('p50', 0):.4%}, p05 "
                f"{quantiles.get('p05', 0):.4%}, p95 "
                f"{quantiles.get('p95', 0):.4%}; "
                f"tiny (<0.5%): {stats['tiny_boxes_relative_lt_0_005']}, "
                f"extreme aspect (>10): {stats['extreme_aspect_ratio_gt_10']}."
            )
        if "find_suspicious_boxes" in results:
            suspicious = results["find_suspicious_boxes"]
            lines.append(
                f"- Suspicious boxes: **{suspicious['num_flagged']} / "
                f"{suspicious['total_annotations']}** "
                f"({suspicious['fraction_flagged']:.2%}) flagged. "
                f"Small-area: {suspicious['small_count']}, "
                f"extreme-aspect: {suspicious['extreme_aspect_count']}."
            )
            if suspicious["examples"]:
                lines.append("")
                lines.append("| Image | File | Area % | Aspect | Reason |")
                lines.append("|---:|---|---:|---:|---|")
                for item in suspicious["examples"][:8]:
                    lines.append(
                        f"| {item['image_id']} | {item['file_name']} | "
                        f"{item['area_pct']:.4%} | {item['aspect_ratio']:.2f} | "
                        f"{item['reason']} |"
                    )
        if "class_balance" in results:
            balance = results["class_balance"]
            lines.append(
                f"- Class balance: {balance['class_counts']}; "
                f"{balance['note']} Densest images: "
                f"{balance['densest_images'][:3]}."
            )
        if "training_summary" in results:
            training = results["training_summary"]
            if "error" in training:
                lines.append(f"- Training: {training['error']}")
            else:
                lines.append(
                    f"- Training: best epoch **{training['best_epoch']}** "
                    f"(val loss {training['best_val_loss']:.4f}, "
                    f"mAP@0.5 {training['best_val_map50']:.4f}); "
                    f"final train/val loss "
                    f"{training['final'].get('train_loss', 0):.4f}/"
                    f"{training['final'].get('val_loss', 0):.4f}; "
                    f"generalisation gap "
                    f"{training['final_generalisation_gap']:.4f}. "
                    f"{training['interpretation']}"
                )
        if "get_image_annotations" in results:
            image = results["get_image_annotations"]
            if "error" in image:
                lines.append(f"- {image['error']}")
            else:
                lines.append(
                    f"- Image {image['image_id']} ({image['file_name']}): "
                    f"{image['num_annotations']} annotations."
                )
                for annotation in image["annotations"][:5]:
                    lines.append(
                        f"  - box {annotation['bbox']}, area "
                        f"{annotation['area_pct']:.4%}, aspect "
                        f"{annotation['aspect_ratio']:.2f}, score "
                        f"{annotation['score']}."
                    )

        if retrieved:
            lines.append("")
            lines.append("**Retrieved evidence**")
            for hit in retrieved[:4]:
                snippet = hit.document.text[:320].replace("\n", " ")
                lines.append(
                    f"- [{hit.document.doc_id}] (score {hit.score:.3f}) {snippet}"
                )

        lines.append("")
        lines.append("**Tools used:** " + ", ".join(f"`{name}`" for name in results))
        return AuditAnswer(
            question=question,
            answer="\n".join(lines),
            provider="offline",
            model=self.model,
            tool_calls=traces,
            retrieved=[hit.to_dict() for hit in retrieved],
        )

    # -- public API -------------------------------------------------------
    def ask(self, question: str) -> AuditAnswer:
        retrieved = self.retrieve(question)
        try:
            if self.provider == "openai":
                return self._answer_openai(question, retrieved)
            if self.provider == "anthropic":
                return self._answer_anthropic(question, retrieved)
            return self._answer_offline(question, retrieved)
        except Exception as exc:
            LOGGER.exception("LLM provider failed; falling back to offline mode")
            fallback = self._answer_offline(question, retrieved)
            fallback.error = f"{type(exc).__name__}: {exc}"
            fallback.answer = (
                f"> Provider `{self.provider}` failed ({fallback.error}); "
                "using the deterministic fallback.\n\n" + fallback.answer
            )
            return fallback


# ---------------------------------------------------------------------------
# Index building / loading
# ---------------------------------------------------------------------------
def _latest_run(directory: Path = Path("runs")) -> Path | None:
    candidates = sorted(
        directory.glob("*/summary.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0].parent if candidates else None


def build_index(
    annotations_path: Path,
    metrics_path: Path | None,
    summary_path: Path | None,
    output_dir: Path,
    embedder_name: str = "auto",
    device: str | None = None,
) -> tuple[VectorStore, Any]:
    """Build and persist the RAG index."""
    annotations = load_json(annotations_path)
    metrics: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None

    if metrics_path and Path(metrics_path).exists():
        with Path(metrics_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    metrics.append(json.loads(line))
    if summary_path and Path(summary_path).exists():
        summary = load_json(summary_path)
    validation_path = Path(annotations_path).parent / "validation_report.json"
    if validation_path.exists():
        validation = load_json(validation_path)

    documents = build_documents(
        annotations, metrics=metrics, summary=summary, validation=validation
    )
    if not documents:
        raise RuntimeError("No documents were produced from the inputs")

    embedder = make_embedder(embedder_name, device=device)
    embeddings = embedder.encode(
        [document.text for document in documents], show_progress_bar=True
    )
    meta = {
        "embedder": embedder.name,
        "dimension": int(embeddings.shape[1]),
        "num_documents": len(documents),
        "annotations": str(annotations_path),
        "metrics": str(metrics_path) if metrics_path else None,
        "summary": str(summary_path) if summary_path else None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    store = VectorStore(documents=documents, embeddings=embeddings, meta=meta)
    store.save(output_dir)
    print(
        f"Indexed {len(documents)} documents with {embedder.name} "
        f"({embeddings.shape[1]} dims) -> {output_dir}"
    )
    return store, embedder


def load_index(
    index_dir: Path,
    embedder_name: str = "auto",
    device: str | None = None,
) -> tuple[VectorStore, Any]:
    """Load an index and the embedder that produced it."""
    store = VectorStore.load(index_dir)
    recorded = store.meta.get("embedder", "hashing")
    if embedder_name == "auto":
        if recorded.startswith("sentence-transformer"):
            embedder = SentenceTransformerEmbedder(
                recorded.split(":", 1)[1], device=device
            )
        else:
            embedder = HashingEmbedder(int(store.meta.get("dimension", EMBEDDING_DIM)))
    elif embedder_name == "hashing":
        if not recorded.startswith("hashing"):
            raise ValueError(
                "Index was built with a sentence-transformer; rebuild with "
                "--embedder hashing or load with --embedder auto"
            )
        embedder = HashingEmbedder(int(store.meta.get("dimension", EMBEDDING_DIM)))
    else:
        if not recorded.startswith("sentence-transformer"):
            raise ValueError(
                "Index was built with hashing; rebuild with the requested "
                "sentence-transformer embedder"
            )
        embedder = SentenceTransformerEmbedder(recorded.split(":", 1)[1], device=device)
    return store, embedder


# ---------------------------------------------------------------------------
# Demo / CLI
# ---------------------------------------------------------------------------
DEMO_QUESTIONS = [
    "Give me a statistical health check of the dataset: how many images and "
    "boxes are there, and what does the box-area distribution look like?",
    "Find suspiciously small bounding boxes and name the images they belong to.",
    "Is there any class imbalance or image-level annotation imbalance?",
    "Did the detector overfit? Compare training and validation loss across epochs.",
]


def _truncate_for_markdown(value: Any, limit: int = 1200) -> str:
    text = json.dumps(value, default=str, ensure_ascii=False)
    if len(text) > limit:
        return text[:limit] + " ..."
    return text


def write_demo(
    auditor: Auditor,
    questions: Sequence[str],
    output_path: Path,
    json_path: Path | None = None,
) -> list[AuditAnswer]:
    """Run the demo queries and write a readable transcript."""
    answers: list[AuditAnswer] = []
    lines = [
        "# LLM Data Auditor - Demo Run",
        "",
        f"- Provider: `{auditor.provider}`",
        f"- Model: `{auditor.model}`",
        f"- Index documents: {len(auditor.store.documents)}",
        f"- Embedder: `{auditor.store.meta.get('embedder')}`",
        "",
    ]
    for index, question in enumerate(questions, start=1):
        print(f"\n[{index}/{len(questions)}] {question}")
        answer = auditor.ask(question)
        answers.append(answer)
        lines.extend(
            [
                f"## Q{index}. {question}",
                "",
                answer.answer,
                "",
                "**Tool calls**",
                "",
            ]
        )
        if answer.tool_calls:
            for trace in answer.tool_calls:
                lines.append(
                    f"- `{trace['tool']}({json.dumps(trace['arguments'])})` "
                    f"-> `{_truncate_for_markdown(trace['result'])}`"
                )
        else:
            lines.append("- none")
        lines.append("")
        lines.append("**Retrieved documents**")
        for hit in answer.retrieved[:5]:
            lines.append(f"- `{hit['doc_id']}` (score {hit['score']:.3f})")
        lines.append("")
        if answer.error:
            lines.append(f"**Provider error:** `{answer.error}`")
            lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    if json_path:
        save_json([answer.to_dict() for answer in answers], json_path)
    print(f"Wrote demo transcript to {output_path}")
    return answers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Agentic RAG auditor for COCO annotations and training logs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser_ = subparsers.add_parser("build", help="Build the RAG index")
    build_parser_.add_argument(
        "--annotations", type=Path, default=Path("data/coco/annotations.json")
    )
    build_parser_.add_argument("--metrics", type=Path, default=None)
    build_parser_.add_argument("--summary", type=Path, default=None)
    build_parser_.add_argument(
        "--out", type=Path, default=Path("artifacts/auditor_index")
    )
    build_parser_.add_argument(
        "--embedder",
        choices=["auto", "sentence-transformer", "hashing"],
        default="auto",
    )
    build_parser_.add_argument("--device", default=None)

    ask_parser = subparsers.add_parser("ask", help="Ask one question")
    ask_parser.add_argument(
        "--index", type=Path, default=Path("artifacts/auditor_index")
    )
    ask_parser.add_argument("--question", required=True)
    ask_parser.add_argument(
        "--provider",
        choices=["auto", "openai", "anthropic", "offline"],
        default="auto",
    )
    ask_parser.add_argument("--model", default=None)
    ask_parser.add_argument("--base-url", default=None)
    ask_parser.add_argument("--top-k", type=int, default=6)
    ask_parser.add_argument(
        "--embedder",
        choices=["auto", "sentence-transformer", "hashing"],
        default="auto",
    )
    ask_parser.add_argument("--device", default=None)

    demo_parser = subparsers.add_parser("demo", help="Run the demo query suite")
    demo_parser.add_argument(
        "--index", type=Path, default=Path("artifacts/auditor_index")
    )
    demo_parser.add_argument(
        "--out", type=Path, default=Path("artifacts/auditor_demo.md")
    )
    demo_parser.add_argument(
        "--json-out", type=Path, default=Path("artifacts/auditor_demo.json")
    )
    demo_parser.add_argument(
        "--provider",
        choices=["auto", "openai", "anthropic", "offline"],
        default="auto",
    )
    demo_parser.add_argument("--model", default=None)
    demo_parser.add_argument("--base-url", default=None)
    demo_parser.add_argument("--top-k", type=int, default=6)
    demo_parser.add_argument(
        "--embedder",
        choices=["auto", "sentence-transformer", "hashing"],
        default="auto",
    )
    demo_parser.add_argument("--device", default=None)

    return parser


def _resolve_metrics_paths(
    metrics: Path | None, summary: Path | None
) -> tuple[Path | None, Path | None]:
    if metrics is None or summary is None:
        latest = _latest_run()
        if latest:
            metrics = metrics or (latest / "metrics.jsonl")
            summary = summary or (latest / "summary.json")
    return metrics, summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)

    if args.command == "build":
        metrics_path, summary_path = _resolve_metrics_paths(args.metrics, args.summary)
        build_index(
            annotations_path=args.annotations,
            metrics_path=metrics_path,
            summary_path=summary_path,
            output_dir=args.out,
            embedder_name=args.embedder,
            device=args.device,
        )
        return 0

    if args.command in {"ask", "demo"}:
        if not (args.index / "meta.json").exists():
            print(f"Index not found at {args.index}; building it first.")
            metrics_path, summary_path = _resolve_metrics_paths(None, None)
            build_index(
                annotations_path=Path("data/coco/annotations.json"),
                metrics_path=metrics_path,
                summary_path=summary_path,
                output_dir=args.index,
                embedder_name=args.embedder,
                device=args.device,
            )
        store, embedder = load_index(
            args.index, embedder_name=args.embedder, device=args.device
        )
        annotations = load_json(store.meta["annotations"])
        metrics: list[dict[str, Any]] = []
        if store.meta.get("metrics"):
            metrics_path = Path(store.meta["metrics"])
            if metrics_path.exists():
                with metrics_path.open("r", encoding="utf-8") as handle:
                    metrics = [json.loads(line) for line in handle if line.strip()]
        summary = None
        if store.meta.get("summary"):
            summary_path = Path(store.meta["summary"])
            if summary_path.exists():
                summary = load_json(summary_path)
        validation_path = (
            Path(store.meta["annotations"]).parent / "validation_report.json"
        )
        validation = load_json(validation_path) if validation_path.exists() else None
        tools = AuditorTools(annotations, metrics, summary, validation)
        auditor = Auditor(
            store,
            embedder,
            tools,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            top_k=args.top_k,
        )
        if args.command == "ask":
            answer = auditor.ask(args.question)
            print("\n" + answer.answer)
            if answer.tool_calls:
                print("\nTools used:")
                for trace in answer.tool_calls:
                    print(f"  - {trace['tool']}({trace['arguments']})")
            return 0
        write_demo(auditor, DEMO_QUESTIONS, args.out, args.json_out)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
