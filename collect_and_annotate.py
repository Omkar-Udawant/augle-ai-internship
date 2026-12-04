#!/usr/bin/env python3
"""Phase 1: Playwright collection and zero-shot annotation.

The scraper browses Wikimedia Commons with Playwright, resolves curated
category listings and per-file metadata through the MediaWiki API (using the
browser's request context), and downloads a 2048px rendition from Wikimedia's
thumbnail service.  Wikimedia is used because its files are explicitly
licensed and the renditions are large enough for a real vision pipeline.
Full-text search is also supported: pass a plain query instead of a
``Category:...`` name.

The annotator runs Grounding DINO (zero-shot) on every image and writes a
strict COCO JSON file.  Only detections above the configured confidence are
kept; images with no detections are recorded in the report and excluded from
the final dataset.

Examples
--------
    python collect_and_annotate.py scrape --out data/raw --target 240
    python collect_and_annotate.py annotate --raw data/raw --out data/coco
    python collect_and_annotate.py validate --annotations data/coco/annotations.json
    python collect_and_annotate.py run --out data --target 240
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import logging
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote, quote_plus, unquote

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from playwright.async_api import BrowserContext, async_playwright
from tqdm import tqdm

from augle.coco_utils import save_json, validate_coco
from augle.geometry import draw_boxes

LOGGER = logging.getLogger("augle.collect")

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
SEARCH_URL = (
    "https://commons.wikimedia.org/w/index.php"
    "?search={query}&title=Special%3ASearch&ns6=1&limit=100&offset={offset}"
)
USER_AGENT = (
    "AugleAI-Internship-DatasetCollector/1.0 "
    "(educational computer-vision dataset; contact: local-user)"
)
DEFAULT_QUERIES = [
    "Category:Industrial robots",
    "Category:KUKA robots",
    "Category:ABB robots",
    "Category:Welding robots",
    "Category:Robot arms",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
MAX_SIDE = 4096


# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------
@dataclass
class ManifestEntry:
    """One downloaded source image."""

    image_id: int
    title: str
    description_url: str
    original_url: str
    file_name: str
    width: int
    height: int
    license_name: str
    license_url: str
    artist: str
    credit: str
    query: str
    sha1: str
    bytes: int
    downloaded_at: str


def _slug_from_title(title: str) -> str:
    """Stable, filesystem-safe identifier for a Commons file title."""
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:16]
    stem = unquote(title.removeprefix("File:"))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    stem = stem[:48] or "image"
    return f"{digest}_{stem}"


def _strip_html(value: Any) -> str:
    """Flatten the small HTML snippets returned by extmetadata."""
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


async def _search_titles(
    context: BrowserContext,
    query: str,
    max_pages: int,
    delay: float,
) -> list[str]:
    """Return file titles from a server-rendered Commons search."""
    page = await context.new_page()
    titles: list[str] = []
    try:
        for page_index in range(max_pages):
            offset = page_index * 100
            url = SEARCH_URL.format(query=quote_plus(query), offset=offset)
            LOGGER.info("Searching %s (offset %d)", query, offset)
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            except Exception as exc:
                LOGGER.warning("Search page failed for %r: %s", query, exc)
                break

            links = await page.eval_on_selector_all(
                "li.mw-search-result .mw-search-result-heading a",
                "els => els.map(e => e.getAttribute('title') || e.textContent)",
            )
            page_titles = [str(link) for link in links if str(link).startswith("File:")]
            titles.extend(page_titles)
            if len(page_titles) < 20:
                break
            await asyncio.sleep(delay)
    finally:
        await page.close()
    return titles


async def _image_info(
    context: BrowserContext,
    title: str,
) -> dict[str, Any] | None:
    """Fetch imageinfo/extmetadata for one Commons file."""
    infos = await _fetch_image_infos(context, [title], delay=0.0)
    return infos.get(title)


def _parse_image_info(page: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one MediaWiki page object into a compact metadata dict."""
    if "imageinfo" not in page:
        return None
    info = page["imageinfo"][0]
    metadata = info.get("extmetadata", {})
    filename = str(page.get("title", "")).removeprefix("File:")
    # ``thumburl`` is the direct 2048px rendition on Wikimedia's thumbnail
    # CDN.  It is much less aggressively rate-limited than generating a
    # thumbnail through /w/thumb.php, which is kept as a fallback.
    thumb_url = str(info.get("thumburl") or "")
    if not thumb_url and filename:
        thumb_url = (
            f"https://commons.wikimedia.org/w/thumb.php?f={quote(filename)}&w=2048"
        )
    return {
        "title": page.get("title", ""),
        "description_url": info.get("descriptionurl", ""),
        "original_url": info.get("url", ""),
        "thumb_url": thumb_url,
        "width": int(info.get("width", 0)),
        "height": int(info.get("height", 0)),
        "mime": info.get("mime", ""),
        "sha1": info.get("sha1", ""),
        "license_name": _strip_html(metadata.get("LicenseShortName", {}).get("value"))
        or "Unknown",
        "license_url": _strip_html(metadata.get("LicenseUrl", {}).get("value")),
        "artist": _strip_html(metadata.get("Artist", {}).get("value")),
        "credit": _strip_html(metadata.get("Credit", {}).get("value")),
    }


async def _api_json(
    context: BrowserContext,
    params: dict[str, Any],
    delay: float = 0.4,
    attempts: int = 5,
) -> dict[str, Any] | None:
    """GET a MediaWiki API endpoint with retry/backoff and JSON decoding.

    Wikimedia answers bursts with HTTP 429 (sometimes as an HTML error page),
    so both transport errors and decode failures are retried.
    """
    for attempt in range(attempts):
        try:
            response = await context.request.get(
                COMMONS_API,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=60_000,
            )
        except Exception as exc:
            LOGGER.warning("API request failed (attempt %d): %s", attempt + 1, exc)
            await asyncio.sleep(2.0 * (attempt + 1))
            continue
        if response.ok:
            try:
                return await response.json()
            except Exception as exc:
                LOGGER.warning(
                    "API JSON decode failed (attempt %d): %s", attempt + 1, exc
                )
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
        if response.status in {429, 500, 502, 503, 504}:
            wait = min(30.0, 2.0 * (attempt + 1))
            LOGGER.warning("API HTTP %d; backing off %.1fs", response.status, wait)
            await asyncio.sleep(wait)
            continue
        LOGGER.warning("API HTTP %d; giving up on this request", response.status)
        return None
    return None


async def _category_titles(
    context: BrowserContext,
    category: str,
    max_pages: int = 3,
    delay: float = 0.5,
) -> list[str]:
    """List file titles in a Commons category via the MediaWiki API.

    Categories are curated, so they avoid the namesake noise of full-text
    search (e.g. footballers named Kuka).  Pagination uses ``cmcontinue``.
    """
    name = category.split(":", 1)[1].strip() if ":" in category else category.strip()
    titles: list[str] = []
    continuation: str | None = None
    for _ in range(max_pages):
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{name}",
            "cmtype": "file",
            "cmlimit": "500",
            "format": "json",
            "formatversion": "2",
        }
        if continuation:
            params["cmcontinue"] = continuation
        payload = await _api_json(context, params, delay=delay)
        if not payload:
            break
        for member in payload.get("query", {}).get("categorymembers", []):
            title = str(member.get("title", ""))
            if title.startswith("File:"):
                titles.append(title)
        continuation = payload.get("continue", {}).get("cmcontinue")
        if not continuation:
            break
        await asyncio.sleep(delay)
    return titles


async def _fetch_image_infos(
    context: BrowserContext,
    titles: Iterable[str],
    delay: float = 0.4,
) -> dict[str, dict[str, Any]]:
    """Batch imageinfo lookups (MediaWiki accepts up to 50 titles per call).

    Batching is important: one request per file gets rate-limited quickly on
    Wikimedia, which makes a 150-image scrape unreliable.
    """
    title_list = [title for title in titles if title]
    results: dict[str, dict[str, Any]] = {}
    for start in range(0, len(title_list), 40):
        chunk = title_list[start : start + 40]
        params = {
            "action": "query",
            "titles": "|".join(chunk),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata|sha1",
            "iiurlwidth": "2048",
            "format": "json",
            "formatversion": "2",
        }
        payload = await _api_json(context, params, delay=delay)
        if not payload:
            continue
        for page in payload.get("query", {}).get("pages", []):
            info = _parse_image_info(page)
            if info:
                results[info["title"]] = info
                results[info["title"].replace("_", " ")] = info
        if delay:
            await asyncio.sleep(delay)
    return results


async def _download_image(context: BrowserContext, url: str) -> bytes | None:
    """Download an image with retry/backoff for transient failures."""
    for attempt in range(3):
        try:
            response = await context.request.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=120_000,
            )
            if response.ok:
                return await response.body()
            if response.status in {429, 500, 502, 503, 504}:
                retry_after = response.headers.get("retry-after", "")
                try:
                    wait = min(30.0, max(2.0, float(retry_after)))
                except (TypeError, ValueError):
                    wait = 2.0 * (attempt + 1)
                LOGGER.warning(
                    "Download HTTP %d; backing off %.1fs", response.status, wait
                )
                await asyncio.sleep(wait)
                continue
            LOGGER.warning("Download HTTP %d", response.status)
            return None
        except Exception as exc:
            LOGGER.warning("Download attempt %d failed: %s", attempt + 1, exc)
            await asyncio.sleep(2.0 * (attempt + 1))
    return None


def _prepare_image(content: bytes, max_side: int = MAX_SIDE) -> Image.Image:
    """Decode bytes, flatten transparency and optionally downscale."""
    with Image.open(BytesIO(content)) as handle:
        image = ImageOps.exif_transpose(handle)
        image = image.convert("RGB")
        if max(image.size) > max_side:
            scale = max_side / max(image.size)
            new_size = (
                max(1, int(round(image.width * scale))),
                max(1, int(round(image.height * scale))),
            )
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        return image.copy()


async def scrape(
    out_dir: Path,
    target: int = 240,
    queries: Iterable[str] | None = None,
    max_pages_per_query: int = 3,
    min_width: int = 800,
    min_height: int = 600,
    delay: float = 0.25,
    headless: bool = True,
) -> list[ManifestEntry]:
    """Download high-resolution images and write ``manifest.jsonl``."""
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    existing: dict[str, ManifestEntry] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                entry = ManifestEntry(**json.loads(line))
                existing[entry.title] = entry
    LOGGER.info("Resuming with %d already downloaded images", len(existing))

    queries = list(queries or DEFAULT_QUERIES)
    entries = list(existing.values())
    seen_titles = set(existing)
    next_id = max((entry.image_id for entry in entries), default=0) + 1

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=headless,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = await browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1440, "height": 1000},
        )
        try:
            for query in queries:
                if len(entries) >= target:
                    break
                if query.lower().startswith("category:"):
                    titles = await _category_titles(
                        context, query, max_pages_per_query, delay
                    )
                else:
                    titles = await _search_titles(
                        context, query, max_pages_per_query, delay
                    )
                LOGGER.info("Query %r yielded %d candidate titles", query, len(titles))
                candidates = [title for title in titles if title not in seen_titles]
                infos = await _fetch_image_infos(context, candidates, delay=delay)
                LOGGER.info(
                    "Resolved metadata for %d/%d candidates",
                    len(infos),
                    len(candidates),
                )
                for title in tqdm(
                    candidates,
                    desc=f"scrape {query[:24]}",
                    unit="img",
                    disable=None,
                ):
                    if len(entries) >= target:
                        break
                    if title in seen_titles:
                        continue
                    info = infos.get(title)
                    if not info:
                        continue
                    seen_titles.add(title)
                    if info["width"] < min_width or info["height"] < min_height:
                        continue
                    if info["mime"] not in {
                        "image/jpeg",
                        "image/png",
                        "image/webp",
                        "image/tiff",
                    }:
                        continue
                    if not info["original_url"]:
                        continue

                    file_stem = _slug_from_title(info["title"])
                    file_name = f"{file_stem}.jpg"
                    destination = images_dir / file_name
                    if destination.exists():
                        continue

                    content = await _download_image(
                        context, info.get("thumb_url") or info["original_url"]
                    )
                    if content is None:
                        LOGGER.warning("Skipping %s: download failed", info["title"])
                        continue
                    try:
                        image = _prepare_image(content)
                        image.save(
                            destination,
                            format="JPEG",
                            quality=95,
                            subsampling=0,
                        )
                    except Exception as exc:
                        LOGGER.warning("Skipping %s: %s", info["title"], exc)
                        continue

                    entry = ManifestEntry(
                        image_id=next_id,
                        title=info["title"],
                        description_url=info["description_url"],
                        original_url=info["original_url"],
                        file_name=file_name,
                        width=int(image.width),
                        height=int(image.height),
                        license_name=info["license_name"],
                        license_url=info["license_url"],
                        artist=info["artist"],
                        credit=info["credit"],
                        query=query,
                        sha1=info["sha1"],
                        bytes=int(destination.stat().st_size),
                        downloaded_at=datetime.now(timezone.utc).isoformat(),
                    )
                    next_id += 1
                    entries.append(entry)
                    with manifest_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(asdict(entry), ensure_ascii=False) + "\n"
                        )
                    LOGGER.info(
                        "Downloaded %s (%dx%d, %s)",
                        entry.file_name,
                        entry.width,
                        entry.height,
                        entry.license_name,
                    )
                    await asyncio.sleep(delay)
        finally:
            await context.close()
            await browser.close()

    LOGGER.info("Scrape complete: %d images in %s", len(entries), images_dir)
    if len(entries) < target:
        LOGGER.warning(
            "Only %d/%d images downloaded; add queries or raise --max-pages-per-query",
            len(entries),
            target,
        )
    return entries


def load_manifest(raw_dir: Path) -> list[ManifestEntry]:
    """Load the manifest written by :func:`scrape`."""
    manifest_path = Path(raw_dir) / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run the scrape step first."
        )
    entries: list[ManifestEntry] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entries.append(ManifestEntry(**json.loads(line)))
    return entries


# ---------------------------------------------------------------------------
# Zero-shot annotation
# ---------------------------------------------------------------------------
def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_grounding_dino(model_id: str, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    LOGGER.info("Loading zero-shot detector %s on %s", model_id, device)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model.to(device)
    model.eval()
    return processor, model


def _detect(
    image: Image.Image,
    processor: Any,
    model: Any,
    device: torch.device,
    prompt: str,
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    min_box_area_pct: float,
    max_boxes: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run one image through Grounding DINO and post-process to xyxy boxes."""
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)

    result = processor.post_process_grounded_object_detection(
        outputs,
        inputs.get("input_ids"),
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]],
    )[0]

    boxes = result["boxes"].detach().cpu().numpy().astype(np.float32)
    scores = result["scores"].detach().cpu().numpy().astype(np.float32)
    labels = [str(label) for label in result.get("labels", [])]

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), scores, labels

    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, image.width)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, image.height)
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    image_area = float(image.width * image.height)
    keep = (
        (widths > 2)
        & (heights > 2)
        & ((widths * heights) / image_area >= min_box_area_pct)
    )
    boxes, scores = boxes[keep], scores[keep]
    labels = [label for label, flag in zip(labels, keep) if flag]

    if len(boxes) == 0:
        return boxes, scores, labels

    from augle.geometry import nms

    keep_indices = nms(boxes, scores, nms_threshold)[:max_boxes]
    return (
        boxes[keep_indices],
        scores[keep_indices],
        [labels[index] for index in keep_indices],
    )


def _write_previews(
    raw_dir: Path,
    annotations: dict[str, Any],
    out_dir: Path,
    count: int = 12,
) -> list[Path]:
    """Save annotated overlays and a contact sheet for the README."""
    preview_dir = out_dir / "annotation_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    image_by_id = {int(image["id"]): image for image in annotations["images"]}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for annotation in annotations["annotations"]:
        grouped.setdefault(int(annotation["image_id"]), []).append(annotation)

    image_ids = list(image_by_id)
    if len(image_ids) > count:
        # Spread the preview across the whole dataset so it shows the variety
        # of sources instead of the first photo series that was downloaded.
        step = len(image_ids) / count
        image_ids = [
            image_ids[min(len(image_ids) - 1, int(i * step))] for i in range(count)
        ]
    else:
        image_ids = image_ids[:count]

    paths: list[Path] = []
    for image_id in image_ids:
        image_info = image_by_id[image_id]
        path = raw_dir / "images" / image_info["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            continue
        boxes = np.array(
            [
                [
                    annotation["bbox"][0],
                    annotation["bbox"][1],
                    annotation["bbox"][0] + annotation["bbox"][2],
                    annotation["bbox"][1] + annotation["bbox"][3],
                ]
                for annotation in grouped.get(image_id, [])
            ],
            dtype=np.float32,
        )
        scores = [
            annotation.get("score", 1.0) for annotation in grouped.get(image_id, [])
        ]
        overlay = draw_boxes(image, boxes, scores=scores)
        overlay_path = preview_dir / f"{path.stem}_annotated.jpg"
        cv2.imwrite(str(overlay_path), overlay)
        paths.append(overlay_path)

    if paths:
        thumb_w, thumb_h = 480, 320
        cols = 3
        rows = math.ceil(min(len(paths), 12) / cols)
        sheet = np.full((rows * thumb_h, cols * thumb_w, 3), 32, dtype=np.uint8)
        for index, path in enumerate(paths[:12]):
            image = cv2.imread(str(path))
            if image is None:
                continue
            scale = min(thumb_w / image.shape[1], thumb_h / image.shape[0])
            resized = cv2.resize(
                image,
                (
                    max(1, int(image.shape[1] * scale)),
                    max(1, int(image.shape[0] * scale)),
                ),
            )
            row, col = divmod(index, cols)
            y = row * thumb_h + (thumb_h - resized.shape[0]) // 2
            x = col * thumb_w + (thumb_w - resized.shape[1]) // 2
            sheet[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        sheet_path = out_dir / "annotations_preview.jpg"
        cv2.imwrite(str(sheet_path), sheet)
        paths.append(sheet_path)
    return paths


def annotate(
    raw_dir: Path,
    out_dir: Path,
    model_id: str = "IDEA-Research/grounding-dino-tiny",
    prompt: str = "robotic arm.",
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
    nms_threshold: float = 0.5,
    min_box_area_pct: float = 0.001,
    max_boxes: int = 20,
    limit: int | None = None,
    device: str = "auto",
    min_images: int = 150,
    inference_size: int = 512,
    skip_validation: bool = False,
) -> dict[str, Any]:
    """Annotate all manifest images and write ``annotations.json``."""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = load_manifest(raw_dir)
    if limit is not None:
        entries = entries[:limit]
    if not entries:
        raise RuntimeError("No images in manifest; run the scrape step first")

    torch_device = _select_device(device)
    torch.set_num_threads(max(1, min(12, os.cpu_count() or 1)))
    processor, model = _load_grounding_dino(model_id, torch_device)
    processor.image_processor.size = {
        "shortest_edge": int(inference_size),
        "longest_edge": int(round(inference_size * 4 / 3)),
    }
    LOGGER.info("Grounding DINO inference size: %d px", inference_size)

    categories = [
        {
            "id": 1,
            "name": "robotic arm",
            "supercategory": "robot",
        }
    ]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    next_annotation_id = 1

    for entry in tqdm(entries, desc="annotate", unit="img"):
        path = raw_dir / "images" / entry.file_name
        if not path.exists():
            skipped.append({"file_name": entry.file_name, "reason": "missing file"})
            continue
        try:
            with Image.open(path) as handle:
                image = ImageOps.exif_transpose(handle).convert("RGB")
            boxes, scores, labels = _detect(
                image,
                processor,
                model,
                torch_device,
                prompt,
                box_threshold,
                text_threshold,
                nms_threshold,
                min_box_area_pct,
                max_boxes,
            )
        except Exception as exc:
            LOGGER.warning("Annotation failed for %s: %s", entry.file_name, exc)
            skipped.append({"file_name": entry.file_name, "reason": str(exc)})
            continue

        if len(boxes) == 0:
            skipped.append(
                {
                    "file_name": entry.file_name,
                    "reason": "no detections above threshold",
                }
            )
            continue

        image_id = int(entry.image_id)
        image_record = {
            "id": image_id,
            "file_name": entry.file_name,
            "width": int(entry.width),
            "height": int(entry.height),
            "license": entry.license_name,
            "license_url": entry.license_url,
            "artist": entry.artist,
            "source_title": entry.title,
            "source_url": entry.description_url,
        }
        image_annotations: list[dict[str, Any]] = []
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = (float(value) for value in box)
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width <= 1 or height <= 1:
                continue
            image_annotations.append(
                {
                    "id": next_annotation_id + len(image_annotations),
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [
                        round(x1, 2),
                        round(y1, 2),
                        round(width, 2),
                        round(height, 2),
                    ],
                    "area": round(width * height, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                    "score": round(float(score), 4),
                    "label": label,
                }
            )

        if not image_annotations:
            skipped.append(
                {
                    "file_name": entry.file_name,
                    "reason": "all detected boxes were degenerate",
                }
            )
            continue
        images.append(image_record)
        annotations.extend(image_annotations)
        next_annotation_id += len(image_annotations)

    licenses = {}
    for entry in entries:
        key = entry.license_name or "Unknown"
        licenses.setdefault(
            key,
            {
                "name": key,
                "url": entry.license_url,
            },
        )

    coco = {
        "info": {
            "description": (
                "Robotic-arm images collected from Wikimedia Commons and "
                "auto-labelled with Grounding DINO."
            ),
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "Augle AI internship submission",
            "date_created": datetime.now(timezone.utc).isoformat(),
            "source": "https://commons.wikimedia.org",
            "annotation_model": model_id,
            "prompt": prompt,
            "inference_size": inference_size,
            "box_threshold": box_threshold,
        },
        "licenses": list(licenses.values()),
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }

    annotations_path = out_dir / "annotations.json"
    save_json(coco, annotations_path)

    report: dict[str, Any] = {
        "annotation_model": model_id,
        "prompt": prompt,
        "thresholds": {
            "box": box_threshold,
            "text": text_threshold,
            "nms": nms_threshold,
            "min_box_area_pct": min_box_area_pct,
        },
        "manifest_images": len(entries),
        "annotated_images": len(images),
        "annotations": len(annotations),
        "skipped": skipped,
    }
    if not skip_validation:
        validation = validate_coco(
            coco,
            images_dir=raw_dir / "images",
            min_images=min_images,
            check_images=True,
        )
        report["validation"] = validation
        save_json(validation, out_dir / "validation_report.json")
        if not validation["valid"]:
            LOGGER.error(
                "COCO validation failed with %d errors", len(validation["errors"])
            )
            for error in validation["errors"][:20]:
                LOGGER.error("  - %s", error)
        elif len(images) < min_images:
            LOGGER.error(
                "Only %d images annotated (minimum %d). Scrape more images.",
                len(images),
                min_images,
            )

    save_json(report, out_dir / "annotation_report.json")
    preview_paths = _write_previews(raw_dir, coco, out_dir)
    LOGGER.info(
        "Wrote %d images / %d annotations to %s",
        len(images),
        len(annotations),
        annotations_path,
    )
    if preview_paths:
        LOGGER.info("Preview sheet: %s", preview_paths[-1])
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect and zero-shot annotate a robotic-arm dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scrape_parser = subparsers.add_parser(
        "scrape", help="Download images with Playwright"
    )
    scrape_parser.add_argument("--out", type=Path, default=Path("data/raw"))
    scrape_parser.add_argument("--target", type=int, default=240)
    scrape_parser.add_argument("--queries", nargs="+", default=None)
    scrape_parser.add_argument("--max-pages-per-query", type=int, default=3)
    scrape_parser.add_argument("--min-width", type=int, default=800)
    scrape_parser.add_argument("--min-height", type=int, default=600)
    scrape_parser.add_argument("--delay", type=float, default=0.25)
    scrape_parser.add_argument(
        "--headed", action="store_true", help="Show the browser window"
    )

    annotate_parser = subparsers.add_parser(
        "annotate", help="Run Grounding DINO and write COCO JSON"
    )
    annotate_parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    annotate_parser.add_argument("--out", type=Path, default=Path("data/coco"))
    annotate_parser.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    annotate_parser.add_argument(
        "--prompt",
        default="robotic arm.",
    )
    annotate_parser.add_argument("--box-threshold", type=float, default=0.25)
    annotate_parser.add_argument("--text-threshold", type=float, default=0.25)
    annotate_parser.add_argument("--nms-threshold", type=float, default=0.5)
    annotate_parser.add_argument("--min-box-area-pct", type=float, default=0.001)
    annotate_parser.add_argument("--max-boxes", type=int, default=20)
    annotate_parser.add_argument("--limit", type=int, default=None)
    annotate_parser.add_argument("--device", default="auto")
    annotate_parser.add_argument("--inference-size", type=int, default=512)
    annotate_parser.add_argument("--min-images", type=int, default=150)
    annotate_parser.add_argument("--skip-validation", action="store_true")

    validate_parser = subparsers.add_parser(
        "validate", help="Validate a COCO JSON file"
    )
    validate_parser.add_argument(
        "--annotations", type=Path, default=Path("data/coco/annotations.json")
    )
    validate_parser.add_argument("--images", type=Path, default=Path("data/raw/images"))
    validate_parser.add_argument("--min-images", type=int, default=150)

    run_parser = subparsers.add_parser("run", help="Scrape then annotate")
    run_parser.add_argument("--out", type=Path, default=Path("data"))
    run_parser.add_argument("--target", type=int, default=240)
    run_parser.add_argument("--queries", nargs="+", default=None)
    run_parser.add_argument("--max-pages-per-query", type=int, default=3)
    run_parser.add_argument("--min-images", type=int, default=150)
    run_parser.add_argument("--device", default="auto")
    run_parser.add_argument("--headed", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)

    if args.command == "scrape":
        asyncio.run(
            scrape(
                out_dir=args.out,
                target=args.target,
                queries=args.queries,
                max_pages_per_query=args.max_pages_per_query,
                min_width=args.min_width,
                min_height=args.min_height,
                delay=args.delay,
                headless=not args.headed,
            )
        )
        return 0

    if args.command == "annotate":
        report = annotate(
            raw_dir=args.raw,
            out_dir=args.out,
            model_id=args.model,
            prompt=args.prompt,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_threshold=args.nms_threshold,
            min_box_area_pct=args.min_box_area_pct,
            max_boxes=args.max_boxes,
            limit=args.limit,
            device=args.device,
            min_images=args.min_images,
            inference_size=args.inference_size,
            skip_validation=args.skip_validation,
        )
        validation = report.get("validation", {})
        return 0 if validation.get("valid", True) else 1

    if args.command == "validate":
        from augle.coco_utils import load_json

        annotations = load_json(args.annotations)
        report = validate_coco(
            annotations,
            images_dir=args.images,
            min_images=args.min_images,
            check_images=True,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1

    if args.command == "run":
        raw_dir = args.out / "raw"
        coco_dir = args.out / "coco"
        asyncio.run(
            scrape(
                out_dir=raw_dir,
                target=args.target,
                queries=args.queries,
                max_pages_per_query=args.max_pages_per_query,
                headless=not args.headed,
            )
        )
        report = annotate(
            raw_dir=raw_dir,
            out_dir=coco_dir,
            min_images=args.min_images,
            device=args.device,
        )
        validation = report.get("validation", {})
        return 0 if validation.get("valid", True) else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
