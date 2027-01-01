"""Portable exports of OCR-detected regions without loading model weights."""

from __future__ import annotations

import io
import json
from collections.abc import Iterable
from typing import Protocol
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


class Region(Protocol):
    bbox: tuple[int, int, int, int]
    text: str


def export_regions(image: Image.Image, boxes: Iterable[Region]) -> bytes:
    """Return ZIP bytes containing one PNG crop per region and a UTF-8 manifest.

    The image must be in the same orientation and pixel space passed to OCR.
    The box right/bottom coordinates are exclusive, as in Pillow.crop.
    """
    width, height = image.size
    regions = []
    result = io.BytesIO()
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
        for index, box in enumerate(boxes, start=1):
            x1, y1, x2, y2 = box.bbox
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Region {index} is outside the source image or empty")
            path = f"regions/region_{index:04d}.png"
            crop = io.BytesIO()
            image.crop(box.bbox).save(crop, format="PNG")
            archive.writestr(path, crop.getvalue())
            regions.append({
                "index": index,
                "text": box.text,
                "bbox": list(box.bbox),
                "image": path,
            })

        manifest = {
            "schema_version": 1,
            "image_width": width,
            "image_height": height,
            "coordinate_space": "source_image_pixels",
            "box_format": "xyxy_right_bottom_exclusive",
            "regions": regions,
        }
        archive.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        )
    return result.getvalue()
