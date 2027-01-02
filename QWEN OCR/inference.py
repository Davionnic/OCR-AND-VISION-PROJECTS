"""Inference helpers for full-page OCR and text spotting.

Qwen2.5-VL emits bounding-box coordinates in the pixel space of the image
*after* the processor's smart-resize. To draw boxes on the original image we
rescale them using the actual resized dimensions (derived from
``image_grid_thw``).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from PIL import Image

import config
from model_loader import LoadedModel


@dataclass
class TextBox:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in ORIGINAL image pixels
    text: str


def _build_messages(image: Image.Image, prompt: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def _run(loaded: LoadedModel, image: Image.Image, prompt: str):
    """Run a single chat turn. Returns (generated_text, inputs)."""
    import torch
    from qwen_vl_utils import process_vision_info

    processor = loaded.processor
    model = loaded.model

    messages = _build_messages(image, prompt)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False
        )

    trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return output_text, inputs


def full_page_ocr(loaded: LoadedModel, image: Image.Image) -> str:
    """Return all text recognized in the image as a single string."""
    text, _ = _run(loaded, image, config.FULL_PAGE_OCR_PROMPT)
    return text.strip()


def _resized_dims(inputs) -> tuple[int, int]:
    """Compute (resized_width, resized_height) the model actually saw."""
    grid = inputs["image_grid_thw"][0].tolist()  # [t, h, w] in patches
    _, h, w = grid
    # Each patch is 14px; grid is already in patch units.
    return w * 14, h * 14


def _extract_json_array(text: str):
    """Pull the first JSON array out of the model output, tolerating fences."""
    decoder = json.JSONDecoder()

    def _scan(candidate: str):
        fallback = None
        pos = candidate.find("[")
        while pos != -1:
            try:
                obj, _ = decoder.raw_decode(candidate[pos:])
                if isinstance(obj, list):
                    if any(isinstance(item, dict) for item in obj):
                        return obj
                    if fallback is None:
                        fallback = obj
            except json.JSONDecodeError:
                pass
            pos = candidate.find("[", pos + 1)
        return fallback

    fenced_fallback = None
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE):
        found = _scan(match.group(1).strip())
        if found is not None:
            if any(isinstance(item, dict) for item in found):
                return found
            if fenced_fallback is None:
                fenced_fallback = found
    full_found = _scan(text)
    if full_found is not None and any(isinstance(item, dict) for item in full_found):
        return full_found
    return fenced_fallback if fenced_fallback is not None else full_found


def text_spotting(
    loaded: LoadedModel, image: Image.Image
) -> tuple[list[TextBox], str]:
    """Detect text with bounding boxes.

    Returns ``(boxes, raw_output)``. Boxes are rescaled to the ORIGINAL image
    coordinate space so they can be drawn directly on the uploaded image.
    """
    raw, inputs = _run(loaded, image, config.TEXT_SPOTTING_PROMPT)

    parsed = _extract_json_array(raw)
    if not parsed:
        return [], raw

    resized_w, resized_h = _resized_dims(inputs)
    orig_w, orig_h = image.size
    sx = orig_w / resized_w if resized_w else 1.0
    sy = orig_h / resized_h if resized_h else 1.0

    boxes: list[TextBox] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox_2d")
        if bbox is None:
            bbox = item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        if any(isinstance(v, bool) for v in bbox):
            continue
        try:
            coords = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in coords):
            continue
        x1, y1, x2, y2 = coords

        # Rescale from resized space to original pixels and clamp.
        x1, x2 = sorted((x1 * sx, x2 * sx))
        y1, y2 = sorted((y1 * sy, y2 * sy))
        ix1 = int(max(0, min(orig_w, x1)))
        ix2 = int(max(0, min(orig_w, x2)))
        iy1 = int(max(0, min(orig_h, y1)))
        iy2 = int(max(0, min(orig_h, y2)))
        if ix1 == ix2 or iy1 == iy2:
            continue

        raw_text = item.get("text_content")
        if raw_text is None:
            raw_text = item.get("text")
        text_content = str(raw_text if raw_text is not None else "").strip()
        boxes.append(
            TextBox(bbox=(ix1, iy1, ix2, iy2), text=text_content)
        )

    return boxes, raw
