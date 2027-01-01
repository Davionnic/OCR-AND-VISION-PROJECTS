"""Qwen 2.5 VL OCR — Streamlit app.

Two modes:
  * Full Page OCR   — extract all text from an image.
  * Text Spotting   — detect text and draw bounding boxes.
"""

from __future__ import annotations

import hashlib
import io
import time

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from drawing import draw_boxes
from region_export import export_regions

st.set_page_config(
    page_title="Qwen 2.5 VL OCR",
    page_icon="\U0001F4C4",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def _get_model():
    # Imported lazily so the UI renders even before heavy deps load.
    from model_loader import load_model

    return load_model()


def _to_rgb_white_bg(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if (
        "A" in image.getbands()
        or image.mode == "PA"
        or "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return image.convert("RGB")


def _image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    _to_rgb_white_bg(image).save(buf, format="PNG")
    return buf.getvalue()


def sidebar() -> dict:
    with st.sidebar:
        st.header("Settings")
        st.caption(f"Model: `{config.MODEL_ID}`")

        mode = st.radio(
            "Mode",
            ["Full Page OCR", "Text Spotting"],
            help=(
                "Full Page OCR extracts all text. Text Spotting also returns "
                "bounding boxes drawn on the image."
            ),
        )

        st.divider()
        opts = {"mode": mode}
        if mode == "Text Spotting":
            opts["show_labels"] = st.checkbox("Show recognized text labels", True)
            opts["show_index"] = st.checkbox("Show box numbers", True)

        st.divider()
        if st.button("Load / warm up model", use_container_width=True):
            try:
                with st.spinner("Loading Qwen 2.5 VL weights… (first run downloads them)"):
                    _get_model()
                st.success("Model ready.")
            except Exception as exc:
                st.error(f"Failed to load the model: {exc}")

        return opts


def perform_ocr(loaded, image: Image.Image, mode: str) -> dict:
    """Compute one result; rendering and download reruns do not invoke the model."""
    from inference import full_page_ocr, text_spotting

    start = time.time()
    if mode == "Full Page OCR":
        with st.spinner("Reading text from the image…"):
            result = {"text": full_page_ocr(loaded, image)}
    else:
        with st.spinner("Detecting and locating text…"):
            boxes, raw = text_spotting(loaded, image)
            result = {"boxes": boxes, "raw": raw}
    result["elapsed"] = time.time() - start
    return result


def render_full_page_ocr(result: dict) -> None:
    text = result["text"]
    elapsed = result["elapsed"]
    st.success(f"Done in {elapsed:.1f}s")
    st.subheader("Extracted text")
    st.text_area("Result", value=text, height=400, label_visibility="collapsed")
    st.download_button(
        "Download .txt",
        data=text.encode("utf-8"),
        file_name="ocr_result.txt",
        mime="text/plain",
    )
    with st.expander("Markdown preview"):
        st.markdown(text)


def render_text_spotting(image: Image.Image, opts: dict, result: dict) -> None:
    boxes = result["boxes"]
    raw = result["raw"]
    elapsed = result["elapsed"]

    if not boxes:
        st.warning("No text boxes could be parsed from the model output.")
        with st.expander("Raw model output"):
            st.code(raw)
        return

    annotated = draw_boxes(
        image,
        boxes,
        show_labels=opts.get("show_labels", True),
        show_index=opts.get("show_index", True),
    )

    st.success(f"Found {len(boxes)} text region(s) in {elapsed:.1f}s")
    st.image(annotated, caption="Detected text", use_container_width=True)
    st.download_button(
        "Download annotated image",
        data=_image_to_png_bytes(annotated),
        file_name="text_spotting.png",
        mime="image/png",
    )

    st.download_button(
        "Download region crops + JSON (ZIP)",
        data=export_regions(image, boxes),
        file_name="text_regions.zip",
        mime="application/zip",
    )

    st.subheader("Detected text regions")
    st.dataframe(
        [
            {
                "#": i + 1,
                "text": b.text,
                "x1": b.bbox[0],
                "y1": b.bbox[1],
                "x2": b.bbox[2],
                "y2": b.bbox[3],
            }
            for i, b in enumerate(boxes)
        ],
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("Raw model output"):
        st.code(raw)


def main() -> None:
    st.title("\U0001F4C4 Qwen 2.5 VL OCR")
    st.caption(
        "Extract and locate text in images using the Qwen 2.5 Vision-Language model."
    )

    opts = sidebar()

    uploaded = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tiff"],
    )

    if uploaded is None:
        st.session_state.pop("ocr_result", None)
        st.info("Upload an image to get started, or warm up the model from the sidebar.")
        return

    # Invalidate stale results before decoding a different upload or mode.
    key = (hashlib.sha256(uploaded.getvalue()).hexdigest(), opts["mode"])
    cached = st.session_state.get("ocr_result")
    if cached is not None and cached["key"] != key:
        st.session_state.pop("ocr_result", None)

    try:
        image = _to_rgb_white_bg(Image.open(uploaded))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("Input image")
        st.image(image, use_container_width=True)

    with right:
        st.subheader("Results")
        if st.button("Run OCR", type="primary", use_container_width=True):
            st.session_state.pop("ocr_result", None)
            try:
                loaded = _get_model()
            except Exception as exc:  # surface load errors nicely
                st.error(f"Failed to load the model: {exc}")
                return

            try:
                result = perform_ocr(loaded, image, opts["mode"])
                st.session_state["ocr_result"] = {"key": key, "result": result}
            except Exception as exc:
                st.error(f"OCR failed: {exc}")
                return

        cached = st.session_state.get("ocr_result")
        if cached is not None:
            result = cached["result"]
            if opts["mode"] == "Full Page OCR":
                render_full_page_ocr(result)
            else:
                render_text_spotting(image, opts, result)
        else:
            st.info("Click **Run OCR** to process the image.")


if __name__ == "__main__":
    main()
