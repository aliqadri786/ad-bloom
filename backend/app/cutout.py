import os
from functools import lru_cache
from typing import Optional

import numpy as np
from PIL import Image
from PIL import ImageOps
from scipy import ndimage as ndi
from rembg import new_session, remove

DEFAULT_REMBG_MODEL = "isnet-general-use"
FALLBACK_REMBG_MODEL = "u2net"
ALPHA_KEEP_THRESHOLD = 100
ALPHA_DROP_THRESHOLD = 35


@lru_cache(maxsize=4)
def get_session(model_name: Optional[str] = None) -> object:
    requested = (model_name or os.getenv("REMBG_MODEL") or DEFAULT_REMBG_MODEL).strip()
    fallback = (os.getenv("REMBG_FALLBACK_MODEL") or FALLBACK_REMBG_MODEL).strip()
    try:
        return new_session(requested)
    except Exception:
        return new_session(fallback)


def remove_background(
    image: Image.Image,
    session: Optional[object] = None,
    model_name: Optional[str] = None,
) -> Image.Image:
    active_session = session if session is not None else get_session(model_name)
    original_rgb = image.convert("RGB")
    cutout = remove(
        image,
        session=active_session,
        alpha_matting=False,
        post_process_mask=True,
    )
    alpha = np.asarray(cutout.convert("RGBA").getchannel("A"), dtype=np.uint8)
    mask_array = np.where(
        alpha > ALPHA_KEEP_THRESHOLD,
        255,
        np.where(alpha < ALPHA_DROP_THRESHOLD, 0, alpha),
    ).astype(np.uint8)
    # Remove tiny disconnected fragments (including USB/table debris) before
    # the product set is passed to the ad compositor.
    labeled, component_count = ndi.label(mask_array > 127)
    if component_count:
        component_sizes = ndi.sum(mask_array > 127, labeled, range(1, component_count + 1))
        max_component_size = float(component_sizes.max()) if len(component_sizes) else 0.0
        minimum_size = max(128.0, max_component_size * 0.025)
        keep_ids = [
            index + 1
            for index, size in enumerate(component_sizes)
            if float(size) >= minimum_size
        ]
        if keep_ids:
            mask_array = np.where(np.isin(labeled, keep_ids), mask_array, 0).astype(np.uint8)
    mask = Image.fromarray(mask_array, "L")

    result = original_rgb.copy()
    result.putalpha(mask)
    bbox = result.getchannel("A").getbbox()
    if bbox:
        pad = 4
        result = result.crop(
            (
                max(0, bbox[0] - pad),
                max(0, bbox[1] - pad),
                min(result.width, bbox[2] + pad),
                min(result.height, bbox[3] + pad),
            )
        )
    return result


def select_single_hero_cutout(
    cutout: Image.Image,
    raw_description: str = "",
) -> Image.Image:
    """Select one representative product unit when the source image is an assortment."""
    text = str(raw_description or "").lower()
    sells_single = any(
        hint in text
        for hint in (
            "single",
            "one at a time",
            "one piece",
            "not a pack",
            "not selling a pack",
        )
    )
    if not sells_single:
        return cutout

    rgba = cutout.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    labeled, component_count = ndi.label(alpha > 127)
    if component_count < 2:
        return rgba

    candidates = []
    canvas_h, canvas_w = alpha.shape
    for component_id in range(1, component_count + 1):
        ys, xs = np.where(labeled == component_id)
        if len(xs) < max(800, int(canvas_w * canvas_h * 0.004)):
            continue
        left, right = int(xs.min()), int(xs.max()) + 1
        top, bottom = int(ys.min()), int(ys.max()) + 1
        width = right - left
        height = bottom - top
        area = len(xs)
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        center_score = 1.0 - (
            abs(cx - canvas_w * 0.50) / max(1.0, canvas_w * 0.50)
            + abs(cy - canvas_h * 0.50) / max(1.0, canvas_h * 0.50)
        ) * 0.20
        candidates.append(
            (
                area * center_score,
                component_id,
                (left, top, right, bottom),
            )
        )

    if not candidates:
        return rgba

    _, _, box = max(candidates, key=lambda item: item[0])
    left, top, right, bottom = box
    pad = max(4, int(min(right - left, bottom - top) * 0.03))
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(rgba.width, right + pad)
    bottom = min(rgba.height, bottom + pad)
    isolated = rgba.crop((left, top, right, bottom))
    isolated = ImageOps.contain(isolated, (1000, 1000), Image.Resampling.LANCZOS)
    return isolated


def build_multi_angle_product_cutout(
    original_paths: list,
    session: Optional[object] = None,
) -> Image.Image:
    """Create one exact, cleaned multi-angle product collage from uploaded images."""
    cutouts: list[Image.Image] = []
    for path in original_paths[:4]:
        try:
            with Image.open(path) as source:
                cutout = remove_background(source.convert("RGBA"), session=session)
            if cutout.getchannel("A").getbbox():
                cutouts.append(cutout)
        except Exception:
            continue

    if not cutouts:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    if len(cutouts) == 1:
        return cutouts[0]

    count = len(cutouts)
    columns = 2 if count > 1 else 1
    rows = (count + columns - 1) // columns
    cell = 900
    canvas = Image.new("RGBA", (cell * columns, cell * rows), (0, 0, 0, 0))
    for index, cutout in enumerate(cutouts):
        padded = ImageOps.contain(cutout, (cell - 80, cell - 80), Image.Resampling.LANCZOS)
        x = (index % columns) * cell + (cell - padded.width) // 2
        y = (index // columns) * cell + (cell - padded.height) // 2
        canvas.alpha_composite(padded, (x, y))

    bbox = canvas.getchannel("A").getbbox()
    return canvas.crop(bbox) if bbox else canvas
