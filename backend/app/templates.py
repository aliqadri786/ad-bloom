from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .imaging import contrast_ratio, sharpen_final_rgb

FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"

FONT_FILES = {
    "sans_bold": "NimbusSans-Bold.otf",
    "sans": "NimbusSans-Regular.otf",
    "narrow_bold": "NimbusSansNarrow-Bold.otf",
    "serif": "DejaVuSerif.ttf",
    "serif_bold": "DejaVuSerif-Bold.ttf",
    "dejavu": "DejaVuSans.ttf",
    "dejavu_bold": "DejaVuSans-Bold.ttf",
    "arabic": "NotoNaskhArabic.ttf",
    "arabic_bold": "NotoNaskhArabic.ttf",
}

TEMPLATE_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "luxury": {
        "label": "Luxury",
        "description": "Dark editorial stage with gold accents and reflection.",
    },
    "premium_studio": {
        "label": "Premium Studio",
        "description": "Warm studio backdrop, pedestal, and magazine typography.",
    },
    "minimalist": {
        "label": "Minimalist",
        "description": "Clean whitespace, restrained type, and gallery framing.",
    },
    "ecommerce": {
        "label": "Modern E-commerce",
        "description": "Clear product stage with an info card, price, and CTA.",
    },
    "bold_promo": {
        "label": "Bold Promotional",
        "description": "High-contrast offer layout with oversized price energy.",
    },
    "seasonal": {
        "label": "Seasonal Campaign",
        "description": "Rich celebratory palette, ornaments, and framed elegance.",
    },
    "social": {
        "label": "Social Media",
        "description": "Vibrant gradient, playful shapes, and thumb-stopping type.",
    },
    "lifestyle": {
        "label": "Premium Lifestyle",
        "description": "Natural editorial scene with warm light and depth.",
    },
}

TEMPLATE_ALIASES = {
    "auto": None,
    "sale": "bold_promo",
    "festive": "seasonal",
    "minimal": "minimalist",
    "outdoor": "lifestyle",
}

TEMPLATE_KEYS = tuple(TEMPLATE_DEFINITIONS.keys())


def _dedupe_badge(badge: str, discount: str) -> str:
    if not badge or not discount:
        return badge
    badge_key = re.sub(r"[^a-z0-9]+", "", badge.lower())
    discount_key = re.sub(r"[^a-z0-9]+", "", discount.lower())
    if badge_key and discount_key and (badge_key == discount_key or discount_key in badge_key):
        return ""
    return badge


def normalize_template_key(style: str, analysis: Optional[Dict[str, Any]] = None) -> str:
    raw = (style or "auto").strip().lower()
    if raw in TEMPLATE_DEFINITIONS:
        return raw
    if raw in TEMPLATE_ALIASES and TEMPLATE_ALIASES[raw]:
        return str(TEMPLATE_ALIASES[raw])
    product_type = ""
    if isinstance(analysis, dict):
        product_type = str(analysis.get("product_type") or "").lower()
    luxury_hints = ("watch", "jewel", "perfume", "fragrance", "ring", "necklace", "bracelet", "sunglass", "luxury")
    if any(hint in product_type for hint in luxury_hints):
        return "luxury"
    return "premium_studio"


def _has_arabic(text: str) -> bool:
    return any(0x0600 <= ord(char) <= 0x06FF for char in text)


def _font(family: str, size: int, text: str = "") -> ImageFont.ImageFont:
    key = family
    arabic_bold = False
    if _has_arabic(text):
        arabic_bold = family.endswith("_bold") or family == "serif_bold"
        key = "arabic_bold" if arabic_bold else "arabic"
    filename = FONT_FILES.get(key, FONT_FILES["sans"])
    path = FONT_DIR / filename
    try:
        font = ImageFont.truetype(str(path), max(6, int(size)))
        if arabic_bold:
            try:
                font.set_variation_by_name("Bold")
            except (OSError, AttributeError, ValueError):
                pass
        return font
    except OSError:
        try:
            return ImageFont.truetype(
                "DejaVuSans-Bold.ttf" if "bold" in key else "DejaVuSans.ttf",
                max(6, int(size)),
            )
        except OSError:
            return ImageFont.load_default()


def _measure(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> float:
    if not text:
        return 0.0
    try:
        if _has_arabic(text):
            return float(draw.textlength(text, font=font, direction="rtl", language="ur"))
        return float(draw.textlength(text, font=font))
    except Exception:
        return float(draw.textlength(text, font=font))


def _draw_line(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, ...],
    stroke_width: int = 0,
    stroke_fill: Optional[Tuple[int, ...]] = None,
) -> None:
    kwargs: Dict[str, Any] = {"font": font, "fill": fill, "anchor": "mm"}
    if stroke_width and stroke_fill:
        kwargs["stroke_width"] = stroke_width
        kwargs["stroke_fill"] = stroke_fill
    try:
        if _has_arabic(text):
            kwargs["direction"] = "rtl"
            kwargs["language"] = "ur"
        draw.text(xy, text, **kwargs)
    except Exception:
        draw.text(xy, text, font=font, fill=fill, anchor="mm")


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: float,
    max_lines: int,
    allow_truncate: bool = False,
) -> Optional[List[str]]:
    paragraphs = [part.strip() for part in text.splitlines() if part.strip()]
    if not paragraphs:
        return None
    lines: List[str] = []
    for paragraph in paragraphs:
        if " | " in paragraph and _measure(draw, paragraph, font) > max_width:
            parts = [part.strip() for part in paragraph.split(" | ") if part.strip()]
            if len(parts) == 2 and len(lines) + 2 <= max_lines:
                separator_lines = [f"{parts[0]} |", parts[1]]
                if all(_measure(draw, line, font) <= max_width for line in separator_lines):
                    lines.extend(separator_lines)
                    continue
        words = paragraph.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if not current or _measure(draw, candidate, font) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
            if len(lines) > max_lines:
                return None
        if current:
            lines.append(current)
        if len(lines) > max_lines:
            return None
    for line in lines:
        if _measure(draw, line, font) > max_width + 0.5:
            if not allow_truncate:
                return None
            while len(line) > 2 and _measure(draw, f"{line.rstrip()}…", font) > max_width:
                line = line[:-1].rstrip()
            if len(lines) <= max_lines:
                index = lines.index(line) if line in lines else 0
                lines[index] = f"{line}…"
    if len(lines) > max_lines:
        if not allow_truncate:
            return None
        lines = lines[:max_lines]
        last = lines[-1].rstrip()
        while len(last) > 2 and _measure(draw, f"{last}…", font) > max_width:
            last = last[:-1].rstrip()
        lines[-1] = f"{last}…"
    return lines


def _layout_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    family: str,
    max_width: float,
    max_height: float,
    start_size: int,
    min_size: int,
    max_lines: int,
    line_spacing: float = 1.1,
    uppercase: bool = False,
) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"[ \t]+", " ", (text or "").strip())
    if not cleaned:
        return None
    if uppercase and not _has_arabic(cleaned):
        cleaned = cleaned.upper()
    start = max(8, int(start_size))
    floor = max(8, int(min_size))
    chosen: Optional[Dict[str, Any]] = None
    for size in range(start, floor - 1, -1):
        font = _font(family, size, cleaned)
        lines = _wrap_text(draw, cleaned, font, max_width, max_lines, allow_truncate=False)
        if not lines:
            continue
        line_height = max(size * line_spacing, size * 0.92)
        total = line_height * len(lines)
        if total <= max_height:
            chosen = {
                "lines": lines,
                "font": font,
                "size": size,
                "line_height": line_height,
                "total_height": total,
                "widths": [_measure(draw, line, font) for line in lines],
                "family": family,
            }
            break
    if chosen is None:
        size = floor
        font = _font(family, size, cleaned)
        lines = _wrap_text(draw, cleaned, font, max_width, max_lines, allow_truncate=True)
        if not lines:
            return None
        line_height = max(size * line_spacing, size * 0.92)
        chosen = {
            "lines": lines,
            "font": font,
            "size": size,
            "line_height": line_height,
            "total_height": line_height * len(lines),
            "widths": [_measure(draw, line, font) for line in lines],
            "family": family,
        }
    return chosen


def _draw_text_block(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    family: str,
    max_width: float,
    max_height: float,
    start_size: int,
    min_size: int,
    max_lines: int,
    x: float,
    y: float,
    width: float,
    align: str,
    fill: Tuple[int, int, int],
    role: str,
    text_boxes: List[Dict[str, Any]],
    bg_color: Tuple[int, int, int],
    uppercase: bool = False,
    line_spacing: float = 1.1,
    stroke_width: int = 0,
    stroke_fill: Optional[Tuple[int, int, int]] = None,
) -> float:
    layout = _layout_text(
        draw,
        text,
        family,
        max_width,
        max_height,
        start_size,
        min_size,
        max_lines,
        line_spacing=line_spacing,
        uppercase=uppercase,
    )
    if layout is None:
        return 0.0
    region_left = x
    region_right = x + width
    min_x = float("inf")
    max_x = float("-inf")
    for index, (line, line_width) in enumerate(zip(layout["lines"], layout["widths"])):
        if align == "left":
            center_x = region_left + line_width / 2.0
        elif align == "right":
            center_x = region_right - line_width / 2.0
        else:
            center_x = region_left + width / 2.0
        center_y = y + index * layout["line_height"] + layout["line_height"] / 2.0
        _draw_line(
            draw,
            (center_x, center_y),
            line,
            layout["font"],
            fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        min_x = min(min_x, center_x - line_width / 2.0)
        max_x = max(max_x, center_x + line_width / 2.0)
    actual_box = (
        max(0, int(round(min_x))),
        max(0, int(round(y))),
        min(draw._image.width if hasattr(draw, "_image") else int(region_right), int(round(max_x))),
        int(round(y + layout["total_height"])),
    )
    text_boxes.append(
        {
            "role": role,
            "text": " ".join(layout["lines"]),
            "box": list(actual_box),
            "color": list(fill),
            "background": list(bg_color),
            "contrast_ratio": round(contrast_ratio(fill, bg_color), 2),
            "font_size": layout["size"],
        }
    )
    return float(layout["total_height"])


def _format_amount(value: Any) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return str(value)
    if amount.is_integer():
        return f"{amount:,.0f}"
    return f"{amount:,.2f}".rstrip("0").rstrip(".")


def _price_texts(pricing: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if not isinstance(pricing, dict):
        return "", ""
    discounted = pricing.get("discounted_price")
    original = pricing.get("original_price")
    main_value = discounted if discounted is not None else original
    if main_value is None:
        return "", ""
    currency = str(pricing.get("currency") or "").strip()
    main = f"{currency} {_format_amount(main_value)}".strip()
    old = ""
    if original is not None and discounted is not None and float(original) > float(discounted):
        old = f"{currency} {_format_amount(original)}".strip()
    return main, old


def _gradient_array(
    width: int,
    height: int,
    top: Tuple[int, int, int],
    bottom: Tuple[int, int, int],
    *,
    radial_center: Optional[Tuple[float, float]] = None,
    radial_color: Optional[Tuple[int, int, int]] = None,
    radial_strength: float = 0.0,
    radial_radius: float = 0.65,
    vignette: float = 0.18,
    grain: float = 1.6,
    seed: int = 7,
) -> np.ndarray:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top_arr = np.array(top, dtype=np.float32)[None, None, :]
    bottom_arr = np.array(bottom, dtype=np.float32)[None, None, :]
    arr = top_arr * (1.0 - y) + bottom_arr * y
    arr = np.repeat(arr, width, axis=1).astype(np.float32)

    if radial_center is not None and radial_color is not None and radial_strength > 0:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        cx = radial_center[0] * width
        cy = radial_center[1] * height
        dist = np.sqrt(((xx - cx) / max(1.0, width)) ** 2 + ((yy - cy) / max(1.0, height)) ** 2)
        falloff = np.clip(1.0 - dist / max(0.05, radial_radius), 0.0, 1.0) ** 2
        glow = falloff[:, :, None] * np.array(radial_color, dtype=np.float32)[None, None, :] * radial_strength
        arr = arr + glow

    if vignette > 0:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx / max(1, width) - 0.5) * 2.0
        ny = (yy / max(1, height) - 0.5) * 2.0
        edge = np.clip((nx * nx + ny * ny) * 0.5, 0.0, 1.0)
        arr = arr * (1.0 - edge[:, :, None] * vignette)

    if grain > 0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, grain, size=(height, width, 1)).astype(np.float32)
        arr = arr + noise

    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def _gradient_image(*args: Any, **kwargs: Any) -> Image.Image:
    return Image.fromarray(_gradient_array(*args, **kwargs), "RGB")


def _add_bokeh(
    canvas: Image.Image,
    colors: Sequence[Tuple[int, int, int]],
    *,
    count: int = 18,
    seed: int = 4,
    max_radius: float = 0.08,
    alpha_range: Tuple[int, int] = (18, 55),
) -> Image.Image:
    width, height = canvas.size
    rng = random.Random(seed)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    base = min(width, height)
    for _ in range(count):
        radius = rng.uniform(base * 0.012, base * max_radius)
        cx = rng.uniform(-0.05, 1.05) * width
        cy = rng.uniform(-0.05, 1.05) * height
        color = rng.choice(colors)
        alpha = rng.randint(alpha_range[0], alpha_range[1])
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(color[0], color[1], color[2], alpha),
        )
    overlay = overlay.filter(ImageFilter.GaussianBlur(max(4, int(base * 0.035))))
    return Image.alpha_composite(canvas.convert("RGBA"), overlay)


def _fit_cover(image: Image.Image, width: int, height: int) -> Image.Image:
    rgb = image.convert("RGB")
    scale = max(width / max(1, rgb.width), height / max(1, rgb.height))
    new_w = max(1, int(round(rgb.width * scale)))
    new_h = max(1, int(round(rgb.height * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _fit_contain(image: Image.Image, box: Tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = box
    max_w = max(1, right - left)
    max_h = max(1, bottom - top)
    scale = min(max_w / max(1, image.width), max_h / max(1, image.height))
    new_size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _rounded_panel(
    canvas: Image.Image,
    box: Tuple[int, int, int, int],
    radius: int,
    fill: Tuple[int, int, int, int],
    outline: Optional[Tuple[int, int, int, int]] = None,
    outline_width: int = 0,
    shadow: bool = False,
) -> Image.Image:
    if shadow:
        left, top, right, bottom = box
        shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow_layer)
        offset = max(4, int(min(canvas.size) * 0.012))
        shadow_draw.rounded_rectangle(
            [left, top + offset, right, bottom + offset],
            radius=radius,
            fill=(0, 0, 0, 70),
        )
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(max(4, offset)))
        canvas = Image.alpha_composite(canvas, shadow_layer)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=outline_width)
    return Image.alpha_composite(canvas, layer)


def _draw_badge_pill(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: Tuple[int, int],
    *,
    max_width: int,
    height: int,
    fill: Tuple[int, int, int],
    fg: Tuple[int, int, int],
    role: str,
    text_boxes: List[Dict[str, Any]],
    align_right: bool = False,
    align: Optional[str] = None,
    min_font: int = 12,
    outline: Optional[Tuple[int, int, int]] = None,
) -> Tuple[int, int, int, int]:
    if not text.strip():
        return (xy[0], xy[1], xy[0], xy[1])
    font_size = max(min_font, int(height * 0.42))
    font = _font("sans_bold", font_size, text)
    label = text.strip() if _has_arabic(text) else text.strip().upper()
    width = int(_measure(draw, label, font)) + int(height * 0.85)
    while width > max_width and font_size > min_font:
        font_size -= 1
        font = _font("sans_bold", font_size, text)
        width = int(_measure(draw, label, font)) + int(height * 0.85)
    width = min(width, max_width)
    horizontal = align or ("right" if align_right else "left")
    if horizontal == "right":
        left = xy[0] - width
    elif horizontal == "center":
        left = xy[0] - width // 2
    else:
        left = xy[0]
    top = xy[1]
    box = (left, top, left + width, top + height)
    radius = min(height // 2, int(height * 0.32))
    draw.rounded_rectangle(
        box,
        radius=radius,
        fill=fill,
        outline=outline,
        width=2 if outline else 0,
    )
    _draw_line(draw, (left + width / 2.0, top + height / 2.0), label, font, fg)
    text_boxes.append(
        {
            "role": role,
            "text": label,
            "box": list(box),
            "color": list(fg),
            "background": list(fill),
            "contrast_ratio": round(contrast_ratio(fg, fill), 2),
            "font_size": font_size,
        }
    )
    return box


def _paste_product(
    canvas: Image.Image,
    cutout: Image.Image,
    box: Tuple[int, int, int, int],
    *,
    shadow_opacity: int = 110,
    shadow_blur: float = 24.0,
    shadow_offset: Tuple[int, int] = (0, 20),
    reflection: bool = False,
    reflection_opacity: float = 0.18,
    floor_shadow: bool = False,
    floor_color: Tuple[int, int, int] = (0, 0, 0),
    anchor_bottom: bool = False,
) -> Tuple[Image.Image, List[int]]:
    left, top, right, bottom = box
    max_w = max(1, right - left)
    max_h = max(1, bottom - top)
    product = cutout.convert("RGBA")
    scale = min(max_w / max(1, product.width), max_h / max(1, product.height))
    new_w = max(1, int(round(product.width * scale)))
    new_h = max(1, int(round(product.height * scale)))
    product = product.resize((new_w, new_h), Image.Resampling.LANCZOS)
    prod_x = left + (max_w - new_w) // 2
    prod_y = bottom - new_h if anchor_bottom else top + (max_h - new_h) // 2

    base = canvas.convert("RGBA")

    if floor_shadow:
        floor_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        floor_draw = ImageDraw.Draw(floor_layer)
        base_min = min(base.size)
        ellipse_w = int(new_w * 0.82)
        cx = prod_x + new_w // 2
        cy = prod_y + new_h
        wide_h = max(16, int(new_h * 0.13))
        floor_draw.ellipse(
            [cx - ellipse_w // 2, cy - wide_h / 2, cx + ellipse_w // 2, cy + wide_h / 2],
            fill=(floor_color[0], floor_color[1], floor_color[2], min(135, shadow_opacity)),
        )
        floor_layer = floor_layer.filter(ImageFilter.GaussianBlur(26))
        base = Image.alpha_composite(base, floor_layer)

        contact_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        contact_draw = ImageDraw.Draw(contact_layer)
        contact_w = int(new_w * 0.62)
        contact_h = max(8, int(new_h * 0.045))
        contact_draw.ellipse(
            [cx - contact_w // 2, cy - contact_h / 2, cx + contact_w / 2, cy + contact_h / 2],
            fill=(floor_color[0], floor_color[1], floor_color[2], min(190, shadow_opacity + 40)),
        )
        contact_layer = contact_layer.filter(ImageFilter.GaussianBlur(6))
        base = Image.alpha_composite(base, contact_layer)

    if reflection:
        gap = max(2, int(new_h * 0.012))
        max_reflection_h = max(10, int(new_h * 0.42))
        available = base.height - (prod_y + new_h + gap)
        ref_h = min(max_reflection_h, available)
        if ref_h > 12:
            flipped = product.transpose(Image.Transpose.FLIP_TOP_BOTTOM).crop((0, 0, product.width, ref_h))
            alpha = np.asarray(flipped.getchannel("A"), dtype=np.float32)
            fade = np.linspace(reflection_opacity, 0.0, ref_h, dtype=np.float32)[:, None]
            alpha = np.clip(alpha * fade, 0.0, 255.0).astype(np.uint8)
            flipped.putalpha(Image.fromarray(alpha, "L"))
            reflection_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            reflection_layer.paste(flipped, (prod_x, prod_y + new_h + gap), flipped)
            reflection_layer = reflection_layer.filter(ImageFilter.GaussianBlur(1.2))
            base = Image.alpha_composite(base, reflection_layer)

    if shadow_opacity > 0:
        alpha_mask = product.getchannel("A")
        shadow = Image.new("RGBA", product.size, (0, 0, 0, shadow_opacity))
        shadow.putalpha(alpha_mask.point(lambda value: int(value * shadow_opacity / 255.0)))
        shadow_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        shadow_layer.paste(shadow, (prod_x + shadow_offset[0], prod_y + shadow_offset[1]), shadow)
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(shadow_blur))
        base = Image.alpha_composite(base, shadow_layer)

    base.paste(product, (prod_x, prod_y), product)
    return base, [prod_x, prod_y, prod_x + new_w, prod_y + new_h]


def _place_logo_or_brand(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    logo: Optional[Image.Image],
    brand: str,
    box: Tuple[int, int, int, int],
    *,
    fill: Tuple[int, int, int],
    text_boxes: List[Dict[str, Any]],
    bg_color: Tuple[int, int, int],
    align: str = "left",
    font_family: str = "sans_bold",
) -> Optional[List[int]]:
    left, top, right, bottom = box
    if logo is not None:
        fitted = _fit_contain(logo.convert("RGBA"), (left, top, right, bottom))
        if align == "right":
            px = right - fitted.width
        elif align == "center":
            px = left + (right - left - fitted.width) // 2
        else:
            px = left
        py = top + (bottom - top - fitted.height) // 2
        layer = canvas.convert("RGBA")
        layer.paste(fitted, (px, py), fitted)
        canvas.paste(layer.convert(canvas.mode))
        return [px, py, px + fitted.width, py + fitted.height]
    if not brand.strip():
        return None
    text = brand.strip() if _has_arabic(brand) else brand.strip().upper()
    font_size = max(12, int((bottom - top) * 0.72))
    font = _font(font_family, font_size, text)
    width = _measure(draw, text, font)
    while width > (right - left) and font_size > 11:
        font_size -= 1
        font = _font(font_family, font_size, text)
        width = _measure(draw, text, font)
    if align == "right":
        cx = right - width / 2.0
    elif align == "center":
        cx = left + (right - left) / 2.0
    else:
        cx = left + width / 2.0
    cy = top + (bottom - top) / 2.0
    _draw_line(draw, (cx, cy), text, font, fill)
    actual_left = int(cx - width / 2)
    actual_box = [actual_left, top, int(cx + width / 2), bottom]
    text_boxes.append(
        {
            "role": "brand",
            "text": text,
            "box": actual_box,
            "color": list(fill),
            "background": list(bg_color),
            "contrast_ratio": round(contrast_ratio(fill, bg_color), 2),
            "font_size": font_size,
        }
    )
    return actual_box


def _draw_price_row(
    draw: ImageDraw.ImageDraw,
    pricing: Optional[Dict[str, Any]],
    *,
    x: float,
    y: float,
    width: float,
    max_height: float,
    align: str,
    main_color: Tuple[int, int, int],
    old_color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int],
    text_boxes: List[Dict[str, Any]],
    min_size: int = 18,
) -> float:
    main_text, old_text = _price_texts(pricing)
    if not main_text:
        return 0.0
    font_size = max(min_size, int(max_height * 0.7))
    font = _font("sans_bold", font_size, main_text)
    old_font = _font("sans", max(10, int(font_size * 0.52)), old_text)
    main_w = _measure(draw, main_text, font)
    old_w = _measure(draw, old_text, old_font) if old_text else 0.0
    gap = max(8, font_size * 0.35) if old_text else 0.0
    total = main_w + gap + old_w
    while total > width and font_size > min_size:
        font_size -= 1
        font = _font("sans_bold", font_size, main_text)
        old_font = _font("sans", max(10, int(font_size * 0.52)), old_text)
        main_w = _measure(draw, main_text, font)
        old_w = _measure(draw, old_text, old_font) if old_text else 0.0
        total = main_w + gap + old_w
    if align == "center":
        start_x = x + (width - total) / 2.0
    elif align == "right":
        start_x = x + width - total
    else:
        start_x = x
    cy = y + max_height * 0.45
    main_cx = start_x + main_w / 2.0
    _draw_line(draw, (main_cx, cy), main_text, font, main_color)
    text_boxes.append(
        {
            "role": "price",
            "text": main_text,
            "box": [
                int(start_x),
                int(y),
                int(start_x + main_w),
                int(y + max_height * 0.8),
            ],
            "color": list(main_color),
            "background": list(bg_color),
            "contrast_ratio": round(contrast_ratio(main_color, bg_color), 2),
            "font_size": font_size,
        }
    )
    if old_text:
        old_x = start_x + main_w + gap
        old_cy = cy + font_size * 0.06
        _draw_line(draw, (old_x + old_w / 2.0, old_cy), old_text, old_font, old_color)
        draw.line(
            [(old_x, old_cy), (old_x + old_w, old_cy)],
            fill=old_color,
            width=max(1, int(font_size * 0.055)),
        )
        text_boxes.append(
            {
                "role": "original_price",
                "text": old_text,
                "box": [
                    int(old_x),
                    int(y + max_height * 0.2),
                    int(old_x + old_w),
                    int(y + max_height * 0.72),
                ],
                "color": list(old_color),
                "background": list(bg_color),
                "contrast_ratio": round(contrast_ratio(old_color, bg_color), 2),
                "font_size": max(10, int(font_size * 0.52)),
            }
        )
    return max_height * 0.85


def _draw_cta(
    draw: ImageDraw.ImageDraw,
    cta: str,
    *,
    x: float,
    y: float,
    max_width: float,
    height: float,
    align: str,
    fill: Tuple[int, int, int],
    fg: Tuple[int, int, int],
    text_boxes: List[Dict[str, Any]],
    outline: Optional[Tuple[int, int, int]] = None,
    uppercase: bool = True,
) -> List[int]:
    label = cta.strip()
    if not label:
        return []
    if uppercase and not _has_arabic(label):
        label = label.upper()
    font_size = max(13, int(height * 0.42))
    font = _font("sans_bold", font_size, label)
    text_w = _measure(draw, label, font)
    width = min(max_width, text_w + height * 1.05)
    left = x + (max_width - width) / 2.0 if align == "center" else (x + max_width - width if align == "right" else x)
    box = (int(left), int(y), int(left + width), int(y + height))
    radius = int(height * 0.28) if height < 100 else int(height / 2)
    draw.rounded_rectangle(
        box,
        radius=radius,
        fill=fill,
        outline=outline,
        width=2 if outline else 0,
    )
    _draw_line(draw, (box[0] + width / 2.0, box[1] + height / 2.0), label, font, fg)
    text_boxes.append(
        {
            "role": "cta",
            "text": label,
            "box": list(box),
            "color": list(fg),
            "background": list(fill),
            "contrast_ratio": round(contrast_ratio(fg, fill), 2),
            "font_size": font_size,
        }
    )
    return list(box)


def _apply_scrim(
    canvas: Image.Image,
    *,
    side: str,
    color: Tuple[int, int, int] = (0, 0, 0),
    strength: int = 190,
    start: float = 0.45,
) -> Image.Image:
    width, height = canvas.size
    overlay = np.zeros((height, width, 4), dtype=np.float32)
    overlay[:, :, 0] = color[0]
    overlay[:, :, 1] = color[1]
    overlay[:, :, 2] = color[2]
    if side == "bottom":
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        ramp = np.clip((ys - start) / max(0.01, 1.0 - start), 0.0, 1.0) ** 1.25
        overlay[:, :, 3] = ramp * strength
    elif side == "right":
        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        ramp = np.clip((xs - start) / max(0.01, 1.0 - start), 0.0, 1.0) ** 1.2
        overlay[:, :, 3] = ramp * strength
    elif side == "left":
        xs = np.linspace(1.0, 0.0, width, dtype=np.float32)[None, :]
        ramp = np.clip((xs - start) / max(0.01, 1.0 - start), 0.0, 1.0) ** 1.2
        overlay[:, :, 3] = ramp * strength
    else:
        overlay[:, :, 3] = strength
    layer = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), "RGBA")
    return Image.alpha_composite(canvas.convert("RGBA"), layer)


def _orientation(width: int, height: int) -> str:
    if width > height * 1.12:
        return "landscape"
    if height > width * 1.12:
        return "portrait"
    return "square"


def _layout_metrics(
    width: int,
    height: int,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    orientation = _orientation(width, height)
    base = min(width, height)
    margin = max(28, int(base * 0.055))
    if orientation == "landscape":
        product_box = (
            int(width * 0.055),
            int(height * 0.12),
            int(width * 0.57),
            int(height * 0.88),
        )
        text_x = int(width * 0.61)
        text_right = width - margin
        content_box = (text_x, int(height * 0.10), text_right, height - int(height * 0.09))
    else:
        if orientation == "portrait":
            product_top = int(height * 0.085)
            product_bottom = int(height * 0.59)
            text_top = int(height * 0.615)
            text_bottom = int(height * 0.935)
        else:
            product_top = int(height * 0.075)
            product_bottom = int(height * 0.585)
            text_top = int(height * 0.615)
            text_bottom = int(height * 0.945)
        product_box = (
            int(width * 0.12),
            product_top,
            int(width * 0.88),
            product_bottom,
        )
        content_box = (margin, text_top, width - margin, text_bottom)

    opts = options or {}
    try:
        scale = max(0.70, min(1.15, float(opts.get("product_scale", 1.0))))
    except (TypeError, ValueError):
        scale = 1.0
    position = str(opts.get("product_position") or "auto").strip().lower()
    left, top, right, bottom = [int(value) for value in product_box]
    if abs(scale - 1.0) > 0.001:
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        new_w = max(40, int((right - left) * scale))
        new_h = max(40, int((bottom - top) * scale))
        left = int(round(cx - new_w / 2.0))
        right = left + new_w
        top = int(round(cy - new_h / 2.0))
        bottom = top + new_h

    gap = max(12, int(base * 0.02))
    allowed_left = margin
    allowed_right = (content_box[0] - gap) if orientation == "landscape" else (width - margin)
    allowed_top = margin
    allowed_bottom = (height - margin) if orientation == "landscape" else (content_box[1] - gap)

    if right - left > allowed_right - allowed_left:
        new_w = allowed_right - allowed_left
        cx = (left + right) / 2.0
        left = int(round(cx - new_w / 2.0))
        right = left + new_w
    if bottom - top > allowed_bottom - allowed_top:
        new_h = allowed_bottom - allowed_top
        cy = (top + bottom) / 2.0
        top = int(round(cy - new_h / 2.0))
        bottom = top + new_h

    if position == "left":
        shift = allowed_left - left
        left += shift
        right += shift
    elif position == "right":
        target_right = allowed_right if orientation == "landscape" else width - margin
        shift = target_right - right
        left += shift
        right += shift
    elif position == "top":
        shift = allowed_top - top
        top += shift
        bottom += shift
    elif position == "bottom":
        shift = allowed_bottom - bottom
        top += shift
        bottom += shift
    elif position == "center":
        target_cx = (allowed_left + allowed_right) / 2.0
        shift = int(round(target_cx - (left + right) / 2.0))
        left += shift
        right += shift
        target_cy = (allowed_top + allowed_bottom) / 2.0
        shift_y = int(round(target_cy - (top + bottom) / 2.0))
        top += shift_y
        bottom += shift_y

    left = max(0, min(width - 40, left))
    right = max(left + 40, min(width, right))
    top = max(0, min(height - 40, top))
    bottom = max(top + 40, min(height, bottom))
    if orientation != "landscape":
        half_w = (right - left) * 0.5
        if left < margin:
            left = margin
            right = min(width - margin, int(left + half_w * 2))
        if right > width - margin:
            right = width - margin
            left = max(margin, int(right - half_w * 2))
    product_box = (left, top, right, bottom)
    return {
        "orientation": orientation,
        "base": base,
        "margin": margin,
        "product_box": product_box,
        "content_box": content_box,
    }


def _palette(template: str, accent_override: Optional[Tuple[int, int, int]] = None) -> Dict[str, Tuple[int, int, int]]:
    palettes: Dict[str, Dict[str, Tuple[int, int, int]]] = {
        "luxury": {
            "bg_top": (16, 15, 18),
            "bg_bottom": (42, 33, 23),
            "glow": (201, 164, 88),
            "accent": (214, 177, 94),
            "accent_2": (244, 224, 166),
            "text": (247, 242, 231),
            "muted": (176, 164, 143),
            "panel": (16, 15, 18),
            "panel_text": (247, 242, 231),
            "badge_bg": (214, 177, 94),
            "badge_fg": (20, 16, 10),
            "cta_bg": (214, 177, 94),
            "cta_fg": (20, 16, 10),
        },
        "premium_studio": {
            "bg_top": (235, 229, 219),
            "bg_bottom": (176, 165, 150),
            "glow": (255, 249, 238),
            "accent": (109, 84, 58),
            "accent_2": (151, 121, 86),
            "text": (30, 27, 23),
            "muted": (95, 86, 75),
            "panel": (246, 242, 235),
            "panel_text": (30, 27, 23),
            "badge_bg": (31, 27, 22),
            "badge_fg": (246, 240, 229),
            "cta_bg": (31, 27, 22),
            "cta_fg": (246, 240, 229),
        },
        "minimalist": {
            "bg_top": (250, 249, 246),
            "bg_bottom": (237, 235, 229),
            "glow": (255, 255, 255),
            "accent": (26, 26, 26),
            "accent_2": (120, 113, 103),
            "text": (20, 20, 20),
            "muted": (104, 100, 94),
            "panel": (250, 249, 246),
            "panel_text": (20, 20, 20),
            "badge_bg": (24, 24, 24),
            "badge_fg": (250, 249, 246),
            "cta_bg": (24, 24, 24),
            "cta_fg": (250, 249, 246),
        },
        "ecommerce": {
            "bg_top": (250, 251, 253),
            "bg_bottom": (229, 235, 244),
            "glow": (255, 255, 255),
            "accent": (37, 99, 235),
            "accent_2": (239, 68, 68),
            "text": (17, 24, 39),
            "muted": (82, 93, 110),
            "panel": (255, 255, 255),
            "panel_text": (17, 24, 39),
            "badge_bg": (17, 24, 39),
            "badge_fg": (255, 255, 255),
            "cta_bg": (37, 99, 235),
            "cta_fg": (255, 255, 255),
        },
        "bold_promo": {
            "bg_top": (208, 22, 43),
            "bg_bottom": (102, 6, 20),
            "glow": (255, 214, 64),
            "accent": (255, 214, 64),
            "accent_2": (255, 255, 255),
            "text": (255, 255, 255),
            "muted": (255, 226, 180),
            "panel": (20, 12, 12),
            "panel_text": (255, 255, 255),
            "badge_bg": (255, 214, 64),
            "badge_fg": (31, 17, 5),
            "cta_bg": (20, 12, 12),
            "cta_fg": (255, 214, 64),
        },
        "seasonal": {
            "bg_top": (22, 74, 55),
            "bg_bottom": (7, 28, 22),
            "glow": (242, 201, 112),
            "accent": (236, 196, 108),
            "accent_2": (158, 34, 48),
            "text": (252, 247, 232),
            "muted": (208, 191, 156),
            "panel": (10, 33, 25),
            "panel_text": (252, 247, 232),
            "badge_bg": (236, 196, 108),
            "badge_fg": (31, 43, 20),
            "cta_bg": (236, 196, 108),
            "cta_fg": (24, 38, 20),
        },
        "social": {
            "bg_top": (64, 42, 190),
            "bg_bottom": (222, 46, 120),
            "glow": (255, 190, 70),
            "accent": (101, 245, 208),
            "accent_2": (255, 208, 87),
            "text": (255, 255, 255),
            "muted": (230, 224, 255),
            "panel": (35, 25, 80),
            "panel_text": (255, 255, 255),
            "badge_bg": (101, 245, 208),
            "badge_fg": (22, 19, 54),
            "cta_bg": (255, 255, 255),
            "cta_fg": (50, 27, 133),
        },
        "lifestyle": {
            "bg_top": (125, 188, 205),
            "bg_bottom": (227, 188, 139),
            "glow": (255, 231, 180),
            "accent": (142, 76, 38),
            "accent_2": (51, 95, 70),
            "text": (33, 28, 22),
            "muted": (94, 79, 61),
            "panel": (250, 244, 232),
            "panel_text": (33, 28, 22),
            "badge_bg": (51, 95, 70),
            "badge_fg": (250, 244, 232),
            "cta_bg": (51, 95, 70),
            "cta_fg": (255, 250, 240),
        },
    }
    palette = dict(palettes.get(template, palettes["premium_studio"]))
    if accent_override is not None:
        palette["accent"] = accent_override
        palette["cta_bg"] = accent_override
        palette["cta_fg"] = (255, 255, 255) if sum(accent_override) < 480 else (20, 20, 20)
        palette["badge_bg"] = accent_override
        palette["badge_fg"] = palette["cta_fg"]
    return palette


def _background_generated_scene(
    background_image: Image.Image,
    width: int,
    height: int,
    palette: Dict[str, Tuple[int, int, int]],
) -> Tuple[Image.Image, List[str]]:
    canvas = _fit_cover(background_image, width, height).convert("RGBA")
    orientation = _orientation(width, height)
    if orientation == "landscape":
        canvas = _apply_scrim(canvas, side="right", color=(8, 8, 10), strength=205, start=0.50)
    else:
        canvas = _apply_scrim(canvas, side="bottom", color=(8, 8, 10), strength=215, start=0.46)
    warnings = [
        "Lifestyle Mode uses AI scene generation; product details may be altered. Use Studio Mode to preserve exact product pixels."
    ]
    return canvas, warnings


def _render_generated_scene_overlay(
    canvas: Image.Image,
    *,
    template: str,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    text_boxes: List[Dict[str, Any]],
    palette: Dict[str, Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> List[int]:
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    orientation = metrics["orientation"]
    margin = metrics["margin"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    draw = ImageDraw.Draw(canvas)
    bg_dark = (14, 13, 17)
    headline = copy.get("headline") or identity.get("display_name") or ""
    supporting = copy.get("supporting_text") or ""
    badge = copy.get("badge") or ""
    discount = copy.get("discount_badge") or ""
    badge = _dedupe_badge(badge, discount)
    cta = copy.get("cta") or "Shop Now"
    align = "left" if orientation == "landscape" else "center"

    _place_logo_or_brand(
        canvas,
        draw,
        logo,
        identity.get("authoritative_brand") or "",
        (margin, margin, margin + int(width * 0.26), margin + S(46)),
        fill=(255, 255, 255),
        text_boxes=text_boxes,
        bg_color=bg_dark,
        align="left",
    )
    if badge:
        _draw_badge_pill(
            canvas,
            draw,
            badge,
            (margin if orientation == "landscape" else width // 2, margin + S(54)),
            max_width=int(width * 0.5),
            height=S(40),
            fill=palette["badge_bg"],
            fg=palette["badge_fg"],
            role="badge",
            text_boxes=text_boxes,
            align="left" if orientation == "landscape" else "center",
        )
    if discount:
        _draw_badge_pill(
            canvas,
            draw,
            discount,
            (width - margin, margin),
            max_width=int(width * 0.32),
            height=S(44),
            fill=(225, 37, 50),
            fg=(255, 255, 255),
            role="discount_badge",
            text_boxes=text_boxes,
            align_right=True,
        )

    content = metrics["content_box"]
    left, top, right, bottom = content
    block_w = right - left
    y = top + int((bottom - top) * 0.08)
    used = _draw_text_block(
        draw,
        headline,
        family="sans_bold",
        max_width=block_w,
        max_height=int((bottom - top) * 0.34),
        start_size=S(64),
        min_size=S(28),
        max_lines=3,
        x=left,
        y=y,
        width=block_w,
        align=align,
        fill=(255, 255, 255),
        role="headline",
        text_boxes=text_boxes,
        bg_color=bg_dark,
        stroke_width=max(1, S(2)),
        stroke_fill=(0, 0, 0),
    )
    y += used + S(14)
    if supporting:
        used = _draw_text_block(
            draw,
            supporting,
            family="sans",
            max_width=block_w,
            max_height=int((bottom - top) * 0.14),
            start_size=S(27),
            min_size=S(16),
            max_lines=2,
            x=left,
            y=y,
            width=block_w,
            align=align,
            fill=(238, 232, 220),
            role="supporting_text",
            text_boxes=text_boxes,
            bg_color=bg_dark,
        )
        y += used + S(16)
    if pricing and (
        pricing.get("original_price") is not None or pricing.get("discounted_price") is not None
    ):
        _draw_price_row(
            draw,
            pricing,
            x=left,
            y=y,
            width=block_w,
            max_height=S(52),
            align=align,
            main_color=(255, 225, 160),
            old_color=(200, 196, 188),
            bg_color=bg_dark,
            text_boxes=text_boxes,
            min_size=S(18),
        )
        y += S(58)
    _draw_cta(
        draw,
        cta,
        x=left,
        y=min(y + S(4), bottom - S(54)),
        max_width=min(block_w, int(width * 0.48)),
        height=S(54),
        align=align,
        fill=palette["cta_bg"],
        fg=palette["cta_fg"],
        text_boxes=text_boxes,
    )
    return [int(width * 0.16), int(height * 0.14), int(width * 0.84), int(height * 0.72)]


def _common_footer_text(
    *,
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    content: Tuple[int, int, int, int],
    align: str,
    copy: Dict[str, Any],
    text_boxes: List[Dict[str, Any]],
    heading_family: str,
    body_family: str,
    heading_color: Tuple[int, int, int],
    body_color: Tuple[int, int, int],
    price_color: Tuple[int, int, int],
    old_price_color: Tuple[int, int, int],
    badge_bg: Tuple[int, int, int],
    badge_fg: Tuple[int, int, int],
    cta_bg: Tuple[int, int, int],
    cta_fg: Tuple[int, int, int],
    bg_color: Tuple[int, int, int],
    base: int,
    headline_scale: float = 1.0,
    show_supporting: bool = True,
    show_price: bool = True,
    show_badge: bool = True,
    show_cta: bool = True,
    headline_uppercase: bool = False,
    cta_outline: Optional[Tuple[int, int, int]] = None,
    show_divider: bool = False,
    divider_color: Optional[Tuple[int, int, int]] = None,
) -> None:
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    left, top, right, bottom = content
    width = right - left
    height = bottom - top
    cursor = top
    badge = (copy.get("badge") or "").strip() if show_badge else ""
    discount = (copy.get("discount_badge") or "").strip()
    badge = _dedupe_badge(badge, discount)
    headline = (copy.get("headline") or copy.get("display_name") or "").strip()
    supporting = (copy.get("supporting_text") or "").strip() if show_supporting else ""
    cta = (copy.get("cta") or "Shop Now").strip() if show_cta else ""

    badge_height = S(36)
    badge_gap = S(14)
    has_badge_row = bool(badge or discount)
    if badge and discount:
        _draw_badge_pill(
            canvas,
            draw,
            badge,
            (left, cursor),
            max_width=int(width * 0.48),
            height=badge_height,
            fill=badge_bg,
            fg=badge_fg,
            role="badge",
            text_boxes=text_boxes,
            align="left",
            min_font=S(11),
        )
        _draw_badge_pill(
            canvas,
            draw,
            discount,
            (right, cursor),
            max_width=int(width * 0.46),
            height=badge_height,
            fill=(217, 43, 43),
            fg=(255, 255, 255),
            role="discount_badge",
            text_boxes=text_boxes,
            align="right",
            min_font=S(11),
        )
    elif badge:
        badge_x = left if align == "left" else (right if align == "right" else left + width / 2.0)
        _draw_badge_pill(
            canvas,
            draw,
            badge,
            (int(badge_x), cursor),
            max_width=min(int(width * 0.8), S(360)),
            height=badge_height,
            fill=badge_bg,
            fg=badge_fg,
            role="badge",
            text_boxes=text_boxes,
            align=align,
            min_font=S(11),
        )
    elif discount:
        _draw_badge_pill(
            canvas,
            draw,
            discount,
            (right, cursor),
            max_width=min(int(width * 0.6), S(280)),
            height=badge_height,
            fill=(217, 43, 43),
            fg=(255, 255, 255),
            role="discount_badge",
            text_boxes=text_boxes,
            align="right",
            min_font=S(11),
        )
    if has_badge_row:
        cursor += badge_height + badge_gap
    cursor_offset = S(2)

    remaining = max(S(60), height - (cursor - top))
    headline_height = int(remaining * (0.44 if show_price else 0.60))
    headline_used = _draw_text_block(
        draw,
        headline,
        family=heading_family,
        max_width=width,
        max_height=headline_height,
        start_size=int(S(64) * headline_scale),
        min_size=S(26),
        max_lines=3 if height > S(230) else 2,
        x=left,
        y=cursor + cursor_offset,
        width=width,
        align=align,
        fill=heading_color,
        role="headline",
        text_boxes=text_boxes,
        bg_color=bg_color,
        uppercase=headline_uppercase,
        line_spacing=1.02,
    )
    cursor += int(headline_used) + S(12)

    if supporting and cursor < bottom - S(36):
        available = max(S(24), min(S(74), int((bottom - cursor) * 0.24)))
        used = _draw_text_block(
            draw,
            supporting,
            family=body_family,
            max_width=width,
            max_height=available,
            start_size=S(27),
            min_size=S(15),
            max_lines=2,
            x=left,
            y=cursor,
            width=width,
            align=align,
            fill=body_color,
            role="supporting_text",
            text_boxes=text_boxes,
            bg_color=bg_color,
        )
        cursor += int(used) + S(10)

    if show_divider and divider_color is not None:
        div_y = cursor + S(2)
        div_w = min(int(width * 0.32), S(180))
        if align == "left":
            draw.line([(left, div_y), (left + div_w, div_y)], fill=divider_color, width=max(2, S(2)))
        elif align == "right":
            draw.line([(right - div_w, div_y), (right, div_y)], fill=divider_color, width=max(2, S(2)))
        else:
            draw.line([(left + (width - div_w) / 2, div_y), (left + (width + div_w) / 2, div_y)], fill=divider_color, width=max(2, S(2)))
        cursor += S(14)

    cta_height = S(52)
    # price/CTA are laid out from the bottom of the content box for consistent snap
    price_block_h = S(48) if show_price else 0
    cta_block_h = cta_height if cta else 0
    bottom_stack_h = price_block_h + (S(10) if price_block_h and cta_block_h else 0) + cta_block_h
    stack_top = bottom - bottom_stack_h
    if cursor > stack_top:
        cursor = stack_top
    price_y = stack_top
    if show_price and copy.get("_pricing"):
        if stack_top < cursor + S(4):
            price_y = stack_top
        _draw_price_row(
            draw,
            copy.get("_pricing"),
            x=left,
            y=price_y,
            width=width,
            max_height=price_block_h,
            align=align,
            main_color=price_color,
            old_color=old_price_color,
            bg_color=bg_color,
            text_boxes=text_boxes,
            min_size=S(16),
        )
    if cta:
        cta_y = stack_top + (price_block_h + S(10) if price_block_h and copy.get("_pricing") else 0)
        _draw_cta(
            draw,
            cta,
            x=left,
            y=cta_y,
            max_width=min(width, int(width * 0.72)),
            height=cta_height,
            align=align,
            fill=cta_bg,
            fg=cta_fg,
            text_boxes=text_boxes,
            outline=cta_outline,
        )


def _finalize(
    canvas: Image.Image,
    *,
    template: str,
    width: int,
    height: int,
    product_box: Optional[List[int]],
    text_boxes: List[Dict[str, Any]],
    logo_box: Optional[List[int]],
    palette: Dict[str, Tuple[int, int, int]],
    warnings: Optional[List[str]] = None,
    mode: str = "studio",
) -> Tuple[Image.Image, Dict[str, Any]]:
    final = sharpen_final_rgb(canvas.convert("RGB"))
    metadata = {
        "template": template,
        "template_label": TEMPLATE_DEFINITIONS.get(template, {}).get("label", template.title()),
        "mode": mode,
        "canvas": {"width": width, "height": height},
        "product_box": product_box,
        "text_boxes": text_boxes,
        "logo_box": logo_box,
        "palette": {key: list(value) for key, value in palette.items()},
        "warnings": warnings or [],
    }
    return final, metadata


def _render_luxury(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "luxury"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    center_x = (product_zone[0] + product_zone[2]) / 2.0
    center_y = (product_zone[1] + product_zone[3]) / 2.0

    bg = _gradient_image(
        width,
        height,
        palette["bg_top"],
        palette["bg_bottom"],
        radial_center=(center_x / width, center_y / height),
        radial_color=palette["glow"],
        radial_strength=0.28,
        radial_radius=0.58,
        vignette=0.34,
        grain=2.0,
        seed=11,
    ).convert("RGBA")
    bg = _add_bokeh(bg, [palette["accent"], palette["glow"], (255, 255, 255)], count=26, seed=17, max_radius=0.07, alpha_range=(10, 34))
    draw_bg = ImageDraw.Draw(bg)
    inset = max(18, int(base * 0.032))
    draw_bg.rectangle([inset, inset, width - inset, height - inset], outline=palette["accent"] + (120,), width=max(2, S(2)))
    corner = S(28)
    for cx, cy, dx, dy in (
        (inset, inset, 1, 1),
        (width - inset, inset, -1, 1),
        (inset, height - inset, 1, -1),
        (width - inset, height - inset, -1, -1),
    ):
        draw_bg.line([(cx, cy), (cx + dx * corner, cy)], fill=palette["accent"], width=max(3, S(3)))
        draw_bg.line([(cx, cy), (cx, cy + dy * corner)], fill=palette["accent"], width=max(3, S(3)))

    brand = identity.get("authoritative_brand") or ""
    brand_box_coords = (margin + S(34), margin + S(24), width - margin - S(34), margin + S(68))
    reserved_top = (brand_box_coords[3] + S(10)) if (logo is not None or brand.strip()) else 0
    product_zone_refined = (
        product_zone[0] + S(16),
        max(product_zone[1] + S(10), reserved_top),
        product_zone[2] - S(16),
        product_zone[3] - S(26),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=145,
        shadow_blur=S(28),
        shadow_offset=(0, S(22)),
        reflection=orientation != "landscape",
        reflection_opacity=0.16,
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        brand_box_coords,
        fill=palette["accent_2"],
        text_boxes=text_boxes,
        bg_color=palette["bg_top"],
        align="center",
        font_family="serif_bold",
    )
    draw = ImageDraw.Draw(bg)

    copy = dict(copy)
    copy["_pricing"] = pricing
    content = metrics["content_box"]
    align = "left" if orientation == "landscape" else "center"
    _common_footer_text(
        canvas=bg,
        draw=draw,
        content=content,
        align=align,
        copy=copy,
        text_boxes=text_boxes,
        heading_family="serif_bold",
        body_family="sans",
        heading_color=palette["text"],
        body_color=palette["accent_2"],
        price_color=palette["accent"],
        old_price_color=palette["muted"],
        badge_bg=palette["badge_bg"],
        badge_fg=palette["badge_fg"],
        cta_bg=palette["cta_bg"],
        cta_fg=palette["cta_fg"],
        bg_color=palette["bg_top"],
        base=base,
        headline_scale=1.05,
        show_divider=True,
        divider_color=palette["accent"],
        cta_outline=None,
    )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


def _render_premium_studio(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "premium_studio"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    horizon_y = int(product_zone[3] * 0.90)
    center_x = (product_zone[0] + product_zone[2]) / 2.0

    bg = _gradient_image(
        width,
        height,
        palette["bg_top"],
        palette["bg_bottom"],
        radial_center=(center_x / width, (horizon_y * 0.55) / height),
        radial_color=palette["glow"],
        radial_strength=0.52,
        radial_radius=0.62,
        vignette=0.18,
        grain=1.4,
        seed=23,
    ).convert("RGBA")
    floor = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    floor_draw = ImageDraw.Draw(floor)
    floor_draw.rectangle([0, horizon_y, width, height], fill=(132, 117, 99, 52))
    floor = floor.filter(ImageFilter.GaussianBlur(S(4)))
    bg = Image.alpha_composite(bg, floor)

    # Pedestal beneath the product.
    pedestal = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(pedestal)
    pedestal_w = int(min(width * 0.62, (product_zone[2] - product_zone[0]) * 0.84))
    pedestal_h = S(52)
    p_left = int(center_x - pedestal_w / 2)
    p_top = horizon_y - int(pedestal_h * 0.32)
    p_right = p_left + pedestal_w
    p_bottom = p_top + pedestal_h
    pdraw.ellipse([p_left, p_top, p_right, p_bottom], fill=(118, 99, 78, 85))
    pdraw.rectangle([p_left, p_top + pedestal_h // 2, p_right, p_bottom - S(8)], fill=(155, 132, 104, 120))
    pdraw.ellipse([p_left, p_top + S(12), p_right, p_bottom - S(8)], fill=(213, 197, 174, 160))
    pdraw.ellipse([p_left + S(16), p_top + S(16), p_right - S(16), p_bottom - S(18)], fill=(232, 220, 201, 170))
    pedestal = pedestal.filter(ImageFilter.GaussianBlur(S(1)))
    bg = Image.alpha_composite(bg, pedestal)

    product_zone_refined = (
        product_zone[0] + S(10),
        product_zone[1] + S(4),
        product_zone[2] - S(10),
        min(product_zone[3] - S(12), horizon_y + S(14)),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=105,
        shadow_blur=S(24),
        shadow_offset=(0, S(20)),
        reflection=False,
        floor_shadow=True,
        floor_color=(52, 39, 28),
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    brand = identity.get("authoritative_brand") or ""
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        (margin, margin, margin + int(width * 0.28), margin + S(54)),
        fill=palette["text"],
        text_boxes=text_boxes,
        bg_color=palette["bg_top"],
        align="left",
        font_family="serif_bold",
    )
    draw = ImageDraw.Draw(bg)
    copy = dict(copy)
    copy["_pricing"] = pricing
    content = metrics["content_box"]
    align = "left"
    _common_footer_text(
        canvas=bg,
        draw=draw,
        content=content,
        align=align,
        copy=copy,
        text_boxes=text_boxes,
        heading_family="serif_bold",
        body_family="sans",
        heading_color=palette["text"],
        body_color=palette["muted"],
        price_color=palette["text"],
        old_price_color=palette["muted"],
        badge_bg=palette["badge_bg"],
        badge_fg=palette["badge_fg"],
        cta_bg=palette["cta_bg"],
        cta_fg=palette["cta_fg"],
        bg_color=palette["bg_top"] if orientation != "landscape" else palette["bg_top"],
        base=base,
        headline_scale=1.0,
        show_divider=True,
        divider_color=palette["accent"],
    )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


def _render_minimalist(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "minimalist"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    center_x = (product_zone[0] + product_zone[2]) / 2.0

    bg = _gradient_image(
        width,
        height,
        palette["bg_top"],
        palette["bg_bottom"],
        radial_center=(center_x / width, 0.36),
        radial_color=(255, 255, 255),
        radial_strength=0.5,
        radial_radius=0.72,
        vignette=0.08,
        grain=1.0,
        seed=31,
    ).convert("RGBA")
    draw_bg = ImageDraw.Draw(bg)
    subtle_circle_r = int(min(width, height) * (0.25 if orientation != "landscape" else 0.36))
    circle_center = (center_x, (product_zone[1] + product_zone[3]) / 2.0)
    draw_bg.ellipse(
        [
            circle_center[0] - subtle_circle_r,
            circle_center[1] - subtle_circle_r,
            circle_center[0] + subtle_circle_r,
            circle_center[1] + subtle_circle_r,
        ],
        fill=(226, 222, 214, 120),
    )
    floor_y = int(product_zone[3] - S(20))
    draw_bg.line([(margin, floor_y), (width - margin, floor_y)], fill=(160, 154, 144, 120), width=max(1, S(1)))

    product_zone_refined = (
        product_zone[0] + S(16),
        product_zone[1] + S(8),
        product_zone[2] - S(16),
        product_zone[3] - S(18),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=60,
        shadow_blur=S(18),
        shadow_offset=(0, S(14)),
        reflection=False,
        floor_shadow=True,
        floor_color=(70, 64, 55),
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    brand = identity.get("authoritative_brand") or ""
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        (margin, margin, margin + int(width * 0.24), margin + S(44)),
        fill=palette["text"],
        text_boxes=text_boxes,
        bg_color=palette["bg_top"],
        align="left",
        font_family="sans_bold",
    )
    draw = ImageDraw.Draw(bg)
    copy = dict(copy)
    copy["_pricing"] = pricing
    content = metrics["content_box"]
    _common_footer_text(
        canvas=bg,
        draw=draw,
        content=content,
        align="left",
        copy=copy,
        text_boxes=text_boxes,
        heading_family="sans_bold",
        body_family="sans",
        heading_color=palette["text"],
        body_color=palette["muted"],
        price_color=palette["text"],
        old_price_color=palette["muted"],
        badge_bg=palette["badge_bg"],
        badge_fg=palette["badge_fg"],
        cta_bg=palette["cta_bg"],
        cta_fg=palette["cta_fg"],
        bg_color=palette["bg_top"],
        base=base,
        headline_scale=0.96,
        show_divider=False,
        cta_outline=None,
    )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


def _render_ecommerce(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "ecommerce"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    center_x = (product_zone[0] + product_zone[2]) / 2.0

    bg = _gradient_image(
        width,
        height,
        palette["bg_top"],
        palette["bg_bottom"],
        radial_center=(center_x / width, 0.32),
        radial_color=(255, 255, 255),
        radial_strength=0.8,
        radial_radius=0.68,
        vignette=0.06,
        grain=0.9,
        seed=37,
    ).convert("RGBA")
    draw_bg = ImageDraw.Draw(bg)
    stage_r = int(min(product_zone[2] - product_zone[0], product_zone[3] - product_zone[1]) * 0.42)
    stage_center = (center_x, (product_zone[1] + product_zone[3]) / 2.0)
    draw_bg.ellipse(
        [
            stage_center[0] - stage_r,
            stage_center[1] - stage_r,
            stage_center[0] + stage_r,
            stage_center[1] + stage_r,
        ],
        fill=(224, 232, 246, 160),
    )

    product_zone_refined = (
        product_zone[0] + S(12),
        product_zone[1] + S(4),
        product_zone[2] - S(12),
        product_zone[3] - S(24),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=96,
        shadow_blur=S(22),
        shadow_offset=(0, S(18)),
        floor_shadow=True,
        floor_color=(53, 65, 84),
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    brand = identity.get("authoritative_brand") or ""
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        (margin, margin, margin + int(width * 0.30), margin + S(64)),
        fill=palette["text"],
        text_boxes=text_boxes,
        bg_color=palette["bg_top"],
        align="left",
    )
    draw = ImageDraw.Draw(bg)
    discount = (copy.get("discount_badge") or "").strip()
    if discount:
        _draw_badge_pill(
            bg,
            draw,
            discount,
            (width - margin, margin),
            max_width=int(width * 0.30),
            height=S(42),
            fill=(222, 44, 44),
            fg=(255, 255, 255),
            role="discount_badge",
            text_boxes=text_boxes,
            align_right=True,
            min_font=S(11),
        )
    draw = ImageDraw.Draw(bg)

    # Info card.
    content = metrics["content_box"]
    if orientation == "landscape":
        card = (
            content[0] - S(10),
            int(height * 0.12),
            width - margin + S(6),
            height - int(height * 0.10),
        )
    else:
        card = (
            margin - S(8),
            content[1] - S(20),
            width - margin + S(8),
            min(height - margin + S(8), content[3] + S(14)),
        )
    bg = _rounded_panel(
        bg,
        card,
        radius=S(28),
        fill=(255, 255, 255, 242),
        outline=(210, 218, 230, 255),
        outline_width=max(1, S(2)),
        shadow=True,
    )
    draw = ImageDraw.Draw(bg)
    card_bg = (255, 255, 255)
    inner_left = card[0] + S(26)
    inner_right = card[2] - S(26)
    inner_top = card[1] + S(22)
    inner_bottom = card[3] - S(22)
    card_content = (inner_left, inner_top, inner_right, inner_bottom)

    copy = dict(copy)
    copy["_pricing"] = pricing
    # Selling point chips above headline if there is vertical room.
    selling_points = copy.get("key_selling_points") if isinstance(copy.get("key_selling_points"), list) else []
    if selling_points and card[3] - card[1] > S(220):
        chip_x = inner_left
        chip_y = inner_top
        chip_h = S(30)
        for point in selling_points[:3]:
            label = str(point).strip()
            if not label:
                continue
            font = _font("sans", S(13), label)
            chip_w = int(_measure(draw, label, font)) + S(24)
            if chip_x + chip_w > inner_right:
                break
            draw.rounded_rectangle(
                [chip_x, chip_y, chip_x + chip_w, chip_y + chip_h],
                radius=S(8),
                fill=(238, 243, 251),
            )
            _draw_line(draw, (chip_x + chip_w / 2.0, chip_y + chip_h / 2.0), label, font, (45, 66, 99))
            chip_x += chip_w + S(8)
        card_content = (inner_left, inner_top + chip_h + S(8), inner_right, inner_bottom)
    footer_copy = dict(copy)
    footer_copy["discount_badge"] = ""
    footer_copy["badge"] = _dedupe_badge((copy.get("badge") or "").strip(), (copy.get("discount_badge") or "").strip())
    _common_footer_text(
        canvas=bg,
        draw=draw,
        content=card_content,
        align="left",
        copy=footer_copy,
        text_boxes=text_boxes,
        heading_family="sans_bold",
        body_family="sans",
        heading_color=palette["text"],
        body_color=palette["muted"],
        price_color=palette["accent"],
        old_price_color=palette["muted"],
        badge_bg=palette["badge_bg"],
        badge_fg=palette["badge_fg"],
        cta_bg=palette["cta_bg"],
        cta_fg=palette["cta_fg"],
        bg_color=card_bg,
        base=base,
        headline_scale=0.82,
        show_badge=bool(footer_copy.get("badge")),
        show_divider=False,
    )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


def _render_bold_promo(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "bold_promo"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    discount = (copy.get("discount_badge") or "").strip()
    if discount and orientation != "landscape":
        product_zone = (
            product_zone[0],
            product_zone[1],
            max(product_zone[0] + S(220), product_zone[2] - S(110)),
            product_zone[3],
        )
    center_x = (product_zone[0] + product_zone[2]) / 2.0
    center_y = (product_zone[1] + product_zone[3]) / 2.0

    bg = _gradient_image(
        width,
        height,
        palette["bg_top"],
        palette["bg_bottom"],
        radial_center=(center_x / width, center_y / height),
        radial_color=palette["glow"],
        radial_strength=0.16,
        radial_radius=0.55,
        vignette=0.18,
        grain=1.8,
        seed=41,
    ).convert("RGBA")
    draw_bg = ImageDraw.Draw(bg)
    # Diagonal yellow slab.
    draw_bg.polygon(
        [(-S(20), int(height * 0.05)), (int(width * 1.02), int(height * 0.25)), (int(width * 1.02), int(height * 0.40)), (-S(20), int(height * 0.22))],
        fill=(255, 214, 64, 235),
    )
    draw_bg.polygon(
        [(-S(20), int(height * 0.78)), (int(width * 1.02), int(height * 0.88)), (int(width * 1.02), height + S(20)), (-S(20), height + S(20))],
        fill=(24, 12, 12, 155),
    )
    # Burst rays behind product.
    burst_r = int(min(width, height) * 0.42)
    for i in range(16):
        angle = (i / 16.0) * math.pi * 2
        p1 = (center_x + math.cos(angle) * burst_r, center_y + math.sin(angle) * burst_r)
        p2 = (center_x + math.cos(angle + 0.17) * burst_r, center_y + math.sin(angle + 0.17) * burst_r)
        draw_bg.polygon([(center_x, center_y), p1, p2], fill=(255, 226, 112, 24))
    halo_r = int(min(product_zone[2] - product_zone[0], product_zone[3] - product_zone[1]) * 0.40)
    draw_bg.ellipse(
        [center_x - halo_r, center_y - halo_r, center_x + halo_r, center_y + halo_r],
        fill=(255, 232, 138, 150),
    )

    product_zone_refined = (
        product_zone[0] + S(4),
        product_zone[1] - S(2),
        product_zone[2] - S(4),
        product_zone[3] - S(12),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=175,
        shadow_blur=S(22),
        shadow_offset=(0, S(24)),
        floor_shadow=True,
        floor_color=(32, 10, 8),
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    brand = identity.get("authoritative_brand") or ""
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        (margin, margin, margin + int(width * 0.26), margin + S(48)),
        fill=(31, 17, 5),
        text_boxes=text_boxes,
        bg_color=(255, 214, 64),
        align="left",
    )
    draw = ImageDraw.Draw(bg)
    if discount:
        sticker_d = int(S(132))
        sticker = Image.new("RGBA", (sticker_d + S(16), sticker_d + S(16)), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(sticker)
        cx = (sticker_d + S(16)) // 2
        sdraw.ellipse([S(8), S(8), S(8) + sticker_d, S(8) + sticker_d], fill=(255, 214, 64, 255), outline=(24, 12, 12, 255), width=max(3, S(4)))
        font = _font("narrow_bold", S(42), discount)
        label = discount.upper()
        while _measure(sdraw, label, font) > sticker_d * 0.82 and font.size > 12:
            font = _font("narrow_bold", font.size - 1, label)
        _draw_line(sdraw, (cx, cx - S(6)), label, font, (24, 12, 12))
        _draw_line(sdraw, (cx, cx + S(36)), "OFFER", _font("sans_bold", S(15)), (24, 12, 12))
        sticker = sticker.rotate(-10, resample=Image.Resampling.BICUBIC, expand=True)
        px = width - margin - sticker.width + S(18)
        py = margin - S(14)
        layer = bg.convert("RGBA")
        layer.paste(sticker, (px, py), sticker)
        bg = layer
        text_boxes.append(
            {
                "role": "discount_badge",
                "text": discount,
                "box": [px, py, px + sticker.width, py + sticker.height],
                "color": [24, 12, 12],
                "background": [255, 214, 64],
                "contrast_ratio": round(contrast_ratio((24, 12, 12), (255, 214, 64)), 2),
                "font_size": S(42),
            }
        )
        draw = ImageDraw.Draw(bg)
    copy = dict(copy)
    copy["_pricing"] = pricing
    content = metrics["content_box"]
    align = "left" if orientation == "landscape" else "center"
    # Custom compact footer for promo punch.
    left, top, right, bottom = content
    width_box = right - left
    height_box = bottom - top
    badge = (copy.get("badge") or "").strip()
    badge = _dedupe_badge(badge, discount)
    headline = copy.get("headline") or identity.get("display_name") or ""
    supporting = copy.get("supporting_text") or ""
    cta = copy.get("cta") or "Shop Now"
    cursor = top + S(4)
    if badge:
        _draw_badge_pill(
            bg,
            draw,
            badge,
            (left if align == "left" else left + width_box // 2, cursor),
            max_width=min(int(width_box * 0.8), S(340)),
            height=S(34),
            fill=(255, 214, 64),
            fg=(31, 17, 5),
            role="badge",
            text_boxes=text_boxes,
            align=align,
            min_font=S(11),
        )
        cursor += S(34 + 12)
    headline_used = _draw_text_block(
        draw,
        headline,
        family="narrow_bold",
        max_width=width_box,
        max_height=int(height_box * 0.34),
        start_size=S(74),
        min_size=S(30),
        max_lines=3,
        x=left,
        y=cursor,
        width=width_box,
        align=align,
        fill=(255, 255, 255),
        role="headline",
        text_boxes=text_boxes,
        bg_color=(126, 12, 28),
        uppercase=True,
        line_spacing=0.96,
        stroke_width=max(1, S(2)),
        stroke_fill=(44, 5, 12),
    )
    cursor += int(headline_used) + S(8)
    if supporting:
        used = _draw_text_block(
            draw,
            supporting,
            family="sans_bold",
            max_width=width_box,
            max_height=S(42),
            start_size=S(23),
            min_size=S(14),
            max_lines=2,
            x=left,
            y=cursor,
            width=width_box,
            align=align,
            fill=(255, 230, 150),
            role="supporting_text",
            text_boxes=text_boxes,
            bg_color=(126, 12, 28),
            stroke_width=max(1, S(3)),
            stroke_fill=(64, 8, 18),
        )
        cursor += int(used) + S(8)
    # Big price panel + CTA.
    main_text, old_text = _price_texts(pricing)
    panel_top = max(cursor, bottom - S(112))
    panel_h = max(S(72), bottom - panel_top)
    panel = (left, panel_top, right, bottom)
    bg = _rounded_panel(
        bg,
        panel,
        radius=S(16),
        fill=(24, 12, 12, 215),
        outline=(255, 214, 64, 210),
        outline_width=max(2, S(2)),
    )
    draw = ImageDraw.Draw(bg)
    if main_text:
        font = _font("narrow_bold", S(58), main_text)
        main_label = main_text.upper()
        while _measure(draw, main_label, font) > width_box * 0.58 and font.size > 20:
            font = _font("narrow_bold", font.size - 1, main_label)
        _draw_line(draw, (left + S(22) + _measure(draw, main_label, font) / 2.0, panel_top + panel_h * 0.46), main_label, font, (255, 214, 64))
        text_boxes.append(
            {
                "role": "price",
                "text": main_label,
                "box": [left + S(20), panel_top + S(6), int(left + S(24) + _measure(draw, main_label, font)), int(panel_top + panel_h - S(6))],
                "color": [255, 214, 64],
                "background": [24, 12, 12],
                "contrast_ratio": round(contrast_ratio((255, 214, 64), (24, 12, 12)), 2),
                "font_size": font.size,
            }
        )
        if old_text:
            old_font = _font("sans", S(20), old_text)
            old_x = left + S(26) + _measure(draw, main_label, font) + S(18)
            old_w = _measure(draw, old_text, old_font)
            if old_x + old_w <= right - S(150):
                _draw_line(draw, (old_x + old_w / 2.0, panel_top + panel_h * 0.42), old_text, old_font, (228, 222, 212))
                draw.line([(old_x, panel_top + panel_h * 0.42), (old_x + old_w, panel_top + panel_h * 0.42)], fill=(228, 222, 212), width=max(2, S(2)))
    if cta:
        cta_w = min(int(width_box * 0.38), S(230))
        _draw_cta(
            draw,
            cta,
            x=right - cta_w - S(16),
            y=panel_top + (panel_h - S(48)) // 2,
            max_width=cta_w,
            height=S(48),
            align="center",
            fill=(255, 214, 64),
            fg=(31, 17, 5),
            text_boxes=text_boxes,
        )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


def _render_seasonal(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "seasonal"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    center_x = (product_zone[0] + product_zone[2]) / 2.0
    center_y = (product_zone[1] + product_zone[3]) / 2.0

    bg = _gradient_image(
        width,
        height,
        palette["bg_top"],
        palette["bg_bottom"],
        radial_center=(center_x / width, center_y / height),
        radial_color=palette["glow"],
        radial_strength=0.34,
        radial_radius=0.55,
        vignette=0.32,
        grain=1.8,
        seed=53,
    ).convert("RGBA")
    bg = _add_bokeh(bg, [palette["accent"], (255, 231, 168), (190, 58, 60)], count=34, seed=59, max_radius=0.065, alpha_range=(14, 48))
    draw_bg = ImageDraw.Draw(bg)
    inset = max(15, int(base * 0.03))
    draw_bg.rectangle([inset, inset, width - inset, height - inset], outline=palette["accent"] + (170,), width=max(2, S(3)))
    draw_bg.rectangle([inset + S(12), inset + S(12), width - inset - S(12), height - inset - S(12)], outline=palette["accent"] + (70,), width=max(1, S(1)))
    # Ornamental gold arches top corners.
    arch_r = S(130)
    draw_bg.arc([-arch_r, -arch_r, arch_r, arch_r], start=0, end=90, fill=palette["accent"] + (110,), width=max(2, S(3)))
    draw_bg.arc([width - arch_r, -arch_r, width + arch_r, arch_r], start=90, end=180, fill=palette["accent"] + (110,), width=max(2, S(3)))
    # Small sparkles.
    rng = random.Random(7)
    footer_zone = metrics["content_box"]
    for _ in range(28):
        sx = rng.randint(int(width * 0.08), int(width * 0.92))
        sy = rng.randint(int(height * 0.08), int(height * 0.92))
        if product_zone[0] < sx < product_zone[2] and product_zone[1] < sy < product_zone[3]:
            continue
        if footer_zone[0] - S(18) < sx < footer_zone[2] + S(18) and footer_zone[1] - S(12) < sy < footer_zone[3] + S(12):
            continue
        r = rng.choice([S(2), S(3), S(4)])
        draw_bg.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(255, 236, 186, rng.randint(90, 180)))

    brand = identity.get("authoritative_brand") or ""
    brand_box_coords = (margin + S(20), margin + S(22), width - margin - S(20), margin + S(66))
    reserved_top = (brand_box_coords[3] + S(8)) if (logo is not None or brand.strip()) else 0
    product_zone_refined = (
        product_zone[0] + S(14),
        max(product_zone[1] + S(8), reserved_top),
        product_zone[2] - S(14),
        product_zone[3] - S(18),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=150,
        shadow_blur=S(25),
        shadow_offset=(0, S(20)),
        floor_shadow=True,
        floor_color=(6, 22, 16),
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        brand_box_coords,
        fill=palette["accent"],
        text_boxes=text_boxes,
        bg_color=palette["bg_top"],
        align="center",
        font_family="serif_bold",
    )
    draw = ImageDraw.Draw(bg)
    copy = dict(copy)
    copy["_pricing"] = pricing
    content = metrics["content_box"]
    align = "left" if orientation == "landscape" else "center"
    _common_footer_text(
        canvas=bg,
        draw=draw,
        content=content,
        align=align,
        copy=copy,
        text_boxes=text_boxes,
        heading_family="serif_bold",
        body_family="sans",
        heading_color=palette["text"],
        body_color=palette["accent"],
        price_color=palette["accent"],
        old_price_color=palette["muted"],
        badge_bg=palette["badge_bg"],
        badge_fg=palette["badge_fg"],
        cta_bg=palette["cta_bg"],
        cta_fg=palette["cta_fg"],
        bg_color=palette["bg_bottom"],
        base=base,
        headline_scale=1.04,
        show_divider=True,
        divider_color=palette["accent"],
    )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


def _render_social(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "social"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    center_x = (product_zone[0] + product_zone[2]) / 2.0
    center_y = (product_zone[1] + product_zone[3]) / 2.0

    bg = _gradient_image(
        width,
        height,
        palette["bg_top"],
        palette["bg_bottom"],
        radial_center=(0.78, 0.22),
        radial_color=palette["glow"],
        radial_strength=0.58,
        radial_radius=0.72,
        vignette=0.16,
        grain=1.8,
        seed=61,
    ).convert("RGBA")
    draw_bg = ImageDraw.Draw(bg)
    # Playful gradient blobs.
    draw_bg.ellipse(
        [-int(width * 0.22), int(height * 0.56), int(width * 0.34), int(height * 1.08)],
        fill=(255, 255, 255, 24),
    )
    draw_bg.ellipse(
        [int(width * 0.72), -int(height * 0.08), int(width * 1.25), int(height * 0.34)],
        fill=(255, 255, 255, 30),
    )
    # Stage disc behind product.
    disc_r = int(min(product_zone[2] - product_zone[0], product_zone[3] - product_zone[1]) * 0.43)
    draw_bg.ellipse(
        [center_x - disc_r, center_y - disc_r, center_x + disc_r, center_y + disc_r],
        fill=(255, 255, 255, 205),
    )
    # Floating accent pills.
    for dx, dy, pw, ph, fill in (
        (-0.34, -0.22, 0.14, 0.045, palette["accent"]),
        (0.27, 0.14, 0.10, 0.036, palette["accent_2"]),
    ):
        cx = center_x + dx * width
        cy = center_y + dy * height
        draw_bg.rounded_rectangle(
            [cx, cy, cx + pw * width, cy + ph * height],
            radius=int(ph * height / 2),
            fill=fill + (210,),
        )

    product_zone_refined = (
        product_zone[0] + S(20),
        product_zone[1] + S(8),
        product_zone[2] - S(20),
        product_zone[3] - S(22),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=120,
        shadow_blur=S(20),
        shadow_offset=(0, S(18)),
        floor_shadow=True,
        floor_color=(36, 22, 86),
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    brand = identity.get("authoritative_brand") or ""
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        (margin, margin, margin + int(width * 0.26), margin + S(44)),
        fill=(255, 255, 255),
        text_boxes=text_boxes,
        bg_color=palette["bg_top"],
        align="left",
    )
    draw = ImageDraw.Draw(bg)
    discount = (copy.get("discount_badge") or "").strip()
    if discount:
        _draw_badge_pill(
            bg,
            draw,
            discount,
            (width - margin, margin),
            max_width=int(width * 0.30),
            height=S(42),
            fill=palette["accent_2"],
            fg=(45, 25, 10),
            role="discount_badge",
            text_boxes=text_boxes,
            align_right=True,
            min_font=S(11),
        )
    draw = ImageDraw.Draw(bg)
    copy = dict(copy)
    copy["_pricing"] = pricing
    content = metrics["content_box"]
    align = "left" if orientation == "landscape" else "center"
    # Readability scrim only in the lower text zone.
    left, top, right, bottom = content
    scrim_top = max(0, top - S(16))
    scrim = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    scrim_draw = ImageDraw.Draw(scrim)
    scrim_draw.rounded_rectangle(
        [left - S(10), scrim_top, right + S(10), bottom + S(6)],
        radius=S(26),
        fill=(25, 16, 68, 150),
    )
    bg = Image.alpha_composite(bg, scrim.filter(ImageFilter.GaussianBlur(S(10))))
    draw = ImageDraw.Draw(bg)
    footer_copy = dict(copy)
    footer_copy["discount_badge"] = ""
    footer_copy["badge"] = _dedupe_badge((copy.get("badge") or "").strip(), discount)
    _common_footer_text(
        canvas=bg,
        draw=draw,
        content=content,
        align=align,
        copy=footer_copy,
        text_boxes=text_boxes,
        heading_family="sans_bold",
        body_family="sans",
        heading_color=(255, 255, 255),
        body_color=(234, 230, 255),
        price_color=palette["accent"],
        old_price_color=(215, 210, 238),
        badge_bg=palette["badge_bg"],
        badge_fg=palette["badge_fg"],
        cta_bg=palette["cta_bg"],
        cta_fg=palette["cta_fg"],
        bg_color=(25, 16, 68),
        base=base,
        headline_scale=0.94,
        show_badge=bool(footer_copy.get("badge")),
        show_divider=False,
    )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


def _render_lifestyle(
    cutout: Image.Image,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    logo: Optional[Image.Image],
    accent_override: Optional[Tuple[int, int, int]],
    layout_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    template = "lifestyle"
    palette = _palette(template, accent_override)
    metrics = _layout_metrics(width, height, layout_options)
    base = metrics["base"]
    margin = metrics["margin"]
    orientation = metrics["orientation"]
    S = lambda value: max(8, int(round(value * base / 1080.0)))
    product_zone = metrics["product_box"]
    center_x = (product_zone[0] + product_zone[2]) / 2.0
    floor_y = int(product_zone[3] * 0.88)

    bg = _gradient_image(
        width,
        height,
        (109, 176, 198),
        (238, 205, 160),
        radial_center=(0.74, 0.18),
        radial_color=(255, 236, 188),
        radial_strength=0.85,
        radial_radius=0.62,
        vignette=0.12,
        grain=1.5,
        seed=71,
    ).convert("RGBA")
    draw_bg = ImageDraw.Draw(bg)
    # Soft sun.
    sun_r = int(base * 0.12)
    sun_cx, sun_cy = int(width * 0.76), int(height * 0.17)
    draw_bg.ellipse(
        [sun_cx - sun_r, sun_cy - sun_r, sun_cx + sun_r, sun_cy + sun_r],
        fill=(255, 247, 219, 190),
    )
    # Distant hills and ground planes.
    draw_bg.polygon(
        [(0, int(height * 0.54)), (int(width * 0.28), int(height * 0.42)), (int(width * 0.55), int(height * 0.52)), (width, int(height * 0.40)), (width, floor_y), (0, floor_y)],
        fill=(94, 132, 112, 150),
    )
    draw_bg.polygon(
        [(0, int(height * 0.60)), (int(width * 0.35), int(height * 0.52)), (int(width * 0.72), int(height * 0.60)), (width, int(height * 0.50)), (width, height), (0, height)],
        fill=(150, 128, 94, 180),
    )
    ground = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(ground)
    gdraw.rectangle([0, int(height * 0.66), width, height], fill=(208, 178, 132, 150))
    ground = ground.filter(ImageFilter.GaussianBlur(S(6)))
    bg = Image.alpha_composite(bg, ground)
    draw_bg = ImageDraw.Draw(bg)
    # Horizon light.
    draw_bg.rectangle([0, floor_y - S(2), width, floor_y + S(2)], fill=(255, 242, 210, 120))

    product_zone_refined = (
        product_zone[0] + S(12),
        product_zone[1] + S(10),
        product_zone[2] - S(12),
        product_zone[3] - S(16),
    )
    bg, prod_box = _paste_product(
        bg,
        cutout,
        product_zone_refined,
        shadow_opacity=115,
        shadow_blur=S(22),
        shadow_offset=(S(8), S(14)),
        floor_shadow=True,
        floor_color=(62, 44, 27),
    )
    draw = ImageDraw.Draw(bg)
    text_boxes: List[Dict[str, Any]] = []
    brand = identity.get("authoritative_brand") or ""
    logo_box = _place_logo_or_brand(
        bg,
        draw,
        logo,
        brand,
        (margin, margin, margin + int(width * 0.25), margin + S(44)),
        fill=palette["text"],
        text_boxes=text_boxes,
        bg_color=palette["bg_top"],
        align="left",
    )
    draw = ImageDraw.Draw(bg)
    copy = dict(copy)
    copy["_pricing"] = pricing
    content = metrics["content_box"]
    align = "left" if orientation == "landscape" else "center"
    left, top, right, bottom = content
    # Warm editorial panel for consistent readability over scenery.
    panel = (left - S(18), top - S(12), right + S(18), bottom + S(12))
    bg = _rounded_panel(
        bg,
        panel,
        radius=S(24),
        fill=(250, 244, 232, 238),
        outline=(255, 255, 255, 235),
        outline_width=max(1, S(2)),
        shadow=True,
    )
    draw = ImageDraw.Draw(bg)
    panel_content = (left + S(8), top + S(2), right - S(8), bottom - S(2))
    _common_footer_text(
        canvas=bg,
        draw=draw,
        content=panel_content,
        align=align,
        copy=copy,
        text_boxes=text_boxes,
        heading_family="serif_bold",
        body_family="sans",
        heading_color=palette["text"],
        body_color=palette["muted"],
        price_color=palette["accent"],
        old_price_color=palette["muted"],
        badge_bg=palette["badge_bg"],
        badge_fg=palette["badge_fg"],
        cta_bg=palette["cta_bg"],
        cta_fg=palette["cta_fg"],
        bg_color=palette["panel"],
        base=base,
        headline_scale=0.92,
        show_divider=False,
    )
    return _finalize(bg, template=template, width=width, height=height, product_box=prod_box, text_boxes=text_boxes, logo_box=logo_box, palette=palette)


_RENDERERS = {
    "luxury": _render_luxury,
    "premium_studio": _render_premium_studio,
    "minimalist": _render_minimalist,
    "ecommerce": _render_ecommerce,
    "bold_promo": _render_bold_promo,
    "seasonal": _render_seasonal,
    "social": _render_social,
    "lifestyle": _render_lifestyle,
}


def render_ad(
    *,
    cutout_img: Image.Image,
    template: str,
    width: int,
    height: int,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]] = None,
    logo_img: Optional[Image.Image] = None,
    background_image: Optional[Image.Image] = None,
    accent_color: Optional[str] = None,
    product_scale: float = 1.0,
    product_position: str = "auto",
) -> Tuple[Image.Image, Dict[str, Any]]:
    template_key = normalize_template_key(template)
    layout_options = {
        "product_scale": product_scale,
        "product_position": product_position,
    }
    accent_override: Optional[Tuple[int, int, int]] = None
    if accent_color and re.fullmatch(r"#[0-9a-fA-F]{6}", accent_color.strip()):
        hex_value = accent_color.strip().lstrip("#")
        accent_override = (
            int(hex_value[0:2], 16),
            int(hex_value[2:4], 16),
            int(hex_value[4:6], 16),
        )

    if background_image is not None:
        palette = _palette(template_key, accent_override)
        base_canvas, warnings = _background_generated_scene(background_image, width, height, palette)
        text_boxes: List[Dict[str, Any]] = []
        product_box = _render_generated_scene_overlay(
            base_canvas,
            template=template_key,
            width=width,
            height=height,
            copy=copy,
            identity=identity,
            pricing=pricing,
            logo=logo_img,
            text_boxes=text_boxes,
            palette=palette,
            layout_options=layout_options,
        )
        return _finalize(
            base_canvas,
            template=template_key,
            width=width,
            height=height,
            product_box=product_box,
            text_boxes=text_boxes,
            logo_box=None,
            palette=palette,
            warnings=warnings,
            mode="generated_lifestyle",
        )

    renderer = _RENDERERS.get(template_key, _render_premium_studio)
    image, metadata = renderer(
        cutout_img,
        width,
        height,
        copy,
        identity,
        pricing,
        logo_img,
        accent_override,
        layout_options,
    )
    metadata["mode"] = "studio"
    return image, metadata
