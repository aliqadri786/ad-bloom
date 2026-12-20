from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .imaging import contrast_ratio
from .llm import scene_for_style
from .templates import (
    TEMPLATE_DEFINITIONS,
    _add_bokeh,
    _apply_scrim,
    _dedupe_badge,
    _draw_badge_pill,
    _draw_cta,
    _draw_price_row,
    _draw_text_block,
    _finalize,
    _fit_cover,
    _gradient_array,
    _layout_text,
    _palette,
    _paste_product,
    _place_logo_or_brand,
    normalize_template_key,
)

Color = Tuple[int, int, int]


def _price_color(palette: Dict[str, Color], bg: Color = (8, 10, 10)) -> Color:
    """Pick the most readable palette color for pricing text on the card."""
    candidates = [
        palette.get("accent_2"),
        palette.get("text"),
        palette.get("accent"),
        palette.get("glow"),
        (255, 255, 255),
    ]
    best: Color = (255, 255, 255)
    best_ratio = -1.0
    for color in candidates:
        if not color:
            continue
        ratio = contrast_ratio(tuple(color), bg)
        if ratio > best_ratio:
            best_ratio = ratio
            best = tuple(color)
    return best


def _parse_accent(accent_color: Optional[str]) -> Optional[Color]:
    if not accent_color or not re.fullmatch(r"#[0-9a-fA-F]{6}", accent_color.strip()):
        return None
    value = accent_color.strip().lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def _style_key(template: str, analysis: Optional[Dict[str, Any]] = None) -> str:
    from .llm import normalize_style_key

    return normalize_style_key(template, analysis)


def build_studio_backdrop(
    template: str,
    width: int,
    height: int,
    accent_override: Optional[Color] = None,
    seed: int = 3,
) -> Image.Image:
    key = normalize_template_key(template) if template in TEMPLATE_DEFINITIONS else template
    scene = scene_for_style(key)
    base_array = _gradient_array(
        width,
        height,
        tuple(scene["bg_top"]),
        tuple(scene["bg_bottom"]),
        radial_center=(0.44, 0.34),
        radial_color=tuple(accent_override or scene["glow"]),
        radial_strength=0.30,
        radial_radius=0.72,
        vignette=0.26,
        grain=1.5,
        seed=seed,
    )
    base = Image.fromarray(base_array, "RGB").convert("RGBA")

    plane_top = int(height * 0.60)
    top_left = int(width * 0.18)
    top_right = int(width * 0.82)
    bottom_left = -int(width * 0.08)
    bottom_right = int(width * 1.08)
    mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.polygon(
        [(top_left, plane_top), (top_right, plane_top), (bottom_right, height), (bottom_left, height)],
        fill=190,
    )
    blur_radius = max(2, int(min(width, height) * 0.006))
    mask = mask.filter(ImageFilter.GaussianBlur(blur_radius))

    plane_top_color = np.array(tuple(scene["plane_top"]), dtype=np.float32)
    plane_bottom_color = np.array(tuple(scene["plane_bottom"]), dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    plane_rgb = plane_top_color[None, None, :] * (1.0 - ys) + plane_bottom_color[None, None, :] * ys
    plane_rgb = np.repeat(plane_rgb, width, axis=1)
    plane_array = np.zeros((height, width, 4), dtype=np.uint8)
    plane_array[:, :, :3] = np.clip(plane_rgb, 0, 255).astype(np.uint8)
    plane_array[:, :, 3] = np.asarray(mask, dtype=np.uint8)
    base = Image.alpha_composite(base, Image.fromarray(plane_array, "RGBA"))

    lines = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    line_draw = ImageDraw.Draw(lines)
    vanishing_x = width * 0.5
    line_color = tuple(scene["glow"]) + (22,)
    for fraction in (-0.15, 0.10, 0.32, 0.50, 0.68, 0.90, 1.15):
        line_draw.line(
            [(vanishing_x, plane_top), (fraction * width, height)],
            fill=line_color,
            width=max(1, int(min(width, height) * 0.0015)),
        )
    for fraction in (0.73, 0.83, 0.92, 0.985):
        y = fraction * height
        span = (y - plane_top) / max(1.0, height - plane_top)
        left = width * (0.18 - 0.26 * span)
        right = width * (0.82 + 0.26 * span)
        line_draw.line([(left, y), (right, y)], fill=line_color, width=1)
    lines = lines.filter(ImageFilter.GaussianBlur(1.0))
    base = Image.alpha_composite(base, lines)

    halo = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    halo_draw = ImageDraw.Draw(halo)
    cx = int(width * 0.45)
    cy = int(height * 0.34)
    halo_w = int(width * 0.30)
    halo_h = int(height * 0.17)
    halo_draw.ellipse(
        [cx - halo_w, cy - halo_h, cx + halo_w, cy + halo_h],
        fill=tuple(accent_override or scene["glow"]) + (36,),
    )
    halo = halo.filter(ImageFilter.GaussianBlur(max(18, int(min(width, height) * 0.04))))
    base = Image.alpha_composite(base, halo)
    return _add_bokeh(
        base,
        [tuple(color) for color in scene["bokeh"]],
        count=22,
        seed=seed + 11,
        max_radius=0.075,
        alpha_range=(10, 34),
    )


def _top_badge_metrics(base: int) -> Tuple[int, int, int, int]:
    """Return scaled (margin, top, height, gap) for the top badge/brand row."""
    ui = base / 1080.0
    margin = max(16, int(round(40 * ui)))
    top = max(20, int(round(72 * ui)))
    height = max(30, int(round(44 * ui)))
    gap = max(10, height // 3)
    return margin, top, height, gap


def _product_box(
    width: int,
    height: int,
    product_scale: float,
    product_position: str,
    layout_preset: str = "center_grounded",
    top_rows: int = 1,
) -> Tuple[int, int, int, int]:
    base = min(width, height)
    margin = max(20, int(base * 0.045))
    _, badge_top, badge_h, badge_gap = _top_badge_metrics(base)
    top_reserved = 0 if top_rows <= 0 else badge_top + top_rows * (badge_h + badge_gap)
    if layout_preset == "split_left_text":
        safe_left = int(width * 0.50)
        safe_right = int(width * 0.92)
        safe_top = max(int(height * 0.12), top_reserved)
        safe_bottom = int(height * 0.65)
    else:
        safe_left = int(width * 0.10)
        safe_right = int(width * 0.90)
        safe_top = max(int(height * 0.08), top_reserved)
        safe_bottom = int(height * (0.625 if layout_preset == "center_grounded" else 0.64))

    try:
        scale = max(0.70, min(1.15, float(product_scale)))
    except (TypeError, ValueError):
        scale = 1.0
    position = str(product_position or "auto").strip().lower()

    center_x = (safe_left + safe_right) / 2.0
    center_y = (safe_top + safe_bottom) / 2.0
    box_w = max(40, int((safe_right - safe_left) * scale))
    box_h = max(40, int((safe_bottom - safe_top) * scale))
    left = center_x - box_w / 2.0
    right = center_x + box_w / 2.0
    top = center_y - box_h / 2.0
    bottom = center_y + box_h / 2.0

    if position == "left":
        shift = safe_left - left
        left += shift
        right += shift
    elif position == "right":
        shift = safe_right - right
        left += shift
        right += shift
    elif position == "top":
        shift = safe_top - top
        top += shift
        bottom += shift
    elif position == "bottom":
        shift = safe_bottom - bottom
        top += shift
        bottom += shift

    if layout_preset == "center_grounded":
        shift = int(height * 0.625) - bottom
        top += shift
        bottom += shift

    left = max(margin, min(left, safe_right - 40))
    right = max(left + 40, min(right, safe_right))
    top = max(safe_top, min(top, safe_bottom - 40))
    bottom = max(top + 40, min(bottom, safe_bottom))
    return int(left), int(top), int(right), int(bottom)


def _draw_top_badges(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    logo_img: Optional[Image.Image],
    palette: Dict[str, Color],
    text_boxes: List[Dict[str, Any]],
    scale: int,
) -> Optional[List[int]]:
    width = canvas.width
    base = min(canvas.width, canvas.height)
    badge_margin, top_y, badge_height, badge_gap = _top_badge_metrics(base)
    discount = str(copy.get("discount_badge") or "").strip()
    badge_y = top_y
    right_x = width - badge_margin
    badge_min_font = max(10, int(round(14 * base / 1080.0)))

    if discount:
        discount_box = _draw_badge_pill(
            canvas,
            draw,
            discount,
            (right_x, badge_y),
            max_width=int(width * 0.36),
            height=badge_height,
            fill=(226, 37, 50),
            fg=(255, 255, 255),
            role="discount_badge",
            text_boxes=text_boxes,
            align_right=True,
            min_font=badge_min_font,
        )
        badge_y = int(discount_box[3] + badge_gap)

    badge = _dedupe_badge(str(copy.get("badge") or "").strip(), discount)
    if badge:
        _draw_badge_pill(
            canvas,
            draw,
            badge,
            (right_x, badge_y),
            max_width=int(width * 0.44),
            height=badge_height,
            fill=palette["badge_bg"],
            fg=palette["badge_fg"],
            role="badge",
            text_boxes=text_boxes,
            align_right=True,
            min_font=badge_min_font,
        )

    brand = str(identity.get("authoritative_brand") or "").strip()
    if not brand and logo_img is None:
        return None
    pill_top = top_y
    pill_bottom = pill_top + badge_height
    pill_left = badge_margin
    pill_right = int(width * 0.52)
    brand_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    brand_draw = ImageDraw.Draw(brand_layer)
    brand_draw.rounded_rectangle(
        [pill_left, pill_top, pill_right, pill_bottom],
        radius=badge_height // 2,
        fill=(8, 10, 10, 155),
        outline=(255, 255, 255, 45),
        width=1,
    )
    canvas.paste(Image.alpha_composite(canvas, brand_layer).convert(canvas.mode))
    draw = ImageDraw.Draw(canvas)
    inner_left = pill_left + max(8, int(round(10 * base / 1080.0)))
    logo_box: Optional[List[int]] = None
    if logo_img is not None:
        logo = logo_img.convert("RGBA")
        max_logo_h = max(20, int(round(badge_height * 0.72)))
        ratio = min(1.0, max_logo_h / max(1, logo.height))
        logo = logo.resize((max(1, int(logo.width * ratio)), max(1, int(logo.height * ratio))), Image.Resampling.LANCZOS)
        py = pill_top + (badge_height - logo.height) // 2
        canvas.paste(logo, (inner_left, py), logo)
        logo_box = [inner_left, py, inner_left + logo.width, py + logo.height]
        inner_left += logo.width + max(6, badge_gap // 2)
    if brand:
        brand_box = (inner_left, pill_top, pill_right - max(6, badge_gap // 2), pill_bottom)
        brand_text_box = _place_logo_or_brand(
            canvas,
            draw,
            None,
            brand,
            brand_box,
            fill=(255, 255, 255),
            text_boxes=text_boxes,
            bg_color=(8, 10, 10),
            align="left",
        )
        if brand_text_box:
            return brand_text_box
    return logo_box


def _draw_bottom_copy(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    copy: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    palette: Dict[str, Color],
    text_boxes: List[Dict[str, Any]],
    scale: int,
    layout_preset: str = "center_grounded",
) -> Optional[List[int]]:
    width, height = canvas.size
    ui = scale / 1080.0
    bg_dark: Color = (8, 10, 10)

    if layout_preset == "split_left_text":
        content_left = int(width * 0.06)
        content_right = int(width * 0.48)
        content_top = int(height * 0.16)
        content_bottom = int(height * 0.88)
        align = "left"
    elif layout_preset == "top_hero_card":
        content_left = int(width * 0.08)
        content_right = int(width * 0.92)
        content_top = int(height * 0.68)
        content_bottom = int(height * 0.945)
        align = "center"
    else:
        margin = max(20, int(round(64 * ui)))
        content_left = margin
        content_right = width - margin
        content_top = int(height * 0.63)
        content_bottom = int(height * 0.945)
        align = "center"

    content_width = max(60, content_right - content_left)
    available = max(80, content_bottom - content_top)

    cta_height = max(34, int(round(58 * ui)))
    price_height = max(26, int(round(54 * ui)))
    support_height = max(22, int(64 * ui))
    rule_height = max(2, int(round(3 * ui)))
    rule_width = max(34, int(round(56 * ui)))
    rule_gap = max(8, int(round(16 * ui)))
    headline_gap = max(8, int(round(14 * ui)))
    price_gap = max(6, int(round(10 * ui)))
    cta_gap = max(18, int(round(30 * ui)))

    has_cta = bool(str(copy.get("cta") or "").strip())
    has_price = bool(
        pricing
        and (
            pricing.get("discounted_price") is not None
            or pricing.get("original_price") is not None
        )
    )
    headline = str(copy.get("headline") or copy.get("display_name") or "Premium Product").strip()
    supporting = str(copy.get("supporting_text") or "").strip()
    supporting = supporting if supporting else ""

    headline_max_cap = max(38, int(round(150 * ui)))
    headline_start = max(26, int(round(66 * ui)))
    headline_min = max(15, int(round(30 * ui)))
    support_start = max(16, int(round(30 * ui)))
    support_min = max(11, int(round(18 * ui)))

    support_layout = (
        _layout_text(
            draw,
            supporting,
            "sans",
            content_width * 0.92,
            support_height,
            support_start,
            support_min,
            max_lines=2,
            line_spacing=1.08,
        )
        if supporting
        else None
    )
    support_block_h = float(support_layout["total_height"]) if support_layout else 0.0

    fixed_without_headline = (
        rule_height
        + rule_gap
        + (headline_gap if supporting else 0)
        + support_block_h
        + ((price_gap + price_height) if has_price else 0)
        + ((cta_gap + cta_height) if has_cta else 0)
    )
    headline_limit = max(headline_min * 1.15, min(headline_max_cap, available - fixed_without_headline))
    headline_layout = _layout_text(
        draw,
        headline,
        "sans_bold",
        content_width,
        headline_limit,
        headline_start,
        headline_min,
        max_lines=2,
        line_spacing=1.04,
    )
    headline_block_h = float(headline_layout["total_height"]) if headline_layout else 0.0
    stack_height = fixed_without_headline + headline_block_h
    cursor = max(content_top, int(round(content_bottom - stack_height)))

    rule_color = _price_color(palette, bg_dark)
    rule_x = content_left + (content_width - rule_width) / 2.0 if align == "center" else content_left
    draw.rounded_rectangle(
        [int(round(rule_x)), int(round(cursor)), int(round(rule_x + rule_width)), int(round(cursor + rule_height))],
        radius=max(1, rule_height // 2),
        fill=rule_color,
    )
    cursor += rule_height + rule_gap

    if headline_layout:
        used = _draw_text_block(
            draw,
            headline,
            family="sans_bold",
            max_width=content_width,
            max_height=headline_limit,
            start_size=headline_start,
            min_size=headline_min,
            max_lines=2,
            x=content_left,
            y=cursor,
            width=content_width,
            align=align,
            fill=(255, 255, 255),
            role="headline",
            text_boxes=text_boxes,
            bg_color=bg_dark,
            line_spacing=1.04,
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )
        cursor += used

    if support_layout:
        cursor += headline_gap
        used = _draw_text_block(
            draw,
            supporting,
            family="sans",
            max_width=content_width * 0.92,
            max_height=support_height,
            start_size=support_start,
            min_size=support_min,
            max_lines=2,
            x=content_left,
            y=cursor,
            width=content_width,
            align=align,
            fill=(231, 225, 215),
            role="supporting_text",
            text_boxes=text_boxes,
            bg_color=bg_dark,
            line_spacing=1.08,
        )
        cursor += used

    if has_price:
        cursor += price_gap
        _draw_price_row(
            draw,
            pricing,
            x=content_left,
            y=cursor,
            width=content_width,
            max_height=price_height,
            align=align,
            main_color=_price_color(palette, bg_dark),
            old_color=(205, 198, 186),
            bg_color=bg_dark,
            text_boxes=text_boxes,
            min_size=max(14, int(round(20 * ui))),
        )
        cursor += price_height

    cta_box: Optional[List[int]] = None
    if has_cta:
        cursor += cta_gap
        cta_fill = tuple(palette.get("cta_bg") or (255, 255, 255))
        cta_fg = tuple(palette.get("cta_fg") or (20, 20, 20))
        if contrast_ratio(cta_fill, bg_dark) < 1.7:
            badge_bg = tuple(palette.get("badge_bg") or cta_fill)
            badge_fg = tuple(palette.get("badge_fg") or cta_fg)
            if contrast_ratio(badge_bg, bg_dark) >= 1.7:
                cta_fill, cta_fg = badge_bg, badge_fg
            else:
                cta_fill, cta_fg = badge_fg, badge_bg
        cta_box = _draw_cta(
            draw,
            str(copy.get("cta") or "").strip(),
            x=content_left,
            y=cursor,
            max_width=content_width,
            height=cta_height,
            align=align,
            fill=cta_fill,
            fg=cta_fg,
            text_boxes=text_boxes,
        )
    return cta_box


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
    scene_source: str = "programmatic_studio",
    is_interactive: bool = False,
    accent_color: Optional[str] = None,
    product_scale: float = 1.0,
    product_position: str = "auto",
) -> Tuple[Image.Image, Dict[str, Any]]:
    key = _style_key(template)
    layout_preset = str(copy.get("layout_preset") or "center_grounded").strip()
    if layout_preset not in {"center_grounded", "split_left_text", "top_hero_card"}:
        layout_preset = "center_grounded"
    if height / max(1, width) >= 1.35:
        layout_preset = "top_hero_card"
    scale = min(width, height)
    accent_override = _parse_accent(accent_color)
    palette = _palette(key, accent_override)
    warnings: List[str] = []

    if background_image is not None:
        scene_source = str(scene_source or "local_gradient")
        canvas = _fit_cover(background_image, width, height).convert("RGBA")
        if scene_source in {"cloudflare_flux", "pollinations_free"}:
            canvas = canvas.filter(
                ImageFilter.GaussianBlur(radius=max(0.8, min(width, height) * 0.0015))
            )
        if scene_source == "local_gradient" and is_interactive:
            warning = (
                f"AI image quota or timeout reached; a clean {key} style-colored fallback background "
                "was used. Retry after the provider quota window resets."
            )
            warnings.append(warning)
    else:
        canvas = build_studio_backdrop(key, width, height, accent_override)
        scene_source = "programmatic_studio"

    ai_background = background_image is not None and scene_source in {
        "cloudflare_flux",
        "pollinations_free",
    }
    render_mode = (
        "generated_lifestyle"
        if is_interactive and ai_background
        else "ai_studio"
        if ai_background
        else "studio"
    )

    canvas = _apply_scrim(canvas, side="bottom", color=(7, 9, 10), strength=250, start=0.34)
    if layout_preset == "split_left_text":
        canvas = _apply_scrim(canvas, side="left", color=(7, 9, 10), strength=238, start=0.20)
    discount_text = str(copy.get("discount_badge") or "").strip()
    badge_text = _dedupe_badge(str(copy.get("badge") or "").strip(), discount_text)
    brand_text = str(identity.get("authoritative_brand") or "").strip()
    has_top_ui = bool(discount_text or badge_text or brand_text or logo_img is not None)
    top_rows = 0 if not has_top_ui else (2 if (discount_text and badge_text) else 1)
    placement_box = _product_box(
        width,
        height,
        product_scale,
        product_position,
        layout_preset,
        top_rows=top_rows,
    )
    canvas, product_box = _paste_product(
        canvas,
        cutout_img,
        placement_box,
        shadow_opacity=150,
        shadow_blur=max(12, int(round(30 * scale / 1080.0))),
        shadow_offset=(0, max(6, int(round(16 * scale / 1080.0)))),
        floor_shadow=True,
        floor_color=(0, 0, 0),
        anchor_bottom=layout_preset == "center_grounded",
    )

    draw = ImageDraw.Draw(canvas)
    text_boxes: List[Dict[str, Any]] = []
    logo_box = _draw_top_badges(canvas, draw, copy, identity, logo_img, palette, text_boxes, scale)
    cta_box = _draw_bottom_copy(canvas, draw, copy, pricing, palette, text_boxes, scale, layout_preset)

    image, metadata = _finalize(
        canvas,
        template=key,
        width=width,
        height=height,
        product_box=product_box,
        text_boxes=text_boxes,
        logo_box=logo_box,
        palette=palette,
        warnings=warnings,
        mode=render_mode,
    )
    metadata["scene_source"] = scene_source
    metadata["cta_box"] = cta_box
    return image, metadata
