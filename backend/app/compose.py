from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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
    _palette,
    _paste_product,
    _place_logo_or_brand,
    normalize_template_key,
)

Color = Tuple[int, int, int]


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


def _product_box(
    width: int,
    height: int,
    product_scale: float,
    product_position: str,
    layout_preset: str = "center_grounded",
) -> Tuple[int, int, int, int]:
    base = min(width, height)
    margin = max(20, int(base * 0.045))
    if layout_preset == "split_left_text":
        safe_left = int(width * 0.50)
        safe_right = int(width * 0.92)
        safe_top = int(height * 0.12)
        safe_bottom = int(height * 0.65)
    else:
        safe_left = int(width * 0.10)
        safe_right = int(width * 0.90)
        safe_top = int(height * 0.08)
        safe_bottom = int(height * 0.65 if layout_preset == "center_grounded" else 0.58)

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
        shift = int(height * 0.65) - bottom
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
    badge_margin = 40
    badge_height = max(44, int(round(44 * scale / 1080.0)))
    discount = str(copy.get("discount_badge") or "").strip()
    badge_y = 72
    right_x = width - 40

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
            min_font=max(12, int(round(16 * scale / 1080.0))),
        )
        badge_y = int(discount_box[3] + max(8, badge_height * 0.25))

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
            min_font=max(11, int(round(14 * scale / 1080.0))),
        )

    brand = str(identity.get("authoritative_brand") or "").strip()
    if not brand and logo_img is None:
        return None
    pill_top = 72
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
    inner_left = pill_left + 10
    logo_box: Optional[List[int]] = None
    if logo_img is not None:
        logo = logo_img.convert("RGBA")
        max_logo_h = max(28, badge_height - 12)
        ratio = min(1.0, max_logo_h / max(1, logo.height))
        logo = logo.resize((max(1, int(logo.width * ratio)), max(1, int(logo.height * ratio))), Image.Resampling.LANCZOS)
        py = pill_top + (badge_height - logo.height) // 2
        canvas.paste(logo, (inner_left, py), logo)
        logo_box = [inner_left, py, inner_left + logo.width, py + logo.height]
        inner_left += logo.width + 8
    if brand:
        brand_box = (inner_left, pill_top, pill_right - 12, pill_bottom)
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
    if layout_preset == "split_left_text":
        content_left = int(width * 0.06)
        content_right = int(width * 0.48)
        content_top = int(height * 0.24)
        content_bottom = int(height * 0.90)
        align = "left"
        content_width = content_right - content_left
        cta_height = max(30, int(round(54 * scale / 1080.0)))
        price_height = max(26, int(round(48 * scale / 1080.0)))
        support_height = max(20, int(round(36 * scale / 1080.0)))
        gap = max(6, int(round(10 * scale / 1080.0)))
        headline_height = max(34, int(height * 0.10))
        has_cta = bool(str(copy.get("cta") or "").strip())
        has_price = bool(
            pricing
            and (
                pricing.get("discounted_price") is not None
                or pricing.get("original_price") is not None
            )
        )

        def render_split(target_draw: ImageDraw.ImageDraw, target_boxes: List[Dict[str, Any]], measure_only: bool = False) -> Tuple[int, Optional[List[int]]]:
            cursor = content_top
            used = _draw_text_block(
                target_draw,
                str(copy.get("headline") or copy.get("display_name") or "Premium Product"),
                family="sans_bold",
                max_width=content_width - scale * 0.02,
                max_height=headline_height,
                start_size=max(24, int(round(62 * scale / 1080.0))),
                min_size=max(14, int(round(27 * scale / 1080.0))),
                max_lines=2,
                x=content_left,
                y=cursor,
                width=content_width,
                align="left",
                fill=(255, 255, 255),
                role="headline",
                text_boxes=target_boxes,
                bg_color=(8, 10, 10),
                stroke_width=1,
                stroke_fill=(0, 0, 0),
            )
            cursor += used + gap

            supporting = str(copy.get("supporting_text") or "").strip()
            if supporting:
                used = _draw_text_block(
                    target_draw,
                    supporting,
                    family="sans",
                    max_width=content_width - scale * 0.04,
                    max_height=support_height,
                    start_size=max(16, int(round(31 * scale / 1080.0))),
                    min_size=max(12, int(round(19 * scale / 1080.0))),
                    max_lines=1,
                    x=content_left,
                    y=cursor,
                    width=content_width,
                    align="left",
                    fill=(234, 228, 216),
                    role="supporting_text",
                    text_boxes=target_boxes,
                    bg_color=(8, 10, 10),
                )
                cursor += used + gap

            if has_price:
                used = _draw_price_row(
                    target_draw,
                    pricing,
                    x=content_left,
                    y=cursor,
                    width=content_width,
                    max_height=price_height,
                    align="left",
                    main_color=palette["accent_2"],
                    old_color=(206, 201, 192),
                    bg_color=(8, 10, 10),
                    text_boxes=target_boxes,
                    min_size=max(14, int(round(20 * scale / 1080.0))),
                )
                cursor += used + gap

            cta_box: Optional[List[int]] = None
            if has_cta:
                cta_y = cursor + (24 if not measure_only else 24)
                cta_box = _draw_cta(
                    target_draw,
                    str(copy.get("cta") or "").strip(),
                    x=content_left,
                    y=cta_y,
                    max_width=content_width,
                    height=cta_height,
                    align="left",
                    fill=palette["cta_bg"],
                    fg=palette["cta_fg"],
                    text_boxes=target_boxes,
                )
                return cta_y + cta_height, cta_box
            return cursor, cta_box

        scratch = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        scratch_draw = ImageDraw.Draw(scratch)
        scratch_boxes: List[Dict[str, Any]] = []
        cta_bottom, _ = render_split(scratch_draw, scratch_boxes, measure_only=True)
        card_top = content_top - 14
        card_bottom = cta_bottom + 14
        card_height = cta_bottom - card_top + 28
        card = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        card_draw = ImageDraw.Draw(card)
        card_draw.rounded_rectangle(
            [
                content_left - int(width * 0.018),
                card_top,
                content_right + int(width * 0.018),
                card_bottom,
            ],
            radius=max(18, int(scale * 0.026)),
            fill=(5, 8, 8, 188),
            outline=(255, 255, 255, 32),
            width=1,
        )
        canvas.paste(Image.alpha_composite(canvas, card).convert(canvas.mode))
        final_draw = ImageDraw.Draw(canvas)
        _, cta_box = render_split(final_draw, text_boxes)
        return cta_box
    elif layout_preset == "top_hero_card":
        content_left = int(width * 0.08)
        content_right = int(width * 0.92)
        content_top = int(height * 0.66)
        content_bottom = int(height * 0.96)
        align = "center"
    else:
        margin = max(24, int(round(58 * scale / 1080.0)))
        content_left = margin
        content_right = width - margin
        content_top = int(height * 0.645)
        content_bottom = int(height * 0.945)
        align = "center"
    content_width = content_right - content_left
    card = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    card_draw = ImageDraw.Draw(card)
    card_draw.rounded_rectangle(
        [
            content_left - int(width * 0.018),
            content_top - int(height * 0.018),
            content_right + int(width * 0.018),
            content_bottom + int(height * 0.012),
        ],
        radius=max(18, int(scale * 0.026)),
        fill=(5, 8, 8, 188),
        outline=(255, 255, 255, 32),
        width=1,
    )
    canvas.paste(Image.alpha_composite(canvas, card).convert(canvas.mode))
    draw = ImageDraw.Draw(canvas)
    available = content_bottom - content_top
    cta_height = max(30, int(round(54 * scale / 1080.0)))
    price_height = max(26, int(round(48 * scale / 1080.0)))
    support_height = max(20, int(round(36 * scale / 1080.0)))
    gap = max(6, int(round(10 * scale / 1080.0)))
    has_cta = bool(str(copy.get("cta") or "").strip())
    has_price = bool(
        pricing
        and (
            pricing.get("discounted_price") is not None
            or pricing.get("original_price") is not None
        )
    )
    reserved = (cta_height if has_cta else 0) + (price_height if has_price else 0) + gap * 2
    headline_height = max(max(34, int(scale * 0.05)), min(int(available * 0.38), available - reserved - support_height))

    headline = str(copy.get("headline") or copy.get("display_name") or "Premium Product")
    cursor = content_top
    used = _draw_text_block(
        draw,
        headline,
        family="sans_bold",
        max_width=content_width - scale * 0.02,
        max_height=headline_height,
        start_size=max(24, int(round(62 * scale / 1080.0))),
        min_size=max(14, int(round(27 * scale / 1080.0))),
        max_lines=2,
        x=content_left,
        y=cursor,
        width=content_width,
        align=align,
        fill=(255, 255, 255),
        role="headline",
        text_boxes=text_boxes,
        bg_color=(8, 10, 10),
        stroke_width=1,
        stroke_fill=(0, 0, 0),
    )
    cursor += used + gap

    supporting = str(copy.get("supporting_text") or "").strip()
    if supporting and cursor + support_height < content_bottom:
        used = _draw_text_block(
            draw,
            supporting,
            family="sans",
            max_width=content_width - scale * 0.04,
            max_height=support_height,
            start_size=max(16, int(round(31 * scale / 1080.0))),
            min_size=max(12, int(round(19 * scale / 1080.0))),
            max_lines=1,
            x=content_left,
            y=cursor,
            width=content_width,
            align=align,
            fill=(234, 228, 216),
            role="supporting_text",
            text_boxes=text_boxes,
            bg_color=(8, 10, 10),
        )
        cursor += used + gap

    if has_price:
        used = _draw_price_row(
            draw,
            pricing,
            x=content_left,
            y=cursor,
            width=content_width,
            max_height=price_height,
            align=align,
            main_color=palette["accent_2"],
            old_color=(206, 201, 192),
            bg_color=(8, 10, 10),
            text_boxes=text_boxes,
            min_size=max(14, int(round(20 * scale / 1080.0))),
        )
        cursor += used + gap

    cta_box: Optional[List[int]] = None
    if has_cta:
        cta_y = min(max(cursor, content_bottom - cta_height), content_bottom - cta_height)
        cta_box = _draw_cta(
            draw,
            str(copy.get("cta") or "").strip(),
            x=content_left,
            y=cta_y,
            max_width=content_width,
            height=cta_height,
            align=align,
            fill=palette["cta_bg"],
            fg=palette["cta_fg"],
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
        canvas = _fit_cover(background_image, width, height).convert("RGBA")
        scene_source = str(scene_source or "local_gradient")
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

    canvas = _apply_scrim(canvas, side="bottom", color=(6, 8, 8), strength=235, start=0.62)
    placement_box = _product_box(width, height, product_scale, product_position, layout_preset)
    canvas, product_box = _paste_product(
        canvas,
        cutout_img,
        placement_box,
        shadow_opacity=120,
        shadow_blur=max(12, int(round(26 * scale / 1080.0))),
        shadow_offset=(0, max(6, int(round(14 * scale / 1080.0)))),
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
