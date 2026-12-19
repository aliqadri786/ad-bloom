"""Redraw the uploaded photo as a clean studio product shot (image-to-image)."""
import base64
import io
import logging
import os
from typing import List, Optional

import requests
from PIL import Image, ImageDraw, ImageOps

from .templates import _font

logger = logging.getLogger("ad_bloom")

# Art direction per style, for the backdrop and light only, so products are never restyled.
STYLE_PROMPTS = {
    "luxury": "Luxury brand campaign: an elegant dark or champagne-beige backdrop with a subtle reflective surface, directional light with refined highlights, generous negative space.",
    "premium_studio": "Studio packshot: seamless studio backdrop, professional softbox lighting, crisp detail, soft grounded shadows.",
    "minimalist": "Minimalist: one plain light backdrop, high-key soft light, large negative space, restrained palette.",
    "ecommerce": "E-commerce marketplace main image: products clear and large on a clean white background, even catalog lighting.",
    "bold_promo": "Sale promotion: one bold saturated solid backdrop with strong contrast, punchy light.",
    "seasonal": "Seasonal festive: warm celebratory backdrop colours with soft glowing light, no ornaments or decorations.",
    "social": "Social media post: vivid modern gradient backdrop, bright playful light.",
    "lifestyle": "Lifestyle: products resting on a natural everyday surface in warm window light, softly blurred surroundings.",
}
# Styles that carry text: (band colour, text colour, accent colour, share of image height).
BANDS = {
    "ecommerce": ((255, 255, 255), (20, 24, 33), (220, 38, 50), 0.14),
    "bold_promo": ((200, 24, 36), (255, 255, 255), (255, 222, 60), 0.22),
    "social": ((88, 40, 160), (255, 255, 255), (255, 214, 90), 0.18),
    "seasonal": ((20, 70, 50), (255, 248, 230), (240, 190, 80), 0.18),
    "luxury": ((14, 12, 10), (212, 175, 95), (212, 175, 95), 0.12),
}
UNDERSIDE_HINTS = ("bottom", "underside", "teeth", "back side")
SINGLE_HINTS = ("single", "one at a time", "one piece", "not a pack", "not selling a pack")


def _band_lines(style, pricing, headline, brand):
    """Text rows for a style as (text, size relative to band height, is_accent)."""
    currency = pricing.get("currency") or "PKR"
    old, new = pricing.get("original_price"), pricing.get("discounted_price")
    badge = pricing.get("discount_badge")
    now = new if new is not None else old
    price = f"{currency} {now:,.0f}" if now is not None else ""
    if price and badge:
        price += f"   was {currency} {old:,.0f}"
    if style == "luxury":
        rows = [(brand, 0.45, False)]
    elif style == "ecommerce":
        rows = [(price, 0.36, False), (badge, 0.30, True)]
    elif style == "bold_promo":
        rows = [(badge, 0.40, True), (headline, 0.20, False), (price, 0.18, False)]
    else:
        rows = [(headline, 0.30, False), ("   ".join(filter(None, [price, badge])), 0.24, True)]
    return [row for row in rows if row[0]]


def _draw_band(canvas, rows, top, text_colour, accent):
    draw = ImageDraw.Draw(canvas)
    width, band = canvas.width, canvas.height - top
    fitted = []
    for text, share, is_accent in rows:
        size = int(band * share)
        font = _font("sans_bold", size, text)
        while draw.textlength(text, font=font) > width * 0.92 and size > 10:
            size -= 2
            font = _font("sans_bold", size, text)
        fitted.append((text, font, size, accent if is_accent else text_colour))
    gap = int(band * 0.06)
    y = top + (band - sum(size for _, _, size, _ in fitted) - gap * (len(fitted) - 1)) // 2
    for text, font, size, colour in fitted:
        draw.text((width // 2, y + size // 2), text, font=font, fill=colour, anchor="mm")
        y += size + gap


def make_studio_photo(
    source_paths: List[str],
    style: str,
    width: int,
    height: int,
    description: str = "",
    pricing: Optional[dict] = None,
    headline: str = "",
    brand: str = "",
) -> Optional[Image.Image]:
    """Return the finished product ad at width x height, or None if the model is unavailable."""
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        return None
    model = os.getenv("CLOUDFLARE_EDIT_MODEL", "@cf/black-forest-labs/flux-2-klein-9b")

    single = any(hint in (description or "").lower() for hint in SINGLE_HINTS)
    items = (
        "Show only one of the products from this photo."
        if single
        else "Keep every item exactly where it is in the input photo: same position, angle, size, shape and colour, one for one. Replace only the background and lighting."
    )
    prompt = (
        "Professional e-commerce catalog photo of exactly the products in this photo. "
        "Keep each item's shape, hardware, printed text and exact colour shade, including dark and muted colours. "
        f"{items} {STYLE_PROMPTS.get(style, STYLE_PROMPTS['premium_studio'])} "
        "The style applies to the background only. Choose a background that makes these products stand out. "
        "The products keep the same bright original colours as in the input photo (pink stays pink, red stays red), "
        "well lit and never tinted, darkened or recoloured. "
        "Plain uncluttered backdrop, only the products, no added text."
    )
    rows = _band_lines(style, pricing or {}, headline, brand) if style in BANDS else []
    photo_height = height - int(height * BANDS[style][3]) if rows else height
    if len(source_paths) > 1:
        prompt += (
            " Input image 0 decides which products appear. The other input images are extra angles of the same "
            "products: copy the underside, teeth, spring and other construction exactly from them, without adding items."
        )
    if any(hint in (description or "").lower() for hint in UNDERSIDE_HINTS):
        prompt += " Turn the products so the underside and teeth are clearly visible, built exactly as in the input photos."
    try:
        references = {}
        for index, path in enumerate(source_paths[:4]):  # the model accepts up to four
            with Image.open(path) as source:
                reference = source.convert("RGB")
            if index == 0:
                # Pad to the output shape, so a wider or taller frame never crops a product away.
                border = reference.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
                reference = ImageOps.pad(
                    reference, (max(width, 1), max(photo_height, 1)), Image.Resampling.LANCZOS, color=border
                )
            reference.thumbnail((511, 511))  # the model rejects larger reference images
            buffer = io.BytesIO()
            reference.save(buffer, "JPEG", quality=95)
            references[f"input_image_{index}"] = (f"{index}.jpg", buffer.getvalue(), "image/jpeg")

        scale = min(1.0, 1024 / max(width, photo_height))
        response = requests.post(
            f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}",
            headers={"Authorization": f"Bearer {token}"},
            data={
                "prompt": prompt,
                "width": str(int(width * scale) // 16 * 16),
                "height": str(int(photo_height * scale) // 16 * 16),
            },
            files=references,
            timeout=180,
        )
        response.raise_for_status()
        data = base64.b64decode(response.json()["result"]["image"])
        photo = Image.open(io.BytesIO(data)).convert("RGBA")
        photo = ImageOps.fit(photo, (width, photo_height), Image.Resampling.LANCZOS)
        if not rows:
            return photo.convert("RGB")
        fill, text_colour, accent, _ = BANDS[style]
        canvas = Image.new("RGBA", (width, height), fill + (255,))
        canvas.paste(photo, (0, 0))
        _draw_band(canvas, rows, photo_height, text_colour, accent)
        return canvas.convert("RGB")
    except Exception as exc:
        logger.warning("Studio photo generation failed: %s", exc)
        return None
