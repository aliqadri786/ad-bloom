import base64
import io
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from typing import Literal

from .templates import normalize_template_key

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logger = logging.getLogger("ad_bloom.llm")


class AdCopySchema(BaseModel):
    headline: str = Field(..., description="Short, punchy 3-6 word poster headline")
    supporting_text: str = Field(..., description="Compact 2-5 word tagline")
    caption: str = Field(..., description="Engaging 2-3 sentence ad caption")
    professional_description: str = Field(..., description="Detailed 50-90 word e-commerce description")
    key_selling_points: List[str] = Field(default_factory=list)
    hashtags: List[str] = Field(default_factory=list)
    seo_keywords: List[str] = Field(default_factory=list)
    cta: str = Field(..., description="Call-to-action button phrase")
    badge: str = Field(..., description="Short promotional badge")
    background_scene_prompt: str = Field(
        ...,
        description="Hyper-specific empty commercial photography backdrop for the exact uploaded product",
    )
    layout_preset: Literal["center_grounded", "split_left_text", "top_hero_card"] = (
        "center_grounded"
    )

CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_IMAGE_MODEL = os.getenv(
    "CLOUDFLARE_WORKERS_MODEL",
    "@cf/black-forest-labs/flux-1-schnell",
).strip()
CLOUDFLARE_IMAGE_TIMEOUT = 60
POLLINATIONS_TIMEOUT = 25

STYLE_ALIASES = {
    "ecom": "ecommerce",
    "e_com": "ecommerce",
    "e-commerce": "ecommerce",
    "e_commerce": "ecommerce",
    "online_store": "ecommerce",
    "promo": "bold_promo",
    "promotional": "bold_promo",
    "offer": "bold_promo",
    "minimal": "minimalist",
    "clean": "minimalist",
    "studio": "premium_studio",
    "sale": "bold_promo",
    "festive": "seasonal",
    "holiday": "seasonal",
    "outdoor": "lifestyle",
    "model": "lifestyle",
}

STYLE_SCENES: Dict[str, Dict[str, Any]] = {
    "luxury": {
        "label": "Luxury editorial",
        "surface": "dark emerald marble vanity table with brushed gold accents",
        "prompt": "warm golden bokeh lights, soft studio rim lighting, shallow depth of field, top-down product photography backdrop",
        "lighting": "warm golden rim lighting with a soft cool fill",
        "bg_top": (12, 30, 27),
        "bg_bottom": (4, 12, 11),
        "glow": (214, 177, 94),
        "plane_top": (30, 58, 51),
        "plane_bottom": (9, 23, 20),
        "bokeh": [(214, 177, 94), (244, 224, 166), (255, 255, 255)],
    },
    "premium_studio": {
        "label": "Premium studio",
        "surface": "warm taupe seamless studio cyclorama with a sculptural display plinth",
        "prompt": "soft top light, gentle floor falloff, subtle golden highlights",
        "lighting": "large softbox key light with a subtle warm edge light",
        "bg_top": (96, 82, 70),
        "bg_bottom": (38, 31, 27),
        "glow": (244, 214, 166),
        "plane_top": (135, 116, 98),
        "plane_bottom": (62, 50, 42),
        "bokeh": [(244, 214, 166), (255, 240, 220), (210, 190, 165)],
    },
    "minimalist": {
        "label": "Minimal gallery",
        "surface": "soft off-white gallery cyclorama with a clean matte display plane",
        "prompt": "diffused daylight, quiet shadows, restrained neutral tones",
        "lighting": "broad diffused daylight with delicate contour shading",
        "bg_top": (242, 241, 237),
        "bg_bottom": (211, 209, 202),
        "glow": (255, 255, 255),
        "plane_top": (230, 229, 224),
        "plane_bottom": (190, 188, 181),
        "bokeh": [(255, 255, 255), (235, 232, 224), (210, 208, 202)],
    },
    "ecommerce": {
        "label": "Modern retail studio",
        "surface": "clean pale-blue retail studio with a glossy acrylic riser",
        "prompt": "crisp product lighting, subtle reflections, soft floor shadow",
        "lighting": "bright even softbox lighting with a clean white rim",
        "bg_top": (226, 235, 247),
        "bg_bottom": (165, 182, 207),
        "glow": (255, 255, 255),
        "plane_top": (211, 224, 240),
        "plane_bottom": (142, 160, 189),
        "bokeh": [(255, 255, 255), (205, 224, 248), (255, 246, 220)],
    },
    "bold_promo": {
        "label": "Bold promotional retail set",
        "surface": "saturated red retail stage with a warm gold display riser",
        "prompt": "energetic warm lighting, golden accents, crisp commercial contrast",
        "lighting": "high-energy warm key light with a bright golden rim",
        "bg_top": (181, 24, 43),
        "bg_bottom": (76, 6, 19),
        "glow": (255, 214, 64),
        "plane_top": (205, 48, 58),
        "plane_bottom": (91, 11, 24),
        "bokeh": [(255, 214, 64), (255, 255, 255), (255, 170, 80)],
    },
    "seasonal": {
        "label": "Seasonal celebration",
        "surface": "dark emerald marble vanity table with warm golden bokeh lights",
        "prompt": "warm golden bokeh lights, soft studio rim lighting, shallow depth of field, top-down product photography backdrop",
        "lighting": "golden festive rim lighting with a deep green ambient fill",
        "bg_top": (20, 74, 55),
        "bg_bottom": (6, 26, 21),
        "glow": (242, 201, 112),
        "plane_top": (36, 91, 68),
        "plane_bottom": (10, 37, 29),
        "bokeh": [(242, 201, 112), (255, 232, 170), (158, 34, 48)],
    },
    "social": {
        "label": "Vibrant social studio",
        "surface": "modern violet-to-magenta studio set with a glossy display pedestal",
        "prompt": "soft neon bokeh, clean reflective pedestal, thumb-stopping color",
        "lighting": "soft neon edge lighting with a bright frontal fill",
        "bg_top": (64, 42, 190),
        "bg_bottom": (164, 32, 112),
        "glow": (255, 190, 70),
        "plane_top": (100, 62, 205),
        "plane_bottom": (55, 29, 128),
        "bokeh": [(101, 245, 208), (255, 208, 87), (255, 255, 255)],
    },
    "lifestyle": {
        "label": "Natural lifestyle",
        "surface": "sunlit natural stone table beside a soft window-lit studio wall",
        "prompt": "window light, warm shadows, gentle depth of field",
        "lighting": "soft natural window light with warm reflected fill",
        "bg_top": (126, 178, 190),
        "bg_bottom": (194, 166, 132),
        "glow": (255, 231, 180),
        "plane_top": (176, 168, 151),
        "plane_bottom": (112, 101, 86),
        "bokeh": [(255, 231, 180), (205, 224, 216), (255, 245, 225)],
    },
}

DEFAULT_SCENE = STYLE_SCENES["premium_studio"]

ASPECT_LABELS = {
    "instagram_post": "square 1:1",
    "instagram_square": "square 1:1",
    "instagram_portrait": "portrait 4:5",
    "instagram_story": "vertical 9:16",
    "facebook_feed": "portrait 4:5",
    "facebook_ad": "landscape 16:9",
    "daraz_listing": "square 1:1",
    "ecommerce": "square 1:1",
    "custom": "custom canvas",
}


def normalize_style_key(style: str, analysis: Optional[Dict[str, Any]] = None) -> str:
    raw = str(style or "auto").strip().lower()
    mapped = STYLE_ALIASES.get(raw, raw)
    return normalize_template_key(mapped, analysis)


def scene_for_style(style: str, analysis: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    key = normalize_style_key(style, analysis)
    return STYLE_SCENES.get(key, DEFAULT_SCENE)


def _string_list(value: Any, limit: int = 4) -> List[str]:
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value if str(item).strip()]
    elif isinstance(value, str) and value.strip():
        items = [value.strip()]
    else:
        items = []
    return items[:limit]


def _surface_for_product(key: str, product_type: str, materials: List[str]) -> str:
    text = " ".join([product_type, *materials]).lower()
    scene = STYLE_SCENES.get(key, DEFAULT_SCENE)
    if key in {"luxury", "seasonal"} and any(
        hint in text
        for hint in ("hair", "clip", "barrette", "jewel", "watch", "perfume", "fragrance", "ring", "necklace", "bracelet", "earring")
    ):
        return "dark emerald marble vanity table"
    if any(hint in text for hint in ("shoe", "sneaker", "sandal", "boot")):
        return "textured concrete studio plinth with a soft limestone floor"
    if any(hint in text for hint in ("phone", "laptop", "headphone", "speaker", "camera", "electronic", "device")):
        return "matte graphite studio platform with clean architectural lines"
    return str(scene["surface"])


def _scene_detail(scene: Dict[str, Any], surface: str) -> str:
    detail = str(scene["prompt"]).strip()
    lowered = detail.lower()
    first_clause = detail.split(",", 1)[0].strip()
    for candidate in (surface, str(scene["surface"])):
        candidate = str(candidate).strip()
        if not candidate:
            continue
        if lowered.startswith(candidate.lower()):
            return detail[len(candidate):].lstrip(" ,.")
        if first_clause and candidate.lower().startswith(first_clause.lower()):
            return detail[len(first_clause):].lstrip(" ,.")
    return detail


def build_studio_backdrop_prompt(
    product_name: str,
    style: str,
    platform: str,
    product_analysis: Optional[Dict[str, Any]] = None,
    raw_description: str = "",
    is_interactive: bool = False,
    has_reference: bool = False,
    source_angle_count: int = 1,
) -> str:
    # The image model only paints the empty set; the real product cutout is composited
    # on top. So never name the product, its colors, or any object here (not even as
    # "no X"): FLUX ignores negation and draws whatever the prompt mentions.
    style_key = normalize_style_key(style, product_analysis)
    aspect = ASPECT_LABELS.get(str(platform or "").strip().lower(), "square 1:1")
    surfaces = {
        "luxury": "dark polished stone surface, cinematic side light, deep soft shadows",
        "premium_studio": "seamless warm beige studio surface, precise softbox lighting",
        "minimalist": "plain pale off-white surface, soft even daylight",
        "ecommerce": "plain light grey seamless sweep, bright balanced catalog lighting",
        "bold_promo": "saturated red seamless surface, crisp spotlight, strong contrast",
        "seasonal": "deep green surface, warm golden bokeh light",
        "social": "smooth purple to pink gradient surface, bright directional light",
        "lifestyle": "light wooden tabletop, warm window light, softly blurred room behind",
    }
    surface = surfaces.get(style_key, surfaces["minimalist"])
    return f"Empty background photograph, {aspect}, top-down view of a bare {surface}. Blank clear space, photorealistic."


def _product_category(
    analysis: Dict[str, Any],
    product_name: str,
    raw_description: str = "",
) -> str:
    for key in ("category", "product_type", "product_category"):
        value = str(analysis.get(key) or "").strip()
        if value:
            return value
    description = " ".join([str(product_name or ""), str(raw_description or "")]).strip()
    return description[:80]


def _interaction_for_product(category: str) -> str:
    text = category.lower()
    if any(hint in text for hint in ("laptop", "computer", "book", "notebook", "tablet", "phone", "camera")):
        return "a person naturally using the product at a clean modern desk"
    if any(hint in text for hint in ("jewel", "watch", "ring", "necklace", "bracelet", "earring", "accessory", "hair clip", "barrette")):
        return "a stylish model wearing the accessory in a realistic close-up lifestyle moment"
    if any(hint in text for hint in ("shirt", "dress", "jacket", "apparel", "clothing", "shoe", "sneaker", "sandal", "boot", "bag")):
        return "a stylish model wearing or carrying the product in a natural commercial pose"
    if any(hint in text for hint in ("mug", "cup", "bottle", "kitchen", "home", "decor", "candle", "furniture")):
        return "a person using the product in a warm, believable home setting"
    return "a person holding and using the product naturally in a polished commercial scene"


def build_interaction_scene_prompt(
    product_name: str,
    style: str,
    platform: str,
    product_analysis: Optional[Dict[str, Any]] = None,
    raw_description: str = "",
    has_reference: bool = False,
) -> str:
    analysis = product_analysis if isinstance(product_analysis, dict) else {}
    key = normalize_style_key(style, analysis)
    category = _product_category(analysis, product_name, raw_description)
    interaction = _interaction_for_product(category)
    colors = _string_list(analysis.get("colors"), 3)
    materials = _string_list(analysis.get("materials"), 3)
    features = _string_list(analysis.get("key_features"), 3)
    visual_notes = str(analysis.get("visual_notes") or "").strip()
    suggested_scene = str(analysis.get("suggested_lifestyle_scene") or "").strip()
    seller_notes = str(raw_description or "").strip()
    aspect = ASPECT_LABELS.get(str(platform or "").strip().lower(), "square 1:1")

    context_parts: List[str] = []
    if category:
        context_parts.append(f"product category: {category}")
    if colors:
        context_parts.append("visible colors: " + ", ".join(colors))
    if materials:
        context_parts.append("materials: " + ", ".join(materials))
    if features:
        context_parts.append("visible features: " + ", ".join(features))
    if visual_notes:
        context_parts.append(f"visual notes: {visual_notes[:240]}")
    if suggested_scene:
        context_parts.append(f"scene hint: {suggested_scene[:200]}")
    if seller_notes:
        context_parts.append(f"seller notes: {seller_notes[:200]}")
    context = "; ".join(context_parts) or "no additional product details"

    reference_note = (
        "An uploaded interaction reference is provided: closely match its hand pose, viewpoint, distance, "
        "product orientation, and the model's natural interaction with the product. Do not copy the reference "
        "product identity or duplicate it; integrate the exact main product into the new scene."
        if has_reference
        else "No reference interaction is uploaded. Design a natural, believable model/person pose using or wearing the product."
    )

    return (
        f"Photorealistic complete {aspect} commercial lifestyle advertisement photograph showing {interaction}. "
        f"The product context is '{product_name}' with {context}. "
        f"Use the selected '{style}' ad style consistently throughout: authentic environment, coordinated palette, "
        f"natural realistic hands or proportions, premium editorial or retail lighting appropriate to the style, "
        f"natural human pose, "
        f"realistic hands and proportions, authentic product-in-use context, cinematic shallow depth of field, "
        f"editorial advertising photography. {reference_note} "
        f"Keep calm negative space for the exact product cutout and ad typography; do not render a duplicate product "
        f"or an invented brand. Absolutely no text, logos, watermarks, borders, fake equipment, tripods, stands, "
        f"bottles, jars, podiums, pedestals, or random props. High-resolution commercial advertisement image."
    )


def _image_from_bytes(raw: bytes) -> Optional[Image.Image]:
    try:
        with Image.open(io.BytesIO(raw)) as raw_image:
            image = raw_image.convert("RGB")
            image.load()
        return image
    except Exception as exc:
        logger.warning("Could not decode generated image bytes: %s", exc)
        return None


def _decode_cloudflare_image(response: requests.Response) -> Optional[Image.Image]:
    content_type = response.headers.get("content-type", "").lower()
    if content_type.startswith("image/"):
        return _image_from_bytes(response.content)

    try:
        payload = response.json()
    except ValueError:
        logger.warning("Cloudflare image response was not JSON or image bytes")
        return None

    result = payload.get("result")
    image_data = result.get("image") if isinstance(result, dict) else None
    if image_data is None and isinstance(payload, dict):
        image_data = payload.get("image")
    if not image_data:
        logger.warning("Cloudflare image response did not contain an image")
        return None

    if isinstance(image_data, (bytes, bytearray)):
        return _image_from_bytes(bytes(image_data))
    if not isinstance(image_data, str):
        logger.warning("Cloudflare image response contained an unsupported image value")
        return None

    encoded = image_data
    if encoded.startswith("data:"):
        if "," not in encoded:
            logger.warning("Cloudflare image response contained malformed data URI")
            return None
        encoded = encoded.split(",", 1)[1]
    try:
        raw = base64.b64decode(encoded, validate=False)
    except Exception as exc:
        logger.warning("Cloudflare image response contained invalid base64: %s", exc)
        return None
    return _image_from_bytes(raw)


def _cloudflare_background_image(prompt: str) -> Optional[Image.Image]:
    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        return None

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}"
        f"/ai/run/{CLOUDFLARE_IMAGE_MODEL}"
    )
    headers = {"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"}
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "num_steps": 4,
    }
    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=CLOUDFLARE_IMAGE_TIMEOUT,
        )
        if response.status_code == 400 and "num_steps" in response.text.lower():
            logger.warning("Cloudflare rejected num_steps; retrying with prompt only")
            response = requests.post(
                url,
                headers=headers,
                json={"prompt": prompt},
                timeout=CLOUDFLARE_IMAGE_TIMEOUT,
            )
    except Exception as exc:
        logger.warning("Cloudflare Workers AI image request failed: %s", exc)
        return None

    if response.status_code != 200:
        detail = response.text[:300].replace("\n", " ")
        logger.warning(
            "Cloudflare Workers AI image request failed (HTTP %s): %s",
            response.status_code,
            detail,
        )
        return None

    image = _decode_cloudflare_image(response)
    if image is None:
        logger.warning("Cloudflare Workers AI returned an undecodable image")
    return image


def _pollinations_background_image(
    prompt: str,
    width: int,
    height: int,
) -> Optional[Image.Image]:
    seed = random.randint(1, 999999)
    encoded_prompt = "/prompt/" + quote(prompt, safe="")
    query: Dict[str, str] = {
        "width": str(int(width)),
        "height": str(int(height)),
        "seed": str(seed),
        "nologo": "true",
        "negative_prompt": (
            "products, duplicate products, people, models, hands, bottles, jars, boxes, "
            "cosmetic items, tripods, light stands, cameras, props, text, logos, brands, "
            "pedestals, podiums, risers, equipment"
        ),
    }
    url = f"https://pollinations.ai{encoded_prompt}?{urlencode(query)}"
    try:
        response = requests.get(url, timeout=POLLINATIONS_TIMEOUT)
    except Exception as exc:
        logger.warning("Pollinations image request failed: %s", exc)
        return None

    if response.status_code != 200:
        detail = response.text[:300].replace("\n", " ")
        logger.warning(
            "Pollinations image request failed (HTTP %s): %s",
            response.status_code,
            detail,
        )
        return None

    return _image_from_bytes(response.content)


def _local_gradient_image(width: int, height: int, style_hint: str = "minimalist") -> Image.Image:
    safe_width = max(1, int(width))
    safe_height = max(1, int(height))
    style_key = str(style_hint or "minimalist").strip().lower()
    palettes = {
        "luxury": ((20, 18, 16), (82, 58, 31)),
        "premium_studio": ((224, 216, 201), (112, 92, 70)),
        "minimalist": ((248, 248, 244), (218, 218, 210)),
        "ecommerce": ((246, 249, 252), (188, 205, 224)),
        "bold_promo": ((236, 52, 68), (94, 13, 30)),
        "seasonal": ((24, 92, 66), (155, 116, 48)),
        "social": ((96, 58, 190), (238, 89, 149)),
        "lifestyle": ((176, 205, 194), (218, 188, 150)),
    }
    top, bottom = palettes.get(style_key, palettes["minimalist"])
    strip = Image.new("RGB", (1, safe_height))
    strip.putdata(
        [
            tuple(
                int(top[index] + (bottom[index] - top[index]) * y / max(1, safe_height - 1))
                for index in range(3)
            )
            for y in range(safe_height)
        ]
    )
    canvas = strip.resize((safe_width, safe_height), Image.Resampling.BILINEAR).convert("RGBA")
    draw = ImageDraw.Draw(canvas, "RGBA")
    horizon = int(safe_height * 0.62)
    draw.rectangle(
        [0, horizon, safe_width, safe_height],
        fill=(255, 255, 255, 18),
    )
    draw.line(
        [(0, horizon), (safe_width, horizon)],
        fill=(255, 255, 255, 38),
        width=max(1, int(safe_height * 0.002)),
    )
    accent = (255, 255, 255, 18) if style_key not in {"bold_promo", "seasonal", "social"} else (255, 220, 150, 24)
    for index in range(8):
        y = horizon + int((safe_height - horizon) * index / 8)
        draw.line([(0, y), (safe_width, y)], fill=accent, width=1)
    return canvas.convert("RGB")


def generate_background_image(
    prompt: str,
    width: int,
    height: int,
    style_hint: str = "minimalist",
) -> Tuple[Image.Image, str]:
    clean_prompt = " ".join(str(prompt or "").split())
    if clean_prompt:
        image = _cloudflare_background_image(clean_prompt)
        if image is not None:
            return image, "cloudflare_flux"

        image = _pollinations_background_image(clean_prompt, width, height)
        if image is not None:
            return image, "pollinations_free"

    logger.warning("Network image providers failed; using local gradient backdrop")
    return _local_gradient_image(width, height, style_hint), "local_gradient"


def generate_background_image_with_warnings(
    prompt: str,
    width: int,
    height: int,
    style_hint: str = "minimalist",
) -> Tuple[Image.Image, str, List[str]]:
    clean_prompt = " ".join(str(prompt or "").split())
    if clean_prompt:
        if CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID:
            image = _cloudflare_background_image(clean_prompt)
            if image is not None:
                return image, "cloudflare_flux", []
        try:
            image = _pollinations_background_image(clean_prompt, width, height)
            if image is not None:
                return image, "pollinations_free", []
        except Exception as exc:
            logger.warning("Pollinations image request failed: %s", exc)

    warning = (
        f"AI image quota/rate limit (402/429), network, or timeout ended this request; "
        f"a clean {style_hint} style-colored fallback background was used. "
        "Please retry after the provider quota window resets, typically after an hourly or daily cycle."
    )
    logger.warning("Network image providers failed; using local gradient backdrop")
    return _local_gradient_image(width, height, style_hint), "local_gradient", [warning]


def generate_style_fallback_background(
    width: int,
    height: int,
    style_hint: str = "minimalist",
) -> Image.Image:
    """Create a guaranteed style-specific background without inventing products."""
    return _local_gradient_image(width, height, style_hint)
