from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from .creative_director import CreativeDirectorOutput
from ..compose import render_ad
from ..identity import sanitize_copy_identity
from ..templates import TEMPLATE_DEFINITIONS, _dedupe_badge
from ..validation import validate_rendered_ad

# Fixed set of distinct creative styles for variation generation
VARIATION_STYLES = [
    "luxury",
    "premium_studio",
    "minimalist",
    "ecommerce",
    "bold_promo",
    "seasonal",
    "social",
    "lifestyle",
]

# Styles are grouped by visual energy so each variation comes from a different
# art direction family instead of two near-identical looks.
STYLE_GROUPS = [
    ["luxury", "premium_studio"],
    ["minimalist", "ecommerce"],
    ["bold_promo", "seasonal"],
    ["social", "lifestyle"],
]

# Each style has a distinct visual personality description
STYLE_PERSONALITIES = {
    "luxury": {
        "mood": "cinematic and sophisticated",
        "palette": ["ffd700", "2a1a0e", "1a1a1a"],
        "composition": "product slightly off-center with subtle reflection",
        "typography": "elegant serif headline, clean sans-serif body",
        "key_elements": ["gold accents", "subtle shadows", "premium texture"],
    },
    "premium_studio": {
        "mood": "clean and magazine-quality",
        "palette": ["f5f0e8", "c9a45c", "2c3e50"],
        "composition": "product hero centered in a style-specific commercial composition with negative space",
        "typography": "magazine-style serif headline, clean body",
        "key_elements": ["warm wood pedestal", "soft studio lighting"],
    },
    "minimalist": {
        "mood": "fresh and airy",
        "palette": ["ffffff", "f2f2f2", "6b6b6b"],
        "composition": "product centered on clean whitespace",
        "typography": "clean sans-serif throughout",
        "key_elements": ["generous padding", "simple lighting"],
    },
    "ecommerce": {
        "mood": "clear and product-focused",
        "palette": ["ffffff", "e0e0e0", "336699"],
        "composition": "product centered on info card",
        "typography": "sans-serif headline, readable body",
        "key_elements": ["info card", "price tag", "CTA button"],
    },
    "bold_promo": {
        "mood": "high-impact and promotional",
        "palette": ["ff0000", "fcd116", "2a2a2a"],
        "composition": "product centered with discount badge, dynamic angle",
        "typography": "bold display type, high contrast",
        "key_elements": ["oversized discount badge", "price strike-through"],
    },
    "seasonal": {
        "mood": "celebratory and warm",
        "palette": ["228b22", "daa520", "8b4513"],
        "composition": "product centered with subtle seasonal accents",
        "typography": "elegant serif with decorative elements",
        "key_elements": ["seasonal ornaments", "warm color palette"],
    },
    "social": {
        "mood": "vibrant and thumb-stopping",
        "palette": ["ee82ee", "f472b6", "1dd1f2"],
        "composition": "product centered with gradient background",
        "typography": "playful display type, friendly sans-serif",
        "key_elements": ["gradient background", "dynamic shapes"],
    },
    "lifestyle": {
        "mood": "natural and editorial",
        "palette": ["8fb9ad", "f4ce14", "2e7d32"],
        "composition": "product in natural environment, grounded",
        "typography": "warm serif headline, approachable body",
        "key_elements": ["natural setting", "warm sunlight", "organic textures"],
    },
}

STYLE_BADGES = {
    "luxury": "SIGNATURE EDITION",
    "premium_studio": "STUDIO SERIES",
    "minimalist": "",
    "ecommerce": "BEST SELLER",
    "bold_promo": "LIMITED OFFER",
    "seasonal": "GIFT EDITION",
    "social": "TRENDING NOW",
    "lifestyle": "EVERYDAY ESSENTIAL",
}

STYLE_HEADLINES = {
    "luxury": "TIMELESS ELEGANCE",
    "premium_studio": "PREMIUM QUALITY",
    "minimalist": "PURE ESSENTIALS",
    "ecommerce": "SHOP THE COLLECTION",
    "bold_promo": "LIMITED TIME OFFER",
    "seasonal": "SEASONAL GIFT IDEAS",
    "social": "TRENDING NOW",
    "lifestyle": "MADE FOR EVERY MOMENT",
}

STYLE_SUPPORTING = {
    "luxury": "QUALITY IN EVERY DETAIL",
    "premium_studio": "DESIGNED TO STAND OUT",
    "minimalist": "LESS, BUT BETTER",
    "ecommerce": "SHOP WITH CONFIDENCE",
    "bold_promo": "LIMITED-TIME DEAL",
    "seasonal": "A GIFT TO REMEMBER",
    "social": "UPGRADE YOUR EVERYDAY",
    "lifestyle": "MADE FOR YOUR LIFESTYLE",
}

STYLE_CTAS = {
    "luxury": "DISCOVER MORE",
    "premium_studio": "EXPLORE COLLECTION",
    "minimalist": "SHOP NOW",
    "ecommerce": "SHOP NOW",
    "bold_promo": "CLAIM OFFER",
    "seasonal": "GIFT IT TODAY",
    "social": "UPGRADE YOURS",
    "lifestyle": "MAKE IT MINE",
}

STYLE_CONCEPTS = {
    "luxury": "Editorial gold on a dark stage",
    "premium_studio": "Magazine studio pedestal",
    "minimalist": "Gallery-like whitespace",
    "ecommerce": "Clear conversion info card",
    "bold_promo": "High-energy offer blitz",
    "seasonal": "Warm celebratory gifting",
    "social": "Thumb-stopping gradient pop",
    "lifestyle": "Natural daylight scene",
}


def select_variation_styles(
    director_output: CreativeDirectorOutput,
    variation_count: int,
) -> List[str]:
    """Choose ``variation_count`` genuinely distinct styles.

    The Creative Director's recommended style is used for the first variation,
    then each remaining pick comes from a different visual-energy group.
    """
    count = max(1, min(int(variation_count), len(VARIATION_STYLES)))
    recommended = director_output.advertising_strategy.recommended_style
    if recommended not in VARIATION_STYLES:
        recommended = "premium_studio"

    rec_group = next(
        (idx for idx, group in enumerate(STYLE_GROUPS) if recommended in group),
        None,
    )
    selected: List[str] = [recommended]
    if rec_group is None:
        ordered_groups = list(STYLE_GROUPS)
    else:
        ordered_groups = [STYLE_GROUPS[rec_group]] + [
            group for idx, group in enumerate(STYLE_GROUPS) if idx != rec_group
        ]

    for group in ordered_groups:
        if len(selected) >= count:
            break
        if recommended in group:
            continue
        for candidate in group:
            if candidate not in selected:
                selected.append(candidate)
                break

    if len(selected) < count:
        for candidate in VARIATION_STYLES:
            if len(selected) >= count:
                break
            if candidate not in selected:
                selected.append(candidate)

    return selected[:count]


def _generate_headline_variation(pa: Any, style: str) -> str:
    """Generate a style-specific headline variation."""
    brand = (pa.brand or "").strip()
    product_type = (pa.product_type or "").strip()

    if style == "luxury":
        return f"{brand.upper()} ELEGANCE" if brand else STYLE_HEADLINES["luxury"]
    if style == "premium_studio":
        return (
            f"PREMIUM {product_type.upper()}"
            if product_type
            else STYLE_HEADLINES["premium_studio"]
        )
    return STYLE_HEADLINES.get(style, "DISCOVER MORE")


def _generate_supporting_copy(pa: Any, style: str) -> str:
    """Generate style-specific supporting copy."""
    return STYLE_SUPPORTING.get(style, "QUALITY YOU CAN TRUST")


def _generate_cta_variation(style: str) -> str:
    """Generate style-specific CTA."""
    return STYLE_CTAS.get(style, "SHOP NOW")


def _generate_badge_variation(style: str, base_badge: Optional[str] = None) -> str:
    if style in STYLE_BADGES:
        return STYLE_BADGES[style]
    return str(base_badge or "")


def _generate_variation_brief(
    director_output: CreativeDirectorOutput,
    variation_index: int,
    total_variations: int = 3,
    style: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a distinct creative brief for one variation."""
    brief = director_output.creative_brief
    pa = brief.product_analysis
    style_key = style if style in STYLE_PERSONALITIES else VARIATION_STYLES[variation_index % len(VARIATION_STYLES)]
    personality = STYLE_PERSONALITIES[style_key]
    concept = STYLE_CONCEPTS.get(style_key, f"{style_key.replace('_', ' ').title()} concept")
    key_elements_text = ", ".join(personality["key_elements"])
    explanation = (
        f"{personality['composition'][0].upper() + personality['composition'][1:]}. "
        f"{personality['typography'][0].upper() + personality['typography'][1:]}. "
        f"Visual elements: {key_elements_text}."
    )

    product_desc = pa.product_type or "product"
    brand_note = f"brand '{pa.brand}'" if pa.brand else "visible branding"

    return {
        # Core identity preserved across all variations
        "product_analysis": {
            "product_type": pa.product_type,
            "brand": pa.brand,
            "main_colors": pa.main_colors,
            "key_features": pa.key_features,
            "visible_text": pa.visible_text,
        },
        # Variation-specific style
        "style": style_key,
        "style_label": TEMPLATE_DEFINITIONS.get(style_key, {}).get("label", style_key.title()),
        "concept": concept,
        "explanation": explanation,
        "visual_mood": personality["mood"],
        "color_palette": personality["palette"],
        "composition_direction": personality["composition"],
        "typography_direction": personality["typography"],
        "key_elements": personality["key_elements"],
        # Headline and copy with style-specific variations
        "recommended_headline": _generate_headline_variation(pa, style_key),
        "supporting_copy": _generate_supporting_copy(pa, style_key),
        "cta_recommendation": _generate_cta_variation(style_key),
        "badge": _generate_badge_variation(style_key),
        # Product preservation (critical - same for all variations)
        "product_preservation": (
            f"{product_desc} with original pixels, {brand_note} and all visible "
            "details preserved exactly"
        ),
        "variation_index": variation_index,
        "total_variations": total_variations,
    }


def build_variation_copy(
    base_copy: Dict[str, Any],
    director_output: CreativeDirectorOutput,
    style: str,
    variation_brief: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create identity-sanitized copy for one variation style."""
    copy = dict(base_copy or {})
    copy["headline"] = variation_brief.get("recommended_headline") or copy.get("headline") or ""
    copy["supporting_text"] = variation_brief.get("supporting_copy") or ""
    copy["cta"] = variation_brief.get("cta_recommendation") or copy.get("cta") or "Shop Now"
    badge = variation_brief.get("badge")
    discount = str((pricing or {}).get("discount_badge") or copy.get("discount_badge") or "").strip()
    copy["badge"] = _dedupe_badge(str(badge or "").strip(), discount)
    copy["discount_badge"] = discount
    copy["_pricing"] = pricing
    copy["layout_preset"] = str(copy.get("layout_preset") or "center_grounded")
    copy, _ = sanitize_copy_identity(copy, identity)
    return copy


def render_variation(
    *,
    cutout_img: Image.Image,
    identity: Dict[str, Any],
    copy: Dict[str, Any],
    style: str,
    width: int,
    height: int,
    pricing: Optional[Dict[str, Any]] = None,
    logo_img: Optional[Image.Image] = None,
    accent_color: Optional[str] = None,
    product_scale: float = 1.0,
    product_position: str = "auto",
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Render and validate a single variation."""
    ad_img, metadata = render_ad(
        cutout_img=cutout_img,
        template=style,
        width=width,
        height=height,
        copy=copy,
        identity=identity,
        pricing=pricing,
        logo_img=logo_img,
        background_image=None,
        scene_source="programmatic_studio",
        is_interactive=False,
        accent_color=accent_color,
        product_scale=product_scale,
        product_position=product_position,
    )
    validation = validate_rendered_ad(
        image=ad_img,
        metadata=metadata,
        cutout_img=cutout_img,
        copy=copy,
        identity=identity,
        pricing=pricing,
        expected_width=width,
        expected_height=height,
    )
    return ad_img, {"metadata": metadata, "validation": validation}


def _initial_variation_item(
    *,
    variation_id: str,
    variation_index: int,
    variation_brief: Dict[str, Any],
    width: int,
    height: int,
) -> Dict[str, Any]:
    style = variation_brief["style"]
    return {
        "variation_index": variation_index,
        "variation_id": f"{variation_id}_v{variation_index + 1}",
        "style": style,
        "template": style,
        "template_label": variation_brief["style_label"],
        "style_label": variation_brief["style_label"],
        "concept": variation_brief.get("concept"),
        "explanation": variation_brief.get("explanation"),
        "visual_mood": variation_brief["visual_mood"],
        "color_palette": variation_brief["color_palette"],
        "composition": variation_brief["composition_direction"],
        "typography": variation_brief["typography_direction"],
        "product_preservation": variation_brief["product_preservation"],
        "headline": variation_brief["recommended_headline"],
        "supporting_text": variation_brief["supporting_copy"],
        "cta": variation_brief["cta_recommendation"],
        "badge": variation_brief["badge"],
        "status": "pending",
        "error": None,
        "quality_score": 0,
        "width": width,
        "height": height,
        "mode": "studio",
        "exports": [],
        "selected": False,
        "brief_used": variation_brief,
    }


def render_single_variation(
    *,
    variation_id: str,
    variation_index: int,
    style: str,
    total_variations: int = 3,
    cutout_img: Image.Image,
    identity: Dict[str, Any],
    director_output: CreativeDirectorOutput,
    base_copy: Dict[str, Any],
    width: int,
    height: int,
    platform: str = "instagram_square",
    language: str = "en",
    pricing: Optional[Dict[str, Any]] = None,
    logo_img: Optional[Image.Image] = None,
    accent_color: Optional[str] = None,
    product_scale: float = 1.0,
    product_position: str = "auto",
    copy_overrides: Optional[Dict[str, Any]] = None,
    export_writer: Optional[
        Callable[[str, Image.Image], Tuple[List[Dict[str, Any]], Dict[str, str], List[str]]]
    ] = None,
) -> Dict[str, Any]:
    """Render, validate and optionally export a single variation item.

    Used both by the multi-variation generator and by per-variation
    regeneration. Never raises: failures are captured in ``item["error"]``.
    """
    variation_brief = _generate_variation_brief(
        director_output,
        variation_index,
        total_variations,
        style=style,
    )
    item = _initial_variation_item(
        variation_id=variation_id,
        variation_index=variation_index,
        variation_brief=variation_brief,
        width=width,
        height=height,
    )
    item["status"] = "rendering"
    try:
        copy = build_variation_copy(
            base_copy=base_copy,
            director_output=director_output,
            style=style,
            variation_brief=variation_brief,
            identity=identity,
            pricing=pricing,
        )
        for key in ("headline", "supporting_text", "cta", "badge"):
            value = (copy_overrides or {}).get(key)
            if isinstance(value, str):
                if key == "badge":
                    copy[key] = value.strip()
                elif value.strip():
                    copy[key] = value.strip()
        if copy_overrides:
            copy, _ = sanitize_copy_identity(copy, identity)

        ad_img, render_info = render_variation(
            cutout_img=cutout_img,
            identity=identity,
            copy=copy,
            style=style,
            width=width,
            height=height,
            pricing=pricing,
            logo_img=logo_img,
            accent_color=accent_color,
            product_scale=product_scale,
            product_position=product_position,
        )
        validation = render_info["validation"]

        exports: List[Dict[str, Any]] = []
        ad_url = None
        ad_jpeg_url = None
        high_res_url = None
        high_res_jpeg_url = None
        export_warnings: List[str] = []
        if export_writer is not None:
            prefix = f"{variation_id}_v{variation_index + 1}"
            exports, _, export_warnings = export_writer(prefix, ad_img)
            for entry in exports:
                fmt = entry.get("format")
                if fmt == "png":
                    ad_url = entry.get("url")
                elif fmt == "jpeg":
                    ad_jpeg_url = entry.get("url")
                elif fmt == "high_res_png":
                    high_res_url = entry.get("url")
                elif fmt == "high_res_jpeg":
                    high_res_jpeg_url = entry.get("url")
            if export_warnings:
                validation["warnings"] = list(
                    dict.fromkeys([*validation.get("warnings", []), *export_warnings])
                )

        item.update(
            {
                "status": "done",
                "headline": copy.get("headline") or item["headline"],
                "supporting_text": copy.get("supporting_text") or item["supporting_text"],
                "cta": copy.get("cta") or item["cta"],
                "badge": copy.get("badge") or "",
                "discount_badge": copy.get("discount_badge") or None,
                "caption": copy.get("caption"),
                "ad_url": ad_url,
                "ad_jpeg_url": ad_jpeg_url,
                "high_res_url": high_res_url,
                "high_res_jpeg_url": high_res_jpeg_url,
                "exports": exports,
                "validation": validation,
                "quality_score": int(validation.get("score") or 0),
                "mode": render_info["metadata"].get("mode", "studio"),
                "warnings": validation.get("warnings") or [],
            }
        )
    except Exception as exc:  # isolate per-variation failure
        item["status"] = "error"
        item["error"] = str(exc)[:400]
    return item


def generate_multi_variation_advertisements(
    *,
    job_id: str,
    cutout_img: Image.Image,
    identity: Dict[str, Any],
    director_output: CreativeDirectorOutput,
    base_copy: Dict[str, Any],
    width: int,
    height: int,
    platform: str = "instagram_square",
    language: str = "en",
    pricing: Optional[Dict[str, Any]] = None,
    variation_count: int = 3,
    logo_img: Optional[Image.Image] = None,
    accent_color: Optional[str] = None,
    product_scale: float = 1.0,
    product_position: str = "auto",
    styles: Optional[List[str]] = None,
    copy_overrides: Optional[Dict[str, Any]] = None,
    export_writer: Optional[
        Callable[[str, Image.Image], Tuple[List[Dict[str, Any]], Dict[str, str], List[str]]]
    ] = None,
    progress_callback: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """Generate ``variation_count`` distinct ads from the same product cutout.

    The product cutout is rendered unchanged into every variation, so the
    original product pixels and visible branding are preserved. Each variation
    uses a different template style, palette, composition, headline and CTA.
    Individual variation failures are isolated and reported per item.
    """
    variation_count = max(3, min(int(variation_count), 5))
    selected_styles = list(styles) if styles else select_variation_styles(director_output, variation_count)
    selected_styles = selected_styles[:variation_count]
    copy_overrides = copy_overrides or {}

    results: List[Dict[str, Any]] = []
    for index, style in enumerate(selected_styles):
        variation_brief = _generate_variation_brief(
            director_output,
            index,
            variation_count,
            style=style,
        )
        pending = _initial_variation_item(
            variation_id=job_id,
            variation_index=index,
            variation_brief=variation_brief,
            width=width,
            height=height,
        )
        pending["status"] = "rendering"
        if progress_callback:
            progress_callback(index, dict(pending))

        item = render_single_variation(
            variation_id=job_id,
            variation_index=index,
            style=style,
            total_variations=variation_count,
            cutout_img=cutout_img,
            identity=identity,
            director_output=director_output,
            base_copy=base_copy,
            width=width,
            height=height,
            platform=platform,
            language=language,
            pricing=pricing,
            logo_img=logo_img,
            accent_color=accent_color,
            product_scale=product_scale,
            product_position=product_position,
            copy_overrides=copy_overrides.get(index) or copy_overrides.get(str(index)) or {},
            export_writer=export_writer,
        )
        results.append(item)
        if progress_callback:
            progress_callback(index, dict(item))

    return results


def get_variation_comparison_data(
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Shape variation results for the comparison gallery UI."""
    concepts = []
    for result in results:
        concepts.append(
            {
                "variation_id": result.get("variation_index", 0),
                "style": result.get("style", "unknown"),
                "style_label": result.get("style_label", ""),
                "headline": result.get("headline", "N/A"),
                "supporting_text": result.get("supporting_text", ""),
                "cta": result.get("cta", "SHOP NOW"),
                "color_palette": result.get("color_palette", []),
                "composition": result.get("composition", ""),
                "typography": result.get("typography", ""),
                "visual_mood": result.get("visual_mood", ""),
                "product_preservation": result.get("product_preservation", ""),
                "quality_score": result.get("quality_score", 0),
                "selected": bool(result.get("selected")),
                "status": result.get("status", "pending"),
                "has_error": bool(result.get("error")),
                "error": result.get("error"),
                "ad_url": result.get("ad_url"),
                "exports": result.get("exports") or [],
                "validation": result.get("validation"),
            }
        )
    return {
        "variation_count": len(results),
        "product_concepts": concepts,
    }
