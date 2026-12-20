from __future__ import annotations

from typing import Any, Dict, List, Optional

from .creative_director import (
    ProductAnalysis,
    AdvertisingStrategy,
    CreativeBrief,
    CreativeDirectorOutput,
)


def _extract_product_analysis(
    image_paths: List[str],
    raw_description: str,
    existing_analysis: Optional[Dict[str, Any]] = None,
    product_identity: Optional[Dict[str, Any]] = None,
) -> ProductAnalysis:
    """Extract structured product analysis from the analysis pipeline.

    Reuses an already-computed analysis dictionary (and resolved product
    identity) when provided so the pipeline does not pay for a second
    multimodal AI call.
    """
    analysis = existing_analysis
    if not isinstance(analysis, dict):
        from .services import analyze_product

        try:
            analysis = analyze_product(image_paths, raw_description=raw_description)
        except Exception:
            analysis = None

    if not isinstance(analysis, dict):
        return ProductAnalysis(uncertainties=["Product analysis failed or unavailable."])

    # Extract brand from visible_brand (prefer authoritative identity when given)
    identity = product_identity if isinstance(product_identity, dict) else {}
    brand = identity.get("authoritative_brand") or analysis.get("visible_brand")
    brand_confidence = analysis.get("brand_confidence")
    if brand and not brand_confidence:
        brand_confidence = 0.9
    if brand is not None:
        try:
            brand_confidence = float(brand_confidence) if brand_confidence else None
        except (ValueError, TypeError):
            brand_confidence = None

    # Extract main colors from analysis if available
    colors = analysis.get("colors")
    main_colors = [c.lstrip("#") for c in colors] if isinstance(colors, list) else None

    # Extract key features
    features = analysis.get("key_features")
    if isinstance(features, str):
        key_features = [features]
    elif isinstance(features, list):
        key_features = [str(f) for f in features]
    else:
        key_features = None

    # Extract visible text
    visible_text = analysis.get("visible_text")
    if isinstance(visible_text, str):
        visible_text = [visible_text]
    elif isinstance(visible_text, list):
        visible_text = [str(v) for v in visible_text]
    else:
        visible_text = None

    # Extract materials
    materials = analysis.get("materials")
    if isinstance(materials, str):
        materials = [materials]
    elif isinstance(materials, list):
        materials = [str(m) for m in materials]
    else:
        materials = None

    # Extract product type
    product_type = analysis.get("product_type")

    # Extract distinctive features
    distinctive = analysis.get("distinctive_features") or analysis.get("visual_notes")
    if isinstance(distinctive, str):
        distinctive = [distinctive]
    elif not isinstance(distinctive, list):
        distinctive = []

    # Build uncertainties list
    uncertainties = []
    if not brand:
        uncertainties.append("No visible brand detected in product images.")
    if not main_colors:
        uncertainties.append("Main product colors could not be determined.")
    if not key_features:
        uncertainties.append("Key product features not identified.")

    return ProductAnalysis(
        product_type=product_type,
        brand=brand,
        brand_confidence=brand_confidence,
        main_colors=main_colors,
        materials=materials,
        key_features=key_features,
        visible_text=visible_text,
        shape_characteristics=analysis.get("shape"),
        distinctive_features=distinctive,
        target_audience_guess=analysis.get("target_audience"),
        product_subcategory=analysis.get("product_subcategory"),
        uncertainties=uncertainties,
    )


def _determine_recommended_style(
    product_analysis: ProductAnalysis, platform: str
) -> str:
    """Determine the most appropriate advertising style based on product analysis."""
    product_type = (product_analysis.product_type or "").lower()

    # Luxury hints
    luxury_hints = (
        "watch",
        "jewel",
        "perfume",
        "fragrance",
        "ring",
        "necklace",
        "bracelet",
        "sunglass",
        "luxury",
    )

    # Check for luxury products first
    if any(hint in product_type for hint in luxury_hints):
        return "luxury"

    # Platform-based defaults
    if platform == "instagram_square":
        return "minimalist"
    if platform == "instagram_portrait":
        return "ecommerce"
    if platform == "instagram_story":
        return "social"
    if platform == "facebook_feed":
        return "premium_studio"
    if platform == "ecommerce":
        return "ecommerce"

    # Default based on any remaining product type clues
    if product_type:
        if "watch" in product_type or "clock" in product_type:
            return "luxury"
        if "phone" in product_type or "device" in product_type:
            return "minimalist"
        if "bag" in product_type or "shoe" in product_type:
            return "bold_promo"

    return "premium_studio"


def _determine_visual_mood(
    product_analysis: ProductAnalysis, style: str
) -> str:
    """Determine the visual mood for the advertisement."""
    # Base mood on style
    moods = {
        "luxury": "cinematic and sophisticated",
        "premium_studio": "clean and magazine-quality",
        "minimalist": "fresh and airy",
        "ecommerce": "clear and product-focused",
        "bold_promo": "high-impact and promotional",
        "seasonal": "celebratory and warm",
        "social": "vibrant and thumb-stopping",
        "lifestyle": "natural and editorial",
    }
    return moods.get(style, "professional and polished")


def _determine_color_palette(
    product_analysis: ProductAnalysis, style: str
) -> Optional[List[str]]:
    """Determine recommended color palette."""
    # Use product's main colors if available
    if product_analysis.main_colors:
        return product_analysis.main_colors[:3]

    # Style-based palettes
    palettes = {
        "luxury": ["ffd700", "2a1a0e", "1a1a1a"],  # gold, dark brown, black
        "premium_studio": ["f5f0e8", "c9a45c", "2c3e50"],  # warm neutral, gold, dark blue
        "minimalist": ["ffffff", "f2f2f2", "6b6b6b"],  # whites and grays
        "ecommerce": ["ffffff", "e0e0e0", "336699"],  # clean palette
        "bold_promo": ["ff0000", "fcd116", "2a2a2a"],  # red, yellow, dark
        "seasonal": ["228b22", "daa520", "8b4513"],  # green, gold, brown
        "social": ["ee82ee", "f472b6", "1dd1f2"],  # purple, pink, cyan
        "lifestyle": ["8fb9ad", "f4ce14", "2e7d32"],  # teal, yellow, dark green
    }
    return palettes.get(style)


def _determine_composition(
    product_analysis: ProductAnalysis, style: str, platform: str
) -> str:
    """Determine product composition/direction."""
    product_type = (product_analysis.product_type or "").lower()

    # Style-specific composition guidelines
    if style == "luxury":
        return "product presented as the premium hero in a cinematic editorial composition, rule-of-thirds or symmetrical negative space"
    if style == "premium_studio":
        return "product hero centered in a magazine-quality controlled studio set, balanced architecture and precise soft lighting"
    if style == "minimalist":
        return "product centered or naturally grounded in clean whitespace, generous negative space and one quiet surface"
    if style == "ecommerce":
        return "product centered in catalog-clean isolation with a calm lower or left area for price and offer copy"
    if style == "bold_promo":
        return "product framed by a high-energy sale composition, dynamic angle and generous calm area for a discount badge"
    if style == "seasonal":
        return "product centered in a tasteful seasonal setting with coordinated accents kept outside the hero area"
    if style == "social":
        return "product as a vivid central focal point with modern social-media depth and clear copy space"
    if style == "lifestyle":
        return "product in natural environment, slightly off-center, grounded composition"

    # Platform adjustments
    if platform == "instagram_story":
        return "tall composition, product centered vertically"
    if platform == "instagram_square":
        return "balanced square composition, centered"

    return "product centered with balanced composition"


def _determine_typography(
    product_analysis: ProductAnalysis, style: str
) -> str:
    """Determine typography direction."""
    typographies = {
        "luxury": "elegant serif headline, clean sans-serif body with fine detail",
        "premium_studio": "magazine-style serif headline, clean body text",
        "minimalist": "clean sans-serif throughout, generous line height",
        "ecommerce": "sans-serif headline, readable body with hierarchy",
        "bold_promo": "bold display type, high contrast, impactful",
        "seasonal": "elegant serif with decorative elements",
        "social": "playful display type, friendly sans-serif body",
        "lifestyle": "warm serif headline, approachable body",
    }
    return typographies.get(style, "clean sans-serif throughout")


def _determine_headline(
    product_analysis: ProductAnalysis, style: str
) -> str:
    """Generate a headline based on product analysis and style."""
    brand = product_analysis.brand or ""
    product_type = product_analysis.product_type or ""

    # Build headline components
    type_descriptors = {
        "watch": "TIMELESS",
        "perfume": "FRAGRANCE",
        "shoe": "STEP OUT",
        "bag": "CARRY STYLE",
    }

    # Simple headline generation based on product type and brand
    if brand and product_type:
        # If we have both brand and type, create a brand + type headline
        type_key = product_type.split()[0] if product_type.split() else "PRODUCT"
        return f"{brand.upper()} {type_descriptors.get(type_key, 'ESSENTIAL')}"
    elif brand:
        return brand.upper()[:6]
    elif product_type:
        return type_descriptors.get(product_type.split()[0] if product_type.split() else "PRODUCT", "ESSENTIAL")[:6]
    else:
        # Fallback: use product features if available
        if product_analysis.key_features:
            feature = product_analysis.key_features[0]
            return feature.upper()[:6]
        return "DISCOVER MORE"[:6]


def _determine_cta(style: str, pricing_available: bool) -> str:
    """Generate CTA recommendation based on style and pricing."""
    ctas = {
        "luxury": "DISCOVER MORE",
        "premium_studio": "EXPLORE COLLECTION",
        "minimalist": "SHOP NOW",
        "ecommerce": "SHOP NOW",
        "bold_promo": "CLAIM OFFER",
        "seasonal": "GIFT IT TODAY",
        "social": "UPGRADE YOURS",
        "lifestyle": "MAKE IT MINE",
    }
    base = ctas.get(style, "SHOP NOW")
    if pricing_available:
        # If we have pricing, we can include discount info
        return base
    return base


def _determine_preservation_requirements(
    product_analysis: ProductAnalysis
) -> str:
    """Determine product preservation requirements."""
    parts = []
    if product_analysis.brand:
        parts.append(f"brand '{product_analysis.brand}' must remain authentic and untouched")
    if product_analysis.key_features:
        parts.append("key visible features must be preserved")
    if product_analysis.main_colors:
        parts.append("product colors must match original")
    if product_analysis.visible_text:
        parts.append("any visible labels/logos must be preserved exactly")
    if not parts:
        parts.append("original product pixels must be preserved as the source of truth")
    return ". ".join(parts) + "."


def creative_director(
    image_paths: List[str],
    raw_description: str = "",
    platform: str = "instagram_square",
    language: str = "en",
    product_analysis: Optional[Dict[str, Any]] = None,
    product_identity: Optional[Dict[str, Any]] = None,
) -> CreativeDirectorOutput:
    """
    AI Creative Director - behaves like an experienced commercial advertising art director.

    Analyzes the uploaded product and develops a complete creative strategy before
    generating an advertisement. Does NOT immediately generate a random background
    and place the product on it.

    ``product_analysis`` and ``product_identity`` may be supplied by the caller
    to reuse the pipeline's already-computed analysis and identity resolution.

    Returns a structured CreativeDirectorOutput suitable for the rendering engine.
    """
    # Step 1: Product Analysis
    product_analysis = _extract_product_analysis(
        image_paths,
        raw_description,
        existing_analysis=product_analysis,
        product_identity=product_identity,
    )

    # Step 2: Determine recommended style
    recommended_style = _determine_recommended_style(product_analysis, platform)

    # Step 3: Develop advertising strategy
    visual_mood = _determine_visual_mood(product_analysis, recommended_style)
    color_palette = _determine_color_palette(product_analysis, recommended_style)
    composition = _determine_composition(product_analysis, recommended_style, platform)
    typography = _determine_typography(product_analysis, recommended_style)
    headline = _determine_headline(product_analysis, recommended_style)
    cta = _determine_cta(recommended_style, product_analysis.brand is not None)
    preservation = _determine_preservation_requirements(product_analysis)

    # Build the advertising strategy
    strategy = AdvertisingStrategy(
        recommended_style=recommended_style,
        target_audience=f"{product_analysis.product_type or 'general'} consumers",
        advertising_objective="drive sales and brand engagement",
        visual_mood=visual_mood,
        color_palette=color_palette,
        background_concept=f"{recommended_style} creative environment complementing {product_analysis.product_type or 'the product'}",
        lighting_direction="controlled and directional to highlight product features",
        composition_direction=composition,
        typography_direction=typography,
        recommended_headline=headline,
        supporting_copy=product_analysis.key_features[0] if product_analysis.key_features else "quality demonstrated",
        cta_recommendation=cta,
        recommended_formats=[platform],
        creative_variations=f"{recommended_style} with distinct visual directions",
        product_preservation_requirements=preservation,
        confidence_and_uncertainties=product_analysis.uncertainties
        or "Product analysis based on available images; brand and feature certainty varies.",
    )

    # Build the product analysis
    brief = CreativeBrief(
        product_analysis=product_analysis,
        advertising_strategy=strategy,
    )

    # Build uncertainties list
    uncertainties = product_analysis.uncertainties or []

    # Compute a confidence score based on what we found
    confidence_factors = 1.0
    if product_analysis.brand:
        confidence_factors *= 0.9  # Brand detection reduces uncertainty
    if product_analysis.main_colors:
        confidence_factors *= 0.95
    if product_analysis.key_features:
        confidence_factors *= 0.9
    if product_analysis.product_type:
        confidence_factors *= 0.85

    confidence_score = min(1.0, max(0.0, confidence_factors))

    return CreativeDirectorOutput(
        product_analysis=product_analysis,
        advertising_strategy=strategy,
        creative_brief=brief,
        confidence_score=confidence_score,
        uncertainties=uncertainties,
    )
