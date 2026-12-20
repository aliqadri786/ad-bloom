import base64
import io
import json
import re
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps

from .config import TASK_REGISTRY
from .pool import get_pool
from .creative_director import CreativeDirectorOutput


def build_copy_prompt(
    product_name: str,
    style: str,
    platform: str,
    language: str,
    raw_description: str = "",
    product_analysis: Optional[Dict[str, Any]] = None,
    pricing: Optional[Dict[str, Any]] = None,
    is_interactive: bool = False,
    product_identity: Optional[Dict[str, Any]] = None,
) -> str:
    analysis_text = (
        json.dumps(product_analysis, ensure_ascii=False)
        if isinstance(product_analysis, dict) and product_analysis
        else "No visual analysis available."
    )
    pricing_text = (
        json.dumps(pricing, ensure_ascii=False)
        if isinstance(pricing, dict) and pricing
        else "No pricing information provided."
    )
    identity = product_identity if isinstance(product_identity, dict) else {}
    authoritative_brand = identity.get("authoritative_brand") or ""
    forbidden = identity.get("forbidden_brands") or []
    identity_block = json.dumps(
        {
            "display_name": identity.get("display_name") or product_name,
            "authoritative_brand": authoritative_brand,
            "brand_source": identity.get("brand_source") or "none",
            "brand_conflict_detected": bool(identity.get("brand_conflict_detected")),
            "conflict_terms": identity.get("conflict_terms") or [],
            "never_mention_brands": forbidden[:80],
        },
        ensure_ascii=False,
    )
    brand_rule = (
        f"The ONLY permitted brand name is '{authoritative_brand}'. Never mention any other brand, "
        "even if the product name or seller notes contain one."
        if authoritative_brand
        else "No brand is confirmed. Do not invent or mention any brand name."
    )

    if language == "ur":
        language_instruction = (
            "Write headline, supporting_text, caption, professional_description, and cta in natural Urdu script. "
            "Hashtags and seo_keywords may include a mix of Urdu and English search terms."
        )
    elif language == "bilingual":
        language_instruction = (
            "Write the headline, supporting_text, caption, professional_description, and cta in English, and append "
            "a natural Urdu translation/line for each so the copy is genuinely bilingual. "
            "Hashtags and seo_keywords should include both English and Urdu terms."
        )
    else:
        language_instruction = "Write all copy in clear, persuasive English."

    prompt = f"""
You are an expert e-commerce copywriter and conversion strategist.
Act as a commercial Art Director after inspecting the uploaded product photo.
Create a high-converting social media ad kit for the product below.

- Product Name: {product_name}
- Aesthetic/Style: {style}
- Platform: {platform}
- Target Language: {language}
- Language instruction: {language_instruction}
- Raw seller notes: {raw_description or "None provided"}
- Is interactive/lifestyle scene: {str(bool(is_interactive)).lower()}
- Product analysis: {analysis_text[:2200]}
- Pricing context: {pricing_text}
- Identity context: {identity_block[:2600]}
- Copywriting requirement: {language_instruction}

CRITICAL RULES:
- {brand_rule}
- Use ONLY facts visible in the product analysis or explicitly supplied by the seller.
- Never invent materials, specifications, discounts, warranties, origins, or claims.
- Do not alter product details to match a different brand or category.
- If pricing is absent, do not invent prices or discounts.
- Keep the headline short enough for a poster ad (3-6 words) and supporting_text a compact tagline (2-5 words).
- Write "background_scene_prompt" as a complete, product-specific commercial advertisement image prompt.
  Treat the selected style exactly as a real ad style:
  luxury = cinematic premium set with rich materials and editorial negative space;
  premium_studio = magazine-quality controlled studio;
  minimalist = clean pale background and quiet white-space;
  ecommerce = catalog-clean centered isolation with calm offer area;
  bold_promo = high-energy sale set with strong contrast and discount-ready negative space;
  seasonal = tasteful coordinated celebration setting;
  social = vivid thumb-stopping modern campaign;
  lifestyle = believable warm real-world setting.
  Never describe a fixed generic podium or surface. Describe an environment tailored to the exact product category,
  visible materials, shape, colors and seller context. Do not invent fake competing products.
  If a lifestyle/reference interaction is expected, design a person/model naturally using or wearing the exact product;
  when a reference pose is supplied, match that interaction but preserve the main product identity.
  Never use "studio setup", "empty-stage", "vanity products", "podium", or "pedestal".
  Exclude random bottles, jars, tripods, stands, cameras, props, duplicated products, text, logos and equipment.
- Always end "background_scene_prompt" with ", completely empty flat surface, no bottles, no jars, no tripods, no light stands, no cameras, no props, no objects, no text".
- Choose "layout_preset" from exactly: "center_grounded", "split_left_text", "top_hero_card".
- Use "split_left_text" for flat-lays or wide/multi-item sets, "top_hero_card" for tall hero products, and "center_grounded" otherwise.

Return ONLY a valid raw JSON object without markdown, code fences, or extra text, using exactly these keys:
{{
  "headline": "A short, punchy 3-6 word headline",
  "supporting_text": "A compact 2-5 word tagline",
  "caption": "An engaging 2-3 sentence ad caption highlighting benefits and value proposition",
  "professional_description": "A detailed product description for an e-commerce listing (50-90 words) covering visible materials, design, and use cases",
  "key_selling_points": ["selling point 1", "selling point 2", "selling point 3"],
  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5", "#tag6", "#tag7", "#tag8"],
  "seo_keywords": ["keyword 1", "keyword 2", "keyword 3", "keyword 4", "keyword 5", "keyword 6"],
  "cta": "Call to action button phrase (e.g. Shop Now, Claim Offer, Explore Collection)",
  "badge": "A short badge text (2-4 words, e.g. PREMIUM QUALITY, BEST SELLER). Avoid AUTO COLLECTION and FESTIVE COLLECTION.",
  "background_scene_prompt": "A hyper-specific product-only backdrop, ending with the required 8k phrase",
  "layout_preset": "center_grounded"
}}
"""
    return prompt


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
    return cleaned


def _parse_json_object(text: Optional[str]) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        parsed = json.loads(_strip_code_fences(text))
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _normalize_string_list(value: Any, limit: int = 15) -> List[str]:
    if isinstance(value, str):
        items = [part.strip() for part in re.split(r"[,\n]", value)]
    elif isinstance(value, list):
        items = [str(part).strip() for part in value]
    else:
        return []
    cleaned: List[str] = []
    for item in items:
        if item and item not in cleaned:
            cleaned.append(item)
        if len(cleaned) >= limit:
            break
    return cleaned


def _normalize_hashtag(tag: str) -> str:
    cleaned = re.sub(r"\s+", "_", tag.strip())
    cleaned = cleaned.lstrip("#").strip("_")
    return f"#{cleaned}" if cleaned else ""


def _normalize_copy(parsed: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(parsed)
    for key in (
        "headline",
        "supporting_text",
        "caption",
        "professional_description",
        "cta",
        "badge",
        "background_scene_prompt",
    ):
        value = normalized.get(key)
        if value is not None:
            normalized[key] = str(value).strip()
    layout = str(normalized.get("layout_preset") or "").strip()
    normalized["layout_preset"] = (
        layout if layout in {"center_grounded", "split_left_text", "top_hero_card"} else "center_grounded"
    )
    hashtags = _normalize_string_list(normalized.get("hashtags"), limit=15)
    normalized["hashtags"] = [tag for tag in (_normalize_hashtag(item) for item in hashtags) if tag]
    normalized["seo_keywords"] = _normalize_string_list(normalized.get("seo_keywords"), limit=20)
    normalized["key_selling_points"] = _normalize_string_list(normalized.get("key_selling_points"), limit=6)
    return normalized


def generate_ad_copy(
    product_name: str,
    style: str,
    platform: str,
    language: str,
    raw_description: str = "",
    product_analysis: Optional[Dict[str, Any]] = None,
    pricing: Optional[Dict[str, Any]] = None,
    is_interactive: bool = False,
    product_identity: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    prompt = build_copy_prompt(
        product_name,
        style,
        platform,
        language,
        raw_description=raw_description,
        product_analysis=product_analysis,
        pricing=pricing,
        is_interactive=is_interactive,
        product_identity=product_identity,
    )
    task_name = "bilingual_content" if language in {"ur", "bilingual"} else "marketing_content"
    text = get_pool().execute(task_name, request={"prompt": prompt})
    parsed = _parse_json_object(text)
    if parsed is None:
        return None
    return _normalize_copy(parsed)


def _encode_image_for_vision(path: str, max_size: int = 900) -> Optional[Dict[str, str]]:
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((max_size, max_size), Image.LANCZOS)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=82)
        return {
            "mime_type": "image/jpeg",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    except Exception:
        return None


def analyze_product(
    image_paths: List[str],
    raw_description: str = "",
) -> Optional[Dict[str, Any]]:
    if not image_paths:
        return None
    images: List[Dict[str, str]] = []
    for path in image_paths[:4]:
        encoded = _encode_image_for_vision(path)
        if encoded is not None:
            images.append(encoded)
    if not images:
        return None
    prompt = f"""
You are a meticulous product merchandising and authenticity expert. Analyze the uploaded product photo(s) and return ONLY a valid raw JSON object with exactly these keys:
{{
  "product_type": "concise product category visible in the image",
  "visible_brand": "the exact brand name legibly printed/engraved on the product itself (logo, dial, label, cap, case, tag), preserving its exact spelling; return an empty string if no brand is clearly legible",
  "brand_confidence": 0.0,
  "visible_text": ["exact legible text, logos, or markings on the product"],
  "key_features": ["visible feature 1", "visible feature 2", "visible feature 3"],
  "materials": ["apparent material 1", "apparent material 2"],
  "colors": ["dominant color 1", "dominant color 2"],
  "physical_details": ["shape, hardware, texture, pattern, closures, finish details"],
  "target_audience": "who this product is for",
  "suggested_keywords": ["search keyword 1", "search keyword 2", "search keyword 3"],
  "visual_notes": "notable visual details, shapes, textures, and styling cues",
  "suggested_lifestyle_scene": "a short photorealistic scene idea for an ad"
}}
Rules:
- For visible_brand and visible_text, read ONLY text that is actually legible in the image. Do not guess from styling, category, or seller notes.
- If a seller note mentions a different brand than the one visibly printed on the product, trust the image and report the conflicting note is not the product identity.
- Never describe details, materials, or markings that are not visible or stated.
- brand_confidence must be a number from 0 to 1 reflecting how legible the visible_brand is (0 if none).
Seller notes: {raw_description or "None provided"}
The first image is the primary hero shot; additional images are alternate angles.
"""
    text = get_pool().execute(
        "product_understanding",
        request={"prompt": prompt, "images": images},
    )
    parsed = _parse_json_object(text)
    if parsed is None:
        return None
    for key in ("key_features", "materials", "colors", "suggested_keywords", "visible_text", "physical_details"):
        if key in parsed:
            parsed[key] = _normalize_string_list(parsed[key], limit=15)
    for key in ("product_type", "target_audience", "visual_notes", "suggested_lifestyle_scene", "visible_brand"):
        if parsed.get(key) is not None:
            parsed[key] = str(parsed[key]).strip()
    return parsed


def build_lifestyle_prompt(
    product_name: str,
    style: str,
    platform: str,
    product_analysis: Optional[Dict[str, Any]] = None,
    has_reference: bool = False,
) -> str:
    aspect = {
        "instagram_post": "square 1:1",
        "instagram_square": "square 1:1",
        "instagram_portrait": "portrait 4:5",
        "instagram_story": "vertical 9:16",
        "facebook_feed": "portrait 4:5",
        "facebook_ad": "landscape 16:9",
        "daraz_listing": "square 1:1",
        "ecommerce": "square 1:1",
    }.get(platform, "square 1:1")
    analysis_text = (
        json.dumps(product_analysis, ensure_ascii=False)
        if isinstance(product_analysis, dict) and product_analysis
        else "No analysis available."
    )
    reference_note = (
        "Use the uploaded reference styling as a mood cue for wardrobe and setting."
        if has_reference
        else ""
    )
    return (
        f"Create a photorealistic, high-end commercial lifestyle advertisement photograph for "
        f"'{product_name}' in a {style} aesthetic, {aspect} aspect ratio, optimized for {platform}. "
        f"Scene idea and product details: {analysis_text[:1200]}. {reference_note} "
        "Keep the product itself accurate to the reference: same shape, colors, proportions, logos, "
        "and visible text. Natural editorial lighting, realistic shadows, premium composition with "
        "generous clean negative space for ad copy, sharp focus on the product. No added text, no added "
        "logos, no watermarks, no borders, no collages."
    )


def generate_lifestyle_image(prompt: str, size: Optional[str] = None) -> Optional[bytes]:
    request: Dict[str, Any] = {"prompt": prompt}
    if size:
        request["size"] = size
    result = get_pool().execute("lifestyle_image_generation", request=request)
    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    if isinstance(result, dict) and result.get("bytes"):
        return bytes(result["bytes"])
    return None

def generate_creative_direction(
    image_paths: List[str],
    raw_description: str = "",
    platform: str = "instagram_square",
    language: str = "en",
) -> CreativeDirectorOutput:
    """
    Generate AI Creative Director analysis - the intelligent advertising art director.

    This analyzes the product and develops a complete creative strategy
    before any image generation occurs.

    Returns a CreativeDirectorOutput with product analysis and advertising strategy.
    """
    from .creative_director_func import creative_director
    return creative_director(
        image_paths=image_paths,
        raw_description=raw_description,
        platform=platform,
        language=language,
    )


def build_creative_brief_from_director(
    director_output: CreativeDirectorOutput,
    template_key: str,
    pricing: Optional[Dict[str, Any]] = None,
    platform: str = "instagram_square",
    language: str = "en",
    raw_description: str = "",
    is_interactive: bool = False,
    base_copy: Optional[Dict[str, Any]] = None,
    product_identity: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Convert Creative Director output into a rendering-ready copy/data dictionary.

    This bridges the Creative Director's structured brief with the existing
    rendering pipeline that expects copy-like dictionaries.

    If ``base_copy`` is provided, it is used as the source copy (already
    identity-sanitized by the caller) and no additional copy generation is
    performed. Otherwise the AI copy generator is invoked directly.
    """
    # Extract the key elements from the creative brief
    strategy = director_output.advertising_strategy
    brief = director_output.creative_brief
    pa = brief.product_analysis

    # Build a display name from the product analysis
    display_name = pa.brand or "Premium Product"

    if base_copy is not None:
        copy_data = dict(base_copy)
    else:
        from ..main import generate_ai_ad_copy

        copy_data = generate_ai_ad_copy(
            display_name=display_name,
            template_key=template_key,
            platform=platform,
            language=language,
            raw_description=raw_description,
            product_analysis=brief.product_analysis.model_dump(),
            pricing=pricing,
            is_interactive=is_interactive,
            product_identity=product_identity,
        )

    # Infuse the creative director's strategic elements into the copy
    # Override with director-recommended values where copy generation is weak
    if not copy_data.get("headline") or copy_data["headline"] == f"Discover {display_name}":
        copy_data["headline"] = director_output.creative_brief.advertising_strategy.recommended_headline

    if not copy_data.get("supporting_text"):
        copy_data["supporting_text"] = director_output.advertising_strategy.supporting_copy

    if not copy_data.get("cta"):
        copy_data["cta"] = director_output.advertising_strategy.cta_recommendation

    # Add strategic metadata that the rendering pipeline can use
    copy_data["_creative_director"] = {
        "style": director_output.advertising_strategy.recommended_style,
        "visual_mood": director_output.advertising_strategy.visual_mood,
        "color_palette": director_output.advertising_strategy.color_palette,
        "composition_direction": director_output.advertising_strategy.composition_direction,
        "typography_direction": director_output.advertising_strategy.typography_direction,
        "headline": director_output.advertising_strategy.recommended_headline,
        "supporting_text": director_output.advertising_strategy.supporting_copy,
        "cta": director_output.advertising_strategy.cta_recommendation,
        "confidence_score": director_output.confidence_score,
        "uncertainties": director_output.uncertainties,
        "product_preservation": director_output.advertising_strategy.product_preservation_requirements,
    }

    return copy_data
