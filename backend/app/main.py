import io
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

_u2net_home = os.getenv("U2NET_HOME", ".u2net")
if not os.path.isabs(_u2net_home):
    _u2net_home = str((BASE_DIR / _u2net_home).resolve())
os.environ["U2NET_HOME"] = _u2net_home

from .ai.config import resolve_providers
from .ai.pool import get_pool
from .ai.services import (
    analyze_product,
    build_lifestyle_prompt,
    generate_ad_copy,
    generate_lifestyle_image,
)
from .compose import render_ad
from .cutout import get_session, remove_background, select_single_hero_cutout
from .identity import resolve_product_identity, sanitize_copy_identity
from .imaging import enhance_product_cutout, refine_cutout, upscale_small_cutout
from .llm import (
    STYLE_ALIASES,
    build_interaction_scene_prompt,
    build_studio_backdrop_prompt,
    generate_background_image,
    generate_background_image_with_warnings,
    generate_style_fallback_background,
    normalize_style_key,
)
from .offers import build_pricing, parse_price
from .preprocess import preprocess_image
from .studio_photo import make_studio_photo
from .templates import TEMPLATE_ALIASES, TEMPLATE_DEFINITIONS, TEMPLATE_KEYS
from .validation import validate_export_image, validate_rendered_ad

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ad_bloom")

app = FastAPI(
    title="Ad Bloom API",
    description="AI-powered Product Photo-to-Ad Generator with a professional template studio",
    version="2.0.0",
)


def _cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    if raw.strip() == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_origin_regex=os.getenv("CORS_ORIGIN_REGEX") or r"https://[a-zA-Z0-9.-]+\.hf\.space",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR = STATIC_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
VARIATION_JOBS: Dict[str, Dict[str, Any]] = {}
VARIATION_JOBS_LOCK = threading.Lock()

REMBG_MODEL = os.getenv("REMBG_MODEL", "isnet-general-use")
REMBG_SESSION = get_session(REMBG_MODEL)

MAX_PRODUCT_IMAGES = 4
MAX_REFERENCE_IMAGES = 4
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
JOB_TTL_SECONDS = int(float(os.getenv("JOB_TTL_SECONDS", "86400")))
MAX_JOBS = int(os.getenv("MAX_JOBS", "200"))

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
LANGUAGES = {"en", "ur", "bilingual"}
VALID_STYLE_INPUTS = set(TEMPLATE_KEYS) | set(TEMPLATE_ALIASES.keys()) | set(STYLE_ALIASES.keys())
PRODUCT_POSITIONS = {"auto", "center", "top", "bottom", "left", "right"}

PLATFORM_SPECS: Dict[str, Tuple[int, int, str]] = {
    "instagram_square": (1080, 1080, "1:1"),
    "instagram_post": (1080, 1080, "1:1"),
    "instagram_portrait": (1080, 1350, "4:5"),
    "instagram_story": (1080, 1920, "9:16"),
    "facebook_feed": (1200, 1500, "4:5"),
    "facebook_ad": (1200, 628, "1.91:1"),
    "ecommerce": (1080, 1080, "1:1"),
    "daraz_listing": (1080, 1080, "1:1"),
    "custom": (1080, 1080, "custom"),
}
PLATFORMS = set(PLATFORM_SPECS.keys())
CUSTOM_MIN_DIM = 400
CUSTOM_MAX_DIM = 2400
MAX_HIGH_RES_DIM = 4096
MAX_EXPORT_PIXELS = 4096 * 4096


class GenerateResponse(BaseModel):
    job_id: str
    status: str


class ValidationCheckResponse(BaseModel):
    id: str
    label: str
    status: str
    detail: str


class ValidationResponse(BaseModel):
    passed: bool
    score: int
    checks: List[ValidationCheckResponse] = []
    warnings: List[str] = []
    errors: List[str] = []


class ExportResponse(BaseModel):
    format: str
    label: str
    url: str
    width: int
    height: int
    mime_type: str


class IdentityResponse(BaseModel):
    authoritative_brand: Optional[str] = None
    brand_source: Optional[str] = None
    display_name: Optional[str] = None
    brand_conflict_detected: bool = False
    conflict_terms: List[str] = []
    visible_text: Optional[Any] = None


class JobStatusResponse(BaseModel):
    status: str
    original_url: Optional[str] = None
    cutout_url: Optional[str] = None
    ad_url: Optional[str] = None
    ad_jpeg_url: Optional[str] = None
    high_res_url: Optional[str] = None
    high_res_jpeg_url: Optional[str] = None
    lifestyle_url: Optional[str] = None
    studio_backdrop_prompt: Optional[str] = None
    studio_backdrop_url: Optional[str] = None
    scene_source: Optional[str] = None
    exports: Optional[List[ExportResponse]] = None
    headline: Optional[str] = None
    supporting_text: Optional[str] = None
    caption: Optional[str] = None
    professional_description: Optional[str] = None
    key_selling_points: Optional[List[str]] = None
    hashtags: Optional[List[str]] = None
    seo_keywords: Optional[List[str]] = None
    cta: Optional[str] = None
    badge: Optional[str] = None
    discount_badge: Optional[str] = None
    original_price: Optional[float] = None
    discounted_price: Optional[float] = None
    currency: Optional[str] = None
    template: Optional[str] = None
    template_label: Optional[str] = None
    mode: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    validation: Optional[ValidationResponse] = None
    identity: Optional[IdentityResponse] = None
    warnings: Optional[List[str]] = None
    ai_warnings: List[str] = []
    error: Optional[str] = None


class VariationItemResponse(BaseModel):
    variation_index: int
    variation_id: Optional[str] = None
    style: Optional[str] = None
    template: Optional[str] = None
    template_label: Optional[str] = None
    style_label: Optional[str] = None
    concept: Optional[str] = None
    explanation: Optional[str] = None
    visual_mood: Optional[str] = None
    color_palette: Optional[List[str]] = None
    composition: Optional[str] = None
    typography: Optional[str] = None
    product_preservation: Optional[str] = None
    headline: Optional[str] = None
    supporting_text: Optional[str] = None
    cta: Optional[str] = None
    badge: Optional[str] = None
    discount_badge: Optional[str] = None
    caption: Optional[str] = None
    status: str = "pending"
    error: Optional[str] = None
    quality_score: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    mode: Optional[str] = None
    ad_url: Optional[str] = None
    ad_jpeg_url: Optional[str] = None
    high_res_url: Optional[str] = None
    high_res_jpeg_url: Optional[str] = None
    exports: List[ExportResponse] = []
    validation: Optional[ValidationResponse] = None
    selected: bool = False
    warnings: List[str] = []
    brief_used: Optional[Any] = None


class VariationJobResponse(BaseModel):
    variation_id: str
    status: str
    variation_count: int = 3
    platform: Optional[str] = None
    language: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    original_url: Optional[str] = None
    cutout_url: Optional[str] = None
    identity: Optional[IdentityResponse] = None
    selected_variation_index: Optional[int] = None
    variations: List[VariationItemResponse] = []
    warnings: List[str] = []
    error: Optional[str] = None
    created_at: Optional[float] = None


class VariationGenerateResponse(BaseModel):
    variation_id: str
    status: str


class RegenerateVariationRequest(BaseModel):
    variation_index: int
    style: Optional[str] = None
    headline: Optional[str] = None
    supporting_text: Optional[str] = None
    cta: Optional[str] = None
    badge: Optional[str] = None
    accent_color: Optional[str] = None


class SelectVariationRequest(BaseModel):
    variation_index: int


def _job_file(job_id: str) -> Path:
    return OUTPUT_DIR / f"{job_id}.json"


def _is_valid_job_id(job_id: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-fA-F-]{36}", job_id or ""))


def _write_job(job_id: str, job: Dict[str, Any]) -> None:
    with JOBS_LOCK:
        JOBS[job_id] = job
    try:
        _job_file(job_id).write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    except Exception:
        logger.exception("Could not persist job state for %s", job_id)


def _read_job(job_id: str) -> Optional[Dict[str, Any]]:
    if not _is_valid_job_id(job_id):
        return None
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is not None:
        return job
    path = _job_file(job_id)
    if not path.exists():
        return None
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Could not read persisted job %s", job_id)
        return None
    if not isinstance(content, dict):
        return None
    with JOBS_LOCK:
        JOBS[job_id] = content
    return content


def _variation_file(variation_id: str) -> Path:
    return OUTPUT_DIR / f"{variation_id}_variations.json"


def _write_variation_job(variation_id: str, job: Dict[str, Any]) -> None:
    with VARIATION_JOBS_LOCK:
        VARIATION_JOBS[variation_id] = job
    try:
        _variation_file(variation_id).write_text(
            json.dumps(job, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    except Exception:
        logger.exception("Could not persist variation job state for %s", variation_id)


def _read_variation_job(variation_id: str) -> Optional[Dict[str, Any]]:
    if not _is_valid_job_id(variation_id):
        return None
    with VARIATION_JOBS_LOCK:
        job = VARIATION_JOBS.get(variation_id)
    if job is not None:
        return job
    path = _variation_file(variation_id)
    if not path.exists():
        return None
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Could not read persisted variation job %s", variation_id)
        return None
    if not isinstance(content, dict):
        return None
    with VARIATION_JOBS_LOCK:
        VARIATION_JOBS[variation_id] = content
    return content


def _base_variation_job(
    variation_id: str,
    status_value: str,
    original_url: str,
    variation_count: int,
    platform: str,
    language: str,
    width: int,
    height: int,
    created_at: Optional[float] = None,
) -> Dict[str, Any]:
    return {
        "variation_id": variation_id,
        "status": status_value,
        "variation_count": variation_count,
        "platform": platform,
        "language": language,
        "width": width,
        "height": height,
        "original_url": original_url,
        "cutout_url": None,
        "identity": None,
        "selected_variation_index": None,
        "variations": [],
        "warnings": [],
        "error": None,
        "created_at": created_at or time.time(),
    }


def _base_job(status_value: str, original_url: str, created_at: Optional[float] = None) -> Dict[str, Any]:
    return {
        "status": status_value,
        "original_url": original_url,
        "cutout_url": None,
        "ad_url": None,
        "ad_jpeg_url": None,
        "high_res_url": None,
        "high_res_jpeg_url": None,
        "lifestyle_url": None,
        "studio_backdrop_prompt": None,
        "studio_backdrop_url": None,
        "scene_source": None,
        "exports": None,
        "headline": None,
        "supporting_text": None,
        "caption": None,
        "professional_description": None,
        "key_selling_points": None,
        "hashtags": None,
        "seo_keywords": None,
        "cta": None,
        "badge": None,
        "discount_badge": None,
        "original_price": None,
        "discounted_price": None,
        "currency": None,
        "template": None,
        "template_label": None,
        "mode": None,
        "width": None,
        "height": None,
        "validation": None,
        "identity": None,
        "warnings": None,
        "ai_warnings": [],
        "error": None,
        "created_at": created_at or time.time(),
    }


def _cleanup_expired_jobs() -> None:
    now = time.time()
    with JOBS_LOCK:
        expired = [
            job_id
            for job_id, job in JOBS.items()
            if now - float(job.get("created_at") or now) > JOB_TTL_SECONDS
        ]
        for job_id in expired:
            JOBS.pop(job_id, None)
        # Enforce maximum job count by removing oldest non-processing jobs
        if len(JOBS) > MAX_JOBS:
            _prune_finished_jobs(len(JOBS) - MAX_JOBS)
    with VARIATION_JOBS_LOCK:
        expired_variations = [
            variation_id
            for variation_id, job in VARIATION_JOBS.items()
            if now - float(job.get("created_at") or now) > JOB_TTL_SECONDS
        ]
        for variation_id in expired_variations:
            VARIATION_JOBS.pop(variation_id, None)
        if len(VARIATION_JOBS) > MAX_VARIATION_JOBS:
            # Remove oldest variation jobs
            sorted_variations = sorted(
                VARIATION_JOBS.items(), key=lambda item: item[1].get("created_at", 0),
            )
            for _, vid in sorted_variations[: len(VARIATION_JOBS) - MAX_VARIATION_JOBS]:
                VARIATION_JOBS.pop(vid, None)
    for job_id in expired:
        for path in OUTPUT_DIR.glob(f"{job_id}*"):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
    for path in OUTPUT_DIR.iterdir():
        if not path.is_file() or path.name == ".gitkeep":
            continue
        try:
            if now - path.stat().st_mtime > JOB_TTL_SECONDS:
                path.unlink(missing_ok=True)
        except OSError:
            pass


def _prune_finished_jobs(keep: int) -> None:
    with JOBS_LOCK:
        if len(JOBS) < keep:
            return
        finished = sorted(
            (
                (float(job.get("created_at") or 0), job_id)
                for job_id, job in JOBS.items()
                if job.get("status") != "processing"
            ),
            key=lambda item: item[0],
        )
        for _, job_id in finished[: max(1, len(JOBS) - keep + 1)]:
            JOBS.pop(job_id, None)


async def _read_validated_image(upload: UploadFile, label: str) -> Image.Image:
    content_type = (upload.content_type or "").lower()
    if content_type and content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} must be a PNG, JPG, or WEBP image.",
        )
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} is empty.",
        )
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"{label} exceeds the {MAX_UPLOAD_MB:g} MB limit.",
        )
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(data)) as image:
            return preprocess_image(image, max_size=2048)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} is not a valid image.",
        ) from exc


def _parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _normalize_text_list(value: Any, fallback: List[str]) -> List[str]:
    if isinstance(value, list):
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        if cleaned:
            return cleaned
    return fallback


def _normalize_hashtags(value: Any, fallback: List[str]) -> List[str]:
    items = _normalize_text_list(value, fallback)
    normalized: List[str] = []
    for item in items:
        cleaned = re.sub(r"\s+", "_", str(item).strip()).lstrip("#").strip("_")
        if cleaned:
            tag = f"#{cleaned}"
            if tag not in normalized:
                normalized.append(tag)
    return normalized[:15]


def _template_badge(template_key: str) -> str:
    return {
        "luxury": "EXCLUSIVE EDITION",
        "premium_studio": "SIGNATURE QUALITY",
        "minimalist": "ESSENTIAL COLLECTION",
        "ecommerce": "BEST SELLER",
        "bold_promo": "LIMITED TIME OFFER",
        "seasonal": "SEASONAL SPECIAL",
        "social": "TRENDING NOW",
        "lifestyle": "FRESH ARRIVAL",
    }.get(template_key, "PREMIUM QUALITY")


def _template_tagline(template_key: str, has_discount: bool) -> str:
    return {
        "luxury": "Timeless Elegance",
        "premium_studio": "Designed to Stand Out",
        "minimalist": "Less, But Better",
        "ecommerce": "Shop with Confidence",
        "bold_promo": "Limited-Time Deal" if has_discount else "Grab Yours Today",
        "seasonal": "A Gift to Remember",
        "social": "Upgrade Your Everyday",
        "lifestyle": "Made for Every Moment",
    }.get(template_key, "Quality You Can See")


def _fallback_copy(
    display_name: str,
    template_key: str,
    language: str,
    raw_description: str,
    product_analysis: Optional[Dict[str, Any]],
    pricing: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    analysis = product_analysis if isinstance(product_analysis, dict) else {}
    features = analysis.get("key_features") if isinstance(analysis.get("key_features"), list) else []
    suggested_keywords = (
        analysis.get("suggested_keywords")
        if isinstance(analysis.get("suggested_keywords"), list)
        else []
    )
    selling_points = [str(feature).strip() for feature in features[:3] if str(feature).strip()]
    description_details = raw_description.strip()
    if not description_details:
        description_details = (
            ", ".join(selling_points)
            if selling_points
            else "crafted with attention to quality, comfort, and everyday style"
        )
    has_discount = bool(pricing and pricing.get("discount_badge"))
    badge = _template_badge(template_key)
    tagline = _template_tagline(template_key, has_discount)
    hashtags = ["#Product", "#ShopNow", "#Trending", "#Quality", "#AdBloom"]
    keywords = list(
        dict.fromkeys(
            [
                display_name,
                *suggested_keywords,
                f"buy {display_name} online",
                f"{display_name} price",
            ]
        )
    )
    keywords = [str(item).strip() for item in keywords if str(item).strip()][:12]

    english = {
        "headline": f"Discover {display_name}",
        "supporting_text": tagline,
        "caption": (
            f"Elevate your experience with {display_name}. {description_details[:140].strip('. ')}. "
            "Crafted for quality and elegance."
        ),
        "professional_description": (
            f"{display_name} is designed to stand out. Featuring {description_details}, "
            "it delivers dependable quality, refined style, and everyday versatility. "
            "A smart choice for customers who value premium presentation and lasting performance."
        ),
        "key_selling_points": selling_points,
        "hashtags": hashtags,
        "seo_keywords": keywords,
        "cta": "Shop Now",
        "badge": badge,
    }
    if language == "en":
        return english

    urdu_line = f"{display_name} — بہترین معیار اور شاندار ڈیزائن، ابھی دستیاب ہے۔"
    urdu_description = (
        f"{display_name} اعلیٰ معیار اور جدید ڈیزائن کے ساتھ تیار کیا گیا ہے۔ "
        "یہ روزمرہ استعمال کے لیے مضبوط، خوبصورت اور بھروسے مند انتخاب ہے۔"
    )
    if language == "ur":
        return {
            "headline": f"دریافت کریں {display_name}",
            "supporting_text": "بہترین معیار، منفرد انداز",
            "caption": f"{urdu_line} بہترین خصوصیات اور منفرد انداز کے ساتھ ابھی آرڈر کریں۔",
            "professional_description": urdu_description,
            "key_selling_points": selling_points,
            "hashtags": [*hashtags, "#پاکستان", "#آنلائن_شاپنگ"],
            "seo_keywords": [*keywords, f"{display_name} قیمت", f"{display_name} خریدیں"],
            "cta": "ابھی خریدیں",
            "badge": badge,
        }
    return {
        "headline": english["headline"],
        "supporting_text": f"{tagline} / ہر لمحے کے لیے",
        "caption": f"{english['caption']}\n\n{urdu_line}",
        "professional_description": f"{english['professional_description']}\n\n{urdu_description}",
        "key_selling_points": selling_points,
        "hashtags": [*hashtags, "#پاکستان"],
        "seo_keywords": [*keywords, f"{display_name} قیمت"],
        "cta": "Shop Now / ابھی خریدیں",
        "badge": badge,
    }


def generate_ai_ad_copy(
    display_name: str,
    template_key: str,
    platform: str,
    language: str,
    raw_description: str = "",
    product_analysis: Optional[Dict[str, Any]] = None,
    pricing: Optional[Dict[str, Any]] = None,
    is_interactive: bool = False,
    product_identity: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    identity = product_identity or {
        "authoritative_brand": None,
        "display_name": display_name,
        "forbidden_brands": [],
    }
    try:
        copy_data = (
            generate_ad_copy(
                display_name,
                template_key,
                platform,
                language,
                raw_description=raw_description,
                product_analysis=product_analysis,
                pricing=pricing,
                is_interactive=is_interactive,
                product_identity=identity,
            )
            or {}
        )
    except Exception as exc:
        logger.warning("AI copy generation failed, using fallback copy: %s", exc)
        copy_data = {}
    if isinstance(copy_data, dict):
        copy_data, replaced = sanitize_copy_identity(copy_data, identity)
        if replaced:
            logger.warning("Sanitized AI copy brand references: %s", ", ".join(replaced))
    else:
        copy_data = {}

    raw_badge = copy_data.get("badge")
    if raw_badge:
        badge = str(raw_badge).strip()
        badge_lower = badge.lower()
        if badge_lower in {"auto", "auto collection", "festive", "festive collection"} or badge_lower.startswith(
            ("auto collection", "festive collection")
        ):
            badge = ""
    else:
        badge = ""

    fallback = _fallback_copy(
        display_name,
        template_key,
        language,
        raw_description,
        product_analysis,
        pricing,
    )
    fallback, _ = sanitize_copy_identity(fallback, identity)

    def pick_text(key: str) -> str:
        value = copy_data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        return str(fallback.get(key) or "").strip()

    merged = {
        "headline": pick_text("headline"),
        "supporting_text": pick_text("supporting_text"),
        "caption": pick_text("caption"),
        "professional_description": pick_text("professional_description"),
        "key_selling_points": _normalize_text_list(
            copy_data.get("key_selling_points"),
            _normalize_text_list(fallback.get("key_selling_points"), []),
        )[:6],
        "hashtags": _normalize_hashtags(copy_data.get("hashtags"), fallback["hashtags"]),
        "seo_keywords": _normalize_text_list(copy_data.get("seo_keywords"), fallback["seo_keywords"]),
        "cta": pick_text("cta"),
        "badge": badge or str(fallback.get("badge") or ""),
        "background_scene_prompt": str(copy_data.get("background_scene_prompt") or "").strip(),
        "layout_preset": (
            str(copy_data.get("layout_preset")).strip()
            if str(copy_data.get("layout_preset")).strip()
            in {"center_grounded", "split_left_text", "top_hero_card"}
            else "center_grounded"
        ),
    }
    merged, replaced = sanitize_copy_identity(merged, identity)
    if replaced:
        logger.warning("Sanitized merged copy brand references: %s", ", ".join(replaced))
    return merged


def _resolve_dimensions(
    platform: str,
    custom_width: Optional[int],
    custom_height: Optional[int],
) -> Tuple[int, int, str]:
    if platform == "custom":
        if custom_width is None or custom_height is None:
            raise ValueError("Custom size requires both custom_width and custom_height.")
        width = int(custom_width)
        height = int(custom_height)
        if not (CUSTOM_MIN_DIM <= width <= CUSTOM_MAX_DIM and CUSTOM_MIN_DIM <= height <= CUSTOM_MAX_DIM):
            raise ValueError(
                f"Custom dimensions must be between {CUSTOM_MIN_DIM} and {CUSTOM_MAX_DIM} pixels."
            )
        if width * height > 5_760_000:
            raise ValueError("Custom dimensions exceed the supported pixel area.")
        return width, height, f"{width}:{height}"
    width, height, ratio = PLATFORM_SPECS[platform]
    return width, height, ratio


def _prompt_platform_for(platform: str, width: int, height: int) -> str:
    if platform in {"instagram_post", "instagram_portrait", "instagram_story", "facebook_ad"}:
        return platform
    if width > height * 1.15:
        return "facebook_ad"
    if height > width * 1.55:
        return "instagram_story"
    if height > width * 1.12:
        return "instagram_portrait"
    return "instagram_post"


def _save_exports(
    job_id: str,
    ad_img: Image.Image,
    high_res: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, str], List[str]]:
    exports: List[Dict[str, Any]] = []
    export_paths: Dict[str, str] = {}
    warnings: List[str] = []

    png_name = f"{job_id}_ad.png"
    jpeg_name = f"{job_id}_ad.jpg"
    ad_img.save(OUTPUT_DIR / png_name, format="PNG", optimize=False)
    ad_img.save(OUTPUT_DIR / jpeg_name, format="JPEG", quality=93, subsampling=0, progressive=True)
    exports.append(
        {
            "format": "png",
            "label": f"PNG · {ad_img.width}×{ad_img.height}",
            "url": f"/static/outputs/{png_name}",
            "width": ad_img.width,
            "height": ad_img.height,
            "mime_type": "image/png",
        }
    )
    exports.append(
        {
            "format": "jpeg",
            "label": f"JPG · {ad_img.width}×{ad_img.height}",
            "url": f"/static/outputs/{jpeg_name}",
            "width": ad_img.width,
            "height": ad_img.height,
            "mime_type": "image/jpeg",
        }
    )
    export_paths["png"] = str(OUTPUT_DIR / png_name)
    export_paths["jpeg"] = str(OUTPUT_DIR / jpeg_name)

    if high_res:
        factor = min(2.0, MAX_HIGH_RES_DIM / float(max(ad_img.width, ad_img.height)))
        if factor >= 1.05:
            hr_w = max(1, int(round(ad_img.width * factor)))
            hr_h = max(1, int(round(ad_img.height * factor)))
            if hr_w * hr_h <= MAX_EXPORT_PIXELS:
                hi_res = ad_img.resize((hr_w, hr_h), Image.Resampling.LANCZOS)
                hr_png = f"{job_id}_ad_2x.png"
                hr_jpeg = f"{job_id}_ad_2x.jpg"
                hi_res.save(OUTPUT_DIR / hr_png, format="PNG")
                hi_res.save(OUTPUT_DIR / hr_jpeg, format="JPEG", quality=93, subsampling=0, progressive=True)
                exports.append(
                    {
                        "format": "high_res_png",
                        "label": f"High-res PNG · {hr_w}×{hr_h}",
                        "url": f"/static/outputs/{hr_png}",
                        "width": hr_w,
                        "height": hr_h,
                        "mime_type": "image/png",
                    }
                )
                exports.append(
                    {
                        "format": "high_res_jpeg",
                        "label": f"High-res JPG · {hr_w}×{hr_h}",
                        "url": f"/static/outputs/{hr_jpeg}",
                        "width": hr_w,
                        "height": hr_h,
                        "mime_type": "image/jpeg",
                    }
                )
                export_paths["high_res_png"] = str(OUTPUT_DIR / hr_png)
                export_paths["high_res_jpeg"] = str(OUTPUT_DIR / hr_jpeg)
            else:
                warnings.append("High-res 2× export skipped because it exceeds the 4096px limit.")
        else:
            warnings.append("High-res 2× export skipped because the canvas is already near 4096px.")
    return exports, export_paths, warnings


def run_ad_generation_pipeline(
    job_id: str,
    original_paths: List[Path],
    product_name: str,
    style: str,
    platform: str,
    language: str,
    output_width: int = 1080,
    output_height: int = 1350,
    aspect_ratio: str = "4:5",
    raw_description: str = "",
    currency: str = "PKR",
    original_price: Optional[float] = None,
    discounted_price: Optional[float] = None,
    is_interactive: bool = False,
    reference_paths: Optional[List[Path]] = None,
    logo_path: Optional[Path] = None,
    brand_name: str = "",
    accent_color: str = "",
    product_scale: float = 1.0,
    product_position: str = "auto",
    high_res: bool = False,
) -> None:
    reference_paths = reference_paths or []
    existing_job = _read_job(job_id) or {}
    original_url = existing_job.get("original_url") or f"/static/outputs/{job_id}_original.png"
    created_at = existing_job.get("created_at") or time.time()
    try:
        logger.info("Starting pipeline for Job ID: %s", job_id)
        logger.info(
            "Processing background removal for Job ID: %s (model=%s)",
            job_id,
            REMBG_MODEL,
        )
        primary_path = Path(original_paths[0])
        with Image.open(primary_path) as primary_image:
            original_img = primary_image.convert("RGBA")
        cutout_img = remove_background(original_img, session=REMBG_SESSION)
        cutout_img = select_single_hero_cutout(cutout_img, raw_description)
        cutout_img = enhance_product_cutout(upscale_small_cutout(refine_cutout(cutout_img)))
        cutout_filename = f"{job_id}_cutout.png"
        cutout_img.save(OUTPUT_DIR / cutout_filename, format="PNG")

        product_analysis = None
        try:
            product_analysis = analyze_product(
                [str(path) for path in original_paths],
                raw_description=raw_description,
            )
        except Exception as exc:
            logger.warning("Product analysis failed for Job ID %s: %s", job_id, exc)

        identity = resolve_product_identity(
            product_name,
            product_analysis,
            user_brand=brand_name,
            raw_description=raw_description,
        )
        if identity.get("brand_conflict_detected"):
            logger.warning(
                "Brand conflict resolved for Job ID %s: conflict=%s authoritative=%s",
                job_id,
                identity.get("conflict_terms"),
                identity.get("authoritative_brand"),
            )
        display_name = str(identity.get("display_name") or product_name)

        pricing = build_pricing(original_price, discounted_price, currency)

        template_key = normalize_style_key(style, product_analysis)
        prompt_platform = _prompt_platform_for(platform, output_width, output_height)
        effective_interactive = bool(is_interactive and reference_paths)
        studio_backdrop_prompt = build_studio_backdrop_prompt(
            display_name,
            template_key,
            prompt_platform,
            product_analysis=product_analysis,
            raw_description=raw_description,
            is_interactive=effective_interactive,
            has_reference=bool(reference_paths),
            source_angle_count=len(original_paths),
        )
        interaction_scene_prompt = ""
        if effective_interactive:
            interaction_scene_prompt = build_interaction_scene_prompt(
                display_name,
                template_key,
                prompt_platform,
                product_analysis=product_analysis,
                raw_description=raw_description,
                has_reference=bool(reference_paths),
            )

        # Base copy is generated first with identity sanitization so that the
        # authoritative visible brand (e.g. LIGE) can never be replaced by an
        # AI-hallucinated brand (e.g. ROLEX).
        base_copy = generate_ai_ad_copy(
            display_name=display_name,
            template_key=template_key,
            platform=platform,
            language=language,
            raw_description=raw_description,
            product_analysis=product_analysis,
            pricing=pricing,
            is_interactive=effective_interactive,
            product_identity=identity,
        )

        # AI Creative Director - develop advertising strategy before image generation
        director_output = None
        try:
            from .ai.creative_director_func import creative_director

            director_output = creative_director(
                image_paths=[str(p) for p in original_paths],
                raw_description=raw_description,
                platform=platform,
                language=language,
                product_analysis=product_analysis,
                product_identity=identity,
            )
        except Exception as exc:
            logger.warning(
                "Creative Director unavailable for Job ID %s; using direct copy path: %s",
                job_id,
                exc,
            )

        # Build copy data guided by the Creative Director, reusing the
        # identity-sanitized base copy.
        if director_output is not None:
            from .ai.services import build_creative_brief_from_director

            copy_data = build_creative_brief_from_director(
                director_output,
                template_key,
                pricing,
                platform,
                language,
                raw_description,
                is_interactive=effective_interactive,
                base_copy=base_copy,
                product_identity=identity,
            )
        else:
            copy_data = base_copy
        copy_data["discount_badge"] = str(pricing.get("discount_badge") or "")

        ai_warnings: List[str] = []
        try:
            recent_failures = get_pool().recent_failures(limit=12)
            if any(failure.get("rate_limited") for failure in recent_failures):
                ai_warnings.append(
                    "Gemini AI quota or rate limit reached; fallback copy or creative guidance was used."
                )
        except Exception:
            pass
        ai_scene_prompt = str(copy_data.get("background_scene_prompt") or "").strip()
        if ai_scene_prompt:
            ai_scene_prompt = " ".join(ai_scene_prompt.split())
            required_suffix = (
                ", completely empty flat surface, no bottles, no jars, no tripods, "
                "no light stands, no cameras, no props, no objects, no text"
            )
            if not ai_scene_prompt.lower().endswith(required_suffix.lower()):
                ai_scene_prompt = ai_scene_prompt.rstrip("., ") + required_suffix

        studio_backdrop_img = None
        studio_backdrop_url = None
        scene_source = "local_gradient"
        pipeline_warnings: List[str] = []
        scene_prompt = interaction_scene_prompt if effective_interactive else studio_backdrop_prompt
        studio_photo = None
        if not effective_interactive:
            studio_photo = make_studio_photo(
                [str(path) for path in original_paths], template_key, output_width, output_height, raw_description,
                pricing=pricing,
                headline=str(copy_data.get("headline") or ""),
                brand=brand_name.strip(),
            )
            if studio_photo is None:
                pipeline_warnings.append(
                    "AI studio photo was unavailable; the product cutout layout was used instead."
                )
        try:
            generated_scene, scene_source, image_ai_warnings = (
                generate_background_image_with_warnings(
                    scene_prompt,
                    output_width,
                    output_height,
                    style_hint=template_key,
                )
                if studio_photo is None
                else (generate_style_fallback_background(output_width, output_height, template_key), "studio_photo", [])
            )
            ai_warnings.extend(image_ai_warnings)
            if generated_scene.size != (output_width, output_height):
                generated_scene = generated_scene.resize(
                    (output_width, output_height),
                    Image.Resampling.LANCZOS,
                )
            studio_backdrop_img = generated_scene
            scene_label = "interaction_scene" if effective_interactive else "studio_backdrop"
            backdrop_filename = f"{job_id}_{scene_label}.png"
            studio_backdrop_img.save(OUTPUT_DIR / backdrop_filename, format="PNG")
            studio_backdrop_url = f"/static/outputs/{backdrop_filename}"
            if scene_source == "local_gradient" and effective_interactive:
                pipeline_warnings.append(
                    "AI scene generation was unavailable; a local gradient backdrop was used with the exact product cutout."
                )
        except Exception as exc:
            logger.warning(
                "Scene generation failed for Job ID %s; using local studio scene: %s",
                job_id,
                exc,
            )
            pipeline_warnings.append(
                "AI scene generation was unavailable; a locally composed studio background was used with the exact product cutout."
            )

        logo_img = None
        if logo_path is not None:
            try:
                with Image.open(logo_path) as logo_file:
                    logo_img = logo_file.convert("RGBA")
                alpha_bbox = logo_img.getchannel("A").getbbox()
                if alpha_bbox:
                    logo_img = logo_img.crop(alpha_bbox)
            except Exception as exc:
                logger.warning("Could not load uploaded logo for Job ID %s: %s", job_id, exc)

        logger.info(
            "Composing %s template for Job ID: %s at %sx%s",
            template_key,
            job_id,
            output_width,
            output_height,
        )
        render_copy = dict(copy_data)
        render_copy["display_name"] = display_name
        ad_img, metadata = render_ad(
            cutout_img=cutout_img,
            template=template_key,
            width=output_width,
            height=output_height,
            copy=render_copy,
            identity=identity,
            pricing=pricing,
            logo_img=logo_img,
            background_image=studio_backdrop_img,
            scene_source=scene_source,
            is_interactive=effective_interactive,
            accent_color=accent_color or None,
            product_scale=product_scale,
            product_position=product_position,
        )
        if pipeline_warnings:
            metadata["warnings"] = list(dict.fromkeys([*metadata.get("warnings", []), *pipeline_warnings]))

        validation = validate_rendered_ad(
            image=ad_img,
            metadata=metadata,
            cutout_img=cutout_img,
            copy=render_copy,
            identity=identity,
            pricing=pricing,
            expected_width=output_width,
            expected_height=output_height,
        )

        if studio_photo is not None:
            ad_img = studio_photo  # publish the clean photo itself, without text overlays
        if studio_photo is not None:
            # Layout checks describe the cutout template, which this image does not use.
            validation["warnings"], validation["checks"] = [], []
        exports, export_paths, export_warnings = _save_exports(job_id, ad_img, high_res)
        for warning in export_warnings:
            if warning not in validation["warnings"]:
                validation["warnings"].append(warning)
        expected_dims = {item["format"]: (item["width"], item["height"]) for item in exports}
        for format_key, path in export_paths.items():
            dims = expected_dims.get(format_key, (output_width, output_height))
            export_check = validate_export_image(path, dims[0], dims[1])
            check_status = export_check["status"]
            validation["checks"].append(
                {
                    "id": f"export_{format_key}",
                    "label": f"Export integrity ({format_key.upper()})",
                    "status": check_status,
                    "detail": export_check["detail"],
                }
            )
            if check_status == "fail":
                validation["errors"].append(f"Export {format_key}: {export_check['detail']}")
                validation["score"] = max(0, validation["score"] - 15)
            elif check_status == "warn":
                validation["warnings"].append(export_check["detail"])
        validation["warnings"] = list(dict.fromkeys(validation["warnings"]))
        validation["errors"] = list(dict.fromkeys(validation["errors"]))
        validation["passed"] = bool(validation["passed"] and not validation["errors"])

        identity_public = {
            "authoritative_brand": identity.get("authoritative_brand"),
            "brand_source": identity.get("brand_source"),
            "display_name": display_name,
            "brand_conflict_detected": bool(identity.get("brand_conflict_detected")),
            "conflict_terms": identity.get("conflict_terms") or [],
            "visible_text": identity.get("visible_text"),
        }
        mode = metadata.get("mode", "ai_studio" if studio_backdrop_img is not None else "studio")
        scene_source = str(metadata.get("scene_source") or scene_source)
        lifestyle_url = studio_backdrop_url
        ad_png_url = f"/static/outputs/{job_id}_ad.png"
        ad_jpeg_url = f"/static/outputs/{job_id}_ad.jpg"
        high_res_url = next(
            (item["url"] for item in exports if item["format"] == "high_res_png"),
            None,
        )
        high_res_jpeg_url = next(
            (item["url"] for item in exports if item["format"] == "high_res_jpeg"),
            None,
        )
        job = {
            "status": "done",
            "original_url": original_url,
            "cutout_url": f"/static/outputs/{cutout_filename}",
            "ad_url": ad_png_url,
            "ad_jpeg_url": ad_jpeg_url,
            "high_res_url": high_res_url,
            "high_res_jpeg_url": high_res_jpeg_url,
            "lifestyle_url": lifestyle_url,
            "studio_backdrop_prompt": scene_prompt,
            "studio_backdrop_url": studio_backdrop_url,
            "interaction_scene_prompt": interaction_scene_prompt,
            "scene_source": scene_source,
            "exports": exports,
            "headline": copy_data.get("headline"),
            "supporting_text": copy_data.get("supporting_text"),
            "caption": copy_data.get("caption"),
            "professional_description": copy_data.get("professional_description"),
            "key_selling_points": copy_data.get("key_selling_points"),
            "hashtags": copy_data.get("hashtags"),
            "seo_keywords": copy_data.get("seo_keywords"),
            "cta": copy_data.get("cta"),
            "badge": copy_data.get("badge"),
            "discount_badge": pricing.get("discount_badge"),
            "original_price": pricing.get("original_price"),
            "discounted_price": pricing.get("discounted_price"),
            "currency": pricing.get("currency"),
            "template": template_key,
            "template_label": TEMPLATE_DEFINITIONS.get(template_key, {}).get("label", template_key.title()),
            "mode": mode,
            "width": output_width,
            "height": output_height,
            "validation": validation,
            "identity": identity_public,
            "warnings": validation.get("warnings") or [],
            "ai_warnings": list(dict.fromkeys(ai_warnings)),
            "error": None,
            "created_at": created_at,
        }
        _write_job(job_id, job)
        logger.info(
            "Pipeline completed successfully for Job ID: %s (template=%s, validation=%s/%s)",
            job_id,
            template_key,
            validation.get("passed"),
            validation.get("score"),
        )
    except Exception as exc:
        logger.error("Pipeline failed for Job ID %s: %s", job_id, exc, exc_info=True)
        error_job = _base_job("error", original_url, created_at)
        error_job["error"] = str(exc)[:500]
        _write_job(job_id, error_job)


def _identity_public(identity: Dict[str, Any], display_name: str) -> Dict[str, Any]:
    return {
        "authoritative_brand": identity.get("authoritative_brand"),
        "brand_source": identity.get("brand_source"),
        "display_name": display_name,
        "brand_conflict_detected": bool(identity.get("brand_conflict_detected")),
        "conflict_terms": identity.get("conflict_terms") or [],
        "visible_text": identity.get("visible_text"),
    }


def _variation_progress_callback(variation_id: str):
    def update(index: int, item: Dict[str, Any]) -> None:
        job = _read_variation_job(variation_id)
        if job is None:
            return
        items = job.setdefault("variations", [])
        while len(items) <= index:
            items.append({})
        previous = items[index] or {}
        if previous.get("selected"):
            item["selected"] = True
        items[index] = item
        _write_variation_job(variation_id, job)

    return update


def run_multi_variation_pipeline(
    variation_id: str,
    original_paths: List[Path],
    product_name: str,
    style: str,
    platform: str,
    language: str,
    output_width: int = 1080,
    output_height: int = 1350,
    raw_description: str = "",
    currency: str = "PKR",
    original_price: Optional[float] = None,
    discounted_price: Optional[float] = None,
    logo_path: Optional[Path] = None,
    brand_name: str = "",
    accent_color: str = "",
    product_scale: float = 1.0,
    product_position: str = "auto",
    high_res: bool = False,
    variation_count: int = 3,
) -> None:
    existing_job = _read_variation_job(variation_id) or _base_variation_job(
        variation_id,
        "processing",
        f"/static/outputs/{variation_id}_original.png",
        variation_count,
        platform,
        language,
        output_width,
        output_height,
    )
    created_at = existing_job.get("created_at") or time.time()
    try:
        logger.info("Starting multi-variation pipeline for %s (%s variations)", variation_id, variation_count)
        primary_path = Path(original_paths[0])
        with Image.open(primary_path) as primary_image:
            original_img = primary_image.convert("RGBA")
        cutout_img = remove_background(original_img, session=REMBG_SESSION)
        cutout_img = select_single_hero_cutout(cutout_img, raw_description)
        cutout_img = enhance_product_cutout(upscale_small_cutout(refine_cutout(cutout_img)))
        cutout_filename = f"{variation_id}_cutout.png"
        cutout_path = OUTPUT_DIR / cutout_filename
        cutout_img.save(cutout_path, format="PNG")

        product_analysis = None
        try:
            product_analysis = analyze_product(
                [str(path) for path in original_paths],
                raw_description=raw_description,
            )
        except Exception as exc:
            logger.warning("Product analysis failed for variation job %s: %s", variation_id, exc)

        identity = resolve_product_identity(
            product_name,
            product_analysis,
            user_brand=brand_name,
            raw_description=raw_description,
        )
        if identity.get("brand_conflict_detected"):
            logger.warning(
                "Brand conflict resolved for variation job %s: conflict=%s authoritative=%s",
                variation_id,
                identity.get("conflict_terms"),
                identity.get("authoritative_brand"),
            )
        display_name = str(identity.get("display_name") or product_name)
        pricing = build_pricing(original_price, discounted_price, currency)
        template_key = normalize_style_key(style, product_analysis)

        base_copy = generate_ai_ad_copy(
            display_name=display_name,
            template_key=template_key,
            platform=platform,
            language=language,
            raw_description=raw_description,
            product_analysis=product_analysis,
            pricing=pricing,
            is_interactive=False,
            product_identity=identity,
        )

        from .ai.creative_director_func import creative_director
        from .ai.multi_variation import (
            VARIATION_STYLES,
            generate_multi_variation_advertisements,
            select_variation_styles,
        )

        director_output = creative_director(
            image_paths=[str(p) for p in original_paths],
            raw_description=raw_description,
            platform=platform,
            language=language,
            product_analysis=product_analysis,
            product_identity=identity,
        )

        styles = select_variation_styles(director_output, variation_count)
        if template_key in VARIATION_STYLES:
            styles = [template_key] + [item for item in styles if item != template_key]
            styles = styles[:variation_count]

        logo_img = None
        if logo_path is not None:
            try:
                with Image.open(logo_path) as logo_file:
                    logo_img = logo_file.convert("RGBA")
                bbox = logo_img.getchannel("A").getbbox()
                if bbox:
                    logo_img = logo_img.crop(bbox)
            except Exception as exc:
                logger.warning("Could not load logo for variation job %s: %s", variation_id, exc)

        high_res_flag = bool(high_res)

        def export_writer(prefix: str, image: Image.Image):
            return _save_exports(prefix, image, high_res_flag)

        progress_callback = _variation_progress_callback(variation_id)

        results = generate_multi_variation_advertisements(
            job_id=variation_id,
            cutout_img=cutout_img,
            identity=identity,
            director_output=director_output,
            base_copy=base_copy,
            width=output_width,
            height=output_height,
            platform=platform,
            language=language,
            pricing=pricing,
            variation_count=variation_count,
            logo_img=logo_img,
            accent_color=accent_color or None,
            product_scale=product_scale,
            product_position=product_position,
            styles=styles,
            export_writer=export_writer,
            progress_callback=progress_callback,
        )

        done_count = sum(1 for item in results if item.get("status") == "done")
        warnings: List[str] = []
        if identity.get("brand_conflict_detected"):
            authoritative = identity.get("authoritative_brand") or display_name
            warnings.append(
                f"Conflicting brand input was resolved to visible product brand '{authoritative}'."
            )
        for item in results:
            for warning in item.get("warnings") or []:
                if warning not in warnings:
                    warnings.append(warning)

        job = _base_variation_job(
            variation_id,
            "done" if done_count > 0 else "error",
            f"/static/outputs/{variation_id}_original.png",
            variation_count,
            platform,
            language,
            output_width,
            output_height,
            created_at,
        )
        job.update(
            {
                "cutout_url": f"/static/outputs/{cutout_filename}",
                "identity": _identity_public(identity, display_name),
                "variations": results,
                "warnings": warnings,
                "error": None if done_count > 0 else "All variation renders failed.",
                "_context": {
                    "cutout_path": str(cutout_path),
                    "logo_path": str(logo_path) if logo_path is not None else None,
                    "product_name": product_name,
                    "display_name": display_name,
                    "raw_description": raw_description,
                    "currency": currency,
                    "pricing": pricing,
                    "identity": identity,
                    "base_copy": base_copy,
                    "director": director_output.model_dump(mode="json"),
                    "accent_color": accent_color,
                    "product_scale": product_scale,
                    "product_position": product_position,
                    "high_res": high_res_flag,
                    "width": output_width,
                    "height": output_height,
                    "platform": platform,
                    "language": language,
                    "variation_count": variation_count,
                    "template_key": template_key,
                },
            }
        )
        _write_variation_job(variation_id, job)
        logger.info("Multi-variation pipeline completed for %s (%s/%s done)", variation_id, done_count, len(results))
    except Exception as exc:
        logger.error("Multi-variation pipeline failed for %s: %s", variation_id, exc, exc_info=True)
        error_job = _base_variation_job(
            variation_id,
            "error",
            f"/static/outputs/{variation_id}_original.png",
            variation_count,
            platform,
            language,
            output_width,
            output_height,
            created_at,
        )
        error_job["error"] = str(exc)[:500]
        _write_variation_job(variation_id, error_job)


def run_variation_regenerate(
    variation_id: str,
    variation_index: int,
    overrides: Dict[str, Any],
) -> None:
    job = _read_variation_job(variation_id)
    if job is None:
        return
    try:
        from .ai.creative_director import CreativeDirectorOutput
        from .ai.multi_variation import render_single_variation

        context = job.get("_context") or {}
        variations = job.get("variations") or []
        if not (0 <= variation_index < len(variations)):
            raise ValueError("Variation index out of range.")
        existing_item = variations[variation_index] or {}
        cutout_path = Path(context.get("cutout_path") or (OUTPUT_DIR / f"{variation_id}_cutout.png"))
        with Image.open(cutout_path) as cutout_file:
            cutout_img = cutout_file.convert("RGBA")
        logo_img = None
        logo_path_value = context.get("logo_path")
        if logo_path_value:
            try:
                with Image.open(Path(logo_path_value)) as logo_file:
                    logo_img = logo_file.convert("RGBA")
                bbox = logo_img.getchannel("A").getbbox()
                if bbox:
                    logo_img = logo_img.crop(bbox)
            except Exception:
                logo_img = None

        director_output = CreativeDirectorOutput.model_validate(context.get("director") or {})
        style = str(overrides.get("style") or existing_item.get("style") or "premium_studio")
        if style not in {
            "luxury",
            "premium_studio",
            "minimalist",
            "ecommerce",
            "bold_promo",
            "seasonal",
            "social",
            "lifestyle",
        }:
            style = "premium_studio"
        total_variations = int(job.get("variation_count") or len(variations) or 3)
        width = int(context.get("width") or job.get("width") or 1080)
        height = int(context.get("height") or job.get("height") or 1350)
        accent_color = overrides.get("accent_color")
        if accent_color is None:
            accent_color = context.get("accent_color")
        high_res_flag = bool(context.get("high_res"))
        copy_overrides = {
            key: overrides.get(key)
            for key in ("headline", "supporting_text", "cta", "badge")
            if overrides.get(key) is not None
        }

        item = render_single_variation(
            variation_id=variation_id,
            variation_index=variation_index,
            style=style,
            total_variations=total_variations,
            cutout_img=cutout_img,
            identity=context.get("identity") or {},
            director_output=director_output,
            base_copy=context.get("base_copy") or {},
            width=width,
            height=height,
            platform=context.get("platform") or job.get("platform") or "instagram_square",
            language=context.get("language") or job.get("language") or "en",
            pricing=context.get("pricing"),
            logo_img=logo_img,
            accent_color=accent_color or None,
            product_scale=float(context.get("product_scale") or 1.0),
            product_position=str(context.get("product_position") or "auto"),
            copy_overrides=copy_overrides,
            export_writer=lambda prefix, img: _save_exports(prefix, img, high_res_flag),
        )
        if existing_item.get("selected"):
            item["selected"] = True
        variations[variation_index] = item
        job["variations"] = variations
        done_count = sum(1 for entry in variations if entry.get("status") == "done")
        job["status"] = "done" if done_count > 0 else "error"
        job["error"] = None if done_count > 0 else "All variation renders failed."
        warnings = []
        for entry in variations:
            for warning in entry.get("warnings") or []:
                if warning not in warnings:
                    warnings.append(warning)
        job["warnings"] = warnings
        _write_variation_job(variation_id, job)
    except Exception as exc:
        logger.error("Variation regeneration failed for %s#%s: %s", variation_id, variation_index, exc, exc_info=True)
        job = _read_variation_job(variation_id) or {}
        variations = job.get("variations") or []
        if 0 <= variation_index < len(variations):
            variations[variation_index] = {
                **(variations[variation_index] or {}),
                "status": "error",
                "error": str(exc)[:400],
            }
            job["variations"] = variations
            _write_variation_job(variation_id, job)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/ai/providers")
def ai_providers():
    resolved = resolve_providers()
    pool = get_pool()
    return {
        "providers": [
            {
                "name": name,
                "priority": config.priority,
                "model": config.model,
                "image_model": config.image_model,
                "capabilities": sorted(config.capabilities),
                "available": config.available,
            }
            for name, config in resolved.items()
        ],
        "pool": pool.provider_status(),
    }


@app.post("/api/generate", status_code=status.HTTP_202_ACCEPTED, response_model=GenerateResponse)
async def generate_ad(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(default=None),
    product_images: List[UploadFile] = File(default=[]),
    reference_wear_images: List[UploadFile] = File(default=[]),
    logo: Optional[UploadFile] = File(default=None),
    product_name: str = Form(...),
    style: str = Form("auto"),
    template: Optional[str] = Form(None),
    platform: str = Form("instagram_square"),
    language: str = Form("en"),
    raw_description: str = Form(""),
    currency: str = Form("PKR"),
    original_price: Optional[str] = Form(None),
    discounted_price: Optional[str] = Form(None),
    is_interactive: str = Form("false"),
    brand_name: str = Form(""),
    accent_color: str = Form(""),
    product_scale: str = Form("1.0"),
    product_position: str = Form("auto"),
    custom_width: Optional[int] = Form(None),
    custom_height: Optional[int] = Form(None),
    high_res: str = Form("false"),
):
    _cleanup_expired_jobs()
    product_name = (product_name or "").strip()
    if not product_name:
        raise HTTPException(status_code=400, detail="Product name is required.")
    if len(product_name) > 140:
        raise HTTPException(status_code=400, detail="Product name must be 140 characters or fewer.")

    requested_style = (template if template is not None else style) or "auto"
    requested_style = str(requested_style).strip().lower()
    platform = (platform or "instagram_square").strip().lower()
    language = (language or "en").strip().lower()
    if requested_style not in VALID_STYLE_INPUTS:
        raise HTTPException(status_code=400, detail=f"Unsupported template/style: {requested_style}.")
    if platform not in PLATFORMS:
        raise HTTPException(status_code=400, detail=f"Unsupported platform: {platform}.")
    if language not in LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {language}.")

    try:
        output_width, output_height, aspect_ratio = _resolve_dimensions(platform, custom_width, custom_height)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        parsed_original = parse_price(original_price, "Original price")
        parsed_discounted = parse_price(discounted_price, "Discounted price")
        pricing = build_pricing(parsed_original, parsed_discounted, currency)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        parsed_scale = float(str(product_scale).strip() or "1.0")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Product scale must be a number between 0.7 and 1.15.") from exc
    if not (0.7 <= parsed_scale <= 1.15):
        raise HTTPException(status_code=400, detail="Product scale must be between 0.7 and 1.15.")

    product_position = (product_position or "auto").strip().lower()
    if product_position not in PRODUCT_POSITIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported product position: {product_position}.")

    brand_name = (brand_name or "").strip()
    if len(brand_name) > 64:
        raise HTTPException(status_code=400, detail="Brand name must be 64 characters or fewer.")

    accent_color = (accent_color or "").strip()
    if accent_color and not re.fullmatch(r"#[0-9a-fA-F]{6}", accent_color):
        raise HTTPException(status_code=400, detail="Accent color must be a hex color like #C9A45C.")

    product_uploads = [
        upload
        for upload in (product_images or [])
        if upload is not None and (upload.filename or upload.content_type)
    ]
    if not product_uploads and file is not None and (file.filename or file.content_type):
        product_uploads = [file]
    if not product_uploads:
        raise HTTPException(status_code=400, detail="Upload at least one product image.")
    if len(product_uploads) > MAX_PRODUCT_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Upload at most {MAX_PRODUCT_IMAGES} product images.",
        )

    reference_uploads = [
        upload
        for upload in (reference_wear_images or [])
        if upload is not None and (upload.filename or upload.content_type)
    ]
    if len(reference_uploads) > MAX_REFERENCE_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Upload at most {MAX_REFERENCE_IMAGES} reference images.",
        )

    has_logo = logo is not None and (logo.filename or logo.content_type)

    job_id = str(uuid.uuid4())
    original_paths: List[Path] = []
    for index, upload in enumerate(product_uploads):
        image = await _read_validated_image(upload, f"Product image {index + 1}")
        filename = f"{job_id}_original.png" if index == 0 else f"{job_id}_original_{index + 1}.png"
        path = OUTPUT_DIR / filename
        image.save(path, format="PNG")
        original_paths.append(path)

    reference_paths: List[Path] = []
    for index, upload in enumerate(reference_uploads):
        image = await _read_validated_image(upload, f"Reference image {index + 1}")
        path = OUTPUT_DIR / f"{job_id}_ref_{index + 1}.png"
        image.save(path, format="PNG")
        reference_paths.append(path)

    logo_path: Optional[Path] = None
    if has_logo:
        logo_image = await _read_validated_image(logo, "Brand logo")
        logo_path = OUTPUT_DIR / f"{job_id}_logo.png"
        logo_image.save(logo_path, format="PNG")

    if len(original_paths) + len(reference_paths) > 8:
        raise HTTPException(status_code=400, detail="Too many images uploaded.")

    original_url = f"/static/outputs/{job_id}_original.png"
    _prune_finished_jobs(MAX_JOBS)
    _write_job(job_id, _base_job("processing", original_url))

    background_tasks.add_task(
        run_ad_generation_pipeline,
        job_id=job_id,
        original_paths=original_paths,
        product_name=product_name,
        style=requested_style,
        platform=platform,
        language=language,
        output_width=output_width,
        output_height=output_height,
        aspect_ratio=aspect_ratio,
        raw_description=(raw_description or "").strip(),
        currency=(currency or "PKR").strip().upper() or "PKR",
        original_price=parsed_original,
        discounted_price=parsed_discounted,
        is_interactive=_parse_bool(is_interactive),
        reference_paths=reference_paths,
        logo_path=logo_path,
        brand_name=brand_name,
        accent_color=accent_color,
        product_scale=parsed_scale,
        product_position=product_position,
        high_res=_parse_bool(high_res),
    )

    return {"job_id": job_id, "status": "processing"}


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str):
    job = _read_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job ID not found.",
        )
    return job


@app.post(
    "/api/variations/generate",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=VariationGenerateResponse,
)
async def generate_variations(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(default=None),
    product_images: List[UploadFile] = File(default=[]),
    logo: Optional[UploadFile] = File(default=None),
    product_name: str = Form(...),
    style: str = Form("auto"),
    template: Optional[str] = Form(None),
    platform: str = Form("instagram_square"),
    language: str = Form("en"),
    raw_description: str = Form(""),
    currency: str = Form("PKR"),
    original_price: Optional[str] = Form(None),
    discounted_price: Optional[str] = Form(None),
    brand_name: str = Form(""),
    accent_color: str = Form(""),
    product_scale: str = Form("1.0"),
    product_position: str = Form("auto"),
    custom_width: Optional[int] = Form(None),
    custom_height: Optional[int] = Form(None),
    high_res: str = Form("false"),
    variation_count: str = Form("3"),
):
    _cleanup_expired_jobs()
    product_name = (product_name or "").strip()
    if not product_name:
        raise HTTPException(status_code=400, detail="Product name is required.")
    if len(product_name) > 140:
        raise HTTPException(status_code=400, detail="Product name must be 140 characters or fewer.")

    requested_style = (template if template is not None else style) or "auto"
    requested_style = str(requested_style).strip().lower()
    platform = (platform or "instagram_square").strip().lower()
    language = (language or "en").strip().lower()
    if requested_style not in VALID_STYLE_INPUTS:
        raise HTTPException(status_code=400, detail=f"Unsupported template/style: {requested_style}.")
    if platform not in PLATFORMS:
        raise HTTPException(status_code=400, detail=f"Unsupported platform: {platform}.")
    if language not in LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {language}.")

    try:
        count = int(str(variation_count).strip() or "3")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Variation count must be 3, 4, or 5.") from exc
    if count < 3 or count > 5:
        raise HTTPException(status_code=400, detail="Variation count must be between 3 and 5.")

    try:
        output_width, output_height, _ = _resolve_dimensions(platform, custom_width, custom_height)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        parsed_original = parse_price(original_price, "Original price")
        parsed_discounted = parse_price(discounted_price, "Discounted price")
        build_pricing(parsed_original, parsed_discounted, currency)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        parsed_scale = float(str(product_scale).strip() or "1.0")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Product scale must be a number between 0.7 and 1.15.") from exc
    if not (0.7 <= parsed_scale <= 1.15):
        raise HTTPException(status_code=400, detail="Product scale must be between 0.7 and 1.15.")

    product_position = (product_position or "auto").strip().lower()
    if product_position not in PRODUCT_POSITIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported product position: {product_position}.")

    brand_name = (brand_name or "").strip()
    if len(brand_name) > 64:
        raise HTTPException(status_code=400, detail="Brand name must be 64 characters or fewer.")

    accent_color = (accent_color or "").strip()
    if accent_color and not re.fullmatch(r"#[0-9a-fA-F]{6}", accent_color):
        raise HTTPException(status_code=400, detail="Accent color must be a hex color like #C9A45C.")

    product_uploads = [
        upload
        for upload in (product_images or [])
        if upload is not None and (upload.filename or upload.content_type)
    ]
    if not product_uploads and file is not None and (file.filename or file.content_type):
        product_uploads = [file]
    if not product_uploads:
        raise HTTPException(status_code=400, detail="Upload at least one product image.")
    if len(product_uploads) > MAX_PRODUCT_IMAGES:
        raise HTTPException(status_code=400, detail=f"Upload at most {MAX_PRODUCT_IMAGES} product images.")

    variation_id = str(uuid.uuid4())
    original_paths: List[Path] = []
    for index, upload in enumerate(product_uploads):
        image = await _read_validated_image(upload, f"Product image {index + 1}")
        filename = f"{variation_id}_original.png" if index == 0 else f"{variation_id}_original_{index + 1}.png"
        path = OUTPUT_DIR / filename
        image.save(path, format="PNG")
        original_paths.append(path)

    logo_path: Optional[Path] = None
    if logo is not None and (logo.filename or logo.content_type):
        logo_image = await _read_validated_image(logo, "Brand logo")
        logo_path = OUTPUT_DIR / f"{variation_id}_logo.png"
        logo_image.save(logo_path, format="PNG")

    original_url = f"/static/outputs/{variation_id}_original.png"
    _prune_finished_jobs(MAX_JOBS)
    _write_variation_job(
        variation_id,
        _base_variation_job(
            variation_id,
            "processing",
            original_url,
            count,
            platform,
            language,
            output_width,
            output_height,
        ),
    )
    background_tasks.add_task(
        run_multi_variation_pipeline,
        variation_id=variation_id,
        original_paths=original_paths,
        product_name=product_name,
        style=requested_style,
        platform=platform,
        language=language,
        output_width=output_width,
        output_height=output_height,
        raw_description=(raw_description or "").strip(),
        currency=(currency or "PKR").strip().upper() or "PKR",
        original_price=parsed_original,
        discounted_price=parsed_discounted,
        logo_path=logo_path,
        brand_name=brand_name,
        accent_color=accent_color,
        product_scale=parsed_scale,
        product_position=product_position,
        high_res=_parse_bool(high_res),
        variation_count=count,
    )
    return {"variation_id": variation_id, "status": "processing"}


@app.get("/api/variations/{variation_id}", response_model=VariationJobResponse)
def get_variation_job(variation_id: str):
    job = _read_variation_job(variation_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Variation job ID not found.")
    return job


@app.post("/api/variations/{variation_id}/regenerate")
def regenerate_variation(variation_id: str, request: RegenerateVariationRequest, background_tasks: BackgroundTasks):
    job = _read_variation_job(variation_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Variation job ID not found.")
    variations = job.get("variations") or []
    index = request.variation_index
    if not (0 <= index < len(variations)):
        raise HTTPException(status_code=400, detail="Variation index is out of range.")

    overrides: Dict[str, Any] = {}
    if request.style is not None:
        style_value = str(request.style).strip().lower()
        if style_value in TEMPLATE_ALIASES:
            style_value = TEMPLATE_ALIASES[style_value]
        if style_value not in TEMPLATE_KEYS:
            raise HTTPException(status_code=400, detail=f"Unsupported template style: {request.style}.")
        overrides["style"] = style_value
    for key in ("headline", "supporting_text", "cta", "badge"):
        value = getattr(request, key)
        if value is not None:
            value = str(value).strip()
            if len(value) > 240:
                raise HTTPException(status_code=400, detail=f"{key.replace('_', ' ').title()} is too long.")
            overrides[key] = value
    if request.accent_color is not None:
        accent_value = str(request.accent_color).strip()
        if accent_value and not re.fullmatch(r"#[0-9a-fA-F]{6}", accent_value):
            raise HTTPException(status_code=400, detail="Accent color must be a hex color like #C9A45C.")
        overrides["accent_color"] = accent_value

    item = variations[index] or {}
    item["status"] = "rendering"
    item["error"] = None
    variations[index] = item
    job["variations"] = variations
    job["status"] = "processing"
    _write_variation_job(variation_id, job)
    background_tasks.add_task(run_variation_regenerate, variation_id, index, overrides)
    return {"variation_id": variation_id, "variation_index": index, "status": "processing"}


@app.post("/api/variations/{variation_id}/select", response_model=VariationJobResponse)
def select_variation(variation_id: str, request: SelectVariationRequest):
    job = _read_variation_job(variation_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Variation job ID not found.")
    variations = job.get("variations") or []
    index = request.variation_index
    if not (0 <= index < len(variations)):
        raise HTTPException(status_code=400, detail="Variation index is out of range.")
    if (variations[index] or {}).get("status") != "done":
        raise HTTPException(status_code=400, detail="Only a completed variation can be selected.")
    for idx, item in enumerate(variations):
        if isinstance(item, dict):
            item["selected"] = idx == index
    job["variations"] = variations
    job["selected_variation_index"] = index
    _write_variation_job(variation_id, job)
    return job


@app.post("/api/creative/analyze")
async def creative_analyze(
    file: Optional[UploadFile] = File(default=None),
    product_images: List[UploadFile] = File(default=[]),
    product_name: str = Form(...),
    style: str = Form("auto"),
    template: Optional[str] = Form(None),
    platform: str = Form("instagram_square"),
    language: str = Form("en"),
    raw_description: str = Form(""),
    brand_name: str = Form(""),
):
    product_name = (product_name or "").strip()
    if not product_name:
        raise HTTPException(status_code=400, detail="Product name is required.")
    if len(product_name) > 140:
        raise HTTPException(status_code=400, detail="Product name must be 140 characters or fewer.")
    requested_style = (template if template is not None else style) or "auto"
    requested_style = str(requested_style).strip().lower()
    platform = (platform or "instagram_square").strip().lower()
    language = (language or "en").strip().lower()
    if requested_style not in VALID_STYLE_INPUTS:
        raise HTTPException(status_code=400, detail=f"Unsupported template/style: {requested_style}.")
    if platform not in PLATFORMS:
        raise HTTPException(status_code=400, detail=f"Unsupported platform: {platform}.")
    if language not in LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {language}.")
    brand_name = (brand_name or "").strip()
    if len(brand_name) > 64:
        raise HTTPException(status_code=400, detail="Brand name must be 64 characters or fewer.")

    product_uploads = [
        upload
        for upload in (product_images or [])
        if upload is not None and (upload.filename or upload.content_type)
    ]
    if not product_uploads and file is not None and (file.filename or file.content_type):
        product_uploads = [file]
    if not product_uploads:
        raise HTTPException(status_code=400, detail="Upload at least one product image.")
    if len(product_uploads) > MAX_PRODUCT_IMAGES:
        raise HTTPException(status_code=400, detail=f"Upload at most {MAX_PRODUCT_IMAGES} product images.")

    warnings: List[str] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_paths: List[Path] = []
        for index, upload in enumerate(product_uploads):
            image = await _read_validated_image(upload, f"Product image {index + 1}")
            path = Path(tmpdir) / f"product_{index + 1}.png"
            image.save(path, format="PNG")
            temp_paths.append(path)

        product_analysis: Optional[Dict[str, Any]] = None
        try:
            product_analysis = analyze_product(
                [str(path) for path in temp_paths],
                raw_description=(raw_description or "").strip(),
            )
        except Exception as exc:
            logger.warning("Creative analysis failed: %s", exc)
            warnings.append("Automatic product analysis was unavailable; rule-based creative guidance was used.")

        identity = resolve_product_identity(
            product_name,
            product_analysis,
            user_brand=brand_name,
            raw_description=(raw_description or "").strip(),
        )
        if identity.get("brand_conflict_detected"):
            authoritative = identity.get("authoritative_brand") or product_name
            warnings.append(
                f"Conflicting brand input was resolved to visible product brand '{authoritative}'."
            )

        try:
            from .ai.creative_director_func import creative_director
            from .ai.multi_variation import select_variation_styles

            director_output = creative_director(
                image_paths=[str(path) for path in temp_paths],
                raw_description=(raw_description or "").strip(),
                platform=platform,
                language=language,
                product_analysis=product_analysis,
                product_identity=identity,
            )
            suggested_styles = select_variation_styles(director_output, 5)
        except Exception as exc:
            logger.error("Creative director failed: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail="Creative direction could not be generated.") from exc

    display_name = str(identity.get("display_name") or product_name)
    return {
        "analysis": product_analysis,
        "identity": {
            **_identity_public(identity, display_name),
            "forbidden_brands": identity.get("forbidden_brands") or [],
        },
        "creative_brief": director_output.model_dump(mode="json"),
        "recommended_style": director_output.advertising_strategy.recommended_style,
        "suggested_styles": suggested_styles,
        "confidence_score": director_output.confidence_score,
        "uncertainties": director_output.uncertainties,
        "warnings": warnings,
    }


@app.post("/api/lifestyle-image")
def lifestyle_image(
    product_name: str = Form(...),
    style: str = Form("auto"),
    platform: str = Form("instagram_square"),
    language: str = Form("en"),
    raw_description: str = Form(""),
):
    requested_style = (style or "auto").strip().lower()
    platform = (platform or "instagram_square").strip().lower()
    language = (language or "en").strip().lower()
    if requested_style not in VALID_STYLE_INPUTS:
        raise HTTPException(status_code=400, detail=f"Unsupported style: {requested_style}.")
    if platform not in PLATFORMS or platform == "custom":
        raise HTTPException(status_code=400, detail=f"Unsupported platform: {platform}.")
    if language not in LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {language}.")

    analysis = {"notes": raw_description} if raw_description.strip() else None
    prompt = build_lifestyle_prompt(product_name.strip(), requested_style, platform, product_analysis=analysis)
    image_bytes = generate_lifestyle_image(prompt, size=PLATFORM_SPECS[platform][2])
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Lifestyle image generation is currently unavailable. Check provider quota/configuration.",
        )
    try:
        lifestyle_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Image provider returned invalid image data.",
        ) from exc
    filename = f"lifestyle_{uuid.uuid4()}.png"
    lifestyle_img.save(OUTPUT_DIR / filename, format="PNG")
    return {"image_url": f"/static/outputs/{filename}"}
