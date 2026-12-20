from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


def _coerce_str_list(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return [text]
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
        return items or None
    return value


class ProductAnalysis(BaseModel):
    """Structured product analysis from the AI analysis pipeline."""
    product_type: Optional[str] = Field(None, description="e.g. watch, perfume, shoe, bag")
    brand: Optional[str] = Field(None, description="Visible brand on the product, or None")
    brand_confidence: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Confidence 0-1 that the brand is correct"
    )
    main_colors: Optional[List[str]] = Field(
        None, description="Dominant hex colors without #, e.g. ['ffd700', 'ffffff']"
    )
    materials: Optional[List[str]] = Field(
        None, description="e.g. ['stainless steel', 'leather', 'glass']"
    )
    key_features: Optional[List[str]] = Field(
        None, description="Top 5 visible functional features"
    )
    visible_text: Optional[List[str]] = Field(
        None, description="Any text visible on the product, e.g. logos, labels"
    )
    shape_characteristics: Optional[str] = Field(
        None, description="e.g. 'round case', 'rectangular', 'curvy'"
    )
    distinctive_features: Optional[List[str]] = Field(
        None, description="e.g. 'gear cutout', 'tactile bezel', ' perforated strap'"
    )
    target_audience_guess: Optional[str] = Field(
        None, description="Optional guess, not invented"
    )
    product_subcategory: Optional[str] = Field(
        None, description="e.g. 'luxury watch', 'eau de parfum', 'running shoe'"
    )
    uncertainties: Optional[List[str]] = Field(
        None, description="What the AI is uncertain about"
    )

    @field_validator(
        "main_colors",
        "materials",
        "key_features",
        "visible_text",
        "distinctive_features",
        "uncertainties",
        mode="before",
    )
    @classmethod
    def coerce_list_fields(cls, v: Any) -> Any:
        return _coerce_str_list(v)

    @field_validator("main_colors", mode="after")
    @classmethod
    def normalize_colors(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if isinstance(v, list):
            cleaned = [c.lstrip("#") for c in v if c and isinstance(c, str)]
            return cleaned or None
        return v


class AdvertisingStrategy(BaseModel):
    """The advertising strategy developed by the Creative Director."""
    recommended_style: str = Field(
        ..., description="e.g. luxury, minimalist, bold_promo, seasonal, social, lifestyle, premium_studio, ecommerce"
    )
    target_audience: str = Field(
        ..., description="e.g. 'affluent men 30-50', 'young women 18-30', 'gift givers'"
    )
    advertising_objective: str = Field(
        ..., description="e.g. 'drive sales', 'build brand awareness', 'introduce new product'"
    )
    visual_mood: str = Field(
        ..., description="e.g. 'cinematic', 'fresh and clean', 'high-contrast', 'warm and editorial'"
    )
    color_palette: Optional[List[str]] = Field(
        None, description="Recommended hex colors without #, e.g. ['ffd700', '2a1a0e']"
    )
    background_concept: str = Field(
        ..., description="Free-text concept description"
    )
    lighting_direction: str = Field(
        ..., description="e.g. 'controlled cinematic side lighting', 'soft natural window light', 'dramatic backlight'"
    )
    composition_direction: str = Field(
        ..., description="e.g. 'product slightly off-center, rule of thirds', 'centered and symmetrical', 'full bleed'"
    )
    typography_direction: str = Field(
        ..., description="e.g. 'elegant serif headline, clean sans-serif body', 'bold display type, minimal body'"
    )
    recommended_headline: str = Field(
        ..., description="3-6 word headline, e.g. 'TIMELESS STYLE'"
    )
    supporting_copy: str = Field(
        ..., description="2-5 word tagline or short phrase"
    )
    cta_recommendation: str = Field(
        ..., description="e.g. 'SHOP NOW', 'CLAIM OFFER', 'EXPLORE COLLECTION'"
    )
    recommended_formats: List[str] = Field(
        ..., description="e.g. ['instagram_square', 'instagram_portrait']"
    )
    creative_variations: Optional[str] = Field(
        None, description="Distinct visual directions for variation generation"
    )
    product_preservation_requirements: str = Field(
        ..., description="Key points about preserving the original product"
    )
    confidence_and_uncertainties: str = Field(
        ..., description="What the AI is confident about and what remains uncertain"
    )

    @field_validator("recommended_formats", mode="before")
    @classmethod
    def coerce_formats(cls, v: Any) -> Any:
        return _coerce_str_list(v)

    @field_validator("confidence_and_uncertainties", mode="before")
    @classmethod
    def normalize_confidence_and_uncertainties(cls, v: Any) -> Any:
        if isinstance(v, (list, tuple)):
            return "; ".join(str(item).strip() for item in v if str(item).strip())
        return v


class CreativeBrief(BaseModel):
    """Complete creative brief from the AI Creative Director."""
    product_analysis: ProductAnalysis
    advertising_strategy: AdvertisingStrategy
    generated_at: float = Field(default_factory=lambda: __import__("time").time())


class CreativeDirectorOutput(BaseModel):
    """Output from the AI Creative Director ready for the rendering engine."""
    product_analysis: ProductAnalysis
    advertising_strategy: AdvertisingStrategy
    creative_brief: CreativeBrief
    confidence_score: float = Field(ge=0.0, le=1.0, description="AI confidence 0-1")
    uncertainties: List[str] = Field(
        default_factory=list, description="Explicit uncertainty items"
    )
