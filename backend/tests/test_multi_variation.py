import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ai import multi_variation
from app.ai.creative_director import (
    AdvertisingStrategy,
    CreativeBrief,
    CreativeDirectorOutput,
    ProductAnalysis,
)
from app.ai.multi_variation import (
    STYLE_PERSONALITIES,
    VARIATION_STYLES,
    _generate_variation_brief,
    generate_multi_variation_advertisements,
    render_single_variation,
    select_variation_styles,
)
from app.identity import resolve_product_identity, sanitize_copy_identity
from app.offers import build_pricing


def _product_cutout():
    image = Image.new("RGBA", (640, 480), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([90, 50, 550, 430], radius=54, fill=(32, 36, 46, 255))
    draw.rounded_rectangle([130, 90, 510, 390], radius=38, fill=(180, 190, 205, 255))
    draw.ellipse([210, 150, 430, 370], fill=(18, 22, 32, 255))
    draw.ellipse([250, 190, 390, 330], fill=(228, 232, 238, 255))
    for x in range(120, 530, 22):
        draw.line([(x, 70), (x, 410)], fill=(96, 104, 120, 255), width=3)
    draw.rectangle([285, 220, 355, 260], fill=(180, 40, 50, 255))
    return image


def _director_output(recommended="luxury"):
    product_analysis = ProductAnalysis(
        product_type="Wristwatch",
        brand="LIGE",
        brand_confidence=1.0,
        main_colors=["Black", "Rose gold"],
        materials=["Metal"],
        key_features=["Round black dial", "Rose gold hands"],
        visible_text=["LIGE"],
    )
    strategy = AdvertisingStrategy(
        recommended_style=recommended,
        target_audience="Wristwatch buyers",
        advertising_objective="drive sales",
        visual_mood="cinematic and sophisticated",
        color_palette=["Black", "Rose gold"],
        background_concept="dark editorial set",
        lighting_direction="soft directional lighting",
        composition_direction="centered hero with negative space",
        typography_direction="elegant serif headline, clean sans body",
        recommended_headline="LIGE ESSENTIAL",
        supporting_copy="Round black dial",
        cta_recommendation="DISCOVER MORE",
        recommended_formats=["instagram_square"],
        product_preservation_requirements="preserve visible brand LIGE",
        confidence_and_uncertainties="derived from provided images",
    )
    brief = CreativeBrief(product_analysis=product_analysis, advertising_strategy=strategy)
    return CreativeDirectorOutput(
        product_analysis=product_analysis,
        advertising_strategy=strategy,
        creative_brief=brief,
        confidence_score=0.8,
        uncertainties=[],
    )


def _identity():
    return resolve_product_identity(
        product_name="Rolex Chronograph Luxury Watch",
        analysis={
            "visible_brand": "LIGE",
            "brand_confidence": "high",
            "product_type": "watch",
            "visible_text": ["LIGE"],
        },
        user_brand="Rolex",
        raw_description="Rolex inspired watch",
    )


def _base_copy(identity):
    raw = {
        "headline": "LIGE ELEGANCE",
        "supporting_text": "Quality in every detail",
        "caption": "A refined Rolex-style watch by LIGE.",
        "professional_description": "A refined Rolex-style watch with mesh strap by LIGE.",
        "cta": "SHOP NOW",
        "badge": "SIGNATURE EDITION",
        "discount_badge": "25% OFF",
        "key_selling_points": ["Textured mesh strap", "Bold black dial"],
        "hashtags": ["#LIGE", "#Watch"],
        "seo_keywords": ["LIGE watch"],
        "layout_preset": "center_grounded",
    }
    sanitized, _ = sanitize_copy_identity(raw, identity)
    return sanitized


def _pricing():
    return build_pricing(19999, 14999, "PKR")


def test_select_variation_styles_prioritizes_recommended_and_stays_distinct():
    director = _director_output("luxury")
    styles = select_variation_styles(director, 3)
    assert styles[0] == "luxury"
    assert len(styles) == 3
    assert len(set(styles)) == 3
    assert all(style in VARIATION_STYLES for style in styles)

    styles_five = select_variation_styles(director, 5)
    assert styles_five[0] == "luxury"
    assert len(styles_five) == 5
    assert len(set(styles_five)) == 5
    assert all(style in VARIATION_STYLES for style in styles_five)


def test_variation_brief_carries_concept_and_product_preservation():
    director = _director_output("luxury")
    luxury = _generate_variation_brief(director, 0, 3, style="luxury")
    social = _generate_variation_brief(director, 1, 3, style="social")

    assert luxury["style"] == "luxury"
    assert luxury["concept"]
    assert luxury["explanation"]
    assert luxury["concept"] != social["concept"]
    assert luxury["explanation"] != social["explanation"]
    assert "LIGE" in luxury["product_preservation"]
    assert "LIGE" in social["product_preservation"]
    assert luxury["color_palette"] == STYLE_PERSONALITIES["luxury"]["palette"]


def test_multi_variation_generation_produces_distinct_identity_safe_renders():
    cutout = _product_cutout()
    identity = _identity()
    director = _director_output("luxury")
    base_copy = _base_copy(identity)
    pricing = _pricing()
    events = []

    def fake_export_writer(prefix, image):
        assert image.size == (1080, 1080)
        return (
            [
                {
                    "format": "png",
                    "url": f"/static/outputs/{prefix}_ad.png",
                    "width": 1080,
                    "height": 1080,
                    "mime_type": "image/png",
                },
                {
                    "format": "jpeg",
                    "url": f"/static/outputs/{prefix}_ad.jpg",
                    "width": 1080,
                    "height": 1080,
                    "mime_type": "image/jpeg",
                },
            ],
            {},
            [],
        )

    job_id = str(uuid.uuid4())
    results = generate_multi_variation_advertisements(
        job_id=job_id,
        cutout_img=cutout,
        identity=identity,
        director_output=director,
        base_copy=base_copy,
        width=1080,
        height=1080,
        platform="instagram_square",
        language="en",
        pricing=pricing,
        variation_count=3,
        export_writer=fake_export_writer,
        progress_callback=lambda index, item: events.append((index, item["status"])),
    )

    assert len(results) == 3
    styles = [item["style"] for item in results]
    assert len(set(styles)) == 3
    assert styles[0] == "luxury"
    assert {item["status"] for item in results} == {"done"}
    assert all(item["validation"]["passed"] for item in results)
    assert all(item["validation"]["score"] >= 95 for item in results)
    assert all(item["ad_url"] == f"/static/outputs/{job_id}_v{i + 1}_ad.png" for i, item in enumerate(results))
    assert all(item["ad_jpeg_url"] == f"/static/outputs/{job_id}_v{i + 1}_ad.jpg" for i, item in enumerate(results))
    assert all(item["concept"] and item["explanation"] for item in results)
    assert all(item["brief_used"]["variation_index"] == i for i, item in enumerate(results))
    assert all("LIGE" in item["product_preservation"] for item in results)

    headlines = [item["headline"] for item in results]
    assert len(set(headlines)) == 3
    for item in results:
        searchable = " ".join(
            str(item.get(field) or "")
            for field in ("headline", "supporting_text", "cta", "badge", "caption")
        ).lower()
        assert "rolex" not in searchable
        assert "lige" in searchable

    for index in range(3):
        statuses = [status for event_index, status in events if event_index == index]
        assert statuses[0] == "rendering"
        assert statuses[-1] == "done"


def test_render_single_variation_sanitizes_overrides_and_allows_empty_badge():
    identity = _identity()
    director = _director_output("luxury")
    item = render_single_variation(
        variation_id="manual",
        variation_index=0,
        style="luxury",
        total_variations=3,
        cutout_img=_product_cutout(),
        identity=identity,
        director_output=director,
        base_copy=_base_copy(identity),
        width=1080,
        height=1080,
        platform="instagram_square",
        language="en",
        pricing=_pricing(),
        copy_overrides={"headline": "ROLEX WATCH", "badge": "", "cta": "BUY NOW"},
    )

    assert item["status"] == "done"
    assert "rolex" not in (item["headline"] or "").lower()
    assert "lige" in (item["headline"] or "").lower()
    assert item["badge"] == ""
    assert item["cta"] == "BUY NOW"
    assert item["validation"]["passed"] is True


def test_variation_failure_is_isolated_and_does_not_break_other_variations(monkeypatch):
    original_render = multi_variation.render_variation

    def flaky_render(**kwargs):
        if kwargs.get("style") == "minimalist":
            raise RuntimeError("synthetic render failure")
        return original_render(**kwargs)

    monkeypatch.setattr(multi_variation, "render_variation", flaky_render)

    identity = _identity()
    results = generate_multi_variation_advertisements(
        job_id="partial-failure",
        cutout_img=_product_cutout(),
        identity=identity,
        director_output=_director_output("luxury"),
        base_copy=_base_copy(identity),
        width=1080,
        height=1080,
        platform="instagram_square",
        language="en",
        pricing=_pricing(),
        variation_count=3,
        styles=["luxury", "minimalist", "social"],
    )

    assert len(results) == 3
    statuses = [item["status"] for item in results]
    assert statuses == ["done", "error", "done"]
    assert "synthetic render failure" in results[1]["error"]
    assert results[0]["validation"]["passed"] is True
    assert results[2]["validation"]["passed"] is True


def test_variation_selection_and_regenerate_validation_endpoints():
    from app import main

    variation_id = str(uuid.uuid4())
    job = main._base_variation_job(
        variation_id,
        "done",
        "/static/outputs/test_original.png",
        3,
        "instagram_square",
        "en",
        1080,
        1080,
    )
    job["variations"] = [
        {
            "variation_index": index,
            "status": "done",
            "style": style,
            "ad_url": f"/static/outputs/test_v{index + 1}_ad.png",
            "selected": False,
        }
        for index, style in enumerate(["luxury", "minimalist", "social"])
    ]
    main._write_variation_job(variation_id, job)
    path = main._variation_file(variation_id)
    try:
        client = TestClient(main.app)
        select_response = client.post(
            f"/api/variations/{variation_id}/select",
            json={"variation_index": 1},
        )
        assert select_response.status_code == 200
        payload = select_response.json()
        assert payload["selected_variation_index"] == 1
        assert [item["selected"] for item in payload["variations"]] == [False, True, False]

        invalid_select = client.post(
            f"/api/variations/{variation_id}/select",
            json={"variation_index": 9},
        )
        assert invalid_select.status_code == 400

        invalid_style = client.post(
            f"/api/variations/{variation_id}/regenerate",
            json={"variation_index": 0, "style": "not-a-style"},
        )
        assert invalid_style.status_code == 400

        missing_job = client.get(f"/api/variations/{uuid.uuid4()}")
        assert missing_job.status_code == 404
    finally:
        with main.VARIATION_JOBS_LOCK:
            main.VARIATION_JOBS.pop(variation_id, None)
        path.unlink(missing_ok=True)
