import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.imaging import (
    contrast_ratio,
    cutout_quality_metrics,
    enhance_product_cutout,
    grayscale_luminance,
    refine_cutout,
    sharpness_metrics,
    upscale_small_cutout,
)


def _cutout_with_island():
    image = Image.new("RGBA", (320, 260), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([70, 40, 250, 220], radius=30, fill=(200, 45, 65, 255))
    draw.ellipse([130, 90, 190, 150], fill=(24, 24, 32, 255))
    draw.rectangle([4, 4, 10, 10], fill=(20, 200, 120, 255))
    for x in range(90, 240, 12):
        draw.line([(x, 60), (x, 200)], fill=(230, 230, 220, 255), width=2)
    return image


def test_refine_cutout_removes_isolated_island_and_keeps_rgb():
    refined = refine_cutout(_cutout_with_island())
    assert refined.mode == "RGBA"
    alpha = np.asarray(refined.getchannel("A"))
    assert alpha.max() > 200
    assert alpha.shape[0] <= 260 and alpha.shape[1] <= 320
    corner_alpha = alpha[0, 0]
    assert corner_alpha < 20


def test_refine_cutout_rescues_weak_transparent_product_matte():
    image = Image.new("RGBA", (300, 340), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    # Simulates a transparent glass/perfume cutout whose rembg matte peaks near 10.
    draw.rounded_rectangle([80, 60, 220, 270], radius=28, fill=(210, 225, 235, 10))
    draw.rectangle([138, 30, 162, 70], fill=(230, 240, 245, 8))
    draw.rectangle([4, 4, 9, 9], fill=(180, 200, 210, 6))

    refined = refine_cutout(image)
    alpha = np.asarray(refined.getchannel("A"))
    assert alpha.max() > 200
    assert (alpha > 16).sum() > 4000
    assert alpha[0, 0] < 20


def test_refine_cutout_feathers_hard_edges_without_ghosting_interior():
    image = Image.new("RGBA", (320, 260), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle([80, 50, 240, 210], fill=(40, 120, 210, 255))

    refined = refine_cutout(image)
    alpha = np.asarray(refined.getchannel("A"))
    semi = ((alpha > 8) & (alpha < 247)).sum()
    assert semi > 40
    assert (alpha > 245).mean() > 0.35
    # Product color stays intact while edges are decontaminated.
    rgb = np.asarray(refined.convert("RGB"))
    assert np.abs(rgb.astype(np.int16) - np.array([40, 120, 210])).mean() < 35


def test_upscale_small_cutout_enlarges_clarity_and_keeps_clean_alpha():
    source = _cutout_with_island()
    refine_source = refine_cutout(source)
    upscaled = upscale_small_cutout(refine_source, min_long_edge=700)
    assert max(upscaled.size) >= 700
    assert upscaled.mode == "RGBA"
    alpha = np.asarray(upscaled.getchannel("A"))
    assert alpha.max() > 200
    assert alpha[0, 0] < 20

    already_large = Image.new("RGBA", (1200, 900), (0, 0, 0, 0))
    assert upscale_small_cutout(already_large, min_long_edge=800).size == (1200, 900)


def test_enhance_preserves_alpha_channel():
    source = _cutout_with_island()
    enhanced = enhance_product_cutout(source)
    assert enhanced.size == source.size
    assert np.array_equal(np.asarray(source.getchannel("A")), np.asarray(enhanced.getchannel("A")))


def test_cutout_quality_and_sharpness_metrics_are_meaningful():
    source = _cutout_with_island()
    stats = cutout_quality_metrics(source)
    assert stats["coverage"] > 0.3
    assert 0.0 <= stats["border_opaque_ratio"] <= 1.0
    assert 0.0 <= stats["semi_transparent_edge_ratio"] <= 1.0

    rendered = Image.new("RGB", (400, 400), (20, 20, 20))
    rendered.paste(source.resize((300, 244)), (50, 80), source.resize((300, 244)))
    sharp = sharpness_metrics(rendered, box=(50, 80, 350, 324))
    assert sharp["score"] > 15


def test_contrast_and_luminance_helpers():
    assert contrast_ratio((0, 0, 0), (255, 255, 255)) > 20
    assert abs(contrast_ratio((255, 255, 255), (255, 255, 255)) - 1.0) < 0.01
    assert abs(grayscale_luminance((255, 255, 255)) - 255.0) < 0.01
    assert grayscale_luminance((0, 0, 0)) == 0.0
