from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy import ndimage as ndi


def refine_cutout(
    cutout_img: Image.Image,
    original_img: Optional[Image.Image] = None,
) -> Image.Image:
    """Refine a rembg matte: remove haze/islands, decontaminate edges, and trim."""
    rgba = cutout_img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32).copy()
    rgb = arr[:, :, :3].copy()
    alpha = arr[:, :, 3].copy()
    if float(alpha.max()) <= 0:
        return rgba

    alpha = np.clip((alpha - 8.0) * (255.0 / 235.0), 0.0, 255.0)

    mask = alpha > 16.0
    labeled, num = ndi.label(mask)
    if num > 1:
        sizes = ndi.sum(mask, labeled, range(1, num + 1))
        max_size = float(sizes.max())
        # Retain the full product set, but remove small disconnected objects
        # such as USB devices, tabletop debris and loose background fragments.
        keep_threshold = max(48.0, max_size * 0.025)
        keep_ids = np.where(sizes >= keep_threshold)[0] + 1
        keep = np.isin(labeled, keep_ids)
        keep = ndi.binary_dilation(keep, iterations=2)
        alpha[~keep] = 0.0

    solid = alpha >= 235.0
    if solid.any():
        distances, indices = ndi.distance_transform_edt(~solid, return_indices=True)
        nearest_rgb = rgb[indices[0], indices[1]]
        semi = (alpha > 0.0) & (alpha < 235.0) & (distances <= 14.0)
        if semi.any():
            blend = np.clip((235.0 - alpha) / 235.0, 0.0, 1.0)
            weight = blend[semi][:, None]
            rgb[semi] = rgb[semi] * (1.0 - weight) + nearest_rgb[semi] * weight

        edge = solid & (ndi.binary_dilation(~solid, iterations=2)) & (~ndi.binary_erosion(solid, iterations=2))
        if edge.any():
            interior = ndi.binary_erosion(solid, iterations=3)
            if interior.any():
                _, inner_indices = ndi.distance_transform_edt(~interior, return_indices=True)
                inner_rgb = rgb[inner_indices[0], inner_indices[1]]
                rgb[edge] = rgb[edge] * 0.72 + inner_rgb[edge] * 0.28

    alpha_smooth = ndi.gaussian_filter(alpha, sigma=0.55)
    alpha = np.where(alpha > 0.0, np.clip(alpha_smooth * 1.03, 0.0, 255.0), 0.0)
    alpha[alpha < 4.0] = 0.0

    arr[:, :, :3] = np.clip(rgb, 0.0, 255.0)
    arr[:, :, 3] = alpha
    cleaned = Image.fromarray(arr.astype(np.uint8), "RGBA")

    bbox = cleaned.getchannel("A").getbbox()
    if bbox:
        pad = 4
        cleaned = cleaned.crop(
            (
                max(0, bbox[0] - pad),
                max(0, bbox[1] - pad),
                min(cleaned.width, bbox[2] + pad),
                min(cleaned.height, bbox[3] + pad),
            )
        )
    return cleaned


def enhance_product_cutout(cutout_img: Image.Image) -> Image.Image:
    """Apply restrained tonal/sharpness enhancement without touching the alpha matte."""
    rgba = cutout_img.convert("RGBA")
    red, green, blue, alpha = rgba.split()
    rgb = Image.merge("RGB", (red, green, blue))
    rgb = ImageEnhance.Contrast(rgb).enhance(1.035)
    rgb = ImageEnhance.Brightness(rgb).enhance(1.012)
    longest = max(rgb.size)
    radius = 1.1 if longest >= 900 else 0.8
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=radius, percent=52, threshold=3))
    r, g, b = rgb.split()
    return Image.merge("RGBA", (r, g, b, alpha))


def sharpen_final_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB").filter(
        ImageFilter.UnsharpMask(radius=1.2, percent=38, threshold=3)
    )


def grayscale_luminance(color: Tuple[int, int, int]) -> float:
    r, g, b = color[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(color_a: Tuple[int, int, int], color_b: Tuple[int, int, int]) -> float:
    def channel(value: float) -> float:
        normalized = max(0.0, min(1.0, value / 255.0))
        return normalized / 12.92 if normalized <= 0.03928 else ((normalized + 0.055) / 1.055) ** 2.4

    lum_a = 0.2126 * channel(color_a[0]) + 0.7152 * channel(color_a[1]) + 0.0722 * channel(color_a[2])
    lum_b = 0.2126 * channel(color_b[0]) + 0.7152 * channel(color_b[1]) + 0.0722 * channel(color_b[2])
    lighter, darker = max(lum_a, lum_b), min(lum_a, lum_b)
    return (lighter + 0.05) / (darker + 0.05)


def sharpness_metrics(image: Image.Image, box: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
    rgb = image.convert("RGB")
    if box is not None:
        left, top, right, bottom = box
        left = max(0, int(left))
        top = max(0, int(top))
        right = min(rgb.width, int(right))
        bottom = min(rgb.height, int(bottom))
        if right - left > 8 and bottom - top > 8:
            rgb = rgb.crop((left, top, right, bottom))
    gray = ImageOps.grayscale(rgb)
    max_dim = max(gray.size)
    if max_dim > 512:
        scale = 512.0 / max_dim
        gray = gray.resize(
            (max(1, int(gray.width * scale)), max(1, int(gray.height * scale))),
            Image.Resampling.LANCZOS,
        )
    arr = np.asarray(gray, dtype=np.float32)
    if arr.size < 16:
        return {"laplacian_variance": 0.0, "score": 0.0}
    variance = float(ndi.laplace(arr).var())
    return {
        "laplacian_variance": round(variance, 2),
        "score": round(min(100.0, variance / 2.2), 1),
    }


def dominant_colors(cutout_img: Image.Image, max_colors: int = 4) -> List[str]:
    rgba = cutout_img.convert("RGBA")
    arr = np.asarray(rgba)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return []
    alpha_mask = arr[:, :, 3] > 140
    if not alpha_mask.any():
        return []
    ys, xs = np.where(alpha_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = rgba.crop((x0, y0, x1, y1)).convert("RGB").resize((96, 96), Image.Resampling.LANCZOS)
    quantized = crop.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette() or []
    colors = quantized.getcolors() or []
    result: List[str] = []
    for _, index in sorted(colors, reverse=True):
        base = index * 3
        if base + 2 >= len(palette):
            continue
        r, g, b = palette[base], palette[base + 1], palette[base + 2]
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        if hex_color not in result:
            result.append(hex_color)
        if len(result) >= max_colors:
            break
    return result


def cutout_quality_metrics(cutout_img: Image.Image) -> Dict[str, Any]:
    rgba = cutout_img.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]
    total = max(1, alpha.size)
    coverage = float((alpha > 16).sum()) / total
    semi_transparent_ratio = float(((alpha > 8) & (alpha < 245)).sum()) / max(1, int((alpha > 8).sum()))
    bbox = rgba.getchannel("A").getbbox()
    border = np.concatenate(
        [alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]]
    )
    border_opaque_ratio = float((border > 16).mean()) if border.size else 0.0
    return {
        "coverage": round(coverage, 4),
        "semi_transparent_edge_ratio": round(semi_transparent_ratio, 4),
        "border_opaque_ratio": round(border_opaque_ratio, 4),
        "bbox": list(bbox) if bbox else None,
        "size": [rgba.width, rgba.height],
    }
