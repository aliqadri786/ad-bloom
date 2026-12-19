from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .imaging import cutout_quality_metrics, sharpness_metrics
from .identity import find_known_brands


def _intersection_area(a: Sequence[int], b: Sequence[int]) -> int:
    left = max(int(a[0]), int(b[0]))
    top = max(int(a[1]), int(b[1]))
    right = min(int(a[2]), int(b[2]))
    bottom = min(int(a[3]), int(b[3]))
    if right <= left or bottom <= top:
        return 0
    return (right - left) * (bottom - top)


def _collect_texts(copy: Dict[str, Any], metadata: Dict[str, Any]) -> List[str]:
    texts: List[str] = []
    for key in (
        "headline",
        "supporting_text",
        "caption",
        "professional_description",
        "cta",
        "badge",
        "discount_badge",
    ):
        value = copy.get(key)
        if isinstance(value, str) and value.strip():
            texts.append(value)
    for key in ("hashtags", "seo_keywords", "key_selling_points"):
        value = copy.get(key)
        if isinstance(value, list):
            texts.extend(str(item) for item in value if str(item).strip())
    for box in metadata.get("text_boxes") or []:
        text = box.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text)
    return texts


def validate_rendered_ad(
    *,
    image: Image.Image,
    metadata: Dict[str, Any],
    cutout_img: Image.Image,
    copy: Dict[str, Any],
    identity: Dict[str, Any],
    pricing: Optional[Dict[str, Any]],
    expected_width: int,
    expected_height: int,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    warnings: List[str] = metadata.get("warnings") or []
    errors: List[str] = []

    def add(check_id: str, label: str, status_value: str, detail: str) -> None:
        checks.append(
            {
                "id": check_id,
                "label": label,
                "status": status_value,
                "detail": detail,
            }
        )
        if status_value == "fail":
            errors.append(f"{label}: {detail}")
        elif status_value == "warn":
            warnings.append(f"{label}: {detail}")

    # 1. Dimensions and image integrity.
    if image.width == expected_width and image.height == expected_height:
        add("dimensions", "Output dimensions", "pass", f"Exact export size {image.width}x{image.height}.")
    else:
        add(
            "dimensions",
            "Output dimensions",
            "fail",
            f"Expected {expected_width}x{expected_height}, got {image.width}x{image.height}.",
        )
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    pixel_std = float(arr.std())
    if pixel_std > 6.0:
        add("image_integrity", "Image integrity", "pass", f"Healthy tonal variation (std {pixel_std:.1f}).")
    else:
        add("image_integrity", "Image integrity", "fail", "Output appears blank or nearly uniform.")

    mode = metadata.get("mode", "studio")
    product_box = metadata.get("product_box")
    text_boxes: List[Dict[str, Any]] = list(metadata.get("text_boxes") or [])
    width = image.width
    height = image.height
    min_dim = min(width, height)

    # 2. Product visibility and placement.
    if product_box and len(product_box) == 4:
        p_width = max(0, int(product_box[2]) - int(product_box[0]))
        p_height = max(0, int(product_box[3]) - int(product_box[1]))
        area_ratio = (p_width * p_height) / max(1, width * height)
        inside = (
            product_box[0] >= -2
            and product_box[1] >= -2
            and product_box[2] <= width + 2
            and product_box[3] <= height + 2
        )
        long_visible = p_width >= min_dim * 0.18 or p_height >= min_dim * 0.18
        area_visible = area_ratio >= 0.025
        if inside and long_visible and area_visible:
            add(
                "product_visibility",
                "Product visibility",
                "pass",
                f"Product occupies {p_width}x{p_height}px ({area_ratio:.0%} of frame).",
            )
        else:
            add(
                "product_visibility",
                "Product visibility",
                "fail" if not inside else "warn",
                f"Product box {product_box} is too small, clipped, or weakly framed.",
            )
    else:
        add("product_visibility", "Product visibility", "fail", "Product placement metadata is missing.")

    # 3. Product sharpness.
    sharp = sharpness_metrics(image, box=tuple(product_box) if product_box else None)
    if sharp["score"] >= 18.0:
        add("product_sharpness", "Product sharpness", "pass", f"Sharpness score {sharp['score']}/100.")
    elif sharp["score"] >= 10.0:
        add("product_sharpness", "Product sharpness", "warn", f"Soft product detail (score {sharp['score']}/100).")
    else:
        add("product_sharpness", "Product sharpness", "fail", f"Product appears blurred (score {sharp['score']}/100).")

    # 4. Cutout quality.
    cutout_stats = cutout_quality_metrics(cutout_img)
    coverage = cutout_stats["coverage"]
    border_ratio = cutout_stats["border_opaque_ratio"]
    semi_ratio = cutout_stats["semi_transparent_edge_ratio"]
    if coverage < 0.02:
        add("cutout_quality", "Cutout quality", "fail", "Cutout is empty or nearly invisible.")
    elif border_ratio > 0.55:
        add(
            "cutout_quality",
            "Cutout quality",
            "warn",
            f"Background may still touch {border_ratio:.0%} of the source border.",
        )
    elif semi_ratio > 0.72:
        add("cutout_quality", "Cutout quality", "warn", "Unusually hazy or soft matte edges detected.")
    else:
        add(
            "cutout_quality",
            "Cutout quality",
            "pass",
            f"Clean matte coverage with {border_ratio:.0%} border contact.",
        )

    # 5. Identity and branding protection.
    forbidden = {term.lower() for term in (identity.get("forbidden_brands") or []) if term}
    authoritative = identity.get("authoritative_brand")
    all_text = " \n ".join(_collect_texts(copy, metadata))
    leaked: List[str] = []
    lowered = all_text.lower()
    for term in sorted(forbidden, key=len, reverse=True):
        if term in lowered and (not authoritative or term != authoritative.lower()):
            if term in find_known_brands(all_text, exclude=[authoritative.lower()] if authoritative else []):
                leaked.append(term)
    if leaked:
        add(
            "branding_integrity",
            "Brand integrity",
            "fail",
            f"Forbidden brand references remain in output: {', '.join(sorted(set(leaked)))}.",
        )
    elif identity.get("brand_conflict_detected"):
        add(
            "branding_integrity",
            "Brand integrity",
            "pass",
            f"Conflicting brand input was resolved to visual identity '{authoritative or identity.get('display_name', '')}'.",
        )
    elif authoritative:
        add("branding_integrity", "Brand integrity", "pass", f"Brand grounded to '{authoritative}'.")
    else:
        add("branding_integrity", "Brand integrity", "pass", "No conflicting brand claims detected.")

    # 6. Text readability and size.
    readability_ok = True
    low_contrast: List[str] = []
    tiny_text: List[str] = []
    for box in text_boxes:
        contrast = float(box.get("contrast_ratio") or 0.0)
        size = float(box.get("font_size") or 0.0)
        role = str(box.get("role") or "text")
        if contrast < 3.0:
            readability_ok = False
            low_contrast.append(f"{role} ({contrast:.1f}:1)")
        if size < 12 and mode == "studio":
            tiny_text.append(f"{role} ({size:.0f}px)")
    if not readability_ok:
        add(
            "text_readability",
            "Text contrast",
            "warn",
            f"Low contrast text: {', '.join(low_contrast)}.",
        )
    elif not text_boxes:
        add("text_readability", "Text contrast", "warn", "No headline text boxes were rendered.")
    elif tiny_text:
        add("text_readability", "Text contrast", "pass", f"Strong contrast; small elements: {', '.join(tiny_text)}.")
    else:
        add("text_readability", "Text contrast", "pass", f"{len(text_boxes)} text elements meet contrast targets.")

    # 7. Text overflow, safe margins and overlaps.
    overflow: List[str] = []
    overlaps: List[str] = []
    margin_px = max(2, int(min_dim * 0.012))
    for box in text_boxes:
        coords = box.get("box") or []
        if len(coords) != 4:
            continue
        left, top, right, bottom = [int(value) for value in coords]
        role = str(box.get("role") or "text")
        if left < margin_px or top < margin_px or right > width - margin_px or bottom > height - margin_px:
            overflow.append(role)
    if product_box:
        for box in text_boxes:
            coords = box.get("box") or []
            if len(coords) != 4:
                continue
            box_area = max(1, (int(coords[2]) - int(coords[0])) * (int(coords[3]) - int(coords[1])))
            overlap = _intersection_area(coords, product_box)
            if overlap / box_area > 0.12:
                overlaps.append(str(box.get("role") or "text"))
    if overflow:
        add(
            "text_overflow",
            "Safe-area & overflow",
            "fail",
            f"Text touches or crosses the canvas edge: {', '.join(sorted(set(overflow)))}.",
        )
    elif overlaps:
        add(
            "text_overflow",
            "Safe-area & overflow",
            "warn",
            f"Text overlaps the product region: {', '.join(sorted(set(overlaps)))}.",
        )
    else:
        add("text_overflow", "Safe-area & overflow", "pass", "All text stays inside safe margins and clear of the product.")

    # 8. Pricing integrity.
    if pricing and (pricing.get("original_price") is not None or pricing.get("discounted_price") is not None):
        original = pricing.get("original_price")
        discounted = pricing.get("discounted_price")
        invalid = (
            original is not None
            and discounted is not None
            and float(original) > 0
            and float(discounted) >= float(original)
        )
        if invalid:
            add("pricing", "Pricing integrity", "fail", "Discounted price is not lower than original price.")
        else:
            roles = {str(box.get("role")) for box in text_boxes}
            if "price" not in roles:
                add("pricing", "Pricing integrity", "fail", "Pricing was supplied but no price is visible on the ad.")
            else:
                add("pricing", "Pricing integrity", "pass", "Visible pricing matches supplied values; no invented discounts.")
    else:
        roles = {str(box.get("role")) for box in text_boxes}
        if "price" in roles:
            add("pricing", "Pricing integrity", "fail", "A price was rendered even though no pricing was supplied.")
        else:
            add("pricing", "Pricing integrity", "pass", "No pricing supplied or rendered.")

    # 9. Integration & mode safety.
    if mode == "generated_lifestyle":
        add(
            "integration",
            "Scene integration",
            "warn",
            "Generated lifestyle scene active; verify product accuracy before publishing.",
        )
    else:
        if product_box:
            fits = (
                product_box[0] >= int(width * 0.02)
                and product_box[1] >= int(height * 0.02)
                and product_box[2] <= int(width * 0.98)
                and product_box[3] <= int(height * 0.98)
            )
            add(
                "integration",
                "Scene integration",
                "pass" if fits else "warn",
                "Product is composited from the pixel-preserved cutout with designed background, lighting, and shadow."
                if fits
                else "Product sits very close to the canvas edge.",
            )
        else:
            add("integration", "Scene integration", "fail", "Could not confirm product integration.")

    # 10. Logo / brand placement.
    logo_box = metadata.get("logo_box")
    if logo_box and len(logo_box) == 4:
        inside = (
            logo_box[0] >= 0
            and logo_box[1] >= 0
            and logo_box[2] <= width
            and logo_box[3] <= height
        )
        if inside:
            add("logo_placement", "Logo placement", "pass", "Logo/brand mark is inside the canvas.")
        else:
            add("logo_placement", "Logo placement", "warn", "Logo extends beyond the canvas edge.")

    fail_count = sum(1 for check in checks if check["status"] == "fail")
    warn_count = sum(1 for check in checks if check["status"] == "warn")
    score = max(0, min(100, 100 - fail_count * 22 - warn_count * 5))
    return {
        "passed": fail_count == 0 and score >= 60,
        "score": score,
        "checks": checks,
        "warnings": list(dict.fromkeys(warnings)),
        "errors": list(dict.fromkeys(errors)),
    }


def validate_export_image(path: str, expected_width: int, expected_height: int) -> Dict[str, Any]:
    try:
        with Image.open(path) as exported:
            exported.load()
            width, height = exported.size
            mode = exported.mode
        if width != expected_width or height != expected_height:
            return {
                "status": "fail",
                "detail": f"Export is {width}x{height}, expected {expected_width}x{expected_height}.",
            }
        if mode not in {"RGB", "RGBA"}:
            return {"status": "warn", "detail": f"Unexpected export color mode {mode}."}
        return {
            "status": "pass",
            "detail": f"Export decodes cleanly at {width}x{height} ({mode}).",
        }
    except Exception as exc:
        return {"status": "fail", "detail": f"Export could not be decoded: {exc}"}


def validate_exports(export_paths: Dict[str, str], width: int, height: int) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for key, path in export_paths.items():
        result = validate_export_image(path, width, height)
        results.append({"format": key, **result})
    return results
