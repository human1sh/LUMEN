from __future__ import annotations

import pytest

from src.city_pipeline import resolve_aoi_bbox, slugify_name, validate_india_bbox


def test_slugify_name() -> None:
    assert slugify_name("Bengaluru, Karnataka") == "bengaluru_karnataka"
    assert slugify_name("  New Delhi ") == "new_delhi"


def test_validate_india_bbox() -> None:
    assert validate_india_bbox((77.4, 12.8, 77.8, 13.1)) == (77.4, 12.8, 77.8, 13.1)
    with pytest.raises(ValueError):
        validate_india_bbox((10.0, 45.0, 12.0, 47.0))  # outside India VIIRS mosaic
    with pytest.raises(ValueError):
        validate_india_bbox((78.0, 13.0, 77.0, 12.0))  # inverted bounds


def test_resolve_aoi_bbox_from_string() -> None:
    bbox, label = resolve_aoi_bbox(bbox_str="75.70,26.80,75.95,27.00", pad_deg=0.0)
    assert bbox == (75.70, 26.80, 75.95, 27.00)
    assert "bbox_" in label
