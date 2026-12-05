"""Unit tests for orthogonal edge-expansion prompt catalog."""

from collections import Counter

import pytest

from koepick.edge_catalog import (
    FIXED_STYLE_AND_QUALITY_JA,
    FORBIDDEN_CAPTION_TERMS,
    build_edge_catalog,
    compute_atypicality_score,
    validate_edge_caption,
)


def test_edge_catalog_ratio_and_uniqueness() -> None:
    specs = build_edge_catalog(total_count=160)
    assert len(specs) == 160
    assert len({s.anchor_id for s in specs}) == 160

    pool_counts = Counter(s.pool for s in specs)
    assert pool_counts["general"] == 60
    assert pool_counts["female"] == 100  # 3:5 ratio

    # Female pool must only contain young/adult female
    female_specs = [s for s in specs if s.pool == "female"]
    assert all(s.gender == "female" and s.age in ("young", "adult") for s in female_specs)

    # General pool must cover all genders and ages
    general_specs = [s for s in specs if s.pool == "general"]
    assert {s.gender for s in general_specs} == {"female", "male", "neutral"}
    assert {s.age for s in general_specs} == {"young", "adult", "mature"}


def test_edge_catalog_fixed_constraints_and_no_forbidden_terms() -> None:
    specs = build_edge_catalog(total_count=320)
    for spec in specs:
        assert FIXED_STYLE_AND_QUALITY_JA in spec.caption
        variable_part = spec.caption.replace(FIXED_STYLE_AND_QUALITY_JA, "")
        for term in FORBIDDEN_CAPTION_TERMS:
            assert term not in variable_part
        validate_edge_caption(spec.caption)


def test_atypicality_prioritization() -> None:
    # Atypical: high pitch + husky + dark_deep + anime
    atypical = compute_atypicality_score(
        pitch="high",
        glottal="breathy",
        texture="husky",
        resonance="dark_deep",
        domain="anime",
    )
    # Canonical: high pitch + pressed + pure + bright_sharp + anime
    canonical = compute_atypicality_score(
        pitch="high",
        glottal="pressed",
        texture="pure",
        resonance="bright_sharp",
        domain="anime",
    )
    assert atypical > canonical

    specs = build_edge_catalog(total_count=64, prioritize_atypical=True)
    # First few specs should have high atypicality scores
    assert specs[0].atypicality_score >= 6


def test_validate_edge_caption_rejects_violations() -> None:
    with pytest.raises(ValueError, match="missing required"):
        validate_edge_caption("高い女性の声。")

    with pytest.raises(ValueError, match="forbidden term"):
        validate_edge_caption(f"ささやき声。{FIXED_STYLE_AND_QUALITY_JA}")
