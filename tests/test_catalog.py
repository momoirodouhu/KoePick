"""Unit tests for neutral anchor voice catalog."""

import pytest

from koepick.catalog import build_anchor_catalog


def test_build_anchor_catalog_presets() -> None:
    compact = build_anchor_catalog(preset="compact")
    standard = build_anchor_catalog(preset="standard")
    wide = build_anchor_catalog(preset="wide")

    assert len(compact) == 54
    assert len(standard) == 243
    assert len(wide) == 324

    for specs in (compact, standard, wide):
        ids = [s.anchor_id for s in specs]
        assert len(ids) == len(set(ids))
        assert all("ニュートラル" in s.caption for s in specs)
        assert all("一定のテンポ" in s.caption for s in specs)


def test_build_anchor_catalog_default_and_variants() -> None:
    default_specs = build_anchor_catalog()
    assert len(default_specs) == 243

    varied = build_anchor_catalog(preset="compact", seed_variants=2)
    assert len(varied) == 108
    assert len({s.anchor_id for s in varied}) == 108
    assert {s.seed_offset for s in varied} == {0, 1000}


def test_build_anchor_catalog_limit_and_invalid() -> None:
    specs = build_anchor_catalog(limit=5)
    assert len(specs) == 5

    with pytest.raises(ValueError):
        build_anchor_catalog(preset="unknown")
    with pytest.raises(ValueError):
        build_anchor_catalog(seed_variants=0)
