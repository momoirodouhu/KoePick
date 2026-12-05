"""Neutral anchor voice prompt catalog for Phase A reference generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

DEFAULT_ANCHOR_TEXT = "こんにちは、これは基準音声のサンプルです。落ち着いたテンポで話しています。"
DEFAULT_TEST_TEXT = "こんにちは、これは生成音声のサンプルです。何かお手伝いしましょうか"

GENDERS = ("female", "male", "neutral")
AGES = ("young", "adult", "mature")
STYLES = ("realistic", "balanced", "anime")

_GENDER_JA = {
    "female": "女性",
    "male": "男性",
    "neutral": "中性的",
}

_AGE_JA = {
    "young": "10代後半〜20代前半の若い",
    "adult": "20代後半〜30代の落ち着いた大人の",
    "mature": "40代〜50代の深みのある年配の",
}

_STYLE_JA = {
    "realistic": "自然でリアルな声質、生っぽい質感",
    "balanced": "自然さと聴きやすさのバランスが良い声質",
    "anime": "アニメ・キャラクターらしい透明感のある声質",
}

_TONE_VARIANTS = (
    ("bright", "やや明るめでハリのある声"),
    ("calm", "落ち着いて穏やかな声"),
    ("warm", "温かみがあり柔らかな声"),
    ("cool", "クールで芯のある引き締まった声"),
)

_TIMBRE_VARIANTS = (
    ("standard", "バランスの取れた標準的な声の太さと響き"),
    ("airy", "息成分を少し含んだ優しく繊細な質感"),
    ("deep", "少し太めで深みのある落ち着いた響き"),
)

CATALOG_PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "compact": (("bright", "calm"), ("standard",)),
    "standard": (("bright", "calm", "warm"), ("standard", "airy", "deep")),
    "wide": (("bright", "calm", "warm", "cool"), ("standard", "airy", "deep")),
}


@dataclass(frozen=True)
class AnchorSpec:
    """Specification for a single neutral anchor voice."""

    anchor_id: str
    gender: str
    age: str
    style: str
    tone: str
    caption: str
    timbre: str = "standard"
    seed_offset: int = 0

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def build_anchor_catalog(
    limit: int | None = None,
    *,
    preset: str = "standard",
    seed_variants: int = 1,
) -> list[AnchorSpec]:
    """Build a deterministic grid of neutral anchor voice specifications.

    All captions intentionally specify neutral, standard-paced delivery to
    avoid entangling speaking style with voice timbre.

    Args:
        limit: Optional maximum number of specs to return.
        preset: Catalog size preset: ``"compact"`` (54), ``"standard"`` (243),
            or ``"wide"`` (324) before ``seed_variants`` multiplication.
        seed_variants: Number of distinct seed variants per caption (>= 1).
    """
    if preset not in CATALOG_PRESETS:
        valid = ", ".join(sorted(CATALOG_PRESETS))
        raise ValueError(f"Unknown catalog preset {preset!r}. Expected one of: {valid}")
    if seed_variants < 1:
        raise ValueError("seed_variants must be >= 1.")

    allowed_tones, allowed_timbres = CATALOG_PRESETS[preset]
    tone_map = dict(_TONE_VARIANTS)
    timbre_map = dict(_TIMBRE_VARIANTS)
    is_legacy_compact = preset == "compact" and seed_variants == 1

    specs: list[AnchorSpec] = []
    for gender in GENDERS:
        for age in AGES:
            for style in STYLES:
                for tone_key in allowed_tones:
                    tone_ja = tone_map[tone_key]
                    for timbre_key in allowed_timbres:
                        timbre_ja = timbre_map[timbre_key]
                        for variant_idx in range(seed_variants):
                            if is_legacy_compact:
                                anchor_id = f"{gender}_{age}_{style}_{tone_key}"
                                caption = (
                                    f"{_AGE_JA[age]}{_GENDER_JA[gender]}の声。"
                                    f"{_STYLE_JA[style]}。{tone_ja}。"
                                    "ニュートラルで標準的な話し方、一定のテンポ。"
                                )
                            else:
                                suffix = f"_v{variant_idx + 1}" if seed_variants > 1 else ""
                                anchor_id = f"{gender}_{age}_{style}_{tone_key}_{timbre_key}{suffix}"
                                caption = (
                                    f"{_AGE_JA[age]}{_GENDER_JA[gender]}の声。"
                                    f"{_STYLE_JA[style]}。{tone_ja}、{timbre_ja}。"
                                    "ニュートラルで標準的な話し方、一定のテンポ。"
                                )
                            specs.append(
                                AnchorSpec(
                                    anchor_id=anchor_id,
                                    gender=gender,
                                    age=age,
                                    style=style,
                                    tone=tone_key,
                                    timbre=timbre_key,
                                    seed_offset=variant_idx * 1000,
                                    caption=caption,
                                )
                            )
    if limit is not None:
        return specs[:limit]
    return specs
