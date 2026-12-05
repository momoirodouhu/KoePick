"""Orthogonal acoustic-axis prompt catalog for expanding speaker embedding space edges.

All captions strictly enforce neutral, flat, standard-tempo delivery and clean
studio acoustics while combining extreme, often atypical orthogonal voice-timbre
attributes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from koepick.catalog import AGES, GENDERS

FIXED_STYLE_AND_QUALITY_JA = (
    "落ち着いた標準的なテンポ、感情のないニュートラルで平坦な読み上げ、"
    "反響のないクリアなスタジオ音質。"
)

# Forbidden terms that would entangle emotion, acting, speaking rate, or room/channel FX.
FORBIDDEN_CAPTION_TERMS: tuple[str, ...] = (
    "喜",
    "怒",
    "哀",
    "楽",
    "照れ",
    "威圧",
    "ささやき",
    "囁き",
    "叫び",
    "甘え",
    "早口",
    "ゆっくり",
    "反響",
    "リバーブ",
    "電話越し",
    "ノイズ",
    "エコー",
    "感情的",
    "演技",
)

_GENDER_JA = {
    "female": "女性",
    "male": "男性",
    "neutral": "中性的",
}

_AGE_JA = {
    "young": "10代後半〜20代前半の若い",
    "adult": "20代後半〜30代の大人の",
    "mature": "40代〜50代の年配の",
}

# 5 orthogonal acoustic / vocal axes (extreme poles)
PITCH_AXES: tuple[tuple[str, str], ...] = (
    ("high", "突き抜けるような超高音"),
    ("low", "地に足のついた重低音"),
)

GLOTTAL_AXES: tuple[tuple[str, str], ...] = (
    ("pressed", "芯が強く硬質で輪郭がはっきりした声"),
    ("breathy", "息が多く混ざるエアリーで柔らかい声"),
)

TEXTURE_AXES: tuple[tuple[str, str], ...] = (
    ("pure", "雑味のない純粋で滑らかな声"),
    ("husky", "かすれ・ハスキー・ザラつきのある声"),
)

RESONANCE_AXES: tuple[tuple[str, str], ...] = (
    ("bright_sharp", "明るく前方に抜ける鋭い響き"),
    ("dark_deep", "暗く太く、胸の奥に響く深い声"),
)

DOMAIN_AXES: tuple[tuple[str, str], ...] = (
    ("realistic", "生々しくリアルな実写・報道寄りの発声"),
    ("anime", "デフォルメされたアニメ・キャラクター寄りの発声"),
)


@dataclass(frozen=True)
class EdgeAnchorSpec:
    """Specification for an edge-expansion speaker anchor."""

    anchor_id: str
    pool: str  # "general" or "female"
    gender: str
    age: str
    style: str  # maps to domain ("realistic" / "anime") for VoiceSpace compatibility
    tone: str  # compact summary of pitch+resonance for VoiceSpace compatibility
    pitch: str
    glottal: str
    texture: str
    resonance: str
    domain: str
    atypicality_score: int
    caption: str
    seed_offset: int = 0

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def compute_atypicality_score(
    *,
    pitch: str,
    glottal: str,
    texture: str,
    resonance: str,
    domain: str,
) -> int:
    """Score how non-canonical / orthogonal a 5-axis combination is.

    Higher scores correspond to rare cross-axis combinations such as:
    - high pitch + husky/rough texture
    - low/deep pitch + pure/smooth or breathy/airy voice
    - dark/deep chest resonance + anime/character domain
    - high pitch + dark/deep chest resonance, or low pitch + bright/sharp resonance
    - pressed/hard glottal closure + husky roughness, or high pitch + realistic domain
    """
    score = 0
    if pitch == "high" and texture == "husky":
        score += 3
    if pitch == "low" and texture == "pure":
        score += 2
    if pitch == "low" and glottal == "breathy":
        score += 3
    if resonance == "dark_deep" and domain == "anime":
        score += 3
    if pitch == "high" and resonance == "dark_deep":
        score += 3
    if pitch == "low" and resonance == "bright_sharp":
        score += 3
    if glottal == "pressed" and texture == "husky":
        score += 1
    if glottal == "breathy" and resonance == "bright_sharp":
        score += 1
    if pitch == "high" and domain == "realistic":
        score += 1
    if pitch == "low" and domain == "anime":
        score += 1
    return score


def validate_edge_caption(caption: str) -> None:
    """Validate that `caption` obeys all fixed style/quality rules and has no forbidden terms."""
    if FIXED_STYLE_AND_QUALITY_JA not in caption:
        raise ValueError(
            f"Caption missing required fixed style/quality specification: {caption!r}"
        )
    variable_part = caption.replace(FIXED_STYLE_AND_QUALITY_JA, "")
    for term in FORBIDDEN_CAPTION_TERMS:
        if term in variable_part:
            raise ValueError(f"Caption contains forbidden term {term!r}: {caption!r}")


def _build_axis_combinations() -> list[tuple[int, str, str, str, str, str, str]]:
    """Return all 32 orthogonal axis tuples sorted by descending atypicality_score."""
    combos: list[tuple[int, str, str, str, str, str, str]] = []
    for pitch_key, pitch_ja in PITCH_AXES:
        for glottal_key, glottal_ja in GLOTTAL_AXES:
            for texture_key, texture_ja in TEXTURE_AXES:
                for res_key, res_ja in RESONANCE_AXES:
                    for dom_key, dom_ja in DOMAIN_AXES:
                        score = compute_atypicality_score(
                            pitch=pitch_key,
                            glottal=glottal_key,
                            texture=texture_key,
                            resonance=res_key,
                            domain=dom_key,
                        )
                        desc = (
                            f"{pitch_ja}、{glottal_ja}、{texture_ja}、"
                            f"{res_ja}、{dom_ja}。"
                        )
                        combos.append(
                            (score, pitch_key, glottal_key, texture_key, res_key, dom_key, desc)
                        )
    # Sort descending by atypicality_score, keeping deterministic order on ties
    combos.sort(key=lambda x: -x[0])
    return combos


def _make_spec(
    *,
    pool: str,
    gender: str,
    age: str,
    combo: tuple[int, str, str, str, str, str, str],
    variant_idx: int,
) -> EdgeAnchorSpec:
    score, pitch_key, glottal_key, texture_key, res_key, dom_key, desc = combo
    anchor_id = (
        f"edge_{pool}_{gender}_{age}_{pitch_key}_{glottal_key}_"
        f"{texture_key}_{res_key}_{dom_key}_v{variant_idx + 1}"
    )
    caption = f"{_AGE_JA[age]}{_GENDER_JA[gender]}の声。{desc}{FIXED_STYLE_AND_QUALITY_JA}"
    validate_edge_caption(caption)
    return EdgeAnchorSpec(
        anchor_id=anchor_id,
        pool=pool,
        gender=gender,
        age=age,
        style=dom_key,
        tone=f"{pitch_key}_{res_key}",
        pitch=pitch_key,
        glottal=glottal_key,
        texture=texture_key,
        resonance=res_key,
        domain=dom_key,
        atypicality_score=score,
        caption=caption,
        seed_offset=variant_idx * 1000,
    )


def build_edge_catalog(
    total_count: int = 160,
    *,
    prioritize_atypical: bool = True,
) -> list[EdgeAnchorSpec]:
    """Build an edge-expansion anchor catalog preserving the 3:5 (general:female) ratio.

    Args:
        total_count: Total number of target anchors to generate. Must be >= 8.
            Split into `general_count` (3/8) and `female_count` (5/8).
        prioritize_atypical: If True, atypical orthogonal axis combinations are
            sampled first before typical combinations.
    """
    if total_count < 8:
        raise ValueError("total_count must be >= 8 to maintain the 3:5 ratio.")

    general_count = round(total_count * 3 / 8)
    female_count = total_count - general_count

    combos = _build_axis_combinations()
    if not prioritize_atypical:
        # Interleave or keep original grid order if requested
        combos = sorted(combos, key=lambda x: (x[1], x[2], x[3], x[4], x[5]))

    # General pool (3 parts): cycle evenly through all 3 genders x 3 ages (9 buckets)
    general_buckets = [(g, a) for g in GENDERS for a in AGES]
    general_specs: list[EdgeAnchorSpec] = []
    seen_ids: set[str] = set()
    idx = 0
    while len(general_specs) < general_count:
        gender, age = general_buckets[idx % len(general_buckets)]
        combo_idx = (idx // len(general_buckets)) % len(combos)
        variant_idx = idx // (len(general_buckets) * len(combos))
        spec = _make_spec(
            pool="general",
            gender=gender,
            age=age,
            combo=combos[combo_idx],
            variant_idx=variant_idx,
        )
        if spec.anchor_id not in seen_ids:
            seen_ids.add(spec.anchor_id)
            general_specs.append(spec)
        idx += 1

    # Female pool (5 parts): cycle evenly through young & adult female
    female_buckets = [("female", "young"), ("female", "adult")]
    female_specs: list[EdgeAnchorSpec] = []
    idx = 0
    while len(female_specs) < female_count:
        gender, age = female_buckets[idx % len(female_buckets)]
        combo_idx = (idx // len(female_buckets)) % len(combos)
        variant_idx = idx // (len(female_buckets) * len(combos))
        spec = _make_spec(
            pool="female",
            gender=gender,
            age=age,
            combo=combos[combo_idx],
            variant_idx=variant_idx,
        )
        if spec.anchor_id not in seen_ids:
            seen_ids.add(spec.anchor_id)
            female_specs.append(spec)
        idx += 1

    # Interleave 3 general : 5 female so partial/resumed runs preserve the 3:5 ratio
    interleaved: list[EdgeAnchorSpec] = []
    gi, fi = 0, 0
    while gi < len(general_specs) or fi < len(female_specs):
        for _ in range(3):
            if gi < len(general_specs):
                interleaved.append(general_specs[gi])
                gi += 1
        for _ in range(5):
            if fi < len(female_specs):
                interleaved.append(female_specs[fi])
                fi += 1

    return interleaved
