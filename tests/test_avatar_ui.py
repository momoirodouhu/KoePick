"""Tests for Discord-style voice-reactive avatar UI helpers."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from koepick.avatar_ui import (
    DEFAULT_AVATAR_DATA_URI,
    encode_audio_data_uri,
    encode_avatar_data_uri,
    render_discord_voice_card,
)


def test_encode_avatar_data_uri_defaults_and_resizes(tmp_path: Path) -> None:
    assert encode_avatar_data_uri(None) == DEFAULT_AVATAR_DATA_URI
    assert encode_avatar_data_uri(tmp_path / "missing.png") == DEFAULT_AVATAR_DATA_URI

    img_path = tmp_path / "large.png"
    Image.new("RGBA", (1024, 512), (100, 150, 200, 255)).save(img_path)
    uri = encode_avatar_data_uri(img_path, max_size=256)
    assert uri.startswith("data:image/png;base64,")


def test_encode_audio_data_uri(tmp_path: Path) -> None:
    assert encode_audio_data_uri(None) == ""
    assert encode_audio_data_uri(tmp_path / "missing.wav") == ""

    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    uri = encode_audio_data_uri(wav_path)
    assert uri.startswith("data:audio/wav;base64,")


def test_render_discord_voice_card_escapes_and_embeds_audio(tmp_path: Path) -> None:
    empty_html = render_discord_voice_card("ab_a", "音声 A", character_name='<script>alert(1)</script>')
    assert 'data-slot="ab_a"' in empty_html
    assert 'data-has-audio="0"' in empty_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in empty_html
    assert "disabled" in empty_html

    wav_path = tmp_path / "voice.wav"
    wav_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    active_html = render_discord_voice_card("ab_b", "音声 B", wav_path=wav_path, character_name="アイリス")
    assert 'data-has-audio="1"' in active_html
    assert "data:audio/wav;base64," in active_html
    assert "アイリス" in active_html
    assert "disabled" not in active_html
