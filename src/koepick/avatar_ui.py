"""Discord-style voice-reactive character avatar UI components for KoePick."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

from PIL import Image, ImageOps

_DEFAULT_AVATAR_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#313338"/>
      <stop offset="100%" stop-color="#1e1f22"/>
    </linearGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#5865f2"/>
      <stop offset="100%" stop-color="#8ea1e1"/>
    </linearGradient>
  </defs>
  <rect width="256" height="256" fill="url(#bg)"/>
  <circle cx="128" cy="102" r="46" fill="url(#accent)"/>
  <path d="M52 224c0-42 34-70 76-70s76 28 76 70" fill="url(#accent)"/>
  <path d="M70 104c0-34 26-60 58-60s58 26 58 60" fill="none" stroke="#dbdee1" stroke-width="10" stroke-linecap="round"/>
  <rect x="58" y="92" width="18" height="36" rx="9" fill="#dbdee1"/>
  <rect x="180" y="92" width="18" height="36" rx="9" fill="#dbdee1"/>
</svg>"""

DEFAULT_AVATAR_DATA_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(_DEFAULT_AVATAR_SVG.encode("utf-8")).decode("ascii")
)

DISCORD_CARD_CSS = """
.kp-discord-card {
    background: #2b2d31;
    border: 1px solid #3f4147;
    border-radius: 14px;
    padding: 16px 14px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    color: #f2f3f5;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    transition: border-color 0.15s ease, background-color 0.15s ease;
    user-select: none;
}
.kp-discord-card.kp-speaking {
    border-color: rgba(35, 165, 90, 0.75);
    background: #2d3230;
}
.kp-avatar-stage {
    position: relative;
    width: 124px;
    height: 124px;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
}
.kp-avatar-ring {
    width: 112px;
    height: 112px;
    border-radius: 50%;
    padding: 4px;
    background: #1e1f22;
    box-shadow: 0 0 0 3px #4e5058;
    transition: box-shadow 0.1s ease, transform 0.06s ease-out;
    will-change: transform, box-shadow;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
}
.kp-discord-card.kp-speaking .kp-avatar-ring {
    box-shadow: 0 0 0 4px #23a55a, 0 0 20px rgba(35, 165, 90, 0.75);
}
.kp-avatar-img {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    object-fit: cover;
    object-position: center 20%;
    display: block;
    pointer-events: none;
}
.kp-card-header {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    flex-wrap: wrap;
}
.kp-slot-badge {
    font-size: 13px;
    font-weight: 700;
    color: #ffffff;
    background: #5865f2;
    padding: 2px 10px;
    border-radius: 999px;
}
.kp-char-name {
    font-size: 13px;
    font-weight: 600;
    color: #dbdee1;
}
.kp-status-row {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    width: 100%;
    justify-content: center;
}
.kp-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: #b5bac1;
    background: #1e1f22;
    padding: 3px 10px;
    border-radius: 999px;
}
.kp-status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #80848e;
    transition: background-color 0.1s ease, box-shadow 0.1s ease;
}
.kp-discord-card.kp-speaking .kp-status-dot {
    background: #23a55a;
    box-shadow: 0 0 8px #23a55a;
}
.kp-discord-card.kp-speaking .kp-status-text {
    color: #4ade80;
    font-weight: 600;
}
.kp-play-btn {
    border: none;
    border-radius: 8px;
    padding: 7px 18px;
    min-width: 112px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    background: #4e5058;
    color: #ffffff;
    transition: background-color 0.15s ease;
}
.kp-play-btn:hover:not(:disabled) {
    background: #6d6f78;
}
.kp-discord-card.kp-playing .kp-play-btn {
    background: #23a55a;
}
.kp-play-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
}
.kp-vu-track {
    width: 85%;
    height: 4px;
    background: #1e1f22;
    border-radius: 999px;
    overflow: hidden;
}
.kp-vu-fill {
    width: 0%;
    height: 100%;
    background: linear-gradient(90deg, #23a55a, #4ade80);
    border-radius: 999px;
    transition: width 0.05s linear;
}
.kp-audio-el {
    display: none;
}
"""

DISCORD_CARD_JS = """
(() => {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!window.__koepickAudioState) {
        let savedRate = 1.0;
        try {
            const raw = window.localStorage.getItem("koepick_playback_rate");
            const parsed = raw ? parseFloat(raw) : 1.0;
            if (Number.isFinite(parsed) && parsed >= 0.5 && parsed <= 3.0) {
                savedRate = parsed;
            }
        } catch (_) {}
        window.__koepickAudioState = {
            ctx: null,
            activeAudio: null,
            nodes: new WeakMap(),
            playbackRate: savedRate,
        };
    }
    const state = window.__koepickAudioState;

    window.__koepickSetPlaybackRate = (rate) => {
        const parsed = parseFloat(rate);
        if (!Number.isFinite(parsed) || parsed < 0.5 || parsed > 3.0) return;
        state.playbackRate = parsed;
        try {
            window.localStorage.setItem("koepick_playback_rate", String(parsed));
        } catch (_) {}
        if (state.activeAudio) {
            state.activeAudio.playbackRate = parsed;
        }
    };

    function ensureContext() {
        if (!state.ctx && AudioCtx) {
            state.ctx = new AudioCtx();
        }
        if (state.ctx && state.ctx.state === "suspended") {
            state.ctx.resume().catch(() => {});
        }
        return state.ctx;
    }

    function ensureAnalyser(audioEl) {
        const ctx = ensureContext();
        if (!ctx) return null;
        let entry = state.nodes.get(audioEl);
        if (!entry) {
            const source = ctx.createMediaElementSource(audioEl);
            const analyser = ctx.createAnalyser();
            analyser.fftSize = 512;
            source.connect(analyser);
            analyser.connect(ctx.destination);
            entry = {
                analyser,
                dataArray: new Uint8Array(analyser.fftSize),
            };
            state.nodes.set(audioEl, entry);
        }
        return entry;
    }

    function resetCard(card) {
        if (!card) return;
        card.classList.remove("kp-speaking", "kp-playing");
        const ring = card.querySelector(".kp-avatar-ring");
        if (ring) ring.style.transform = "translateY(0px) scale(1)";
        const vu = card.querySelector(".kp-vu-fill");
        if (vu) vu.style.width = "0%";
        const statusText = card.querySelector(".kp-status-text");
        const hasAudio = card.dataset.hasAudio === "1";
        if (statusText) statusText.textContent = hasAudio ? "待機中" : "音声なし";
        const btn = card.querySelector(".kp-play-btn");
        if (btn) btn.textContent = "▶ 再生";
    }

    function startMeterLoop(card, audioEl) {
        const analyserEntry = ensureAnalyser(audioEl);
        let smoothRms = 0;
        let lastVoicedAt = 0;
        const VOICED_THRESHOLD = 0.018;
        const HANGOVER_MS = 130;

        function tick() {
            if (!document.body.contains(card) || audioEl.paused || audioEl.ended) {
                resetCard(card);
                if (state.activeAudio === audioEl) {
                    state.activeAudio = null;
                }
                return;
            }

            let rms = 0;
            if (analyserEntry) {
                const { analyser, dataArray } = analyserEntry;
                analyser.getByteTimeDomainData(dataArray);
                let sumSq = 0;
                for (let i = 0; i < dataArray.length; i++) {
                    const centered = (dataArray[i] - 128) / 128;
                    sumSq += centered * centered;
                }
                rms = Math.sqrt(sumSq / dataArray.length);
            }

            smoothRms = smoothRms * 0.62 + rms * 0.38;
            const now = performance.now();
            if (smoothRms > VOICED_THRESHOLD) {
                lastVoicedAt = now;
            }
            const isSpeaking = (now - lastVoicedAt) < HANGOVER_MS;

            const ring = card.querySelector(".kp-avatar-ring");
            const vu = card.querySelector(".kp-vu-fill");
            const statusText = card.querySelector(".kp-status-text");

            if (isSpeaking) {
                card.classList.add("kp-speaking");
                if (statusText) statusText.textContent = "発話中";
                const norm = Math.min(1, Math.max(0, (smoothRms - 0.014) / 0.16));
                const bob = Math.sin(now * 0.026) * norm * 2.5;
                const bounceY = -(3 + norm * 9) + bob;
                const scale = 1 + norm * 0.05;
                if (ring) {
                    ring.style.transform =
                        `translateY(${bounceY.toFixed(1)}px) scale(${scale.toFixed(3)})`;
                }
                if (vu) {
                    vu.style.width = `${Math.min(100, smoothRms * 460).toFixed(0)}%`;
                }
            } else {
                card.classList.remove("kp-speaking");
                if (statusText) statusText.textContent = "再生中";
                if (ring) ring.style.transform = "translateY(0px) scale(1)";
                if (vu) vu.style.width = "4%";
            }

            requestAnimationFrame(tick);
        }

        requestAnimationFrame(tick);
    }

    function togglePlay(card) {
        const audioEl = card.querySelector(".kp-audio-el");
        if (!audioEl || card.dataset.hasAudio !== "1") return;

        if (!audioEl.paused && !audioEl.ended) {
            audioEl.pause();
            audioEl.currentTime = 0;
            resetCard(card);
            return;
        }

        if (state.activeAudio && state.activeAudio !== audioEl) {
            state.activeAudio.pause();
            state.activeAudio.currentTime = 0;
            const prevCard = state.activeAudio.closest(".kp-discord-card");
            resetCard(prevCard);
        }

        ensureAnalyser(audioEl);
        state.activeAudio = audioEl;
        card.classList.add("kp-playing");
        const btn = card.querySelector(".kp-play-btn");
        if (btn) btn.textContent = "⏹ 停止";

        audioEl.currentTime = 0;
        audioEl.playbackRate = state.playbackRate || 1.0;
        audioEl.play().then(() => {
            startMeterLoop(card, audioEl);
        }).catch(() => {
            resetCard(card);
        });
    }

    element.addEventListener("click", (ev) => {
        const trigger = ev.target.closest(".kp-avatar-stage, .kp-play-btn");
        if (!trigger) return;
        const card = trigger.closest(".kp-discord-card");
        if (!card) return;
        togglePlay(card);
    });
})();
"""

LOADING_OVERLAY_CSS = """
.kp-loading-overlay {
    position: fixed;
    inset: 0;
    z-index: 9999;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    background: rgba(18, 19, 22, 0.78);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transition: opacity 0.16s ease, visibility 0.16s ease;
}
.kp-loading-overlay.kp-visible {
    opacity: 1;
    visibility: visible;
    pointer-events: all;
}
.kp-loading-panel {
    width: min(340px, 92vw);
    background: #2b2d31;
    border: 1px solid #3f4147;
    border-radius: 18px;
    padding: 28px 24px 24px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 14px;
    color: #f2f3f5;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.kp-loading-ring {
    width: 88px;
    height: 88px;
    border-radius: 50%;
    padding: 4px;
    background: #1e1f22;
    box-shadow: 0 0 0 3px #5865f2, 0 0 20px rgba(88, 101, 242, 0.45);
    animation: kp-pulse-ring 1.3s ease-in-out infinite;
    overflow: hidden;
}
.kp-loading-avatar {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    object-fit: cover;
    object-position: center 20%;
    display: block;
}
.kp-eq-bars {
    display: flex;
    align-items: flex-end;
    justify-content: center;
    gap: 5px;
    height: 22px;
}
.kp-eq-bar {
    width: 5px;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(180deg, #4ade80, #23a55a);
    animation: kp-eq 0.9s ease-in-out infinite;
}
.kp-eq-bar:nth-child(2) { animation-delay: 0.12s; }
.kp-eq-bar:nth-child(3) { animation-delay: 0.24s; }
.kp-eq-bar:nth-child(4) { animation-delay: 0.36s; }
.kp-eq-bar:nth-child(5) { animation-delay: 0.48s; }
.kp-loading-title {
    font-size: 15px;
    font-weight: 700;
    color: #ffffff;
    text-align: center;
}
.kp-loading-sub {
    font-size: 12px;
    color: #b5bac1;
    text-align: center;
}
@keyframes kp-pulse-ring {
    0%, 100% {
        transform: scale(1);
        box-shadow: 0 0 0 3px #5865f2, 0 0 14px rgba(88, 101, 242, 0.4);
    }
    50% {
        transform: scale(1.04);
        box-shadow: 0 0 0 4px #23a55a, 0 0 24px rgba(35, 165, 90, 0.6);
    }
}
@keyframes kp-eq {
    0%, 100% { height: 6px; opacity: 0.55; }
    50% { height: 22px; opacity: 1; }
}
"""

LOADING_OVERLAY_JS = """
(() => {
    window.__koepickShowLoading = (title, subtitle) => {
        const state = window.__koepickAudioState;
        if (state && state.activeAudio) {
            state.activeAudio.pause();
            state.activeAudio.currentTime = 0;
            state.activeAudio = null;
        }
        const overlay = document.getElementById("koepick-loading-overlay");
        if (!overlay) return;

        const img = document.getElementById("koepick-loading-avatar");
        if (img) {
            let avatarSrc = "";
            try {
                avatarSrc = window.localStorage.getItem("koepick_avatar_uri") || "";
            } catch (_) {}
            if (!avatarSrc) {
                const existing = document.querySelector(".kp-avatar-img");
                if (existing) avatarSrc = existing.getAttribute("src") || "";
            }
            if (avatarSrc) img.setAttribute("src", avatarSrc);
        }

        const titleEl = document.getElementById("koepick-loading-title");
        if (titleEl) titleEl.textContent = title || "次の声を準備中...";
        const subEl = document.getElementById("koepick-loading-sub");
        if (subEl) subEl.textContent = subtitle || "キャラクターに合う声を探しています";

        overlay.classList.add("kp-visible");
    };

    window.__koepickHideLoading = () => {
        const overlay = document.getElementById("koepick-loading-overlay");
        if (overlay) {
            overlay.classList.remove("kp-visible");
        }
    };
})();
"""


def render_loading_overlay() -> str:
    """Render the custom KoePick full-screen loading overlay."""
    safe_avatar = html.escape(DEFAULT_AVATAR_DATA_URI, quote=True)
    return f"""
<div id="koepick-loading-overlay" class="kp-loading-overlay" aria-live="polite">
  <div class="kp-loading-panel">
    <div class="kp-loading-ring">
      <img id="koepick-loading-avatar" class="kp-loading-avatar" src="{safe_avatar}" alt="loading" />
    </div>
    <div class="kp-eq-bars" aria-hidden="true">
      <div class="kp-eq-bar"></div>
      <div class="kp-eq-bar"></div>
      <div class="kp-eq-bar"></div>
      <div class="kp-eq-bar"></div>
      <div class="kp-eq-bar"></div>
    </div>
    <div id="koepick-loading-title" class="kp-loading-title">次の声を準備中...</div>
    <div id="koepick-loading-sub" class="kp-loading-sub">キャラクターに合う声を探しています</div>
  </div>
</div>
""".strip()


def encode_avatar_data_uri(image_path: str | Path | None, *, max_size: int = 512) -> str:
    """Load an illustration/icon and return a resized PNG data URI (or default SVG)."""
    if not image_path:
        return DEFAULT_AVATAR_DATA_URI
    path = Path(image_path)
    if not path.is_file():
        return DEFAULT_AVATAR_DATA_URI
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGBA")
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except (OSError, ValueError):
        return DEFAULT_AVATAR_DATA_URI


def encode_audio_data_uri(wav_path: str | Path | None) -> str:
    """Read a WAV file and return a base64 `data:audio/wav;base64,...` URI."""
    if not wav_path:
        return ""
    path = Path(wav_path)
    if not path.is_file():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def render_discord_voice_card(
    slot_id: str,
    title: str,
    *,
    avatar_uri: str | None = None,
    wav_path: str | Path | None = None,
    character_name: str = "",
) -> str:
    """Render HTML for a Discord-style voice-reactive character card."""
    safe_slot = html.escape(slot_id, quote=True)
    safe_title = html.escape(title)
    safe_avatar = html.escape(avatar_uri or DEFAULT_AVATAR_DATA_URI, quote=True)
    audio_uri = encode_audio_data_uri(wav_path)
    has_audio = bool(audio_uri)

    name_html = ""
    if character_name.strip():
        name_html = f'<span class="kp-char-name">{html.escape(character_name.strip())}</span>'

    status_label = "待機中" if has_audio else "音声なし"
    disabled_attr = "" if has_audio else " disabled"
    audio_tag = (
        f'<audio class="kp-audio-el" preload="auto" src="{audio_uri}"></audio>'
        if has_audio
        else '<audio class="kp-audio-el"></audio>'
    )

    return f"""
<div class="kp-discord-card" data-slot="{safe_slot}" data-has-audio="{'1' if has_audio else '0'}">
  <div class="kp-card-header">
    <span class="kp-slot-badge">{safe_title}</span>
    {name_html}
  </div>
  <div class="kp-avatar-stage" title="クリックして再生 / 停止">
    <div class="kp-avatar-ring">
      <img class="kp-avatar-img" src="{safe_avatar}" alt="{safe_title}" />
    </div>
  </div>
  <div class="kp-vu-track">
    <div class="kp-vu-fill"></div>
  </div>
  <div class="kp-status-row">
    <span class="kp-status-pill">
      <span class="kp-status-dot"></span>
      <span class="kp-status-text">{status_label}</span>
    </span>
    <button type="button" class="kp-play-btn"{disabled_attr}>▶ 再生</button>
  </div>
  {audio_tag}
</div>
""".strip()
