"""
HE STOPPED. — Chapter 5 (4:00 - 5:00): HE STOPPED (Emotional Centerpiece)
Stark Neutral / Desaturated color grading with 5 dynamic camera shots:
  Shot 1 (00-12s): Hard Freeze Wide Shot (sudden stillness, "HE STOPPED." title)
  Shot 2 (12-26s): Slow Push-In on the Man (breathing out, tension leaving shoulders)
  Shot 3 (26-38s): Reverse Low-Angle on Dog (stops pulling, looks back, leash slackens)
  Shot 4 (38-50s): Close-Up on Slack Leash & Suspended Dust Motes
  Shot 5 (50-60s): Slow Pull-Back as subtle golden warmth begins to return
"""

import math
import os
import wave
import cairo
import numpy as np
from scipy.signal import butter, sosfilt

from engine.core import (
    W, H, clamp, lerp, smoothstep, ease_in_out, lerp_color,
    draw_vignette, draw_ground_shadow, draw_chapter_title,
    draw_dog_articulated, draw_human_articulated,
)

# ==============================================================================
# 1. CHAPTER 5 SOUND DESIGN (4:00 - 5:00, 44.1 kHz Stereo WAV)
# ==============================================================================
SR = 44100
DUR = 60.0
N_SAMPLES = int(SR * DUR)


def _butter(data, cutoff, btype="low", order=3):
    nyq = 0.5 * SR
    if isinstance(cutoff, (list, tuple)):
        norm = [max(1e-4, min(0.999, c / nyq)) for c in cutoff]
    else:
        norm = max(1e-4, min(0.999, cutoff / nyq))
    return sosfilt(butter(order, norm, btype=btype, output="sos"), data)


def _env(n, atk=0.05, rel=0.05):
    e = np.ones(n, dtype=np.float32)
    a = min(int(atk * SR), n // 2)
    r = min(int(rel * SR), n // 2)
    if a > 0:
        e[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if r > 0:
        e[-r:] = np.linspace(1.0, 0.0, r, dtype=np.float32)
    return e


def _mix_in(mix, start_s, sig, gain=1.0, pan=0.0):
    s = int(start_s * SR)
    if s >= N_SAMPLES:
        return
    e = min(N_SAMPLES, s + len(sig))
    seg = sig[: e - s].astype(np.float32) * gain
    ang = (pan + 1.0) * (np.pi / 4.0)
    mix[s:e, 0] += seg * np.cos(ang)
    mix[s:e, 1] += seg * np.sin(ang)


def _synth_heartbeat(dur_sec=0.45):
    t = np.linspace(0, dur_sec, int(SR * dur_sec), endpoint=False, dtype=np.float32)
    lub = np.sin(2 * np.pi * (55 * np.exp(-10 * t) + 38) * t) * np.exp(-18 * t)
    dub_t = np.clip(t - 0.19, 0, None)
    dub = np.where(t >= 0.19, np.sin(2 * np.pi * (62 * np.exp(-14 * dub_t) + 42) * dub_t) * np.exp(-24 * dub_t), 0.0)
    return (lub * 0.92 + dub * 0.52).astype(np.float32)


def build_audio(out_wav="output/audio_ch05.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(505)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # 0.0s -> 0.5s: Pure stunned silence!
    # Then ultra-soft muted wind fades in gently
    wind = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 240.0, "low")
    wind /= (np.max(np.abs(wind)) + 1e-6)
    _mix_in(mix, 0.5, wind[: N_SAMPLES - int(0.5 * SR)] * _env(N_SAMPLES - int(0.5 * SR), 1.8, 3.0), gain=0.055, pan=0.0)

    # Calm steady heartbeat (starts slowing slightly from 1.15s -> 1.38s intervals)
    ht = 2.0
    idx = 0
    while ht < 58.0:
        hb = _synth_heartbeat(0.45)
        fade = 1.0 - 0.35 * smoothstep(42.0, 58.0, ht)
        _mix_in(mix, ht, hb, gain=0.22 * fade, pan=0.0)
        ht += 1.15 + 0.23 * (idx / 42.0)
        idx += 1

    # Single distant exhale breath around 14.5s
    br_n = int(SR * 2.2)
    br = _butter(rng.standard_normal(br_n).astype(np.float32), [260.0, 1200.0], "band") * _env(br_n, 0.4, 1.4)
    _mix_in(mix, 14.5, br, gain=0.055, pan=0.0)

    # Subtle single warm note emerging in Shot 5 (46..60s) preparing Golden Hour
    wn = int(SR * 14.0)
    wt = np.linspace(0, 14.0, wn, endpoint=False, dtype=np.float32)
    warm_note = (np.sin(2 * np.pi * 196.0 * wt) * 0.5 + np.sin(2 * np.pi * 293.66 * wt) * 0.3)
    warm_note = _butter(warm_note, 480.0, "low", order=2) * _env(wn, 4.5, 2.0)
    _mix_in(mix, 46.0, warm_note, gain=0.09, pan=0.0)

    mix = np.tanh(mix * 1.1)
    peak = np.max(np.abs(mix)) + 1e-6
    mix = (mix / peak) * 0.80
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out_wav


# ==============================================================================
# 2. SHARED DESATURATED STARK CITY WORLD
# ==============================================================================
def _draw_frozen_city(ctx, t_local, warmth=0.0):
    sky_top = lerp_color((0.36, 0.40, 0.46), (0.62, 0.44, 0.34), warmth)
    sky_bot = lerp_color((0.68, 0.72, 0.76), (0.94, 0.68, 0.44), warmth)
    sky = cairo.LinearGradient(0, 0, 0, 520)
    sky.add_color_stop_rgb(0.0, *sky_top)
    sky.add_color_stop_rgb(1.0, *sky_bot)
    ctx.set_source(sky)
    ctx.rectangle(-160, -80, W + 320, 620)
    ctx.fill()

    # Frozen desaturated skyscrapers
    for i in range(-1, 14):
        bx = i * 118
        bh = 180 + ((i * 53) % 180)
        tone = 0.28 + ((i * 19) % 8) * 0.02
        c = lerp_color((tone, tone + 0.02, tone + 0.04), (tone + 0.08, tone + 0.02, tone - 0.02), warmth)
        ctx.set_source_rgb(*c)
        ctx.rectangle(bx, 520 - bh, 108, bh)
        ctx.fill()

    # Flat quiet road
    road_c = lerp_color((0.30, 0.32, 0.35), (0.34, 0.28, 0.26), warmth)
    ctx.set_source_rgb(*road_c)
    ctx.rectangle(-160, 520, W + 320, 280)
    ctx.fill()

    # Suspended dust motes hanging almost motionless in the air
    for m in range(28):
        mx = (m * 97 + math.sin(t_local * 0.25 + m) * 14) % W
        my = 110 + ((m * 59 + math.cos(t_local * 0.2 + m) * 10) % 410)
        alpha = 0.16 + 0.10 * math.sin(t_local * 0.8 + m)
        ctx.set_source_rgba(0.95, 0.96, 0.98, alpha)
        ctx.arc(mx, my, 1.4 + (m % 2) * 0.9, 0, 2 * math.pi)
        ctx.fill()


def _draw_leash(ctx, hx, dx, slack=0.0):
    sag = lerp(0.0, 58.0, slack)
    ctx.set_source_rgba(0.90, 0.82, 0.62, 0.92)
    ctx.set_line_width(3.2)
    ctx.move_to(hx + 16, 456)
    ctx.curve_to(
        (hx + dx) * 0.5, 456 + sag,
        (hx + dx) * 0.5, 498 + sag * 0.6,
        dx + 10, 498,
    )
    ctx.stroke()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (4:00 - 5:00)
# ==============================================================================
def render_frame(ctx, t_local):
    warmth = smoothstep(42.0, 60.0, t_local)
    slack = smoothstep(26.0, 39.0, t_local)

    # Shot 1 (0 - 12s): Hard Freeze Wide Shot — "HE STOPPED."
    if t_local < 12.0:
        _draw_frozen_city(ctx, t_local, warmth=0.0)
        hx, dx = 480, 790
        _draw_leash(ctx, hx, dx, slack=0.0)
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.30)
        draw_human_articulated(ctx, hx, 476, t_local, walking=False, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.32)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        draw_vignette(ctx, strength=0.48)
        draw_chapter_title(ctx, "HE STOPPED.", "", t_local, dur=6.5, y_pos=155, size=56)

    # Shot 2 (12 - 26s): Slow Push-In on the Man
    elif t_local < 26.0:
        p = ease_in_out((t_local - 12.0) / 14.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.65 + p * 0.42, 1.65 + p * 0.42)
        ctx.translate(-480, -418)
        _draw_frozen_city(ctx, t_local, warmth=0.0)
        draw_ground_shadow(ctx, 480, 535, 38, 11, alpha=0.32)
        draw_human_articulated(ctx, 480, 476, t_local, walking=False, head_tilt=0.06 * p, scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.52)

    # Shot 3 (26 - 38s): Reverse Low-Angle on Dog Looking Back
    elif t_local < 38.0:
        p = ease_in_out((t_local - 26.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.85 + p * 0.25, 1.85 + p * 0.25)
        ctx.translate(-785, -496)
        _draw_frozen_city(ctx, t_local, warmth=0.0)
        _draw_leash(ctx, 480, 790, slack=slack)
        draw_ground_shadow(ctx, 790, 540, 44, 11, alpha=0.34)
        draw_dog_articulated(ctx, 790, 512, t_local, mood="sit", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.50)

    # Shot 4 (38 - 50s): Close-Up on Slack Leash & Suspended Dust
    elif t_local < 50.0:
        p = ease_in_out((t_local - 38.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(2.15, 2.15)
        ctx.translate(-635, -482)
        _draw_frozen_city(ctx, t_local, warmth=warmth)
        _draw_leash(ctx, 480, 790, slack=1.0)
        draw_dog_articulated(ctx, 790, 512, t_local, mood="sit", scale=1.0)
        draw_human_articulated(ctx, 480, 476, t_local, walking=False, scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.46)

    # Shot 5 (50 - 60s): Slow Pull-Back as Golden Warmth Returns
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.18 - p * 0.18, 1.18 - p * 0.18)
        ctx.translate(-W * 0.5, -H * 0.5)
        _draw_frozen_city(ctx, t_local, warmth=warmth)
        hx, dx = 480, 790
        _draw_leash(ctx, hx, dx, slack=1.0)
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.30)
        draw_human_articulated(ctx, hx, 476, t_local, walking=False, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.32)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="sit", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.40)


if __name__ == "__main__":
    print("Building Chapter 5 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
