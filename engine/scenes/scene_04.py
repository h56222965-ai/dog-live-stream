"""
HE STOPPED. — Chapter 4 (3:00 - 4:00): THE DISTRACTION (Cinematic Multi-Shot Edition)
Warm High-Contrast Midday color grading with 5 dynamic camera shots:
  Shot 1 (00-12s): High-Contrast City Avenue (dense buildings, passing cars)
  Shot 2 (12-26s): Tight Tracking Shot (dog pulling hard, taut leash, handheld shake)
  Shot 3 (26-38s): Macro Close-up on taut leash & brass clasp vibrating under tension
  Shot 4 (38-50s): Side Rush (fast passing traffic streaks, rising tension)
  Shot 5 (50-60s): Climax Build-up into the sudden freeze at 4:00 (Chapter 5)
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
# 1. CHAPTER 4 SOUND DESIGN (3:00 - 4:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch04.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(404)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Rising city traffic rumble with clean 40ms anti-click release at 60.0s
    traffic = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 680.0, "low")
    traffic /= (np.max(np.abs(traffic)) + 1e-6)
    ramp = np.linspace(0.45, 1.55, N_SAMPLES, dtype=np.float32) * _env(N_SAMPLES, 0.5, 0.04)
    _mix_in(mix, 0.0, traffic * ramp, gain=0.18, pan=0.15)

    # Passing car whooshes (stereo panned right -> left)
    for wt in [6.5, 15.2, 23.8, 34.0, 41.5, 45.2, 49.0, 53.5, 57.0]:
        wn = int(SR * 1.4)
        whoosh = _butter(rng.standard_normal(wn).astype(np.float32), [280.0, 1450.0], "band") * _env(wn, 0.45, 0.55)
        _mix_in(mix, wt, whoosh, gain=0.14, pan=rng.uniform(-0.4, 0.4))

    # Faster hurried footsteps building toward 58.5s
    for step_t in np.arange(0.5, 58.5, 0.52):
        fn = int(SR * 0.11)
        ft = np.linspace(0, 0.11, fn, endpoint=False, dtype=np.float32)
        body = np.sin(2 * np.pi * 102 * ft) * np.exp(-42 * ft)
        grit = _butter(rng.standard_normal(fn).astype(np.float32), [650, 3000], "band") * np.exp(-40 * ft)
        _mix_in(mix, step_t, body * 0.45 + grit * 0.65, gain=0.16, pan=rng.uniform(-0.25, 0.25))

    # Tense metallic leash jingles during pulling
    for jt in np.arange(14.0, 58.0, 3.2):
        jn = int(SR * 0.18)
        jtt = np.linspace(0, 0.18, jn, endpoint=False, dtype=np.float32)
        jingle = sum(np.sin(2 * np.pi * f * jtt) * np.exp(-(24 + i * 5) * jtt) for i, f in enumerate([2950, 4100, 5280])) / 3.0
        _mix_in(mix, jt, jingle, gain=0.12, pan=0.35)

    # Low tension drone rising in last 20 seconds, cut cleanly at 59.96s
    dn = int(SR * 20.0)
    dt = np.linspace(0, 20.0, dn, endpoint=False, dtype=np.float32)
    drone = (np.sin(2 * np.pi * 73.42 * dt) * 0.5 + np.sin(2 * np.pi * 110.0 * dt) * 0.35)
    drone = _butter(drone, 360.0, "low") * np.linspace(0.1, 1.0, dn, dtype=np.float32) * _env(dn, 0.5, 0.04)
    _mix_in(mix, 40.0, drone, gain=0.15, pan=0.0)

    mix = np.tanh(mix * 1.2)
    peak = np.max(np.abs(mix)) + 1e-6
    mix = (mix / peak) * 0.85
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out_wav


# ==============================================================================
# 2. SHARED CITY MIDDAY WORLD
# ==============================================================================
def _draw_city_bg(ctx, t_local, scroll_x):
    # Warm high-contrast midday sky
    sky = cairo.LinearGradient(0, 0, 0, 520)
    sky.add_color_stop_rgb(0.0, 0.23, 0.51, 0.96)
    sky.add_color_stop_rgb(1.0, 0.99, 0.90, 0.54)
    ctx.set_source(sky)
    ctx.rectangle(-160, -80, W + 320, 620)
    ctx.fill()

    # Dense high-contrast skyscrapers
    for i in range(-1, 14):
        bx = i * 118 - (scroll_x * 0.45) % 118
        bh = 190 + ((i * 53) % 190)
        tone = 0.16 + ((i * 19) % 10) * 0.015
        ctx.set_source_rgb(tone, tone + 0.03, tone + 0.08)
        ctx.rectangle(bx, 520 - bh, 108, bh)
        ctx.fill()
        # Glare windows
        ctx.set_source_rgba(0.99, 0.92, 0.65, 0.32)
        for wy in range(28, bh - 20, 26):
            for wx in range(14, 92, 24):
                if (i + wy + wx) % 2 == 0:
                    ctx.rectangle(bx + wx, 520 - bh + wy, 12, 14)
                    ctx.fill()

    # Concrete sidewalk & asphalt road
    ctx.set_source_rgb(0.24, 0.25, 0.29)
    ctx.rectangle(-160, 520, W + 320, 280)
    ctx.fill()
    # Road stripes
    ctx.set_source_rgba(0.98, 0.85, 0.35, 0.72)
    for i in range(-2, 14):
        sx = i * 140 - (scroll_x * 1.45) % 140
        ctx.rectangle(sx, 575, 68, 6)
        ctx.fill()


def _draw_passing_car(ctx, t_local, speed_mult=1.0):
    # Stylized blurred traffic streaks crossing the foreground/midground
    for i in range(3):
        cx = W + 240 - ((t_local * (680 + i * 160) * speed_mult + i * 520) % (W + 760))
        cy = 486 + (i % 2) * 14
        ctx.set_source_rgba(0.10, 0.12, 0.18, 0.55)
        ctx.rectangle(cx, cy, 170, 38)
        ctx.fill()
        # Headlight smear
        ctx.set_source_rgba(1.0, 0.95, 0.72, 0.50)
        ctx.rectangle(cx - 28, cy + 16, 36, 10)
        ctx.fill()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (3:00 - 4:00)
# ==============================================================================
def render_frame(ctx, t_local):
    shake_amp = lerp(0.8, 4.2, smoothstep(12.0, 58.0, t_local))
    sx = math.sin(t_local * 29.0) * shake_amp
    sy = math.cos(t_local * 23.0) * (shake_amp * 0.6)

    # Shot 1 (0 - 12s): High-Contrast City Avenue
    if t_local < 12.0:
        scroll_x = t_local * 240.0
        _draw_city_bg(ctx, t_local, scroll_x)
        _draw_passing_car(ctx, t_local, 0.9)
        hx, dx = 480, 770
        ctx.set_source_rgba(0.95, 0.80, 0.45, 0.95)
        ctx.set_line_width(3.2)
        ctx.move_to(hx + 16, 456); ctx.line_to(dx + 10, 498); ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.32)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.34)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="pull", scale=1.0)
        draw_chapter_title(ctx, "4. THE DISTRACTION", "Noise builds", t_local, dur=4.5, y_pos=115, size=38)

    # Shot 2 (12 - 26s): Tight Tracking Shot — The Pull
    elif t_local < 26.0:
        scroll_x = t_local * 310.0
        ctx.save()
        ctx.translate(W * 0.5 + sx, H * 0.5 + sy)
        ctx.scale(1.38, 1.38)
        ctx.translate(-640, -478)
        _draw_city_bg(ctx, t_local, scroll_x)
        hx, dx = 455, 815
        ctx.set_source_rgba(0.98, 0.72, 0.25, 0.98)
        ctx.set_line_width(3.5)
        ctx.move_to(hx + 16, 456); ctx.line_to(dx + 10, 498); ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.34)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, head_tilt=0.08, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.36)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="pull", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.34)

    # Shot 3 (26 - 38s): Macro Close-up on Taut Leash & Tension
    elif t_local < 38.0:
        scroll_x = t_local * 350.0
        vib = math.sin(t_local * 62.0) * 3.0
        ctx.save()
        ctx.translate(W * 0.5 + sx * 1.2, H * 0.5 + sy)
        ctx.scale(2.2, 2.2)
        ctx.translate(-645, -482)
        _draw_city_bg(ctx, t_local, scroll_x)
        hx, dx = 455, 815
        ctx.set_source_rgba(0.99, 0.68, 0.18, 1.0)
        ctx.set_line_width(4.0)
        ctx.move_to(hx + 16, 456 + vib); ctx.line_to(dx + 10, 498 - vib); ctx.stroke()
        draw_dog_articulated(ctx, dx, 512, t_local, mood="pull", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.40)

    # Shot 4 (38 - 50s): Side Rush — Passing Traffic Blur
    elif t_local < 50.0:
        scroll_x = t_local * 390.0
        ctx.save()
        ctx.translate(sx, sy)
        _draw_city_bg(ctx, t_local, scroll_x)
        _draw_passing_car(ctx, t_local, 1.45)
        hx, dx = 445, 825
        ctx.set_source_rgba(0.99, 0.68, 0.18, 1.0)
        ctx.set_line_width(3.6)
        ctx.move_to(hx + 16, 456); ctx.line_to(dx + 10, 498); ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.34)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.36)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="pull", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.38)

    # Shot 5 (50 - 60s): Climax Build-up into Sudden Freeze at 4:00
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        scroll_x = t_local * (390.0 + p * 120.0)
        ctx.save()
        ctx.translate(W * 0.5 + sx * (1.0 + p * 0.5), H * 0.5 + sy)
        ctx.scale(1.0 + p * 0.45, 1.0 + p * 0.45)
        ctx.translate(-W * 0.5, -H * 0.5)
        _draw_city_bg(ctx, t_local, scroll_x)
        _draw_passing_car(ctx, t_local, 1.65)
        hx, dx = 445, 835
        ctx.set_source_rgba(0.99, 0.68, 0.18, 1.0)
        ctx.set_line_width(3.8)
        ctx.move_to(hx + 16, 456); ctx.line_to(dx + 10, 498); ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.36)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.38)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="pull", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.45 + p * 0.20)


if __name__ == "__main__":
    print("Building Chapter 4 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
