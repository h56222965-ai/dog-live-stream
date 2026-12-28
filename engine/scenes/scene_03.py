"""
HE STOPPED. — Chapter 3 (2:00 - 3:00): FIRST STEP (Cinematic Multi-Shot Edition)
Crisp Daylight color grading with 5 dynamic camera shots:
  Shot 1 (00-12s): Bright Sky Tilt-Down Reveal (drifting clouds, morning sun)
  Shot 2 (12-26s): Wide Parallax Tracking Shot (trees, houses, lampposts scrolling)
  Shot 3 (26-38s): Low-Angle Close-up on footsteps & paws hitting pavement
  Shot 4 (38-50s): Medium Side Shot (breeze, drifting leaves, happy dog)
  Shot 5 (50-60s): Wide Push toward busier city avenue (transition to Chapter 4)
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
# 1. CHAPTER 3 SOUND DESIGN (2:00 - 3:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch03.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(303)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Fresh morning wind (gentle band-pass breeze)
    wind = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 480.0, "low")
    wind /= (np.max(np.abs(wind)) + 1e-6)
    _mix_in(mix, 0.0, wind * _env(N_SAMPLES, 2.0, 1.5), gain=0.12, pan=-0.1)

    # Subtle distant morning birds (high soft chirps)
    for bt in [2.5, 6.2, 11.4, 19.0, 27.3, 35.8, 44.1, 52.0]:
        bn = int(SR * 0.14)
        btt = np.linspace(0, 0.14, bn, endpoint=False, dtype=np.float32)
        chirp = np.sin(2 * np.pi * (2800 + 900 * np.sin(2 * np.pi * 12 * btt)) * btt) * _env(bn, 0.02, 0.05)
        _mix_in(mix, bt, chirp, gain=0.032, pan=rng.uniform(-0.7, 0.7))

    # Crisp daylight pad chord (Fmaj7 -> Cmaj7)
    p1 = int(SR * 32.0)
    pt1 = np.linspace(0, 32.0, p1, endpoint=False, dtype=np.float32)
    pad1 = sum(np.sin(2 * np.pi * f * pt1) * 0.35 for f in [174.61, 220.0, 261.63, 329.63])
    pad1 = _butter(pad1, 860.0, "low", order=2) * _env(p1, 2.5, 3.0)
    _mix_in(mix, 0.0, pad1, gain=0.10, pan=0.0)

    p2 = int(SR * 30.0)
    pt2 = np.linspace(0, 30.0, p2, endpoint=False, dtype=np.float32)
    pad2 = sum(np.sin(2 * np.pi * f * pt2) * 0.35 for f in [130.81, 164.81, 196.0, 246.94])
    pad2 = _butter(pad2, 920.0, "low", order=2) * _env(p2, 2.5, 3.0)
    _mix_in(mix, 30.0, pad2, gain=0.10, pan=0.0)

    # Steady concrete footsteps throughout Chapter 3
    for step_t in np.arange(3.0, 59.5, 0.72):
        fn = int(SR * 0.12)
        ft = np.linspace(0, 0.12, fn, endpoint=False, dtype=np.float32)
        body = np.sin(2 * np.pi * 98 * ft) * np.exp(-40 * ft)
        grit = _butter(rng.standard_normal(fn).astype(np.float32), [600, 2800], "band") * np.exp(-38 * ft)
        _mix_in(mix, step_t, body * 0.45 + grit * 0.65, gain=0.13, pan=0.06 * math.sin(step_t))

    # Distant city hum gently rising in Shot 5 (50..60s)
    hum_n = int(SR * 10.0)
    hum = _butter(np.cumsum(rng.standard_normal(hum_n).astype(np.float32)), 320.0, "low")
    hum /= (np.max(np.abs(hum)) + 1e-6)
    ramp = np.linspace(0.0, 1.0, hum_n, dtype=np.float32)
    _mix_in(mix, 50.0, hum * ramp, gain=0.09, pan=0.2)

    mix = np.tanh(mix * 1.15)
    peak = np.max(np.abs(mix)) + 1e-6
    mix = (mix / peak) * 0.84
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out_wav


# ==============================================================================
# 2. SHARED DAYLIGHT PARALLAX WORLD
# ==============================================================================
def _draw_daylight_world(ctx, t_local, scroll_x=0.0, sky_shift_y=0.0, city_density=0.0):
    ctx.save()
    ctx.translate(0, sky_shift_y)

    # Crisp daylight sky gradient
    sky_top = lerp_color((0.20, 0.62, 0.94), (0.28, 0.56, 0.84), city_density)
    sky_bot = lerp_color((0.86, 0.95, 1.0), (0.95, 0.92, 0.78), city_density)
    sky = cairo.LinearGradient(0, -180, 0, 520)
    sky.add_color_stop_rgb(0.0, *sky_top)
    sky.add_color_stop_rgb(1.0, *sky_bot)
    ctx.set_source(sky)
    ctx.rectangle(-160, -240, W + 320, 820)
    ctx.fill()

    # Morning sun glow
    sx, sy = 1040, 120
    sun_glow = cairo.RadialGradient(sx, sy, 18, sx, sy, 220)
    sun_glow.add_color_stop_rgba(0.0, 1.0, 0.98, 0.86, 0.95)
    sun_glow.add_color_stop_rgba(0.3, 1.0, 0.95, 0.72, 0.40)
    sun_glow.add_color_stop_rgba(1.0, 1.0, 0.95, 0.72, 0.0)
    ctx.set_source(sun_glow)
    ctx.arc(sx, sy, 220, 0, 2 * math.pi)
    ctx.fill()

    # Drifting clouds
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.82)
    for i in range(6):
        cx = ((i * 290 - scroll_x * 0.12 - t_local * 14) % (W + 320)) - 160
        cy = 65 + (i % 3) * 52
        ctx.arc(cx, cy, 34, 0, 2 * math.pi)
        ctx.arc(cx + 32, cy - 10, 42, 0, 2 * math.pi)
        ctx.arc(cx + 72, cy, 30, 0, 2 * math.pi)
        ctx.fill()

    # Far parallax hills / city skyline
    ctx.set_source_rgba(0.38, 0.56, 0.72, 0.55)
    for i in range(-1, 12):
        bx = i * 140 - (scroll_x * 0.25) % 140
        bh = 90 + ((i * 37) % 85) + city_density * 45
        ctx.rectangle(bx, 520 - bh, 118, bh)
        ctx.fill()

    # Midground trees & houses
    for i in range(-1, 9):
        tx = i * 220 - (scroll_x * 0.55) % 220
        # Trunk
        ctx.set_source_rgb(0.28, 0.20, 0.14)
        ctx.rectangle(tx + 34, 410, 16, 110)
        ctx.fill()
        # Foliage
        sway = math.sin(t_local * 2.2 + i) * 4.0
        ctx.set_source_rgb(0.12, 0.56, 0.34)
        ctx.arc(tx + 42 + sway, 385, 48, 0, 2 * math.pi)
        ctx.fill()
        ctx.set_source_rgb(0.18, 0.68, 0.42)
        ctx.arc(tx + 58 + sway, 370, 32, 0, 2 * math.pi)
        ctx.fill()

    # Pavement sidewalk
    floor_y = 520
    road_g = cairo.LinearGradient(0, floor_y, 0, H + 120)
    road_g.add_color_stop_rgb(0.0, 0.72, 0.75, 0.78)
    road_g.add_color_stop_rgb(0.25, 0.62, 0.66, 0.70)
    road_g.add_color_stop_rgb(1.0, 0.34, 0.37, 0.42)
    ctx.set_source(road_g)
    ctx.rectangle(-160, floor_y, W + 320, H - floor_y + 160)
    ctx.fill()

    # Sidewalk seam lines
    ctx.set_source_rgba(0.20, 0.24, 0.28, 0.35)
    ctx.set_line_width(2.0)
    for i in range(-2, 16):
        lx = i * 110 - (scroll_x * 1.0) % 110
        ctx.move_to(lx, floor_y)
        ctx.line_to(lx - 48, H + 40)
        ctx.stroke()

    ctx.restore()


def _draw_floating_leaves(ctx, t_local):
    ctx.set_source_rgba(0.22, 0.72, 0.38, 0.75)
    for i in range(12):
        lx = ((i * 137 - t_local * (95 + (i % 3) * 25)) % (W + 100)) - 50
        ly = 180 + ((i * 67 + math.sin(t_local * 2.5 + i) * 45) % 340)
        ctx.save()
        ctx.translate(lx, ly)
        ctx.rotate(t_local * 2.8 + i)
        ctx.scale(1.6, 0.7)
        ctx.arc(0, 0, 5.0, 0, 2 * math.pi)
        ctx.fill()
        ctx.restore()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (2:00 - 3:00)
# ==============================================================================
def render_frame(ctx, t_local):
    # Shot 1 (0 - 12s): Bright Daylight Sky Tilt-Down Reveal
    if t_local < 12.0:
        p = ease_in_out(t_local / 12.0)
        sky_shift = lerp(180.0, 0.0, p)
        scroll_x = t_local * 120.0
        _draw_daylight_world(ctx, t_local, scroll_x=scroll_x, sky_shift_y=sky_shift)
        draw_chapter_title(ctx, "3. FIRST STEP", "06:30 AM — Fresh morning air", t_local, dur=5.0, y_pos=125, size=38)

        # Fade from bright doorway white (0..1.5s)
        if t_local < 1.5:
            white = 1.0 - smoothstep(0.0, 1.5, t_local)
            ctx.set_source_rgba(0.95, 0.98, 1.0, white)
            ctx.rectangle(0, 0, W, H)
            ctx.fill()

    # Shot 2 (12 - 26s): Wide Parallax Tracking Shot
    elif t_local < 26.0:
        scroll_x = t_local * 155.0
        _draw_daylight_world(ctx, t_local, scroll_x=scroll_x)
        _draw_floating_leaves(ctx, t_local)
        hx, dx = 500, 745
        ctx.set_source_rgba(0.95, 0.80, 0.45, 0.92)
        ctx.set_line_width(3.0)
        ctx.move_to(hx + 16, 456)
        ctx.curve_to((hx + dx) * 0.5, 495, (hx + dx) * 0.5, 520, dx + 10, 498)
        ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.28)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.30)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)
        draw_vignette(ctx, strength=0.22)

    # Shot 3 (26 - 38s): Low-Angle Close-up on Footsteps & Paws
    elif t_local < 38.0:
        scroll_x = t_local * 190.0
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.85, 1.85)
        ctx.translate(-635, -518)
        _draw_daylight_world(ctx, t_local, scroll_x=scroll_x)
        hx, dx = 505, 735
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.30)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.32)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.28)

    # Shot 4 (38 - 50s): Medium Side Shot — Breeze & Floating Leaves
    elif t_local < 50.0:
        scroll_x = t_local * 150.0
        p = ease_in_out((t_local - 38.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.38 + p * 0.12, 1.38 + p * 0.12)
        ctx.translate(-690, -478)
        _draw_daylight_world(ctx, t_local, scroll_x=scroll_x)
        _draw_floating_leaves(ctx, t_local)
        hx, dx = 500, 745
        ctx.set_source_rgba(0.95, 0.80, 0.45, 0.92)
        ctx.set_line_width(3.0)
        ctx.move_to(hx + 16, 456)
        ctx.curve_to((hx + dx) * 0.5, 495, (hx + dx) * 0.5, 520, dx + 10, 498)
        ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.28)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.30)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.24)

    # Shot 5 (50 - 60s): Wide Push Toward Busier City Avenue
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        scroll_x = t_local * (155.0 + p * 75.0)
        _draw_daylight_world(ctx, t_local, scroll_x=scroll_x, city_density=p)
        _draw_floating_leaves(ctx, t_local)
        hx = lerp(500, 460, p)
        dx = lerp(745, 785, p)
        ctx.set_source_rgba(0.95, 0.80, 0.45, 0.92)
        ctx.set_line_width(3.0)
        ctx.move_to(hx + 16, 456)
        ctx.curve_to((hx + dx) * 0.5, 495, (hx + dx) * 0.5, 520, dx + 10, 498)
        ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.28)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.30)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        draw_vignette(ctx, strength=0.28)


if __name__ == "__main__":
    print("Building Chapter 3 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
