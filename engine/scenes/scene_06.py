"""
HE STOPPED. — Chapter 6 (5:00 - 6:00): SILENCE (Golden Hour Prep)
Warm orange/amber twilight preparation with 5 dynamic camera shots:
  Shot 1 (00-12s): Golden Hour Wide Establishing Shot (eye contact, warm dust)
  Shot 2 (12-26s): Slow Push-In on calm sitting dog (gentle tail wag, blinking)
  Shot 3 (26-38s): Medium Shot as man steps closer & leans toward dog
  Shot 4 (38-50s): Warm Rim-Lit Silhouette Profile against low setting sun
  Shot 5 (50-60s): Pull-Back as they prepare to walk home in sync (Chapter 7)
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
# 1. CHAPTER 6 SOUND DESIGN (5:00 - 6:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch06.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(606)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Gentle warm breeze
    wind = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 320.0, "low")
    wind /= (np.max(np.abs(wind)) + 1e-6)
    _mix_in(mix, 0.0, wind * _env(N_SAMPLES, 2.5, 2.0), gain=0.075, pan=0.05)

    # Emotional Gmaj7 -> Em9 ambient pad progression
    p1 = int(SR * 32.0)
    pt1 = np.linspace(0, 32.0, p1, endpoint=False, dtype=np.float32)
    pad1 = sum(np.sin(2 * np.pi * f * pt1) * 0.36 for f in [196.0, 246.94, 293.66, 369.99])
    pad1 = _butter(pad1, 620.0, "low", order=2) * _env(p1, 4.0, 4.0)
    _mix_in(mix, 0.0, pad1, gain=0.11, pan=0.0)

    p2 = int(SR * 30.0)
    pt2 = np.linspace(0, 30.0, p2, endpoint=False, dtype=np.float32)
    pad2 = sum(np.sin(2 * np.pi * f * pt2) * 0.36 for f in [164.81, 196.0, 246.94, 293.66])
    pad2 = _butter(pad2, 660.0, "low", order=2) * _env(p2, 4.0, 4.0)
    _mix_in(mix, 30.0, pad2, gain=0.11, pan=0.0)

    # Two soft footsteps as the man steps closer (27.2s & 28.4s)
    for st in [27.2, 28.4]:
        fn = int(SR * 0.13)
        ft = np.linspace(0, 0.13, fn, endpoint=False, dtype=np.float32)
        body = np.sin(2 * np.pi * 92 * ft) * np.exp(-38 * ft)
        grit = _butter(rng.standard_normal(fn).astype(np.float32), [500, 2200], "band") * np.exp(-40 * ft)
        _mix_in(mix, st, body * 0.5 + grit * 0.5, gain=0.11, pan=-0.1)

    # Gentle soft collar jingle when dog stands ready (52.5s)
    jn = int(SR * 0.22)
    jtt = np.linspace(0, 0.22, jn, endpoint=False, dtype=np.float32)
    jingle = sum(np.sin(2 * np.pi * f * jtt) * np.exp(-(20 + i * 5) * jtt) for i, f in enumerate([2840, 3920, 5130])) / 3.0
    _mix_in(mix, 52.5, jingle, gain=0.075, pan=0.18)

    mix = np.tanh(mix * 1.12)
    peak = np.max(np.abs(mix)) + 1e-6
    mix = (mix / peak) * 0.82
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out_wav


# ==============================================================================
# 2. SHARED GOLDEN HOUR PREP WORLD
# ==============================================================================
def _draw_golden_bg(ctx, t_local, glow_strength=1.0):
    p = smoothstep(0.0, 60.0, t_local)
    sky_top = lerp_color((0.48, 0.24, 0.14), (0.60, 0.22, 0.10), p)
    sky_bot = lerp_color((0.98, 0.57, 0.24), (0.96, 0.62, 0.16), p)
    sky = cairo.LinearGradient(0, 0, 0, 520)
    sky.add_color_stop_rgb(0.0, *sky_top)
    sky.add_color_stop_rgb(1.0, *sky_bot)
    ctx.set_source(sky)
    ctx.rectangle(-160, -80, W + 320, 620)
    ctx.fill()

    # Low glowing sun disc behind the characters
    sx, sy = 640, lerp(310, 350, p)
    sg = cairo.RadialGradient(sx, sy, 22, sx, sy, 290)
    sg.add_color_stop_rgba(0.0, 1.0, 0.96, 0.78, 0.92 * glow_strength)
    sg.add_color_stop_rgba(0.35, 0.98, 0.62, 0.20, 0.45 * glow_strength)
    sg.add_color_stop_rgba(1.0, 0.98, 0.52, 0.12, 0.0)
    ctx.set_source(sg)
    ctx.arc(sx, sy, 290, 0, 2 * math.pi)
    ctx.fill()

    # Soft far city silhouettes warmed by sunset haze
    for i in range(-1, 14):
        bx = i * 118
        bh = 140 + ((i * 53) % 130)
        ctx.set_source_rgba(0.28, 0.12, 0.08, 0.55)
        ctx.rectangle(bx, 520 - bh, 108, bh)
        ctx.fill()

    # Warm lit pavement
    road_g = cairo.LinearGradient(0, 520, 0, H + 80)
    road_g.add_color_stop_rgb(0.0, 0.36, 0.20, 0.12)
    road_g.add_color_stop_rgb(1.0, 0.16, 0.08, 0.06)
    ctx.set_source(road_g)
    ctx.rectangle(-160, 520, W + 320, 280)
    ctx.fill()

    # Floating golden dust motes
    for m in range(30):
        mx = (m * 89 + math.sin(t_local * 0.45 + m) * 26) % W
        my = 140 + ((m * 61 - t_local * 12) % 380)
        alpha = 0.18 + 0.16 * math.sin(t_local * 1.4 + m)
        ctx.set_source_rgba(1.0, 0.88, 0.58, alpha)
        ctx.arc(mx, my, 1.5 + (m % 3) * 0.8, 0, 2 * math.pi)
        ctx.fill()


def _draw_slack_leash(ctx, hx, dx):
    ctx.set_source_rgba(0.98, 0.84, 0.52, 0.92)
    ctx.set_line_width(3.0)
    ctx.move_to(hx + 16, 456)
    ctx.curve_to((hx + dx) * 0.5, 514, (hx + dx) * 0.5, 530, dx + 10, 498)
    ctx.stroke()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (5:00 - 6:00)
# ==============================================================================
def render_frame(ctx, t_local):
    # Shot 1 (0 - 12s): Golden Hour Wide Establishing Shot
    if t_local < 12.0:
        _draw_golden_bg(ctx, t_local, glow_strength=0.95)
        hx, dx = 480, 770
        _draw_slack_leash(ctx, hx, dx)
        draw_ground_shadow(ctx, hx, 535, 42, 11, alpha=0.35)
        draw_human_articulated(ctx, hx, 476, t_local, walking=False, head_tilt=0.06, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 46, 11, alpha=0.36)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="sit", scale=1.0)
        draw_vignette(ctx, strength=0.36)
        draw_chapter_title(ctx, "6. SILENCE", "Understanding", t_local, dur=5.0, y_pos=118, size=38)

    # Shot 2 (12 - 26s): Slow Push-In on Calm Sitting Dog
    elif t_local < 26.0:
        p = ease_in_out((t_local - 12.0) / 14.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.90 + p * 0.28, 1.90 + p * 0.28)
        ctx.translate(-765, -496)
        _draw_golden_bg(ctx, t_local, glow_strength=1.0)
        draw_ground_shadow(ctx, 770, 540, 46, 11, alpha=0.38)
        draw_dog_articulated(ctx, 770, 512, t_local, mood="sit", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.38)

    # Shot 3 (26 - 38s): Medium Shot — Man Steps Closer
    elif t_local < 38.0:
        step_p = smoothstep(26.5, 30.0, t_local)
        hx = lerp(480, 585, step_p)
        dx = 770
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.42, 1.42)
        ctx.translate(-665, -478)
        _draw_golden_bg(ctx, t_local, glow_strength=1.0)
        _draw_slack_leash(ctx, hx, dx)
        draw_ground_shadow(ctx, hx, 535, 42, 11, alpha=0.35)
        draw_human_articulated(ctx, hx, 476, t_local, walking=(26.5 < t_local < 30.0), head_tilt=0.14 * step_p, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 46, 11, alpha=0.36)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="sit", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.36)

    # Shot 4 (38 - 50s): Warm Rim-Lit Silhouette Profile
    elif t_local < 50.0:
        p = ease_in_out((t_local - 38.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.62 + p * 0.14, 1.62 + p * 0.14)
        ctx.translate(-670, -475)
        _draw_golden_bg(ctx, t_local, glow_strength=1.25)
        _draw_slack_leash(ctx, 585, 760)
        draw_ground_shadow(ctx, 585, 535, 44, 11, alpha=0.38)
        draw_human_articulated(ctx, 585, 476, t_local, walking=False, head_tilt=0.10, scale=1.0)
        draw_ground_shadow(ctx, 760, 540, 46, 11, alpha=0.38)
        draw_dog_articulated(ctx, 760, 512, t_local, mood="happy", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.34)

    # Shot 5 (50 - 60s): Ready to Walk Together
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        _draw_golden_bg(ctx, t_local, glow_strength=1.1)
        hx = lerp(585, 520, p)
        dx = lerp(760, 740, p)
        _draw_slack_leash(ctx, hx, dx)
        draw_ground_shadow(ctx, hx, 535, 42, 11, alpha=0.35)
        draw_human_articulated(ctx, hx, 476, t_local, walking=(t_local > 53.0), scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 46, 11, alpha=0.36)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        draw_vignette(ctx, strength=0.32)


if __name__ == "__main__":
    print("Building Chapter 6 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
