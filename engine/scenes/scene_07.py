"""
HE STOPPED. — Chapter 7 (6:00 - 7:00): IN SYNC (Rich Sunset Gold Edition)
Full procedural parallax world + sunset silhouettes + emerging streetlights +
birds + floating golden dust + 5 dynamic camera shots + 60s Stereo DSP audio.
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
# 1. CHAPTER 7 SOUND DESIGN (6:00 - 7:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch07.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(707)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Warm evening breeze
    wind = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 360.0, "low")
    wind /= (np.max(np.abs(wind)) + 1e-6)
    _mix_in(mix, 0.0, wind * _env(N_SAMPLES, 2.0, 2.0), gain=0.085, pan=0.0)

    # Rich Sunset Gold chord progression (Fmaj7 -> Cmaj7 -> Dm9 -> Am7)
    chords = [
        (0.0,  16.0, [174.61, 220.0, 261.63, 329.63], 920.0),
        (15.0, 16.0, [130.81, 164.81, 196.0, 246.94], 880.0),
        (30.0, 16.0, [146.83, 220.0, 261.63, 329.63], 820.0),
        (45.0, 15.0, [110.0, 164.81, 196.0, 261.63], 760.0),
    ]
    for start_s, dur_s, freqs, bright in chords:
        n = int(SR * dur_s)
        t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
        pad = np.zeros_like(t)
        for f in freqs:
            pad += np.sin(2 * np.pi * (f * 0.998) * t) * 0.30
            pad += np.sin(2 * np.pi * f * t) * 0.42
            pad += np.sin(2 * np.pi * (f * 1.002) * t) * 0.30
        pad = _butter(pad, bright, "low", order=2) * _env(n, 3.0, 3.5)
        _mix_in(mix, start_s, pad, gain=0.115, pan=0.0)

    # Calm synchronized footsteps (steady 0.85s rhythm matching the walk)
    for step_t in np.arange(0.4, 59.5, 0.85):
        fn = int(SR * 0.12)
        ft = np.linspace(0, 0.12, fn, endpoint=False, dtype=np.float32)
        body = np.sin(2 * np.pi * 94 * ft) * np.exp(-38 * ft)
        grit = _butter(rng.standard_normal(fn).astype(np.float32), [520, 2400], "band") * np.exp(-40 * ft)
        _mix_in(mix, step_t, body * 0.48 + grit * 0.52, gain=0.11, pan=0.03 * math.sin(step_t))

    # Soft distant evening birds flying home (first 40s)
    for bt in [5.2, 13.8, 22.4, 31.1, 38.6]:
        bn = int(SR * 0.16)
        btt = np.linspace(0, 0.16, bn, endpoint=False, dtype=np.float32)
        chirp = np.sin(2 * np.pi * (2400 + 600 * np.sin(2 * np.pi * 10 * btt)) * btt) * _env(bn, 0.03, 0.06)
        _mix_in(mix, bt, chirp, gain=0.025, pan=rng.uniform(-0.65, 0.65))

    mix = np.tanh(mix * 1.12)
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
# 2. SHARED SUNSET PARALLAX WORLD
# ==============================================================================
def _draw_sunset_world(ctx, t_local, scroll_x):
    p = smoothstep(0.0, 60.0, t_local)

    # Rich Sunset Gold -> Deep Twilight sky
    sky_top = lerp_color((0.18, 0.11, 0.28), (0.12, 0.11, 0.29), p)
    sky_mid = lerp_color((0.72, 0.30, 0.08), (0.46, 0.16, 0.32), p)
    sky_bot = lerp_color((0.97, 0.64, 0.14), (0.86, 0.42, 0.18), p)
    sky = cairo.LinearGradient(0, 0, 0, 520)
    sky.add_color_stop_rgb(0.0, *sky_top)
    sky.add_color_stop_rgb(0.55, *sky_mid)
    sky.add_color_stop_rgb(1.0, *sky_bot)
    ctx.set_source(sky)
    ctx.rectangle(-160, -80, W + 320, 620)
    ctx.fill()

    # Large low setting sun
    sx, sy = 640, lerp(360, 445, p)
    sg = cairo.RadialGradient(sx, sy, 26, sx, sy, 320)
    sg.add_color_stop_rgba(0.0, 1.0, 0.94, 0.68, 0.95)
    sg.add_color_stop_rgba(0.32, 0.98, 0.56, 0.14, 0.48)
    sg.add_color_stop_rgba(1.0, 0.98, 0.42, 0.08, 0.0)
    ctx.set_source(sg)
    ctx.arc(sx, sy, 320, 0, 2 * math.pi)
    ctx.fill()

    # Silhouette birds flying gently across sunset
    ctx.set_source_rgba(0.16, 0.08, 0.14, 0.65)
    ctx.set_line_width(2.0)
    for b in range(5):
        bx = ((b * 180 + t_local * 38) % (W + 220)) - 110
        by = 120 + (b % 3) * 34 + math.sin(t_local * 2.5 + b) * 8
        flap = math.sin(t_local * 7.5 + b * 1.4) * 5
        ctx.move_to(bx - 10, by - flap)
        ctx.curve_to(bx - 4, by - 4, bx, by, bx, by)
        ctx.curve_to(bx, by, bx + 4, by - 4, bx + 10, by - flap)
        ctx.stroke()

    # Far parallax city skyline
    for i in range(-1, 14):
        bx = i * 118 - (scroll_x * 0.25) % 118
        bh = 115 + ((i * 53) % 110)
        ctx.set_source_rgba(0.16, 0.09, 0.14, 0.78)
        ctx.rectangle(bx, 520 - bh, 108, bh)
        ctx.fill()

    # Midground trees & emerging streetlights
    lamp_glow = smoothstep(28.0, 58.0, t_local)
    for i in range(-1, 8):
        tx = i * 240 - (scroll_x * 0.65) % 240
        # Park tree silhouette
        ctx.set_source_rgb(0.12, 0.07, 0.10)
        ctx.rectangle(tx + 36, 405, 16, 115)
        ctx.fill()
        ctx.arc(tx + 44, 382, 46, 0, 2 * math.pi)
        ctx.fill()

        # Streetlight pole turning on gradually
        px = tx + 150
        ctx.set_source_rgb(0.14, 0.12, 0.16)
        ctx.rectangle(px, 315, 7, 205)
        ctx.fill()
        ctx.set_source_rgba(1.0, 0.86, 0.36, 0.35 + 0.65 * lamp_glow)
        ctx.arc(px + 3.5, 315, 8, 0, 2 * math.pi)
        ctx.fill()
        if lamp_glow > 0.05:
            lg = cairo.RadialGradient(px + 3.5, 315, 6, px + 3.5, 315, 110)
            lg.add_color_stop_rgba(0.0, 1.0, 0.84, 0.32, 0.36 * lamp_glow)
            lg.add_color_stop_rgba(1.0, 1.0, 0.84, 0.32, 0.0)
            ctx.set_source(lg)
            ctx.arc(px + 3.5, 315, 110, 0, 2 * math.pi)
            ctx.fill()

    # Warm lit sunset pavement
    road_g = cairo.LinearGradient(0, 520, 0, H + 80)
    road_g.add_color_stop_rgb(0.0, 0.28, 0.14, 0.12)
    road_g.add_color_stop_rgb(1.0, 0.10, 0.06, 0.08)
    ctx.set_source(road_g)
    ctx.rectangle(-160, 520, W + 320, 280)
    ctx.fill()

    # Pavement seams
    ctx.set_source_rgba(0.0, 0.0, 0.0, 0.28)
    ctx.set_line_width(2.0)
    for i in range(-2, 16):
        lx = i * 115 - (scroll_x * 1.0) % 115
        ctx.move_to(lx, 520)
        ctx.line_to(lx - 52, H + 40)
        ctx.stroke()

    # Floating golden dust motes
    for m in range(28):
        mx = ((m * 93 - scroll_x * 0.4) % (W + 80)) - 40
        my = 160 + ((m * 57 - t_local * 10) % 360)
        alpha = 0.16 + 0.14 * math.sin(t_local * 1.4 + m)
        ctx.set_source_rgba(1.0, 0.86, 0.48, alpha)
        ctx.arc(mx, my, 1.5 + (m % 2) * 0.9, 0, 2 * math.pi)
        ctx.fill()


def _draw_synced_leash(ctx, hx, dx, t_local):
    sway = math.sin(t_local * 6.0) * 5.0
    ctx.set_source_rgba(0.98, 0.84, 0.48, 0.95)
    ctx.set_line_width(3.0)
    ctx.move_to(hx + 16, 456)
    ctx.curve_to(
        (hx + dx) * 0.5, 505 + sway,
        (hx + dx) * 0.5, 520 + sway,
        dx + 10, 498,
    )
    ctx.stroke()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (6:00 - 7:00)
# ==============================================================================
def render_frame(ctx, t_local):
    scroll_x = t_local * 135.0
    hx, dx = 520, 740

    # Shot 1 (0 - 12s): Wide Sunset Dolly Shot
    if t_local < 12.0:
        _draw_sunset_world(ctx, t_local, scroll_x)
        _draw_synced_leash(ctx, hx, dx, t_local)
        draw_ground_shadow(ctx, hx, 535, 52, 12, alpha=0.38)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 56, 12, alpha=0.38)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)
        draw_vignette(ctx, strength=0.32)
        draw_chapter_title(ctx, "7. IN SYNC", "Walking together", t_local, dur=5.0, y_pos=115, size=38)

    # Shot 2 (12 - 26s): Low-Angle Synchronized Stride
    elif t_local < 26.0:
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.82, 1.82)
        ctx.translate(-630, -514)
        _draw_sunset_world(ctx, t_local, scroll_x)
        _draw_synced_leash(ctx, hx, dx, t_local)
        draw_ground_shadow(ctx, hx, 535, 54, 12, alpha=0.40)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 58, 12, alpha=0.40)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.34)

    # Shot 3 (26 - 38s): Close-Up on Slack Leash Swaying Gently
    elif t_local < 38.0:
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(2.15, 2.15)
        ctx.translate(-630, -488)
        _draw_sunset_world(ctx, t_local, scroll_x)
        _draw_synced_leash(ctx, hx, dx, t_local)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.36)

    # Shot 4 (38 - 50s): Side Silhouette Against Setting Sun & Streetlights
    elif t_local < 50.0:
        p = ease_in_out((t_local - 38.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.38 + p * 0.14, 1.38 + p * 0.14)
        ctx.translate(-630, -468)
        _draw_sunset_world(ctx, t_local, scroll_x)
        _draw_synced_leash(ctx, hx, dx, t_local)
        draw_ground_shadow(ctx, hx, 535, 56, 12, alpha=0.42)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 58, 12, alpha=0.42)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.36)

    # Shot 5 (50 - 60s): Wide Pull-Back Toward Park Gates
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.12 - p * 0.12, 1.12 - p * 0.12)
        ctx.translate(-W * 0.5, -H * 0.5)
        _draw_sunset_world(ctx, t_local, scroll_x)
        _draw_synced_leash(ctx, hx, dx, t_local)
        draw_ground_shadow(ctx, hx, 535, 52, 12, alpha=0.38)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 56, 12, alpha=0.38)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.38)


if __name__ == "__main__":
    print("Building Chapter 7 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
