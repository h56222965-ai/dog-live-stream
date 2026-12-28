"""
HE STOPPED. — Chapter 9 (8:00 - 9:00): WALKING HOME (Cinematic Night Streetlights)
Deep night indigo/black sky, volumetric golden streetlight cones, wet asphalt
reflections, elongated shadows, approaching warm home window, 5 dynamic camera
shots, and built-in 60s Stereo DSP soundtrack (`build_audio`).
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
# 1. CHAPTER 9 SOUND DESIGN (8:00 - 9:00, 44.1 kHz Stereo WAV)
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


def _synth_cricket(dur_sec=0.08):
    t = np.linspace(0, dur_sec, int(SR * dur_sec), endpoint=False, dtype=np.float32)
    carrier = np.sin(2 * np.pi * 4300 * t)
    mod = 0.5 * (1.0 + np.sin(2 * np.pi * 48 * t))
    return (carrier * mod * _env(len(t), 0.01, 0.02)).astype(np.float32)


def build_audio(out_wav="output/audio_ch09.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(909)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Cool quiet night air
    wind = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 235.0, "low")
    wind /= (np.max(np.abs(wind)) + 1e-6)
    _mix_in(mix, 0.0, wind * _env(N_SAMPLES, 2.0, 2.0), gain=0.072, pan=0.0)

    # Subtle peaceful night crickets across stereo field
    for ct in np.arange(0.8, 59.5, 2.1):
        _mix_in(mix, ct, _synth_cricket(0.08), gain=0.042, pan=rng.uniform(-0.8, 0.8))

    # Warm gentle night pad (Cmaj9 -> Am9 -> Fmaj7 resolving home)
    chords = [
        (0.0,  22.0, [130.81, 164.81, 196.0, 246.94], 490.0),
        (20.0, 22.0, [110.0, 164.81, 196.0, 246.94], 460.0),
        (40.0, 20.0, [130.81, 174.61, 220.0, 261.63], 420.0),
    ]
    for start_s, dur_s, freqs, bright in chords:
        n = int(SR * dur_s)
        t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
        pad = sum(np.sin(2 * np.pi * f * t) * 0.34 for f in freqs)
        pad = _butter(pad, bright, "low", order=2) * _env(n, 4.0, 4.0)
        _mix_in(mix, start_s, pad, gain=0.095, pan=0.0)

    # Slow steady footsteps returning home (0.94s interval)
    for step_t in np.arange(0.8, 58.2, 0.94):
        fn = int(SR * 0.12)
        ft = np.linspace(0, 0.12, fn, endpoint=False, dtype=np.float32)
        body = np.sin(2 * np.pi * 92 * ft) * np.exp(-38 * ft)
        grit = _butter(rng.standard_normal(fn).astype(np.float32), [500, 2200], "band") * np.exp(-40 * ft)
        _mix_in(mix, step_t, body * 0.5 + grit * 0.5, gain=0.105, pan=0.04)

    # Subtle key/porch step sound right near the end (58.6s)
    kn = int(SR * 0.18)
    kt = np.linspace(0, 0.18, kn, endpoint=False, dtype=np.float32)
    keys = sum(np.sin(2 * np.pi * f * kt) * np.exp(-(24 + i * 5) * kt) for i, f in enumerate([2780, 3860, 5020])) / 3.0
    _mix_in(mix, 58.6, keys, gain=0.09, pan=0.12)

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
# 2. SHARED NIGHT STREETLIGHT WORLD
# ==============================================================================
def _draw_night_world(ctx, t_local, scroll_x, show_home=0.0):
    # Deep night sky
    sky = cairo.LinearGradient(0, 0, 0, 520)
    sky.add_color_stop_rgb(0.0, 0.025, 0.035, 0.075)
    sky.add_color_stop_rgb(1.0, 0.055, 0.075, 0.13)
    ctx.set_source(sky)
    ctx.rectangle(-160, -80, W + 320, 620)
    ctx.fill()

    # Twinkling stars
    for s in range(38):
        sx = (s * 107 + 19) % W
        sy = 24 + ((s * 61) % 240)
        tw = 0.5 + 0.5 * math.sin(t_local * (1.5 + (s % 4) * 0.4) + s)
        ctx.set_source_rgba(0.95, 0.97, 1.0, tw * 0.72)
        ctx.arc(sx, sy, 1.1 + (s % 2) * 0.8, 0, 2 * math.pi)
        ctx.fill()

    # Distant quiet houses with occasional warm windows
    for i in range(-1, 10):
        bx = i * 190 - (scroll_x * 0.35) % 190
        bh = 110 + ((i * 41) % 75)
        ctx.set_source_rgb(0.035, 0.045, 0.085)
        ctx.rectangle(bx, 520 - bh, 155, bh)
        ctx.fill()
        # Roof
        ctx.move_to(bx - 10, 520 - bh)
        ctx.line_to(bx + 77, 520 - bh - 42)
        ctx.line_to(bx + 165, 520 - bh)
        ctx.close_path()
        ctx.fill()
        # Warm window glow
        if i % 2 == 0:
            ctx.set_source_rgba(1.0, 0.82, 0.38, 0.48)
            ctx.rectangle(bx + 42, 520 - bh + 30, 28, 34)
            ctx.fill()

    # Streetlights with volumetric cones & asphalt reflections
    for i in range(-1, 6):
        px = i * 320 - (scroll_x * 0.9) % 320 + 160
        # Pole
        ctx.set_source_rgb(0.08, 0.09, 0.13)
        ctx.rectangle(px, 240, 8, 280)
        ctx.fill()
        # Volumetric yellow light cone
        cone = cairo.LinearGradient(px + 4, 240, px + 4, 540)
        cone.add_color_stop_rgba(0.0, 0.98, 0.82, 0.25, 0.30)
        cone.add_color_stop_rgba(1.0, 0.98, 0.82, 0.25, 0.0)
        ctx.set_source(cone)
        ctx.move_to(px - 8, 245)
        ctx.line_to(px + 16, 245)
        ctx.line_to(px + 145, 545)
        ctx.line_to(px - 135, 545)
        ctx.close_path()
        ctx.fill()
        # Lamp bulb halo
        bulb = cairo.RadialGradient(px + 4, 242, 4, px + 4, 242, 58)
        bulb.add_color_stop_rgba(0.0, 1.0, 0.95, 0.65, 0.90)
        bulb.add_color_stop_rgba(1.0, 1.0, 0.84, 0.25, 0.0)
        ctx.set_source(bulb)
        ctx.arc(px + 4, 242, 58, 0, 2 * math.pi)
        ctx.fill()
        # Warm puddle reflection on asphalt
        ctx.set_source_rgba(0.98, 0.82, 0.28, 0.16)
        ctx.save()
        ctx.translate(px + 4, 558)
        ctx.scale(2.6, 0.32)
        ctx.arc(0, 0, 42, 0, 2 * math.pi)
        ctx.fill()
        ctx.restore()

    # Approaching home in Shot 5
    if show_home > 0.01:
        hx = lerp(W + 180, 920, show_home)
        ctx.set_source_rgb(0.05, 0.055, 0.095)
        ctx.rectangle(hx, 315, 250, 205)
        ctx.fill()
        # Pitched roof
        ctx.move_to(hx - 18, 315)
        ctx.line_to(hx + 125, 235)
        ctx.line_to(hx + 268, 315)
        ctx.close_path()
        ctx.fill()
        # Warm glowing porch window
        wg = cairo.RadialGradient(hx + 80, 405, 10, hx + 80, 405, 120)
        wg.add_color_stop_rgba(0.0, 1.0, 0.84, 0.42, 0.55)
        wg.add_color_stop_rgba(1.0, 1.0, 0.84, 0.42, 0.0)
        ctx.set_source(wg)
        ctx.arc(hx + 80, 405, 120, 0, 2 * math.pi)
        ctx.fill()
        ctx.set_source_rgba(1.0, 0.86, 0.46, 0.92)
        ctx.rectangle(hx + 52, 380, 56, 52)
        ctx.fill()
        # Front door
        ctx.set_source_rgb(0.18, 0.11, 0.08)
        ctx.rectangle(hx + 150, 405, 58, 115)
        ctx.fill()

    # Dark asphalt sidewalk & road
    road_g = cairo.LinearGradient(0, 520, 0, H + 80)
    road_g.add_color_stop_rgb(0.0, 0.065, 0.075, 0.11)
    road_g.add_color_stop_rgb(1.0, 0.025, 0.03, 0.05)
    ctx.set_source(road_g)
    ctx.rectangle(-160, 520, W + 320, 280)
    ctx.fill()


def _draw_leash(ctx, hx, dx, t_local):
    sway = math.sin(t_local * 5.2) * 4.0
    ctx.set_source_rgba(0.95, 0.82, 0.45, 0.90)
    ctx.set_line_width(3.0)
    ctx.move_to(hx + 16, 456)
    ctx.curve_to((hx + dx) * 0.5, 505 + sway, (hx + dx) * 0.5, 520 + sway, dx + 10, 498)
    ctx.stroke()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (8:00 - 9:00)
# ==============================================================================
def render_frame(ctx, t_local):
    scroll_x = t_local * 112.0
    hx, dx = 520, 740

    # Shot 1 (0 - 12s): Night Wide Tracking Shot
    if t_local < 12.0:
        _draw_night_world(ctx, t_local, scroll_x)
        _draw_leash(ctx, hx, dx, t_local)
        draw_ground_shadow(ctx, hx, 535, 56, 12, alpha=0.45)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 58, 12, alpha=0.45)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        draw_vignette(ctx, strength=0.48)
        draw_chapter_title(ctx, "9. WALKING HOME", "Beneath the streetlights", t_local, dur=5.0, y_pos=115, size=38)

    # Shot 2 (12 - 26s): Passing Through Streetlight Pool
    elif t_local < 26.0:
        p = ease_in_out((t_local - 12.0) / 14.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.32 + p * 0.14, 1.32 + p * 0.14)
        ctx.translate(-630, -458)
        _draw_night_world(ctx, t_local, scroll_x)
        _draw_leash(ctx, hx, dx, t_local)
        draw_ground_shadow(ctx, hx, 535, 56, 12, alpha=0.46)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 58, 12, alpha=0.46)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.50)

    # Shot 3 (26 - 38s): Low-Angle Long Shadows & Wet Asphalt Reflections
    elif t_local < 38.0:
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.85, 1.85)
        ctx.translate(-630, -522)
        _draw_night_world(ctx, t_local, scroll_x)
        _draw_leash(ctx, hx, dx, t_local)
        draw_ground_shadow(ctx, hx, 535, 68, 13, alpha=0.52)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 68, 13, alpha=0.52)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.52)

    # Shot 4 (38 - 50s): Warm Side Close-Up — Quiet Companionship
    elif t_local < 50.0:
        p = ease_in_out((t_local - 38.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.52 + p * 0.12, 1.52 + p * 0.12)
        ctx.translate(-630, -474)
        _draw_night_world(ctx, t_local, scroll_x)
        _draw_leash(ctx, hx, dx, t_local)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.50)

    # Shot 5 (50 - 60s): Approach Home
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        _draw_night_world(ctx, t_local, scroll_x * (1.0 - p * 0.65), show_home=p)
        hx2 = lerp(520, 680, p)
        dx2 = lerp(740, 845, p)
        _draw_leash(ctx, hx2, dx2, t_local)
        draw_ground_shadow(ctx, hx2, 535, 52, 12, alpha=0.45)
        draw_human_articulated(ctx, hx2, 476, t_local, walking=(t_local < 58.6), scale=1.0)
        draw_ground_shadow(ctx, dx2, 540, 56, 12, alpha=0.45)
        draw_dog_articulated(ctx, dx2, 512, t_local, mood="calm", scale=1.0)
        draw_vignette(ctx, strength=0.46)


if __name__ == "__main__":
    print("Building Chapter 9 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
