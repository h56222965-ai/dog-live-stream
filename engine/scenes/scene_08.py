"""
HE STOPPED. — Chapter 8 (7:00 - 8:00): THE PARK (Deep Twilight Purple & Pink)
Includes park bench, swaying willow/park trees, emerging stars, crescent moon,
glowing fireflies, sleeping dog, 5 dynamic camera shots, and 60s Stereo DSP audio.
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
# 1. CHAPTER 8 SOUND DESIGN (7:00 - 8:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch08.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(808)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Gentle cool evening breeze through park trees
    wind = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 270.0, "low")
    wind /= (np.max(np.abs(wind)) + 1e-6)
    _mix_in(mix, 0.0, wind * _env(N_SAMPLES, 2.5, 2.0), gain=0.08, pan=-0.1)

    # Soft twilight chord progression (Dm9 -> Bbmaj7 -> Gm7)
    chords = [
        (0.0,  22.0, [146.83, 220.0, 261.63, 329.63], 580.0),
        (20.0, 22.0, [116.54, 174.61, 220.0, 293.66], 540.0),
        (40.0, 20.0, [98.0, 146.83, 174.61, 233.08], 500.0),
    ]
    for start_s, dur_s, freqs, bright in chords:
        n = int(SR * dur_s)
        t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
        pad = sum(np.sin(2 * np.pi * f * t) * 0.34 for f in freqs)
        pad = _butter(pad, bright, "low", order=2) * _env(n, 4.0, 4.0)
        _mix_in(mix, start_s, pad, gain=0.11, pan=0.0)

    # Subtle distant crickets emerging as night falls
    for ct in np.arange(16.0, 59.5, 2.6):
        _mix_in(mix, ct, _synth_cricket(0.085), gain=0.036, pan=rng.uniform(-0.75, 0.75))

    # Soft footsteps walking away from bench in Shot 5 (53.5..58.5s)
    for step_t in np.arange(53.5, 58.8, 0.92):
        fn = int(SR * 0.12)
        ft = np.linspace(0, 0.12, fn, endpoint=False, dtype=np.float32)
        body = np.sin(2 * np.pi * 92 * ft) * np.exp(-38 * ft)
        grit = _butter(rng.standard_normal(fn).astype(np.float32), [480, 2100], "band") * np.exp(-40 * ft)
        _mix_in(mix, step_t, body * 0.5 + grit * 0.5, gain=0.095, pan=0.05)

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
# 2. SHARED TWILIGHT PARK WORLD
# ==============================================================================
def _draw_twilight_park(ctx, t_local, sky_shift_y=0.0):
    p = smoothstep(0.0, 60.0, t_local)
    ctx.save()
    ctx.translate(0, sky_shift_y)

    # Deep Twilight Purple -> Pink -> Indigo sky
    sky_top = lerp_color((0.20, 0.08, 0.34), (0.06, 0.05, 0.14), p)
    sky_mid = lerp_color((0.46, 0.12, 0.44), (0.18, 0.08, 0.28), p)
    sky_bot = lerp_color((0.86, 0.18, 0.46), (0.34, 0.10, 0.26), p)
    sky = cairo.LinearGradient(0, -180, 0, 520)
    sky.add_color_stop_rgb(0.0, *sky_top)
    sky.add_color_stop_rgb(0.55, *sky_mid)
    sky.add_color_stop_rgb(1.0, *sky_bot)
    ctx.set_source(sky)
    ctx.rectangle(-160, -240, W + 320, 820)
    ctx.fill()

    # Twinkling stars emerging
    star_vis = smoothstep(4.0, 42.0, t_local)
    for s in range(36):
        sx = (s * 113 + 37) % W
        sy = -80 + ((s * 67) % 340)
        tw = 0.5 + 0.5 * math.sin(t_local * (1.8 + (s % 4) * 0.5) + s)
        ctx.set_source_rgba(1.0, 0.96, 1.0, star_vis * tw * 0.82)
        ctx.arc(sx, sy, 1.2 + (s % 3) * 0.7, 0, 2 * math.pi)
        ctx.fill()

    # Crescent moon
    mx, my = 960, 105
    moon_g = cairo.RadialGradient(mx, my, 12, mx, my, 95)
    moon_g.add_color_stop_rgba(0.0, 1.0, 0.97, 0.88, 0.45 * (0.4 + 0.6 * p))
    moon_g.add_color_stop_rgba(1.0, 1.0, 0.97, 0.88, 0.0)
    ctx.set_source(moon_g)
    ctx.arc(mx, my, 95, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgba(0.98, 0.95, 0.86, 0.85)
    ctx.arc(mx, my, 24, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgb(*sky_top)
    ctx.arc(mx + 10, my - 6, 22, 0, 2 * math.pi)
    ctx.fill()

    # Park trees silhouettes
    for tx, tr in [(160, 74), (360, 62), (960, 78), (1140, 68)]:
        sway = math.sin(t_local * 1.4 + tx) * 3.5
        ctx.set_source_rgb(0.08, 0.04, 0.14)
        ctx.rectangle(tx - 10, 390, 20, 130)
        ctx.fill()
        ctx.arc(tx + sway, 355, tr, 0, 2 * math.pi)
        ctx.fill()

    # Warm park lamppost
    lx = 815
    ctx.set_source_rgb(0.10, 0.08, 0.14)
    ctx.rectangle(lx, 300, 8, 220)
    ctx.fill()
    lg = cairo.RadialGradient(lx + 4, 300, 6, lx + 4, 300, 130)
    lg.add_color_stop_rgba(0.0, 1.0, 0.88, 0.45, 0.55)
    lg.add_color_stop_rgba(1.0, 1.0, 0.82, 0.35, 0.0)
    ctx.set_source(lg)
    ctx.arc(lx + 4, 300, 130, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgba(1.0, 0.94, 0.65, 0.96)
    ctx.arc(lx + 4, 300, 9, 0, 2 * math.pi)
    ctx.fill()

    # Grass ground
    gg = cairo.LinearGradient(0, 520, 0, H + 80)
    gg.add_color_stop_rgb(0.0, 0.12, 0.06, 0.18)
    gg.add_color_stop_rgb(1.0, 0.05, 0.03, 0.09)
    ctx.set_source(gg)
    ctx.rectangle(-160, 520, W + 320, 280)
    ctx.fill()

    # Wooden park bench
    bx, by = 540, 456
    draw_ground_shadow(ctx, bx + 95, 536, 118, 16, alpha=0.45)
    ctx.set_source_rgb(0.18, 0.10, 0.12)
    ctx.rectangle(bx, by, 190, 16)
    ctx.rectangle(bx, by + 24, 190, 14)
    ctx.rectangle(bx + 12, by + 38, 10, 42)
    ctx.rectangle(bx + 168, by + 38, 10, 42)
    ctx.fill()

    # Glowing fireflies floating gently around park
    for f in range(18):
        fx = 220 + ((f * 73 + math.sin(t_local * 0.9 + f) * 42) % 840)
        fy = 310 + ((f * 41 + math.cos(t_local * 1.1 + f) * 28) % 210)
        pulse = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(t_local * 2.8 + f * 1.7))
        ctx.set_source_rgba(1.0, 0.92, 0.45, pulse * 0.72)
        ctx.arc(fx, fy, 2.2 + (f % 2), 0, 2 * math.pi)
        ctx.fill()

    ctx.restore()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (7:00 - 8:00)
# ==============================================================================
def render_frame(ctx, t_local):
    # Shot 1 (0 - 12s): Twilight Wide Establishing Shot
    if t_local < 12.0:
        _draw_twilight_park(ctx, t_local)
        draw_ground_shadow(ctx, 635, 535, 42, 11, alpha=0.38)
        draw_human_articulated(ctx, 635, 474, t_local, walking=False, head_tilt=0.05, scale=0.98)
        draw_ground_shadow(ctx, 735, 540, 46, 11, alpha=0.40)
        draw_dog_articulated(ctx, 735, 514, t_local, mood="sleep", scale=1.0)
        draw_vignette(ctx, strength=0.42)
        draw_chapter_title(ctx, "8. THE PARK", "Quiet twilight", t_local, dur=5.0, y_pos=115, size=38)

    # Shot 2 (12 - 26s): Slow Push-In on Bench
    elif t_local < 26.0:
        p = ease_in_out((t_local - 12.0) / 14.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.42 + p * 0.22, 1.42 + p * 0.22)
        ctx.translate(-680, -478)
        _draw_twilight_park(ctx, t_local)
        draw_human_articulated(ctx, 635, 474, t_local, walking=False, head_tilt=0.08, scale=0.98)
        draw_dog_articulated(ctx, 735, 514, t_local, mood="sleep", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.44)

    # Shot 3 (26 - 38s): Low-Angle Close-up on Peaceful Dog & Fireflies
    elif t_local < 38.0:
        p = ease_in_out((t_local - 26.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(2.15 + p * 0.16, 2.15 + p * 0.16)
        ctx.translate(-735, -502)
        _draw_twilight_park(ctx, t_local)
        draw_dog_articulated(ctx, 735, 514, t_local, mood="sleep", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.48)

    # Shot 4 (38 - 50s): Sky Tilt-Up — Stars & Crescent Moon
    elif t_local < 50.0:
        p = ease_in_out((t_local - 38.0) / 12.0)
        _draw_twilight_park(ctx, t_local, sky_shift_y=lerp(0.0, 145.0, p))
        draw_vignette(ctx, strength=0.42)

    # Shot 5 (50 - 60s): Pull-Back — Standing Up & Heading Home
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        hx = lerp(635, 760, p)
        dx = lerp(735, 865, p)
        _draw_twilight_park(ctx, t_local)
        draw_ground_shadow(ctx, hx, 535, 42, 11, alpha=0.38)
        draw_human_articulated(ctx, hx, 476, t_local, walking=(t_local > 53.0), scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 46, 11, alpha=0.40)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        draw_vignette(ctx, strength=0.46)


if __name__ == "__main__":
    print("Building Chapter 8 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
