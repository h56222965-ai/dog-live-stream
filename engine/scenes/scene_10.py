"""
HE STOPPED. — Chapter 10 (9:00 - 10:00): REST (Warm Dim Interior Finale)
Closing front door, hanging the leash back, warm bedside lamp glow, moonlit
window, peaceful sleeping dog breathing, final pull-back & fade-out,
plus built-in 60s Stereo DSP soundtrack (`build_audio`).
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
# 1. CHAPTER 10 SOUND DESIGN (9:00 - 10:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch10.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(1010)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Warm quiet indoor room tone fading gently to silence at 60s
    room = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 120.0, "low")
    room /= (np.max(np.abs(room)) + 1e-6)
    _mix_in(mix, 0.0, room * _env(N_SAMPLES, 1.2, 6.0), gain=0.065, pan=0.0)

    # Front door closing softly at 1.2s
    dn = int(SR * 0.42)
    dt = np.linspace(0, 0.42, dn, endpoint=False, dtype=np.float32)
    thud = np.sin(2 * np.pi * (78 * np.exp(-12 * dt) + 32) * dt) * np.exp(-16 * dt)
    latch = _butter(rng.standard_normal(dn).astype(np.float32), [1400, 3900], "band") * np.exp(-52 * dt)
    _mix_in(mix, 1.2, thud * 0.8 + latch * 0.4, gain=0.30, pan=-0.2)

    # Leash unclipped and hung back on hook (5.2s & 27.5s)
    for jt in [5.2, 27.5]:
        jn = int(SR * 0.22)
        jtt = np.linspace(0, 0.22, jn, endpoint=False, dtype=np.float32)
        jingle = sum(np.sin(2 * np.pi * f * jtt) * np.exp(-(22 + i * 5) * jtt) for i, f in enumerate([2840, 3920, 5130])) / 3.0
        _mix_in(mix, jt, jingle, gain=0.09, pan=0.22)

    # Final resolving ambient chords (Cmaj9 -> warm low Cmaj drone)
    chords = [
        (3.0,  28.0, [130.81, 164.81, 196.0, 246.94], 420.0),
        (28.0, 30.0, [130.81, 196.0, 246.94], 360.0),
    ]
    for start_s, dur_s, freqs, bright in chords:
        n = int(SR * dur_s)
        t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
        pad = sum(np.sin(2 * np.pi * f * t) * 0.36 for f in freqs)
        pad = _butter(pad, bright, "low", order=2) * _env(n, 4.5, 6.5)
        _mix_in(mix, start_s, pad, gain=0.095, pan=0.0)

    # Soft wooden footsteps into bedroom (13.0..18.5s)
    for step_t in np.arange(13.0, 18.8, 1.15):
        fn = int(SR * 0.13)
        ft = np.linspace(0, 0.13, fn, endpoint=False, dtype=np.float32)
        thud = np.sin(2 * np.pi * 110 * ft) * np.exp(-34 * ft)
        scuff = _butter(rng.standard_normal(fn).astype(np.float32), [280, 1100], "band") * np.exp(-44 * ft)
        _mix_in(mix, step_t, thud * 0.65 + scuff * 0.35, gain=0.10, pan=0.0)

    mix = np.tanh(mix * 1.08)
    peak = np.max(np.abs(mix)) + 1e-6
    mix = (mix / peak) * 0.78
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out_wav


# ==============================================================================
# 2. SHARED WARM DIM INTERIOR WORLD
# ==============================================================================
def _draw_warm_room(ctx, t_local, lamp_dim=1.0):
    bg = cairo.LinearGradient(0, 0, 0, H)
    bg.add_color_stop_rgb(0.0, 0.015, 0.02, 0.05)
    bg.add_color_stop_rgb(1.0, 0.04, 0.025, 0.02)
    ctx.set_source(bg)
    ctx.rectangle(-160, -80, W + 320, H + 160)
    ctx.fill()

    # Moonlit window
    wx, wy, ww, wh = 120, 105, 320, 260
    ctx.set_source_rgb(0.03, 0.04, 0.07)
    ctx.rectangle(wx - 10, wy - 10, ww + 20, wh + 20)
    ctx.fill()
    sky = cairo.LinearGradient(wx, wy, wx, wy + wh)
    sky.add_color_stop_rgb(0.0, 0.02, 0.04, 0.09)
    sky.add_color_stop_rgb(1.0, 0.06, 0.09, 0.16)
    ctx.set_source(sky)
    ctx.rectangle(wx, wy, ww, wh)
    ctx.fill()
    # Stars through window
    for s in range(14):
        sx = wx + 22 + (s * 47) % (ww - 44)
        sy = wy + 18 + (s * 31) % (wh - 90)
        tw = 0.5 + 0.5 * math.sin(t_local * 1.4 + s)
        ctx.set_source_rgba(0.95, 0.97, 1.0, tw * 0.65)
        ctx.arc(sx, sy, 1.2, 0, 2 * math.pi)
        ctx.fill()
    # Crossbars
    ctx.set_source_rgb(0.03, 0.04, 0.07)
    ctx.rectangle(wx + ww / 2 - 4, wy, 8, wh)
    ctx.rectangle(wx, wy + wh / 2 - 4, ww, 8)
    ctx.fill()

    # Warm wooden floor
    fg = cairo.LinearGradient(0, 520, 0, H + 80)
    fg.add_color_stop_rgb(0.0, 0.10, 0.06, 0.04)
    fg.add_color_stop_rgb(1.0, 0.03, 0.02, 0.02)
    ctx.set_source(fg)
    ctx.rectangle(-160, 520, W + 320, 280)
    ctx.fill()

    # Soft bedside lamp glow
    lx, ly = 925, 395
    lg = cairo.RadialGradient(lx, ly, 10, lx, ly, 340)
    lg.add_color_stop_rgba(0.0, 1.0, 0.72, 0.30, 0.34 * lamp_dim)
    lg.add_color_stop_rgba(0.45, 0.85, 0.45, 0.14, 0.12 * lamp_dim)
    lg.add_color_stop_rgba(1.0, 0.85, 0.45, 0.14, 0.0)
    ctx.set_source(lg)
    ctx.arc(lx, ly, 340, 0, 2 * math.pi)
    ctx.fill()

    # Nightstand & warm lamp
    ctx.set_source_rgb(0.09, 0.06, 0.05)
    ctx.rectangle(880, 442, 92, 88)
    ctx.fill()
    ctx.set_source_rgb(0.22, 0.18, 0.14)
    ctx.rectangle(920, 412, 10, 30)
    ctx.fill()
    ctx.set_source_rgba(1.0, 0.82, 0.46, 0.75 * lamp_dim)
    ctx.move_to(902, 412)
    ctx.line_to(948, 412)
    ctx.line_to(940, 382)
    ctx.line_to(910, 382)
    ctx.close_path()
    ctx.fill()

    # Bed & soft rug
    ctx.set_source_rgb(0.14, 0.09, 0.08)
    ctx.save()
    ctx.translate(420, 542)
    ctx.scale(2.1, 0.32)
    ctx.arc(0, 0, 54, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()

    bx, by, bw = 540, 440, 320
    ctx.set_source_rgb(0.06, 0.05, 0.07)
    ctx.rectangle(bx, by + 35, bw, 57)
    ctx.fill()
    ctx.rectangle(bx + bw - 20, by - 50, 24, 142)
    ctx.fill()
    ctx.set_source_rgb(0.70, 0.66, 0.62)
    ctx.rectangle(bx + bw - 82, by + 17, 58, 25)
    ctx.fill()
    ctx.set_source_rgb(0.18, 0.14, 0.22)
    ctx.rectangle(bx, by + 22, bw - 84, 48)
    ctx.fill()


def _draw_resting_leash(ctx, hx, hy, t_local):
    sway = math.sin(t_local * 1.6) * max(0.2, 4.0 * math.exp(-max(0.0, t_local - 26.0) * 0.25))
    ctx.set_source_rgb(0.16, 0.10, 0.07)
    ctx.rectangle(hx - 26, hy - 16, 52, 32)
    ctx.fill()
    ctx.set_source_rgb(0.85, 0.68, 0.28)
    ctx.arc(hx, hy + 4, 6, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgb(0.76, 0.48, 0.22)
    ctx.set_line_width(6.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(hx, hy + 6)
    ctx.curve_to(hx - 14 + sway, hy + 55, hx + 16 + sway, hy + 90, hx + 4 + sway, hy + 128)
    ctx.stroke()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (9:00 - 10:00)
# ==============================================================================
def render_frame(ctx, t_local):
    lamp_dim = 1.0 - 0.65 * smoothstep(50.0, 59.5, t_local)

    # Shot 1 (0 - 12s): Back Home, Warm Room
    if t_local < 12.0:
        _draw_warm_room(ctx, t_local, lamp_dim=1.0)
        draw_ground_shadow(ctx, 420, 540, 44, 11, alpha=0.38)
        draw_dog_articulated(ctx, 420, 514, t_local, mood="calm", scale=1.0)
        draw_ground_shadow(ctx, 560, 535, 38, 11, alpha=0.35)
        draw_human_articulated(ctx, 560, 476, t_local, walking=False, scale=1.0)
        draw_vignette(ctx, strength=0.52)
        draw_chapter_title(ctx, "10. REST", "Home at last", t_local, dur=5.0, y_pos=115, size=38)

    # Shot 2 (12 - 26s): Wide Warm Bedroom Interior
    elif t_local < 26.0:
        p = ease_in_out((t_local - 12.0) / 14.0)
        hx = lerp(560, 680, p)
        _draw_warm_room(ctx, t_local, lamp_dim=1.0)
        draw_ground_shadow(ctx, 420, 540, 46, 11, alpha=0.40)
        draw_dog_articulated(ctx, 420, 514, t_local, mood="sleep", scale=1.0)
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.35)
        draw_human_articulated(ctx, hx, 476, t_local, walking=(t_local < 18.8), scale=1.0)
        draw_vignette(ctx, strength=0.54)

    # Shot 3 (26 - 38s): Close-Up on Leash Resting Back on Hook
    elif t_local < 38.0:
        p = ease_in_out((t_local - 26.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.48)
        ctx.scale(2.15 + p * 0.16, 2.15 + p * 0.16)
        ctx.translate(-640, -320)
        _draw_warm_room(ctx, t_local, lamp_dim=0.95)
        _draw_resting_leash(ctx, 640, 275, t_local)
        ctx.restore()
        draw_vignette(ctx, strength=0.55)

    # Shot 4 (38 - 50s): Low-Angle Close-Up on Dog Sleeping Peacefully
    elif t_local < 50.0:
        p = ease_in_out((t_local - 38.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(2.2 + p * 0.18, 2.2 + p * 0.18)
        ctx.translate(-420, -504)
        _draw_warm_room(ctx, t_local, lamp_dim=0.88)
        draw_dog_articulated(ctx, 420, 514, t_local, mood="sleep", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.56)

    # Shot 5 (50 - 60s): Slow Pull-Back & Final Fade to Black
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.10 - p * 0.10, 1.10 - p * 0.10)
        ctx.translate(-W * 0.5, -H * 0.5)
        _draw_warm_room(ctx, t_local, lamp_dim=lamp_dim)
        draw_ground_shadow(ctx, 420, 540, 46, 11, alpha=0.40)
        draw_dog_articulated(ctx, 420, 514, t_local, mood="sleep", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.60)
        draw_chapter_title(ctx, "HE STOPPED.", "Good night.", t_local - 50.0, dur=7.5, y_pos=155, size=48)

        if t_local > 56.0:
            fade = smoothstep(56.0, 60.0, t_local)
            ctx.set_source_rgba(0, 0, 0, fade)
            ctx.rectangle(0, 0, W, H)
            ctx.fill()


if __name__ == "__main__":
    print("Building Chapter 10 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
