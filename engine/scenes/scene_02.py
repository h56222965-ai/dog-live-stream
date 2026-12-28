"""
HE STOPPED. — Chapter 2 (1:00 - 2:00): THE LEASH (Cinematic Multi-Shot Edition)
Soft Morning Amber color grading with 5 dynamic camera shots:
  Shot 1 (00-12s): Macro Close-up on steaming morning coffee cup
  Shot 2 (12-26s): Wide Hallway/Kitchen Pan (morning light, walking, dog following)
  Shot 3 (26-38s): Close-up on the leash hook (picking up the leather leash & clasp)
  Shot 4 (38-50s): Low-Angle Shot on excited dog bouncing as leash is clipped on
  Shot 5 (50-60s): Tracking Shot toward the front door opening to crisp daylight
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
# 1. CHAPTER 2 SOUND DESIGN (1:00 - 2:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch02.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(202)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Warm indoor room tone
    room = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 180.0, "low")
    room /= (np.max(np.abs(room)) + 1e-6)
    _mix_in(mix, 0.0, room * _env(N_SAMPLES, 1.5, 1.5), gain=0.075, pan=0.0)

    # Shot 1: Subtle coffee pouring & gentle ceramic clink
    pour_n = int(SR * 4.5)
    pour = _butter(rng.standard_normal(pour_n).astype(np.float32), [600.0, 2600.0], "band")
    _mix_in(mix, 1.5, pour * _env(pour_n, 0.6, 1.0), gain=0.06, pan=-0.15)
    # Ceramic mug set down (8.2s)
    cn = int(SR * 0.14)
    ct = np.linspace(0, 0.14, cn, endpoint=False, dtype=np.float32)
    clink = (np.sin(2 * np.pi * 1120 * ct) * 0.5 + np.sin(2 * np.pi * 2480 * ct) * 0.3) * np.exp(-32 * ct)
    _mix_in(mix, 8.2, clink, gain=0.14, pan=-0.15)

    # Warm morning chord progression (Fmaj7 -> Am7)
    p1 = int(SR * 30.0)
    pt1 = np.linspace(0, 30.0, p1, endpoint=False, dtype=np.float32)
    pad1 = sum(np.sin(2 * np.pi * f * pt1) * 0.38 for f in [174.61, 220.0, 261.63, 329.63])
    pad1 = _butter(pad1, 680.0, "low", order=2) * _env(p1, 3.0, 3.5)
    _mix_in(mix, 0.0, pad1, gain=0.10, pan=0.0)

    p2 = int(SR * 30.0)
    pt2 = np.linspace(0, 30.0, p2, endpoint=False, dtype=np.float32)
    pad2 = sum(np.sin(2 * np.pi * f * pt2) * 0.38 for f in [220.0, 261.63, 329.63, 392.0])
    pad2 = _butter(pad2, 740.0, "low", order=2) * _env(p2, 3.0, 3.5)
    _mix_in(mix, 28.0, pad2, gain=0.10, pan=0.0)

    # Shot 2 & 5: Wooden footsteps walking through hallway
    for step_t in list(np.arange(13.0, 25.0, 0.88)) + list(np.arange(50.5, 56.5, 0.78)):
        fn = int(SR * 0.13)
        ft = np.linspace(0, 0.13, fn, endpoint=False, dtype=np.float32)
        thud = np.sin(2 * np.pi * 118 * ft) * np.exp(-34 * ft)
        scuff = _butter(rng.standard_normal(fn).astype(np.float32), [300, 1250], "band") * np.exp(-44 * ft)
        _mix_in(mix, step_t, thud * 0.65 + scuff * 0.35, gain=0.14, pan=rng.uniform(-0.2, 0.2))

    # Shot 3 & 4: Metallic leash jingle & clasp snap
    for jt in [28.0, 28.5, 31.4, 39.2, 41.0, 44.5, 44.8]:
        jn = int(SR * 0.22)
        jtt = np.linspace(0, 0.22, jn, endpoint=False, dtype=np.float32)
        jingle = sum(np.sin(2 * np.pi * f * jtt) * np.exp(-(20 + i * 5) * jtt) for i, f in enumerate([2840, 3920, 5130])) / 3.0
        _mix_in(mix, jt, jingle, gain=0.13, pan=0.22)

    # Front door latch opening at 56.5s
    dn = int(SR * 0.38)
    dt = np.linspace(0, 0.38, dn, endpoint=False, dtype=np.float32)
    thud = np.sin(2 * np.pi * (82 * np.exp(-12 * dt) + 34) * dt) * np.exp(-16 * dt)
    latch = _butter(rng.standard_normal(dn).astype(np.float32), [1500, 4200], "band") * np.exp(-52 * dt)
    _mix_in(mix, 56.5, thud * 0.8 + latch * 0.45, gain=0.35, pan=0.05)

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
# 2. SHARED HALLWAY / KITCHEN PROPS & TEXTURES
# ==============================================================================
def _draw_hallway_bg(ctx, t_local):
    amber_p = smoothstep(0.0, 56.0, t_local)
    wall_top = lerp_color((0.10, 0.12, 0.18), (0.20, 0.16, 0.13), amber_p)
    wall_bot = lerp_color((0.06, 0.07, 0.11), (0.12, 0.09, 0.08), amber_p)
    bg = cairo.LinearGradient(0, 0, 0, H)
    bg.add_color_stop_rgb(0.0, *wall_top)
    bg.add_color_stop_rgb(1.0, *wall_bot)
    ctx.set_source(bg)
    ctx.rectangle(-160, -80, W + 320, H + 160)
    ctx.fill()

    # Warm morning wallpaper stripes
    ctx.set_source_rgba(1.0, 0.85, 0.55, 0.025)
    ctx.set_line_width(2.0)
    for x in range(-140, W + 160, 48):
        ctx.move_to(x, -80)
        ctx.line_to(x, 520)
        ctx.stroke()

    # Warm wood floor
    floor_y = 520
    fg = cairo.LinearGradient(0, floor_y, 0, H + 80)
    fg.add_color_stop_rgb(0.0, 0.18, 0.12, 0.08)
    fg.add_color_stop_rgb(1.0, 0.07, 0.05, 0.04)
    ctx.set_source(fg)
    ctx.rectangle(-160, floor_y, W + 320, H - floor_y + 120)
    ctx.fill()

    ctx.set_line_width(1.6)
    for px in range(-200, W + 260, 110):
        ctx.set_source_rgba(0.0, 0.0, 0.0, 0.30)
        ctx.move_to(px, floor_y)
        ctx.line_to(px - 95, H + 60)
        ctx.stroke()


def _draw_coffee_cup(ctx, cx, cy, t_local, scale=1.0):
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(scale, scale)

    # Countertop surface
    ctx.set_source_rgb(0.24, 0.17, 0.12)
    ctx.rectangle(-160, 34, 320, 40)
    ctx.fill()

    # Cup shadow
    draw_ground_shadow(ctx, 4, 35, 36, 9, alpha=0.4)

    # Ceramic handle
    ctx.set_source_rgb(0.86, 0.84, 0.80)
    ctx.set_line_width(7)
    ctx.arc(28, 4, 14, -math.pi * 0.45, math.pi * 0.45)
    ctx.stroke()

    # Cup body
    ctx.rectangle(-28, -22, 56, 56)
    ctx.fill()

    # Coffee rim
    ctx.set_source_rgb(0.18, 0.09, 0.04)
    ctx.save()
    ctx.scale(1.0, 0.25)
    ctx.arc(0, -88, 25, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()

    # Animated steam curls
    ctx.set_line_width(3.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for i in range(3):
        phase = t_local * 1.8 + i * 2.1
        sy_off = (phase % 3.0) * 24.0
        alpha = max(0.0, 0.35 * (1.0 - (sy_off / 72.0)))
        ctx.set_source_rgba(1.0, 0.96, 0.88, alpha)
        sx = (i - 1) * 14
        sway = math.sin(phase * 2.2) * 8.0
        ctx.move_to(sx, -28 - sy_off)
        ctx.curve_to(sx + sway, -44 - sy_off, sx - sway, -60 - sy_off, sx, -76 - sy_off)
        ctx.stroke()

    ctx.restore()


def _draw_leash_hook(ctx, hx, hy, t_local, grabbed=False):
    ctx.save()
    ctx.translate(hx, hy)
    # Wooden plaque
    ctx.set_source_rgb(0.16, 0.10, 0.07)
    ctx.rectangle(-26, -16, 52, 32)
    ctx.fill()
    # Brass hook
    ctx.set_source_rgb(0.85, 0.68, 0.28)
    ctx.arc(0, 4, 6, 0, 2 * math.pi)
    ctx.fill()

    if not grabbed:
        sway = math.sin(t_local * 2.0) * 4.0
        ctx.set_source_rgb(0.76, 0.48, 0.22)
        ctx.set_line_width(6.0)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(0, 6)
        ctx.curve_to(-18 + sway, 55, 22 + sway, 90, 6 + sway, 130)
        ctx.stroke()
        # Brass clasp
        ctx.set_source_rgb(0.92, 0.78, 0.35)
        ctx.arc(6 + sway, 134, 6.5, 0, 2 * math.pi)
        ctx.fill()
    ctx.restore()


def _draw_front_door(ctx, dx, open_p=0.0):
    dw, dh = 148, 300
    dy = 520 - dh
    # Doorway glow (crisp daylight outside)
    day_g = cairo.LinearGradient(dx, dy, dx + dw, dy + dh)
    day_g.add_color_stop_rgb(0.0, 0.56, 0.84, 0.98)
    day_g.add_color_stop_rgb(1.0, 0.98, 0.95, 0.82)
    ctx.set_source(day_g)
    ctx.rectangle(dx, dy, dw, dh)
    ctx.fill()

    # Swinging wooden door panel
    panel_w = dw * (1.0 - open_p * 0.78)
    ctx.set_source_rgb(0.24, 0.14, 0.08)
    ctx.rectangle(dx, dy, panel_w, dh)
    ctx.fill()
    # Door knob
    if panel_w > 24:
        ctx.set_source_rgb(0.92, 0.76, 0.34)
        ctx.arc(dx + panel_w - 18, dy + dh * 0.52, 6, 0, 2 * math.pi)
        ctx.fill()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (1:00 - 2:00)
# ==============================================================================
def render_frame(ctx, t_local):
    # Shot 1 (0 - 12s): Macro Close-up on Morning Coffee
    if t_local < 12.0:
        p = ease_in_out(t_local / 12.0)
        _draw_hallway_bg(ctx, t_local)
        _draw_coffee_cup(ctx, W * 0.5, H * 0.54, t_local, scale=2.6 + p * 0.35)
        draw_vignette(ctx, strength=0.45)
        draw_chapter_title(ctx, "2. THE LEASH", "06:15 AM — Getting ready", t_local, dur=4.8, y_pos=115, size=38)

    # Shot 2 (12 - 26s): Wide Hallway Pan
    elif t_local < 26.0:
        p = ease_in_out((t_local - 12.0) / 14.0)
        pan_x = lerp(-40.0, 35.0, p)
        hx = lerp(280, 620, p)
        dx = lerp(150, 470, p)
        ctx.save()
        ctx.translate(pan_x, 0)
        _draw_hallway_bg(ctx, t_local)
        _draw_leash_hook(ctx, 810, 280, t_local, grabbed=False)
        _draw_front_door(ctx, 980, open_p=0.0)
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.35)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.38)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.40)

    # Shot 3 (26 - 38s): Close-up on Leash Hook
    elif t_local < 38.0:
        p = ease_in_out((t_local - 26.0) / 12.0)
        grabbed = t_local >= 31.4
        ctx.save()
        ctx.translate(W * 0.5, H * 0.48)
        ctx.scale(2.1 + p * 0.25, 2.1 + p * 0.25)
        ctx.translate(-810, -320)
        _draw_hallway_bg(ctx, t_local)
        _draw_leash_hook(ctx, 810, 280, t_local, grabbed=grabbed)
        ctx.restore()
        draw_vignette(ctx, strength=0.42)

    # Shot 4 (38 - 50s): Low-Angle Close-up on Excited Dog
    elif t_local < 50.0:
        p = ease_in_out((t_local - 38.0) / 12.0)
        bounce = abs(math.sin(t_local * 5.2)) * 18.0
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.85 + p * 0.15, 1.85 + p * 0.15)
        ctx.translate(-680, -490)
        _draw_hallway_bg(ctx, t_local)
        draw_ground_shadow(ctx, 680, 542, 46 - bounce * 0.4, 11, alpha=0.38)
        draw_dog_articulated(ctx, 680, 512 - bounce, t_local, mood="happy", scale=1.05)
        ctx.restore()
        draw_vignette(ctx, strength=0.40)

    # Shot 5 (50 - 60s): Tracking Toward Front Door Opening
    else:
        p = ease_in_out((t_local - 50.0) / 10.0)
        open_p = smoothstep(56.0, 59.8, t_local)
        hx = lerp(520, 840, p)
        dx = lerp(690, 960, p)
        _draw_hallway_bg(ctx, t_local)
        _draw_front_door(ctx, 980, open_p=open_p)
        # Slack golden leash
        ctx.set_source_rgba(0.95, 0.80, 0.45, 0.92)
        ctx.set_line_width(3.0)
        ctx.move_to(hx + 16, 456)
        ctx.curve_to((hx + dx) * 0.5, 495, (hx + dx) * 0.5, 520, dx + 10, 498)
        ctx.stroke()
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.35)
        draw_human_articulated(ctx, hx, 476, t_local, walking=(t_local < 56.5), scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.38)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="happy", scale=1.0)

        # Bright daylight spill as door opens
        if open_p > 0.01:
            ctx.set_source_rgba(0.92, 0.97, 1.0, open_p * 0.85)
            ctx.rectangle(0, 0, W, H)
            ctx.fill()

    if t_local < 1.2:
        fade = 1.0 - smoothstep(0.0, 1.2, t_local)
        ctx.set_source_rgba(0, 0, 0, fade)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()


if __name__ == "__main__":
    print("Building Chapter 2 audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
