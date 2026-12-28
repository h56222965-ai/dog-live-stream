"""
HE STOPPED. — Chapter 1 (0:00 - 1:00): THE ALARM (Cinematic Multi-Shot Edition)
5 Dynamic Camera Shots so nothing stays static:
  Shot 1 (00-10s): Macro Close-up on Digital Alarm Clock (05:59 -> 06:00, shake & red glow)
  Shot 2 (10-22s): Wide Establishing Bedroom Pan (Rain glass, wood grain, volumetric light)
  Shot 3 (22-36s): Medium Shot on Bed (Turning off alarm, waking up, stretching, dust motes)
  Shot 4 (36-48s): Low-Angle Close-up on Dog (Opening eyes, blinking, ear twitch, wagging tail)
  Shot 5 (48-60s): Tracking Pull-back (Standing, walking toward door, dog following, transition)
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
    draw_dog_articulated, draw_human_articulated, draw_blink_eye,
)

# ==============================================================================
# 1. CHAPTER 1 SOUND DESIGN (0:00 - 1:00, 44.1 kHz Stereo WAV)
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


def build_audio(out_wav="output/audio_ch01.wav"):
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    rng = np.random.default_rng(101)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # Indoor room tone
    room = _butter(np.cumsum(rng.standard_normal(N_SAMPLES).astype(np.float32)), 135.0, "low")
    room /= (np.max(np.abs(room)) + 1e-6)
    _mix_in(mix, 0.0, room * _env(N_SAMPLES, 1.5, 2.0), gain=0.085, pan=0.0)

    # Rain against window glass (stereo panned left)
    rain = _butter(rng.standard_normal(N_SAMPLES).astype(np.float32), [520.0, 2600.0], "band")
    rain /= (np.max(np.abs(rain)) + 1e-6)
    _mix_in(mix, 0.0, rain * _env(N_SAMPLES, 1.5, 2.0), gain=0.07, pan=-0.55)

    # Shot 1: Subtle clock tick (0..4s) then sharp digital alarm (4..12.8s)
    for tick_t in [0.8, 1.8, 2.8, 3.6]:
        tn = int(SR * 0.025)
        tt = np.linspace(0, 0.025, tn, endpoint=False, dtype=np.float32)
        tick = _butter(rng.standard_normal(tn).astype(np.float32), [1800, 4200], "band") * np.exp(-120 * tt)
        _mix_in(mix, tick_t, tick, gain=0.11, pan=0.35)

    beep_t = np.linspace(0, 0.16, int(SR * 0.16), endpoint=False, dtype=np.float32)
    beep = (0.65 * np.sin(2 * np.pi * 880 * beep_t) + 0.22 * np.sin(2 * np.pi * 1760 * beep_t)) * _env(len(beep_t), 0.008, 0.03)
    for ts in [4.0, 4.35, 5.2, 5.55, 6.4, 6.75, 8.0, 8.35, 9.2, 9.55, 11.0, 11.35, 12.2]:
        _mix_in(mix, ts, beep, gain=0.15, pan=0.35)

    # Alarm off click (13.0s)
    cn = int(SR * 0.08)
    ct = np.linspace(0, 0.08, cn, endpoint=False, dtype=np.float32)
    click = _butter(rng.standard_normal(cn).astype(np.float32), [1400, 4200], "band") * np.exp(-65 * ct)
    _mix_in(mix, 13.0, click, gain=0.28, pan=0.35)

    # Shot 3: Blanket rustle (22.5s & 24.0s)
    for rt, rg in [(22.5, 0.09), (24.0, 0.07)]:
        rn = int(SR * 1.3)
        rustle = _butter(rng.standard_normal(rn).astype(np.float32), [380, 1900], "band") * _env(rn, 0.2, 0.6)
        _mix_in(mix, rt, rustle, gain=rg, pan=0.12)

    # Warm dawn ambient pad (D minor -> Fmaj7 progression)
    p1 = int(SR * 26.0)
    pt1 = np.linspace(0, 26.0, p1, endpoint=False, dtype=np.float32)
    pad1 = sum(np.sin(2 * np.pi * f * pt1) * 0.4 for f in [146.83, 174.61, 220.0])
    pad1 = _butter(pad1, 460.0, "low", order=2) * _env(p1, 3.5, 3.5)
    _mix_in(mix, 15.0, pad1, gain=0.10, pan=0.0)

    p2 = int(SR * 22.0)
    pt2 = np.linspace(0, 22.0, p2, endpoint=False, dtype=np.float32)
    pad2 = sum(np.sin(2 * np.pi * f * pt2) * 0.35 for f in [174.61, 220.0, 261.63, 329.63])
    pad2 = _butter(pad2, 540.0, "low", order=2) * _env(p2, 3.5, 4.0)
    _mix_in(mix, 38.0, pad2, gain=0.10, pan=0.0)

    # Shot 4: Soft dog collar jingle as dog wakes up (38.5s, 41.2s)
    for jt in [38.5, 41.2]:
        jn = int(SR * 0.2)
        jtt = np.linspace(0, 0.2, jn, endpoint=False, dtype=np.float32)
        jingle = sum(np.sin(2 * np.pi * f * jtt) * np.exp(-(20 + i * 5) * jtt) for i, f in enumerate([2840, 3920, 5130])) / 3.0
        _mix_in(mix, jt, jingle, gain=0.08, pan=-0.25)

    # Shot 5: Wooden footsteps walking toward the door (49.0s .. 57.5s)
    for i, st in enumerate(np.arange(49.0, 57.5, 0.85)):
        fn = int(SR * 0.14)
        ft = np.linspace(0, 0.14, fn, endpoint=False, dtype=np.float32)
        thud = np.sin(2 * np.pi * 112 * ft) * np.exp(-32 * ft)
        scuff = _butter(rng.standard_normal(fn).astype(np.float32), [280, 1150], "band") * np.exp(-42 * ft)
        _mix_in(mix, st, thud * 0.65 + scuff * 0.35, gain=0.15, pan=clamp(0.15 - i * 0.06, -0.45, 0.45))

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
# 2. SHARED PROCEDURAL TEXTURES & PROPS
# ==============================================================================
def _draw_textured_room(ctx, dawn_p):
    wall_top = lerp_color((0.035, 0.055, 0.11), (0.075, 0.115, 0.21), dawn_p)
    wall_bot = lerp_color((0.018, 0.028, 0.065), (0.04, 0.065, 0.13), dawn_p)
    bg = cairo.LinearGradient(0, 0, 0, H)
    bg.add_color_stop_rgb(0.0, *wall_top)
    bg.add_color_stop_rgb(1.0, *wall_bot)
    ctx.set_source(bg)
    ctx.rectangle(-160, -80, W + 320, H + 160)
    ctx.fill()

    # Subtle vertical wallpaper texture
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.016)
    ctx.set_line_width(1.0)
    for x in range(-140, W + 160, 32):
        ctx.move_to(x, -80)
        ctx.line_to(x, 520)
        ctx.stroke()

    # Wooden floor
    floor_y = 520
    floor_grad = cairo.LinearGradient(0, floor_y, 0, H + 80)
    floor_grad.add_color_stop_rgb(0.0, 0.085, 0.065, 0.075)
    floor_grad.add_color_stop_rgb(1.0, 0.03, 0.025, 0.04)
    ctx.set_source(floor_grad)
    ctx.rectangle(-160, floor_y, W + 320, H - floor_y + 120)
    ctx.fill()

    # Baseboard
    ctx.set_source_rgb(0.03, 0.035, 0.055)
    ctx.rectangle(-160, floor_y - 12, W + 320, 14)
    ctx.fill()

    ctx.set_line_width(1.5)
    for px in range(-200, W + 260, 110):
        ctx.set_source_rgba(0.0, 0.0, 0.0, 0.34)
        ctx.move_to(px, floor_y)
        ctx.line_to(px - 95, H + 60)
        ctx.stroke()
        ctx.set_source_rgba(0.28, 0.20, 0.16, 0.08)
        for g in range(3):
            gx = px + 24 + g * 26
            ctx.move_to(gx, floor_y + 4)
            ctx.curve_to(gx - 18, floor_y + 70, gx - 55, floor_y + 130, gx - 88, H + 40)
            ctx.stroke()


def _draw_rain_window(ctx, t_local, dawn_p):
    wx, wy, ww, wh = 120, 105, 340, 270
    ctx.set_source_rgba(0.0, 0.0, 0.0, 0.45)
    ctx.rectangle(wx - 16, wy - 10, ww + 32, wh + 28)
    ctx.fill()

    ctx.set_source_rgb(0.045, 0.06, 0.10)
    ctx.rectangle(wx - 12, wy - 12, ww + 24, wh + 24)
    ctx.fill()

    sky_top = lerp_color((0.04, 0.08, 0.18), (0.14, 0.23, 0.40), dawn_p)
    sky_bot = lerp_color((0.08, 0.15, 0.30), (0.34, 0.42, 0.58), dawn_p)
    sky = cairo.LinearGradient(wx, wy, wx, wy + wh)
    sky.add_color_stop_rgb(0.0, *sky_top)
    sky.add_color_stop_rgb(1.0, *sky_bot)
    ctx.set_source(sky)
    ctx.rectangle(wx, wy, ww, wh)
    ctx.fill()

    heights = [75, 118, 92, 145, 104, 132, 82]
    bw = ww / len(heights)
    for i, bh in enumerate(heights):
        bx = wx + i * bw
        ctx.set_source_rgba(0.025, 0.04, 0.08, 0.94)
        ctx.rectangle(bx, wy + wh - bh, bw - 3, bh)
        ctx.fill()
        ctx.set_source_rgba(0.95, 0.82, 0.45, 0.30)
        for wyi in range(14, bh - 12, 16):
            if (i + wyi) % 2 == 0:
                ctx.rectangle(bx + 8, wy + wh - bh + wyi, 6, 8)
                ctx.fill()

    ctx.save()
    ctx.rectangle(wx, wy, ww, wh)
    ctx.clip()
    ctx.set_source_rgba(0.76, 0.87, 1.0, 0.38)
    ctx.set_line_width(1.3)
    for i in range(34):
        rx = wx + ((i * 37 + t_local * 85) % (ww + 50)) - 25
        ry = wy + ((i * 59 + t_local * 235) % (wh + 50)) - 25
        ctx.move_to(rx, ry)
        ctx.line_to(rx - 6, ry + 20)
        ctx.stroke()

    for d in range(14):
        dx = wx + 18 + (d * 23) % (ww - 36)
        dy = wy + ((d * 41 + t_local * (10 + (d % 4) * 3)) % wh)
        ctx.set_source_rgba(0.86, 0.93, 1.0, 0.45)
        ctx.arc(dx, dy, 1.8 + (d % 2) * 0.8, 0, 2 * math.pi)
        ctx.fill()
    ctx.restore()

    ctx.set_source_rgb(0.045, 0.06, 0.10)
    ctx.rectangle(wx + ww / 2 - 4, wy, 8, wh)
    ctx.rectangle(wx, wy + wh / 2 - 4, ww, 8)
    ctx.fill()

    shaft = cairo.LinearGradient(wx, wy + wh, wx + 290, 595)
    shaft.add_color_stop_rgba(0.0, 0.38, 0.54, 0.86, 0.10 + 0.08 * dawn_p)
    shaft.add_color_stop_rgba(1.0, 0.38, 0.54, 0.86, 0.0)
    ctx.set_source(shaft)
    ctx.move_to(wx, wy + wh)
    ctx.line_to(wx + ww, wy + wh)
    ctx.line_to(wx + ww + 320, 610)
    ctx.line_to(wx + 90, 610)
    ctx.close_path()
    ctx.fill()

    for m in range(26):
        mx = wx + 40 + ((m * 47 + math.sin(t_local * 0.4 + m) * 24) % (ww + 240))
        my = wy + 120 + ((m * 31 - t_local * 10) % 340)
        alpha = 0.14 + 0.12 * math.sin(t_local * 1.8 + m)
        ctx.set_source_rgba(0.82, 0.90, 1.0, alpha)
        ctx.arc(mx, my, 1.3 + (m % 2) * 0.9, 0, 2 * math.pi)
        ctx.fill()


def _draw_bed_and_alarm(ctx, t_local):
    nx, ny = 885, 442
    draw_ground_shadow(ctx, nx + 48, 536, 58, 12, alpha=0.45)
    ctx.set_source_rgb(0.08, 0.07, 0.10)
    ctx.rectangle(nx, ny, 96, 88)
    ctx.fill()
    ctx.set_source_rgba(0.0, 0.0, 0.0, 0.35)
    ctx.rectangle(nx + 8, ny + 14, 80, 26)
    ctx.stroke()

    cx, cy = nx + 18, ny - 26
    ctx.set_source_rgb(0.03, 0.03, 0.05)
    ctx.rectangle(cx, cy, 60, 26)
    ctx.fill()

    is_ringing = 4.0 <= t_local <= 13.0
    pulse = 0.50 + 0.50 * math.sin(t_local * 16.0) if is_ringing else 0.78
    time_str = "05:59" if t_local < 4.0 else "06:00"

    glow = cairo.RadialGradient(cx + 30, cy + 13, 3, cx + 30, cy + 13, 105)
    glow.add_color_stop_rgba(0.0, 1.0, 0.10, 0.10, 0.40 * pulse)
    glow.add_color_stop_rgba(1.0, 1.0, 0.10, 0.10, 0.0)
    ctx.set_source(glow)
    ctx.arc(cx + 30, cy + 13, 105, 0, 2 * math.pi)
    ctx.fill()

    ctx.select_font_face("Monospace", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(14)
    ctx.set_source_rgba(1.0, 0.20, 0.20, pulse)
    ctx.move_to(cx + 8, cy + 18)
    ctx.show_text(time_str)

    bx, by, bw = 540, 440, 320
    draw_ground_shadow(ctx, bx + bw / 2, 542, 198, 22, alpha=0.48)
    ctx.set_source_rgb(0.06, 0.055, 0.085)
    ctx.rectangle(bx, by + 35, bw, 57)
    ctx.fill()
    ctx.rectangle(bx + bw - 20, by - 50, 24, 142)
    ctx.fill()
    ctx.set_source_rgb(0.76, 0.80, 0.87)
    ctx.rectangle(bx + bw - 82, by + 17, 58, 25)
    ctx.fill()
    ctx.set_source_rgb(0.13, 0.19, 0.31)
    ctx.rectangle(bx, by + 22, bw - 84, 48)
    ctx.fill()
    ctx.set_source_rgb(0.20, 0.28, 0.43)
    ctx.rectangle(bx + bw - 102, by + 20, 18, 50)
    ctx.fill()


# ==============================================================================
# 3. FIVE DYNAMIC CAMERA SHOTS (0:00 - 1:00)
# ==============================================================================
def render_frame(ctx, t_local):
    dawn_p = smoothstep(8.0, 58.0, t_local)

    # Shot 1 (0 - 10s): Macro Close-up on Digital Alarm Clock
    if t_local < 10.0:
        p = ease_in_out(t_local / 10.0)
        shake = math.sin(t_local * 55.0) * (3.5 if 4.0 <= t_local <= 10.0 else 0.0)
        ctx.save()
        ctx.translate(W * 0.5 + shake, H * 0.5 + shake * 0.5)
        ctx.scale(3.6 + p * 0.8, 3.6 + p * 0.8)
        ctx.translate(-933, -430)
        _draw_textured_room(ctx, dawn_p)
        _draw_bed_and_alarm(ctx, t_local)
        ctx.restore()
        draw_vignette(ctx, strength=0.68)
        draw_chapter_title(ctx, "1. THE ALARM", "06:00 AM", t_local, dur=4.5, y_pos=120, size=40)

    # Shot 2 (10 - 22s): Wide Establishing Bedroom Pan
    elif t_local < 22.0:
        p = ease_in_out((t_local - 10.0) / 12.0)
        pan_x = lerp(-45.0, 28.0, p)
        ctx.save()
        ctx.translate(pan_x, 0)
        _draw_textured_room(ctx, dawn_p)
        _draw_rain_window(ctx, t_local, dawn_p)
        _draw_bed_and_alarm(ctx, t_local)
        breathe = math.sin(t_local * 1.4) * 3.2
        ctx.set_source_rgb(0.15, 0.22, 0.35)
        ctx.arc(705, 466 - breathe, 38, math.pi, 2 * math.pi)
        ctx.fill()
        ctx.set_source_rgb(0.92, 0.80, 0.68)
        ctx.arc(802, 456, 16, 0, 2 * math.pi)
        ctx.fill()
        draw_ground_shadow(ctx, 415, 540, 44, 11, alpha=0.40)
        draw_dog_articulated(ctx, 415, 514, t_local, mood="sleep", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.52)

    # Shot 3 (22 - 36s): Medium Shot on Bed — Waking Up
    elif t_local < 36.0:
        p = ease_in_out((t_local - 22.0) / 14.0)
        sit_p = smoothstep(22.0, 27.5, t_local)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(1.45 + p * 0.12, 1.45 + p * 0.12)
        ctx.translate(-725, -425)
        _draw_textured_room(ctx, dawn_p)
        _draw_rain_window(ctx, t_local, dawn_p)
        _draw_bed_and_alarm(ctx, t_local)
        hx = lerp(748, 678, sit_p)
        hy = lerp(458, 440, sit_p)
        draw_human_articulated(ctx, hx, hy, t_local, walking=False, head_tilt=0.14 * (1 - sit_p), scale=0.98)
        ctx.restore()
        draw_vignette(ctx, strength=0.50)

    # Shot 4 (36 - 48s): Low-Angle Close-up on Dog Waking Up
    elif t_local < 48.0:
        p = ease_in_out((t_local - 36.0) / 12.0)
        ctx.save()
        ctx.translate(W * 0.5, H * 0.5)
        ctx.scale(2.15 + p * 0.18, 2.15 + p * 0.18)
        ctx.translate(-420, -496)
        _draw_textured_room(ctx, dawn_p)
        _draw_rain_window(ctx, t_local, dawn_p)
        dog_mood = "sit" if t_local < 43.0 else "happy"
        draw_ground_shadow(ctx, 415, 540, 44, 11, alpha=0.40)
        draw_dog_articulated(ctx, 415, 512, t_local, mood=dog_mood, scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.48)

    # Shot 5 (48 - 60s): Tracking Pull-back — Walking toward Door
    else:
        p = ease_in_out((t_local - 48.0) / 12.0)
        hx = lerp(580, 290, p)
        dx = lerp(415, 195, p)
        ctx.save()
        ctx.translate(lerp(0.0, 28.0, p), 0)
        _draw_textured_room(ctx, dawn_p)
        _draw_rain_window(ctx, t_local, dawn_p)
        _draw_bed_and_alarm(ctx, t_local)
        draw_ground_shadow(ctx, hx, 535, 38, 11, alpha=0.38)
        draw_human_articulated(ctx, hx, 476, t_local, walking=True, scale=1.0)
        draw_ground_shadow(ctx, dx, 540, 44, 11, alpha=0.40)
        draw_dog_articulated(ctx, dx, 512, t_local, mood="calm", scale=1.0)
        ctx.restore()
        draw_vignette(ctx, strength=0.46)

    # Opening fade-in (0..1.5s) & Closing fade-out (58.2..60s)
    if t_local < 1.5:
        fade = 1.0 - smoothstep(0.0, 1.5, t_local)
        ctx.set_source_rgba(0, 0, 0, fade)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
    elif t_local > 58.2:
        fade = smoothstep(58.2, 60.0, t_local)
        ctx.set_source_rgba(0, 0, 0, fade)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()


if __name__ == "__main__":
    print("Building Chapter 1 multi-shot audio...")
    wav = build_audio()
    print(f"✅ Saved {wav}")
