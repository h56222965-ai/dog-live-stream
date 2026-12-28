#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
discipline_dog.py  -  "DAY 1: A Good Boy's Promise" (a.k.a. "I'LL WAIT")

A 60 s, 1280x720, 24 fps, 2D minimalist dark cinematic short rendered with PyCairo
(vector, anti-aliased) and a fully procedural sound design mixed in numpy + FFmpeg.
No AI video models, no stock footage.

Sub-commands (all used by .github/workflows/discipline-dog-v2.yml):

  plan      print the GitHub matrices for N films x P parts
  stills    render a few PNG frames (fast visual check, ~20 s)
  video     render one PART of one FILM  (frame range split => parallel jobs)
  audio     build the full mixed audio of one FILM  (edge-tts + synth + FFmpeg)
  assemble  concat parts, mux audio, concat films into one episode MP4

Scaling: one "film" is 60 s. A 10-minute episode is simply `--films 10`; film k becomes
"DAY k+1" with a different narration variant, shirt colour and title card.
Every film is split into `--parts` chunks that render in parallel and are joined losslessly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

try:  # 'plan' and 'assemble' do not need these
    import cairo
    import numpy as np
except ImportError:  # pragma: no cover
    cairo = None
    np = None

# ----------------------------------------------------------------------------- config
W, H, FPS = 1280, 720, 24
FILM_SECS = 60.0
FILM_FRAMES = int(round(FILM_SECS * FPS))
SR = 44100
ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
OUT = ROOT / "out"

# palette (linear 0..1 RGB tuples)
INK = (0.055, 0.05, 0.06)
CREAM = (0.965, 0.925, 0.84)
CREAM_D = (0.80, 0.745, 0.65)
RED = (0.88, 0.13, 0.15)
RED_D = (0.50, 0.04, 0.07)
TAN = (0.78, 0.58, 0.38)
TAN_D = (0.60, 0.42, 0.27)
HAIR = (0.17, 0.115, 0.10)
SHOE = (0.12, 0.11, 0.13)
SHORTS = (0.17, 0.17, 0.22)
FURN = (0.115, 0.11, 0.15)        # dark furniture
FURN_LINE = (0.36, 0.35, 0.44)    # thin light outline so dark props read on dark walls

# timeline (seconds)
T_ALARM_ON = 9.5
T_HEART_ON, T_HEART_OFF = 14.6, 29.6
T_SHADOW_IN = 15.0
T_CLOSE, T_SLAM, T_CARD, T_RUN = 29.0, 30.0, 31.0, 32.2
T_X0, T_X1 = 44.2, 45.2             # run -> sunrise cross-dissolve
T_SUN = 45.0                         # sunrise "local" time origin
T_TITLE0, T_TITLE1 = 53.0, 54.0      # sunrise -> title cross-dissolve
RUN_CAD = 1.45                       # run cycles per second (2.9 steps/s)
RUN_SPEED = 640.0                    # px/s world scroll
WHISPERS = [(17.0, "you're tired.", (760, 150)),
            (22.0, "tomorrow.", (830, 215)),
            (26.5, "tomorrow...", (780, 165))]

# ----------------------------------------------------------------------------- math
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def sstep(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def seg(t, a, b):
    return clamp((t - a) / (b - a))


def ease_out_back(t, s=1.70158):
    t = clamp(t) - 1.0
    return 1.0 + t * t * ((s + 1) * t + s)


def h01(*vals):
    """Deterministic integer hash -> [0,1). Used instead of random(): frame f always looks the same."""
    x = 0x9E3779B9
    for v in vals:
        x = (x ^ (int(v) & 0xFFFFFFFF)) & 0xFFFFFFFF
        x = (x * 0x85EBCA6B) & 0xFFFFFFFF
        x ^= x >> 13
        x = (x * 0xC2B2AE35) & 0xFFFFFFFF
        x ^= x >> 16
    return (x & 0xFFFFFF) / float(0x1000000)


# ----------------------------------------------------------------------------- fonts
def pick_font(cands, default="DejaVu Sans"):
    try:
        out = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True).stdout.lower()
    except Exception:
        out = ""
    for c in cands:
        if c.lower() in out:
            return c
    return default


HAND_FONT = pick_font(["Comic Neue", "Patrick Hand", "Quicksand"])
MONO_FONT = pick_font(["DejaVu Sans Mono", "Liberation Mono"], "monospace")

# ----------------------------------------------------------------------------- cairo helpers
def col(ctx, c, a=1.0):
    ctx.set_source_rgba(c[0], c[1], c[2], a)


def ell(ctx, cx, cy, rx, ry, rot=0.0):
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(rot)
    ctx.scale(rx, ry)
    ctx.new_sub_path()
    ctx.arc(0, 0, 1.0, 0, 2 * math.pi)
    ctx.restore()


def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def fill_ink(ctx, fill, lw=4.0, alpha=1.0, ink=INK):
    col(ctx, fill, alpha)
    ctx.fill_preserve()
    col(ctx, ink, alpha)
    ctx.set_line_width(lw)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.stroke()


def glow(ctx, cx, cy, r, color, a=0.5):
    g = cairo.RadialGradient(cx, cy, 0, cx, cy, r)
    g.add_color_stop_rgba(0.0, color[0], color[1], color[2], a)
    g.add_color_stop_rgba(0.45, color[0], color[1], color[2], a * 0.35)
    g.add_color_stop_rgba(1.0, color[0], color[1], color[2], 0.0)
    ctx.set_source(g)
    ctx.rectangle(cx - r, cy - r, 2 * r, 2 * r)
    ctx.fill()


def vignette(ctx, strength=0.55):
    g = cairo.RadialGradient(W / 2, H / 2, H * 0.38, W / 2, H / 2, H * 0.98)
    g.add_color_stop_rgba(0, 0, 0, 0, 0.0)
    g.add_color_stop_rgba(1, 0, 0, 0, strength)
    ctx.set_source(g)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()


def hand_line(ctx, x0, y0, x1, y1, seed, boil, amp=1.4, seg_len=70, lw=2.2, color=(0.5, 0.5, 0.58), alpha=0.6):
    """Slightly wobbly 'pencil' line that re-boils 8x per second."""
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / seg_len))
    ctx.new_path()
    for i in range(n + 1):
        u = i / n
        x = lerp(x0, x1, u) + (h01(seed, i, boil, 1) - 0.5) * 2 * amp
        y = lerp(y0, y1, u) + (h01(seed, i, boil, 2) - 0.5) * 2 * amp
        if i == 0:
            ctx.move_to(x, y)
        else:
            ctx.line_to(x, y)
    col(ctx, color, alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.stroke()


def wavy(ctx, x0, x1, y, amp, wl, progress, lw, color, alpha=1.0, phase=0.0):
    """Red wavy underline that draws itself left to right."""
    if progress <= 0:
        return
    xe = x0 + (x1 - x0) * clamp(progress)
    ctx.new_path()
    x = x0
    first = True
    while x <= xe:
        yy = y + math.sin((x - x0) / wl * 2 * math.pi + phase) * amp
        if first:
            ctx.move_to(x, yy)
            first = False
        else:
            ctx.line_to(x, yy)
        x += 3.0
    col(ctx, color, alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.stroke()


def text_width(ctx, s, size, font=None, spacing=0.0):
    ctx.select_font_face(font or HAND_FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    return sum(ctx.text_extents(ch).x_advance + spacing for ch in s)


def draw_text(ctx, s, x, y, size, color, align="left", reveal=1.0, alpha=1.0, font=None,
              glow_c=None, glow_w=0.0, outline=None, ol_w=0.0, spacing=0.0, jitter=0.0, t=0.0):
    """Typewriter-capable text. (x,y) = baseline anchor. align: left|center|right."""
    ctx.save()
    ctx.select_font_face(font or HAND_FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    adv = [ctx.text_extents(ch).x_advance + spacing for ch in s]
    total = sum(adv)
    cx = x - (total if align == "right" else total / 2.0 if align == "center" else 0.0)
    n_vis = len(s) * clamp(reveal)
    for i, ch in enumerate(s):
        if i >= n_vis:
            break
        a = alpha * clamp(n_vis - i)
        jx = (h01(i, int(t * 14), 7) - 0.5) * jitter
        jy = (h01(i, int(t * 14), 8) - 0.5) * jitter
        ctx.new_path()
        ctx.move_to(cx + jx, y + jy)
        ctx.text_path(ch)
        if glow_c is not None and glow_w > 0:
            for w, aa in ((glow_w * 2.6, 0.10), (glow_w * 1.6, 0.16), (glow_w, 0.26)):
                col(ctx, glow_c, a * aa)
                ctx.set_line_width(w)
                ctx.set_line_join(cairo.LINE_JOIN_ROUND)
                ctx.stroke_preserve()
        if outline is not None and ol_w > 0:
            col(ctx, outline, a)
            ctx.set_line_width(ol_w)
            ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            ctx.stroke_preserve()
        col(ctx, color, a)
        ctx.fill()
        cx += adv[i]
    ctx.restore()


def layer(ctx, fn, alpha):
    """Render fn(ctx) into an offscreen group and composite it with `alpha` (cross-dissolves)."""
    if alpha <= 0.002:
        return
    ctx.push_group()
    fn(ctx)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(clamp(alpha))


def dust(ctx, t, seed, region, count, color=(1, 0.95, 0.85), alpha=0.5, spot=None):
    """Floating dust motes. spot=(cx,cy,r): motes are brighter inside the light."""
    x0, y0, x1, y1 = region
    for i in range(count):
        sp = 0.4 + h01(seed, i, 3) * 0.9
        ph = h01(seed, i, 4) * 6.283
        x = x0 + ((h01(seed, i, 1) * (x1 - x0) + t * sp * 9.0 + math.sin(t * 0.6 + ph) * 14.0) % (x1 - x0))
        y = y0 + ((h01(seed, i, 2) * (y1 - y0) - t * sp * 6.0 + math.cos(t * 0.5 + ph) * 10.0) % (y1 - y0))
        r = 1.0 + h01(seed, i, 5) * 1.9
        a = alpha * (0.55 + 0.45 * math.sin(t * 1.7 + ph))
        if spot is not None:
            d = math.hypot(x - spot[0], y - spot[1]) / spot[2]
            a *= 0.12 + 0.88 * max(0.0, 1.0 - d)
        if a < 0.02:
            continue
        col(ctx, color, a)
        ctx.arc(x, y, r, 0, 2 * math.pi)
        ctx.fill()


def heart(ctx, x, y, s, color, alpha=1.0):
    ctx.new_path()
    ctx.move_to(x, y + 0.9 * s)
    ctx.curve_to(x - 1.3 * s, y - 0.1 * s, x - 0.6 * s, y - 1.0 * s, x, y - 0.35 * s)
    ctx.curve_to(x + 0.6 * s, y - 1.0 * s, x + 1.3 * s, y - 0.1 * s, x, y + 0.9 * s)
    ctx.close_path()
    fill_ink(ctx, color, 2.5, alpha)


# ----------------------------------------------------------------------------- limbs / kinematics
def fk(o, l1, a1, l2, a2):
    """Angles measured from straight DOWN, positive = toward the character's facing direction."""
    p1 = (o[0] + l1 * math.sin(a1), o[1] + l1 * math.cos(a1))
    p2 = (p1[0] + l2 * math.sin(a1 + a2), p1[1] + l2 * math.cos(a1 + a2))
    return p1, p2


def ik(o, tgt, l1, l2, bend=1):
    dx, dy = tgt[0] - o[0], tgt[1] - o[1]
    d = math.hypot(dx, dy)
    d = max(abs(l1 - l2) + 1e-3, min(d, l1 + l2 - 1e-3))
    th = math.atan2(dx, dy)
    g = math.acos(clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1))
    al = math.acos(clamp((l1 * l1 + l2 * l2 - d * d) / (2 * l1 * l2), -1, 1))
    return th - bend * g, bend * (math.pi - al)


def limb(ctx, p0, p1, p2, w, fill=CREAM, ol=3.5):
    for c, ww in ((INK, w + 2 * ol), (fill, w)):
        col(ctx, c)
        ctx.set_line_width(ww)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.move_to(*p0)
        ctx.line_to(*p1)
        if p2 is not None:
            ctx.line_to(*p2)
        ctx.stroke()


# ----------------------------------------------------------------------------- the boy
def _eyes(ctx, F):
    gx, kind = F["gx"], F["eye"]
    for k, ex in enumerate((-21 + gx, 21 + gx)):
        ey = 4
        col(ctx, INK)
        if kind in ("open", "determined", "hope"):
            ell(ctx, ex, ey, 6.5, 8.5 if kind != "determined" else 7.0)
            ctx.fill()
            col(ctx, (1, 1, 1))
            ctx.arc(ex + 2, ey - 3, 2.2, 0, 2 * math.pi)
            ctx.fill()
        elif kind == "closed":
            ctx.set_line_width(4)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.arc(ex, ey - 4, 8, 0.15 * math.pi, 0.85 * math.pi)
            ctx.stroke()
        elif kind == "happy":
            ctx.set_line_width(4)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.arc(ex, ey + 6, 8, 1.15 * math.pi, 1.85 * math.pi)
            ctx.stroke()
        elif kind == "sleepy":
            ell(ctx, ex, ey, 6.5, 8.0)
            ctx.fill()
            col(ctx, CREAM)
            ctx.rectangle(ex - 9, ey - 10, 18, 11)
            ctx.fill()
            col(ctx, INK)
            ctx.set_line_width(3.5)
            ctx.move_to(ex - 9, ey + 1)
            ctx.line_to(ex + 9, ey + 1)
            ctx.stroke()


def _mouth(ctx, F):
    gx, kind = F["gx"] * 0.5, F["mouth"]
    col(ctx, INK)
    ctx.set_line_width(4)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    if kind == "smile":
        ctx.arc(gx, 20, 15, 0.18 * math.pi, 0.82 * math.pi)
        ctx.stroke()
    elif kind == "flat":
        ctx.move_to(gx - 10, 32)
        ctx.line_to(gx + 10, 32)
        ctx.stroke()
    elif kind == "open":
        ell(ctx, gx, 33, 10, 9)
        ctx.fill()
    elif kind == "smirk":
        ctx.move_to(gx - 11, 33)
        ctx.curve_to(gx - 2, 36, gx + 8, 34, gx + 14, 26)
        ctx.stroke()
    elif kind == "frown":
        ctx.arc(gx, 44, 14, 1.2 * math.pi, 1.8 * math.pi)
        ctx.stroke()
    elif kind == "grit":
        rrect(ctx, gx - 14, 25, 28, 14, 5)
        col(ctx, (0.97, 0.97, 0.95))
        ctx.fill_preserve()
        col(ctx, INK)
        ctx.set_line_width(3.2)
        ctx.stroke()
        ctx.move_to(gx, 25)
        ctx.line_to(gx, 39)
        ctx.stroke()
    elif kind == "sleep":
        ell(ctx, gx, 33, 5, 4)
        ctx.fill()


def _brows(ctx, F):
    gx, b, by = F["gx"], F["brow"], F["browY"]
    if abs(b) < 0.02 and by == 0 and F["eye"] in ("closed", "happy"):
        return
    a = b * 7.0
    ctx.set_line_width(4.2)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    col(ctx, INK)
    yb = -15 - by
    x = -21 + gx
    ctx.move_to(x - 12, yb - a)
    ctx.line_to(x + 12, yb + a)
    ctx.stroke()
    x = 21 + gx
    ctx.move_to(x - 12, yb + a)
    ctx.line_to(x + 12, yb - a)
    ctx.stroke()


def _boy_head(ctx, R, F, band, flutter, t):
    ell(ctx, 0, 0, R, R * 0.96)
    fill_ink(ctx, CREAM, 4.6)
    ell(ctx, -R * 0.93, 8, 10, 13)               # ear (back side)
    fill_ink(ctx, CREAM, 3.4)
    # hair cap
    a0, a1 = math.pi * 1.04, math.pi * 1.96
    ctx.new_path()
    ctx.arc(0, 0, R + 3, a0, a1)
    ex, sx = (R + 3) * math.cos(a1) * 0.96, (R + 3) * math.cos(a0) * 0.96
    n = 7
    for i in range(n + 1):
        u = i / n
        ctx.line_to(lerp(ex, sx, u), -R * 0.40 + (7 if i % 2 else -5))
    ctx.close_path()
    fill_ink(ctx, HAIR, 4.2)
    # headband
    if band:
        yb = -R * 0.30
        for c, w in ((INK, 24), (RED, 17)):
            col(ctx, c)
            ctx.set_line_width(w)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.move_to(-R * 0.96, yb - 4)
            ctx.curve_to(-R * 0.5, yb + 14, R * 0.5, yb + 14, R * 0.96, yb - 4)
            ctx.stroke()
        for k, (dy, ln) in enumerate(((0, 62), (10, 50))):      # fluttering tails behind the head
            sway = math.sin(t * 17 + k * 1.7) * 13 * flutter
            for c, w in ((INK, 15), (RED, 9)):
                col(ctx, c)
                ctx.set_line_width(w)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.move_to(-R * 0.94, yb + dy)
                ctx.curve_to(-R * 0.94 - ln * 0.4, yb + dy + sway * 0.4,
                             -R * 0.94 - ln * 0.8, yb + dy - sway * 0.6 + 6 * flutter,
                             -R * 0.94 - ln, yb + dy + sway + 10 * flutter + 6)
                ctx.stroke()
    _brows(ctx, F)
    _eyes(ctx, F)
    _mouth(ctx, F)


def boy(ctx, x, y, s=1.0, facing=1, pose=None, face=None, t=0.0, shirt=(0.27, 0.33, 0.48),
        band=False, flutter=0.0, reach=None):
    """Draws the boy with feet at (x,y). Returns anchors in WORLD coords: hand_n, hand_f."""
    P = dict(lean=0.0, bob=0.0, hipY=78.0, hipN=0.0, kneeN=0.0, hipF=0.0, kneeF=0.0,
             shN=0.0, elN=0.15, shF=0.0, elF=0.15, tilt=0.0)
    if pose:
        P.update(pose)
    F = dict(eye="open", mouth="flat", brow=0.0, browY=0.0, gx=7.0)
    if face:
        F.update(face)
    TORSO, R = 84.0, 58.0
    L1, L2, A1, A2 = 40.0, 38.0, 44.0, 42.0
    hip_y = -P["hipY"] - P["bob"]
    shoulder = (0.0, -TORSO + 16.0)

    def world(lx, ly):   # torso-local -> world
        c, sn = math.cos(P["lean"]), math.sin(P["lean"])
        rx, ry = c * lx - sn * ly, sn * lx + c * ly
        return (x + facing * s * rx, y + s * (ry + hip_y))

    # arm angles (near arm may IK-reach a world target, e.g. the grooming brush)
    shN, elN = P["shN"], P["elN"]
    if reach is not None:
        lx = (reach[0] - x) / (facing * s)
        ly = (reach[1] - y) / s - hip_y
        c, sn = math.cos(-P["lean"]), math.sin(-P["lean"])
        a1, a2 = ik(shoulder, (c * lx - sn * ly, sn * lx + c * ly), A1, A2, bend=1)
        shN, elN = a1, a2

    ctx.save()
    ctx.translate(x, y)
    ctx.scale(facing * s, s)
    hip = (0.0, hip_y)

    def leg(o, a1, a2, color):
        p1, p2 = fk(o, L1, a1, L2, -a2)
        limb(ctx, o, p1, p2, 17, fill=color)
        ell(ctx, p2[0] + 8, p2[1] - 1, 19, 10)
        fill_ink(ctx, SHOE, 3.4)

    leg((-8, hip[1]), P["hipF"], P["kneeF"], CREAM_D)     # far leg first
    ctx.save()
    ctx.translate(hip[0], hip[1])
    ctx.rotate(P["lean"])
    # far arm
    f1, f2 = fk(shoulder, A1, P["shF"], A2, P["elF"])
    limb(ctx, shoulder, f1, f2, 14, fill=CREAM_D)
    ell(ctx, f2[0], f2[1], 9, 9)
    fill_ink(ctx, CREAM_D, 3.2)
    # torso + shorts
    rrect(ctx, -29, -TORSO, 58, TORSO + 8, 24)
    fill_ink(ctx, shirt, 4.4)
    rrect(ctx, -31, -12, 62, 26, 10)
    fill_ink(ctx, SHORTS, 3.6)
    # near arm
    n1, n2 = fk(shoulder, A1, shN, A2, elN)
    limb(ctx, shoulder, n1, n2, 14)
    ell(ctx, n2[0], n2[1], 9.5, 9.5)
    fill_ink(ctx, CREAM, 3.4)
    hand_n = world(n2[0], n2[1])
    hand_f = world(f2[0], f2[1])
    # head
    ctx.save()
    ctx.translate(0, -TORSO - 40)
    ctx.rotate(P["tilt"])
    _boy_head(ctx, R, F, band, flutter, t)
    ctx.restore()
    ctx.restore()
    leg((8, hip[1]), P["hipN"], P["kneeN"], CREAM)        # near leg on top
    ctx.restore()
    return dict(hand_n=hand_n, hand_f=hand_f)


def run_pose(phi, amp=1.0):
    s, c = math.sin(phi), math.cos(phi)
    return dict(lean=0.22, bob=abs(c) * 9 * amp, hipY=76.0,
                hipN=0.95 * s * amp, kneeN=1.15 * max(0.0, c) * amp + 0.1,
                hipF=-0.95 * s * amp, kneeF=1.15 * max(0.0, -c) * amp + 0.1,
                shN=-0.9 * s * amp, elN=1.1, shF=0.9 * s * amp, elF=1.1)


# ----------------------------------------------------------------------------- the dog
def dog(ctx, x, y, s=1.0, facing=1, mode="stand", t=0.0, tilt=0.0, perk=0.0, wag_amp=0.3,
        wag_rate=9.0, eye="open", tongue=0.0, bandana=False, phi=0.0, hope=0.0, coat=CREAM):
    """Cream minimalist dog, facing +x before mirroring. Feet touch (x,y).
    Returns world anchors: mouth, collar, back(u) with u in [-1 rump .. +1 neck] (sit mode)."""
    def wp(lx, ly):
        return (x + facing * s * lx, y + s * ly)

    def rot_about(p, piv, a):
        dx, dy = p[0] - piv[0], p[1] - piv[1]
        c, sn = math.cos(a), math.sin(a)
        return (piv[0] + c * dx - sn * dy, piv[1] + sn * dx + c * dy)

    ctx.save()
    ctx.translate(x, y)
    ctx.scale(facing * s, s)

    bob = 0.0
    if mode == "run":
        bob = abs(math.sin(phi)) * 11
    ctx.translate(0, -bob)

    breathe = 1.0 + 0.012 * math.sin(t * 2.2)
    legs = []
    if mode == "stand":
        HC, piv = (96, -150), (62, -122)
        body = (0, -100, 82 * breathe, 46 * breathe, 0.0)
        legs = [((36, -72), 0.04, -0.04, 36, 34, CREAM_D), ((-40, -72), -0.30, 0.55, 38, 36, CREAM_D),
                ((52, -72), 0.02, -0.02, 36, 34, coat), ((-56, -72), -0.32, 0.55, 38, 36, coat)]
        tail_base, tail_a = (-80, -118), 1.05
        collar = (66, -112)
    elif mode == "run":
        HC, piv = (104, -152), (66, -124)
        body = (0, -102, 82, 44, -0.06 * math.sin(phi))
        sp, cp = math.sin(phi), math.cos(phi)
        legs = [((36, -74), 0.9 * math.sin(phi + 0.5), -0.9 * max(0, math.cos(phi + 0.5)) - 0.1, 36, 34, CREAM_D),
                ((-40, -74), -0.3 + 0.9 * math.sin(phi + 3.1), 0.3 + 0.9 * max(0, -math.cos(phi + 3.1)), 38, 36, CREAM_D),
                ((52, -74), 0.9 * sp, -0.9 * max(0, cp) - 0.1, 36, 34, coat),
                ((-56, -74), -0.3 + 0.9 * math.sin(phi + 2.6), 0.3 + 0.9 * max(0, -math.cos(phi + 2.6)), 38, 36, coat)]
        tail_base, tail_a = (-80, -122), 0.75
        collar = (70, -114)
    else:  # sit
        HC, piv = (78, -205), (50, -170)
        body = None
        tail_base, tail_a = (-76, -36), 0.35
        collar = (52, -160)

    # tail (behind body)
    wag = wag_amp * math.sin(t * wag_rate)
    ta = tail_a + wag
    tip = (tail_base[0] - 66 * math.cos(ta), tail_base[1] - 66 * math.sin(ta) * (1.0 if mode != "sit" else 0.55))
    mid = ((tail_base[0] + tip[0]) / 2 - 6, (tail_base[1] + tip[1]) / 2 + 10)
    for c, w in ((INK, 21), (coat, 14)):
        col(ctx, c)
        ctx.set_line_width(w)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*tail_base)
        ctx.curve_to(mid[0], mid[1], mid[0], mid[1], tip[0], tip[1])
        ctx.stroke()

    # legs behind / body
    def draw_leg(spec):
        hipp, a1, a2, l1, l2, c = spec
        p1, p2 = fk(hipp, l1, a1, l2, a2)
        limb(ctx, hipp, p1, p2, 15, fill=c, ol=3.2)
        ell(ctx, p2[0] + 5, p2[1] - 1, 14, 7.5)
        fill_ink(ctx, c, 3.0)

    if mode in ("stand", "run"):
        for sp_ in legs[:2]:
            draw_leg(sp_)
        ell(ctx, body[0], body[1], body[2], body[3], body[4])
        fill_ink(ctx, coat, 4.4)
        ell(ctx, -14, -128, 22, 12, 0.0)          # saddle patch
        col(ctx, TAN, 0.55)
        ctx.fill()
        for sp_ in legs[2:]:
            draw_leg(sp_)
    else:
        ell(ctx, -26, -46, 55, 45)                                    # haunch
        fill_ink(ctx, coat, 4.4)
        ell(ctx, -4, -6, 28, 9)                                        # hind paw
        fill_ink(ctx, CREAM_D, 3.2)
        ell(ctx, 8, -112, 76, 40, -1.0)                                # torso rising to the chest
        fill_ink(ctx, coat, 4.4)
        limb(ctx, (46, -96), (47, -50), (47, -8), 15, fill=coat, ol=3.2)  # front legs
        ell(ctx, 53, -5, 15, 8)
        fill_ink(ctx, coat, 3.0)
        limb(ctx, (62, -98), (62, -50), (62, -8), 15, fill=CREAM_D, ol=3.2)

    # neck/collar and bandana
    cx_, cy_ = collar
    col(ctx, (0.34, 0.21, 0.12))
    ctx.set_line_width(11)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(cx_ - 8, cy_ - 16)
    ctx.line_to(cx_ + 12, cy_ + 12)
    ctx.stroke()
    ell(ctx, cx_ + 10, cy_ + 20, 6, 6)
    fill_ink(ctx, (0.95, 0.78, 0.25), 2.6)
    if bandana:
        flap = math.sin(t * 6) * 3
        ctx.new_path()
        ctx.move_to(cx_ - 14, cy_ - 14)
        ctx.line_to(cx_ + 26, cy_ + 2)
        ctx.line_to(cx_ + 8 + flap, cy_ + 46)
        ctx.close_path()
        fill_ink(ctx, RED, 3.4)

    # head (rotates about the neck pivot)
    ctx.save()
    ctx.translate(piv[0], piv[1])
    ctx.rotate(tilt)
    ctx.translate(-piv[0], -piv[1])
    hx, hy = HC
    ear_c = (hx - 14 + perk * 8, hy - 2 - perk * 36)
    ear_r = 0.30 - perk * 0.62
    ell(ctx, hx + 10, hy - 4 - perk * 30, 14, 30 - perk * 8, -0.15 + ear_r * 0.5)    # far ear
    fill_ink(ctx, TAN_D, 3.4)
    ell(ctx, hx, hy, 41, 39)
    fill_ink(ctx, coat, 4.4)
    ell(ctx, hx + 38, hy + 13, 31, 21, 0.08)                                           # snout
    fill_ink(ctx, coat, 4.0)
    ell(ctx, hx + 64, hy + 3, 10, 8)                                                   # nose
    col(ctx, INK)
    ctx.fill()
    col(ctx, INK)                                                                      # mouth
    ctx.set_line_width(3.4)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(hx + 62, hy + 12)
    ctx.curve_to(hx + 52, hy + 26, hx + 38, hy + 28, hx + 26, hy + 22)
    ctx.stroke()
    if tongue > 0.02:
        ell(ctx, hx + 44, hy + 30 + 6 * tongue, 8, 13 * tongue)
        fill_ink(ctx, (0.96, 0.55, 0.62), 2.8)
    ex, ey = hx + 15, hy - 7                                                            # eye
    col(ctx, INK)
    if eye in ("open", "hope"):
        k = 1.25 if eye == "hope" else 1.0
        ell(ctx, ex, ey, 8.5 * k, 10.5 * k)
        ctx.fill()
        col(ctx, (1, 1, 1))
        ctx.arc(ex + 3, ey - 4, 3.6 * k, 0, 2 * math.pi)
        ctx.fill()
        ctx.arc(ex - 3, ey + 4, 1.8 * k, 0, 2 * math.pi)
        ctx.fill()
    elif eye == "happy":
        ctx.set_line_width(4.2)
        ctx.arc(ex, ey + 7, 9, 1.15 * math.pi, 1.85 * math.pi)
        ctx.stroke()
    brow_up = 7 + 9 * hope                                                              # tan eyebrow dot
    ell(ctx, ex + 1, ey - 13 - brow_up * 0.5, 5.5, 3.6, -0.3 * hope)
    col(ctx, TAN_D)
    ctx.fill()
    ell(ctx, hx - 15, hy - 2 - perk * 30, 15, 31 - perk * 8, ear_r)                     # near ear
    fill_ink(ctx, TAN, 3.6)
    ctx.restore()

    ctx.restore()

    mouth_l = rot_about((hx + 44, hy + 24), piv, tilt)
    anchors = dict(mouth=wp(mouth_l[0], mouth_l[1] - bob), collar=wp(cx_ + 6, cy_ + 2 - bob))
    if mode == "sit":
        def back(u):
            ux, uy = u * 76.0, -44.0
            r = -1.0
            return wp(8 + ux * math.cos(r) - uy * math.sin(r), -112 + ux * math.sin(r) + uy * math.cos(r))
        anchors["back"] = back
        anchors["head"] = wp(*rot_about((hx, hy), piv, tilt))
    else:
        anchors["head"] = wp(*rot_about((hx, hy), piv, tilt))
    return anchors


def leash_on_floor(ctx, mouth, floor_y, facing, t, lw=7.0):
    """Handle loop held in the mouth, strap hangs, rests ON the floor and ends in a metal clip."""
    mx, my = mouth
    f = facing
    ex, ey = mx + 120 * f, floor_y - lw * 0.5 - 1
    pts = [(mx, my), (mx + 2 * f, my + 0.72 * (ey - my)), (ex - 55 * f, ey), (ex, ey)]
    for c, w in ((INK, lw + 5), (TAN, lw)):
        col(ctx, c)
        ctx.set_line_width(w)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*pts[0])
        ctx.curve_to(*pts[1], *pts[2], *pts[3])
        ctx.stroke()
    rrect(ctx, ex - 5, ey - 7, 18 * f if f > 0 else -18, 14, 4) if False else None
    ell(ctx, ex + 8 * f, ey - 1, 9, 6)                    # clip resting on the floor
    fill_ink(ctx, (0.72, 0.74, 0.78), 2.6)
    ell(ctx, mx + 6 * f, my + 3, 13, 9, 0.5 * f)           # handle loop in the mouth
    col(ctx, TAN)
    ctx.set_line_width(5)
    col(ctx, INK)
    ctx.set_line_width(10)
    ctx.stroke_preserve()
    col(ctx, TAN)
    ctx.set_line_width(5)
    ctx.stroke()


def leash_between(ctx, a, b, phi, lw=6.0):
    dx, dy = b[0] - a[0], b[1] - a[1]
    sag = 26 + 9 * math.sin(phi * 2)
    p1 = (a[0] + dx * 0.33, a[1] + dy * 0.33 + sag)
    p2 = (a[0] + dx * 0.66, a[1] + dy * 0.66 + sag)
    for c, w in ((INK, lw + 4), (TAN, lw)):
        col(ctx, c)
        ctx.set_line_width(w)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*a)
        ctx.curve_to(*p1, *p2, *b)
        ctx.stroke()


# ----------------------------------------------------------------------------- props
def alarm_clock(ctx, x, y, s, t, ringing, pressed, lit, display="5:00"):
    """Origin = bottom centre of the clock. lit 0..1 = brightness of the red digits."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(s, s)
    if ringing:
        ctx.rotate(math.sin(t * 150) * 0.018)
        for k in range(3):
            u = (t * 3.2 + k / 3.0) % 1.0
            r = 62 + u * 44
            col(ctx, RED, (1 - u) * 0.55)
            ctx.set_line_width(3.2)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.new_path()
            ctx.arc(0, -36, r, -0.55, 0.55)
            ctx.stroke()
            ctx.new_path()
            ctx.arc(0, -36, r, math.pi - 0.55, math.pi + 0.55)
            ctx.stroke()
    for fx in (-30, 30):                                           # feet
        rrect(ctx, fx - 7, -9, 14, 9, 3)
        fill_ink(ctx, (0.2, 0.2, 0.25), 2.4)
    by = 5.0 if pressed else 0.0                                   # SNOOZE button on top
    rrect(ctx, -26, -84 + by, 52, 16, 7)
    fill_ink(ctx, (0.46, 0.09, 0.11), 2.6)
    draw_text(ctx, "SNOOZE", 0, -72 + by, 9.5, (1, 0.85, 0.85), align="center", font=MONO_FONT, spacing=0.6)
    rrect(ctx, -47, -70, 94, 62, 13)
    fill_ink(ctx, (0.13, 0.13, 0.17), 3.2, ink=(0.45, 0.45, 0.54))
    rrect(ctx, -39, -62, 78, 46, 7)
    fill_ink(ctx, (0.045, 0.03, 0.04), 2.0, ink=(0.3, 0.3, 0.36))
    if lit > 0.01:
        glow(ctx, 0, -40, 92, RED, 0.35 * lit)
        draw_text(ctx, display, 0, -27, 41, RED, align="center", font=MONO_FONT, alpha=lit,
                  glow_c=RED, glow_w=5.5, spacing=1.0)
    ctx.restore()


def window_moon(ctx, x, y, w, h, t):
    rrect(ctx, x, y, w, h, 6)
    ctx.save()
    ctx.clip_preserve()
    g = cairo.LinearGradient(0, y, 0, y + h)
    g.add_color_stop_rgb(0, 0.035, 0.05, 0.13)
    g.add_color_stop_rgb(1, 0.10, 0.15, 0.30)
    ctx.set_source(g)
    ctx.paint()
    for i in range(14):                                              # stars
        sx, sy = x + 12 + h01(5, i, 1) * (w - 24), y + 10 + h01(5, i, 2) * (h * 0.7)
        col(ctx, (1, 1, 1), 0.35 + 0.4 * (0.5 + 0.5 * math.sin(t * 1.3 + i)))
        ctx.arc(sx, sy, 1.3, 0, 2 * math.pi)
        ctx.fill()
    mx, my = x + w * 0.62, y + h * 0.30
    glow(ctx, mx, my, 120, (0.7, 0.8, 1.0), 0.30)
    ctx.push_group()                                                 # crescent = disc minus offset disc
    col(ctx, (0.95, 0.96, 0.88))
    ctx.arc(mx, my, 42, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_operator(cairo.OPERATOR_DEST_OUT)
    ctx.arc(mx + 19, my - 9, 36, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_operator(cairo.OPERATOR_OVER)
    ctx.pop_group_to_source()
    ctx.paint()
    ctx.restore()
    rrect(ctx, x, y, w, h, 6)
    col(ctx, FURN_LINE, 0.9)
    ctx.set_line_width(5)
    ctx.stroke()
    col(ctx, FURN_LINE, 0.75)
    ctx.set_line_width(3.5)
    ctx.move_to(x + w / 2, y)
    ctx.line_to(x + w / 2, y + h)
    ctx.move_to(x, y + h * 0.5)
    ctx.line_to(x + w, y + h * 0.5)
    ctx.stroke()


def paper_brush(ctx, base, tip, w=14):
    """Grooming brush: wooden handle from the hand `base` to the head at `tip`."""
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    L = math.hypot(dx, dy) + 1e-6
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    hx, hy = tip[0] - ux * 16, tip[1] - uy * 16
    for c, ww in ((INK, 12), ((0.62, 0.42, 0.24), 7)):
        col(ctx, c)
        ctx.set_line_width(ww)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*base)
        ctx.line_to(hx, hy)
        ctx.stroke()
    ctx.new_path()                                                  # head
    pts = [(hx + nx * 17, hy + ny * 17), (tip[0] + nx * 14, tip[1] + ny * 14),
           (tip[0] - nx * 14, tip[1] - ny * 14), (hx - nx * 17, hy - ny * 17)]
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    fill_ink(ctx, (0.80, 0.30, 0.30), 3.4)
    col(ctx, INK)                                                    # bristles
    ctx.set_line_width(2.4)
    for k in range(-2, 3):
        bx, by = tip[0] + nx * k * 5.5, tip[1] + ny * k * 5.5
        ctx.move_to(bx, by)
        ctx.line_to(bx + ux * 6, by + uy * 6)
    ctx.stroke()


def fist(ctx, x, y, sleeve):
    far = (x + 520, y - 620)
    mid = (x + (far[0] - x) * 0.22, y + (far[1] - y) * 0.22)
    for c, w in ((INK, 88), (sleeve, 76)):
        col(ctx, c)
        ctx.set_line_width(w)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*mid)
        ctx.line_to(*far)
        ctx.stroke()
    for c, w in ((INK, 64), (CREAM, 55)):
        col(ctx, c)
        ctx.set_line_width(w)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x, y)
        ctx.line_to(*mid)
        ctx.stroke()
    ell(ctx, x, y, 60, 52)
    fill_ink(ctx, CREAM, 5)
    for i in range(4):
        ell(ctx, x - 40 + 26.5 * i, y + 36, 15.5, 17)
        fill_ink(ctx, CREAM, 4)
    ell(ctx, x - 57, y + 4, 17, 24, 0.5)
    fill_ink(ctx, CREAM, 4)


# ----------------------------------------------------------------------------- shared timing helpers
def heart_times():
    out, t = [], T_HEART_ON
    while t < T_HEART_OFF:
        out.append(t)
        t += lerp(1.05, 0.52, (t - T_HEART_ON) / (T_HEART_OFF - T_HEART_ON))
    return out


HEART_T = heart_times() if True else []


def heart_pulse(t):
    p = 0.0
    for tb in HEART_T:
        d = t - tb
        if 0 <= d < 0.6:
            p = max(p, math.exp(-d * 9.0) + 0.55 * math.exp(-max(0.0, d - 0.22) * 11.0) * (1.0 if d > 0.22 else 0.0))
    return clamp(p)


# ----------------------------------------------------------------------------- shadow (excuse) figure
def shadow_fig(ctx, t, bx, by, k, talk):
    sc = 0.62 + 0.38 * k
    sway = math.sin(t * 1.1) * 9
    breathe = math.sin(t * 2.0) * 4
    ctx.save()
    ctx.translate(bx, by)
    ctx.scale(sc, sc)
    glow(ctx, 0, -230, 430, RED, 0.34 * k * (0.85 + 0.15 * math.sin(t * 3)))
    ink = (0.025, 0.0, 0.015)

    def shapes():
        ctx.new_path()                                               # cloak, ragged hem
        ctx.move_to(-120, 0)
        for i in range(9):
            ctx.line_to(-120 + i * 30, (-14 if i % 2 else 6))
        ctx.line_to(120, 0)
        ctx.curve_to(112, -150, 70 + sway, -270, 44 + sway, -318 + breathe)
        ctx.line_to(-44 + sway, -318 + breathe)
        ctx.curve_to(-70 + sway, -270, -112, -150, -120, 0)
        ctx.close_path()

    shapes()
    col(ctx, RED, 0.55 * k)
    ctx.set_line_width(7)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.stroke_preserve()
    col(ctx, ink)
    ctx.fill()
    ell(ctx, sway, -372 + breathe, 58, 62)
    col(ctx, RED, 0.55 * k)
    ctx.set_line_width(7)
    ctx.stroke_preserve()
    col(ctx, ink)
    ctx.fill()
    # reaching arm toward the sleeper + a hanging arm
    shoulder = (62 + sway, -285 + breathe)
    reach = (300 + 18 * math.sin(t * 1.6), -120 + 16 * math.sin(t * 1.3 + 1))
    a1, a2 = ik(shoulder, reach, 150, 150, bend=-1)
    p1, p2 = fk(shoulder, 150, a1, 150, a2)
    for c, w in ((RED, 30), (ink, 22)):
        col(ctx, c, 0.55 * k if c == RED else 1.0)
        ctx.set_line_width(w)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.move_to(*shoulder)
        ctx.line_to(*p1)
        ctx.line_to(*p2)
        ctx.stroke()
    col(ctx, ink)
    ctx.set_line_width(7)
    for j in range(3):                                               # claws
        ctx.move_to(*p2)
        ctx.line_to(p2[0] + 38, p2[1] + (j - 1) * 20)
    ctx.stroke()
    # glowing eyes + grin
    for ex in (-23 + sway, 23 + sway):
        glow(ctx, ex, -380 + breathe, 38, (1.0, 0.5, 0.45), 0.55 * k)
        ell(ctx, ex, -380 + breathe, 13, 7, 0.28 if ex < sway else -0.28)
        col(ctx, (1.0, 0.86, 0.78), k)
        ctx.fill()
    gy = -352 + breathe
    ctx.new_path()
    ctx.move_to(-36 + sway, gy)
    ctx.curve_to(-20 + sway, gy + 20 + 22 * talk, 20 + sway, gy + 20 + 22 * talk, 36 + sway, gy)
    ctx.curve_to(20 + sway, gy + 6, -20 + sway, gy + 6, -36 + sway, gy)
    ctx.close_path()
    col(ctx, (1.0, 0.62, 0.55), k)
    ctx.fill()
    col(ctx, ink, k)
    ctx.set_line_width(3)
    for i in range(-3, 4):
        ctx.move_to(i * 9 + sway, gy + 3)
        ctx.line_to(i * 9 + sway, gy + 12 + 16 * talk)
    ctx.stroke()
    ctx.restore()


# ----------------------------------------------------------------------------- scenes
def sc_bedroom(ctx, t, film):
    boil = int(t * 8)
    ctx.save()
    z = 1.0 + 0.045 * sstep(0, 29, t)                                # slow push-in
    ctx.translate(640 + 25 * sstep(14, 29, t), 410)
    ctx.scale(z, z)
    ctx.translate(-640, -410)
    g = cairo.LinearGradient(0, 0, 0, 560)
    g.add_color_stop_rgb(0, 0.075, 0.08, 0.115)
    g.add_color_stop_rgb(1, 0.042, 0.042, 0.065)
    ctx.set_source(g)
    ctx.rectangle(-100, -80, W + 200, 640)
    ctx.fill()
    g = cairo.LinearGradient(0, 560, 0, H)
    g.add_color_stop_rgb(0, 0.05, 0.045, 0.06)
    g.add_color_stop_rgb(1, 0.018, 0.018, 0.026)
    ctx.set_source(g)
    ctx.rectangle(-100, 560, W + 200, H - 560 + 100)
    ctx.fill()
    hand_line(ctx, -80, 560, W + 80, 560, 11, boil, amp=1.3, lw=2.6, alpha=0.6)
    hand_line(ctx, -80, 610, W + 80, 611, 12, boil, amp=1.6, lw=2.0, alpha=0.22)
    hand_line(ctx, -80, 668, W + 80, 667, 13, boil, amp=1.8, lw=1.8, alpha=0.14)

    # window + moonlight beam
    window_moon(ctx, 110, 70, 240, 270, t)
    g = cairo.LinearGradient(230, 340, 420, 560)
    g.add_color_stop_rgba(0, 0.45, 0.6, 1.0, 0.16)
    g.add_color_stop_rgba(1, 0.45, 0.6, 1.0, 0.03)
    ctx.set_source(g)
    ctx.move_to(112, 342)
    ctx.line_to(348, 342)
    ctx.line_to(520, 560)
    ctx.line_to(190, 560)
    ctx.close_path()
    ctx.fill()

    # the excuse shadow (behind the bed)
    k = sstep(T_SHADOW_IN, T_SHADOW_IN + 2.2, t) * (1 - sstep(28.4, 29.0, t))
    talk = 0.0
    for tw, _txt, _pos in WHISPERS:
        if tw <= t < tw + 1.7:
            talk = 0.5 + 0.5 * math.sin(t * 19)
    pulse = heart_pulse(t)
    if k > 0.01:
        shadow_fig(ctx, t, 930, 505, k, talk)

    # bedside table + clock
    rrect(ctx, 560, 432, 132, 128, 8)
    fill_ink(ctx, FURN, 3.0, ink=FURN_LINE)
    rrect(ctx, 574, 448, 104, 38, 6)
    col(ctx, FURN_LINE, 0.6)
    ctx.set_line_width(2.5)
    ctx.stroke()
    ringing = t >= T_ALARM_ON
    alarm_clock(ctx, 626, 432, 1.0, t, ringing, False, 0.85 + 0.15 * math.sin(t * 6) * (1 if ringing else 0.2))

    # dog waiting (leash in mouth, resting on the floor)
    hope = sstep(T_SHADOW_IN + 0.5, T_SHADOW_IN + 2.0, t)
    tilt = 0.03 * math.sin(t * 0.7) + 0.26 * hope * (0.8 + 0.2 * math.sin(t * 1.7))
    wag = 0.32 * (1 - sstep(11, 14, t)) + 0.10 * sstep(15.5, 17, t) * (1 - sstep(28, 29, t))
    blink = (t % 3.4) < 0.12
    a = dog(ctx, 392, 560, 1.0, 1, mode="stand", t=t, tilt=tilt, perk=0.55 * hope, wag_amp=wag,
            wag_rate=7.5, eye="happy" if blink else ("hope" if hope > 0.3 else "open"), hope=hope,
            coat=film["coat"])
    leash_on_floor(ctx, a["mouth"], 560, 1, t)

    # bed + sleeper
    rrect(ctx, 724, 470, 500, 48, 10)
    fill_ink(ctx, FURN, 3.0, ink=FURN_LINE)
    for lx in (744, 1190):
        rrect(ctx, lx, 516, 18, 44, 4)
        fill_ink(ctx, FURN, 2.6, ink=FURN_LINE)
    rrect(ctx, 1186, 350, 38, 170, 10)
    fill_ink(ctx, FURN, 3.0, ink=FURN_LINE)
    rrect(ctx, 1020, 436, 156, 36, 16)
    fill_ink(ctx, (0.62, 0.60, 0.56), 3.0, ink=FURN_LINE)
    breathe = math.sin(t * 1.25) * 2.6
    cover = sstep(12.4, 13.4, t)
    ell(ctx, 1104, 420 - cover * 4, 50, 48, -0.3)
    fill_ink(ctx, CREAM, 4.2)
    F = dict(eye="closed", mouth="sleep", brow=0.0, browY=0.0, gx=2.0)
    ctx.save()
    ctx.translate(1104, 424)
    ctx.rotate(-0.3)
    ctx.scale(0.8, 0.8)
    _brows(ctx, F)
    _eyes(ctx, F)
    _mouth(ctx, F)
    ctx.restore()
    ctx.new_path()                                                    # hair on the pillow side
    ctx.arc(1104, 420, 53, math.pi * 1.0, math.pi * 1.85)
    ctx.close_path()
    fill_ink(ctx, HAIR, 3.6)
    top = 462 - 24 * cover                                            # blanket pulled up at ~12.5 s
    ctx.new_path()
    ctx.move_to(754, 508)
    ctx.curve_to(780, 466 + breathe, 900, 458 + breathe, 980, top + 4 + breathe)
    ctx.curve_to(1040, top - 6 + breathe, 1110, top + 6 + breathe, 1168, top + 22)
    ctx.line_to(1176, 510)
    ctx.close_path()
    fill_ink(ctx, (0.20, 0.26, 0.40), 3.6, ink=(0.45, 0.50, 0.66))
    col(ctx, (0.45, 0.5, 0.66), 0.5)
    ctx.set_line_width(2.4)
    for fx in (850, 930, 1010):
        ctx.move_to(fx, 480 + breathe)
        ctx.curve_to(fx + 8, 490, fx - 6, 500, fx + 2, 508)
    ctx.stroke()
    for i in range(3):                                                # Z z z
        u = ((t * 0.35 + i / 3.0) % 1.0)
        draw_text(ctx, "z", 1150 + i * 24 + u * 18, 372 - u * 70 - i * 18, 22 + i * 8,
                  (0.8, 0.85, 1.0), align="center", alpha=(1 - u) * 0.8 * (1 - cover), font=HAND_FONT)

    # spotlight on the dog during beat 2
    sp = sstep(15.0, 17.0, t) * (1 - sstep(28.4, 29.0, t))
    if sp > 0.01:
        g = cairo.LinearGradient(0, 0, 0, 560)
        g.add_color_stop_rgba(0, 1, 0.96, 0.82, 0.22 * sp)
        g.add_color_stop_rgba(1, 1, 0.96, 0.82, 0.05 * sp)
        ctx.set_source(g)
        ctx.move_to(366, -20)
        ctx.line_to(418, -20)
        ctx.line_to(590, 566)
        ctx.line_to(206, 566)
        ctx.close_path()
        ctx.fill()
        ell(ctx, 398, 568, 196, 24)
        col(ctx, (1, 0.96, 0.82), 0.20 * sp)
        ctx.fill()
    dust(ctx, t, 31, (150, 60, 760, 590), 60, (0.85, 0.9, 1.0), 0.45, spot=(300, 400, 280))
    if sp > 0.01:
        dust(ctx, t, 32, (210, 40, 600, 570), 46, (1, 0.95, 0.8), 0.75 * sp, spot=(398, 330, 230))

    # whispers (typewriter, never over characters: upper right)
    for tw, txt, pos in WHISPERS:
        tt = t - tw
        if 0 <= tt < 3.2:
            al = (1 - sstep(2.4, 3.2, tt)) * k
            draw_text(ctx, txt, pos[0], pos[1], 60, (0.92, 0.22, 0.24), align="left", reveal=sstep(0, 0.9, tt),
                      alpha=al, glow_c=RED, glow_w=5.0, jitter=1.6, t=t)
    ctx.restore()

    # mood overlays: red wash + heartbeat vignette
    if k > 0.01:
        col(ctx, RED, 0.06 * k + 0.10 * pulse * k)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
    vignette(ctx, 0.62 + 0.18 * pulse)
    if pulse > 0.02:
        g = cairo.RadialGradient(W / 2, H / 2, H * 0.30, W / 2, H / 2, H * 0.95)
        g.add_color_stop_rgba(0, 0.6, 0, 0.05, 0)
        g.add_color_stop_rgba(1, 0.6, 0, 0.05, 0.38 * pulse)
        ctx.set_source(g)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()


def sc_closeup(ctx, t, film):
    boil = int(t * 8)
    post = max(0.0, t - T_SLAM)
    shake = math.exp(-post * 9.0) * 14.0 if t >= T_SLAM else 0.0
    ctx.save()
    ctx.translate((h01(boil, 1, 9) - 0.5) * shake * 2, (h01(boil, 2, 9) - 0.5) * shake * 2)
    ctx.set_source_rgb(0.018, 0.016, 0.022)
    ctx.paint()
    ringing = t < T_SLAM
    lit = 1.0 if ringing else 0.12 + 0.88 * math.exp(-post * 5.0)
    glow(ctx, 640, 380, 620, RED, 0.28 * lit)
    hand_line(ctx, -50, 640, W + 50, 640, 21, boil, amp=1.5, lw=2.4, alpha=0.4)
    pressed = T_SLAM + 0.04 <= t < T_SLAM + 0.45
    alarm_clock(ctx, 640, 560, 4.2, t, ringing, pressed, lit)
    # hand
    if t < 29.7:
        hp = None
    elif t < 29.95:
        u = sstep(29.7, 29.95, t)
        hp = (lerp(1020, 700, u) + math.sin(t * 40) * 2, lerp(-170, -40, u))
    elif t < 30.04:
        u = seg(t, 29.95, 30.04) ** 2
        hp = (lerp(700, 640, u), lerp(-40, 132, u))
    elif t < 30.45:
        hp = (640, 132)
    else:
        u = sstep(30.45, 30.95, t)
        hp = (lerp(640, 780, u), lerp(132, -230, u))
    if hp is not None:
        fist(ctx, hp[0], hp[1], film["shirt"])
    dust(ctx, t, 41, (200, 80, 1100, 600), 40, (1, 0.7, 0.65), 0.35, spot=(640, 380, 420))
    ctx.restore()
    vignette(ctx, 0.55)


def sc_daycard(ctx, t, film):
    boil = int(t * 8)
    ctx.set_source_rgb(0.015, 0.014, 0.02)
    ctx.paint()
    glow(ctx, 640, 380, 560, RED, 0.22)
    u = seg(t, T_CARD, T_CARD + 0.35)
    k = lerp(1.35, 1.0, ease_out_back(u))
    sh = math.exp(-(t - T_CARD) * 14) * 7
    ctx.save()
    ctx.translate(640 + (h01(boil, 3) - 0.5) * sh, 392 + (h01(boil, 4) - 0.5) * sh)
    ctx.scale(k, k)
    draw_text(ctx, "DAY %d." % film["day"], 0, 60, 230, CREAM, align="center", glow_c=RED, glow_w=6)
    wavy(ctx, -300, 300, 100, 7, 56, seg(t, T_CARD + 0.25, T_CARD + 0.8), 9, RED, phase=t * 3)
    ctx.restore()
    dust(ctx, t, 51, (0, 0, W, H), 50, (1, 0.9, 0.85), 0.4)
    vignette(ctx, 0.6)


def _buildings(seed, period, hmin, hmax, wmin, wmax):
    out, x, i = [], 0.0, 0
    while x < period:
        w = wmin + h01(seed, i, 1) * (wmax - wmin)
        h = hmin + h01(seed, i, 2) * (hmax - hmin)
        out.append((x, w, h, i))
        x += w + 6 + h01(seed, i, 3) * 20
        i += 1
    return out, x


_BCACHE = {}


def draw_buildings(ctx, scroll, seed, base_y, hmin, hmax, wmin, wmax, color, win_alpha, period=2600):
    key = (seed, hmin, hmax, wmin, wmax)
    if key not in _BCACHE:
        _BCACHE[key] = _buildings(seed, period, hmin, hmax, wmin, wmax)
    blds, total = _BCACHE[key]
    off = -(scroll % total)
    for rep in (0, 1):
        for (bx, bw, bh, bi) in blds:
            x0 = bx + off + rep * total
            if x0 > W or x0 + bw < 0:
                continue
            col(ctx, color)
            ctx.rectangle(x0, base_y - bh, bw, bh + 4)
            ctx.fill()
            if win_alpha > 0:
                cols, rows = int(bw // 24), int(bh // 34)
                for cx in range(cols):
                    for cy in range(rows):
                        if h01(seed, bi, cx, cy) < 0.22:
                            col(ctx, (1.0, 0.78, 0.4), win_alpha * (0.6 + 0.4 * h01(seed, bi, cx, cy, 5)))
                            ctx.rectangle(x0 + 8 + cx * 24, base_y - bh + 14 + cy * 34, 11, 16)
                            ctx.fill()


def sc_run(ctx, t, film):
    tt = t - T_RUN
    boil = int(t * 8)
    g = cairo.LinearGradient(0, 0, 0, 612)
    g.add_color_stop_rgb(0, 0.02, 0.025, 0.06)
    g.add_color_stop_rgb(1, 0.115, 0.09, 0.17)
    ctx.set_source(g)
    ctx.rectangle(0, 0, W, 620)
    ctx.fill()
    glow(ctx, 930, 120, 170, (0.6, 0.7, 1.0), 0.16)
    col(ctx, (0.92, 0.94, 1.0))
    ctx.arc(930, 120, 30, 0, 2 * math.pi)
    ctx.fill()
    draw_buildings(ctx, tt * RUN_SPEED * 0.12, 71, 612, 150, 330, 70, 140, (0.065, 0.065, 0.11), 0.30)
    draw_buildings(ctx, tt * RUN_SPEED * 0.32, 73, 612, 110, 260, 60, 120, (0.04, 0.04, 0.075), 0.55)
    # road
    g = cairo.LinearGradient(0, 612, 0, H)
    g.add_color_stop_rgb(0, 0.06, 0.055, 0.075)
    g.add_color_stop_rgb(1, 0.02, 0.02, 0.03)
    ctx.set_source(g)
    ctx.rectangle(0, 612, W, H - 612)
    ctx.fill()
    hand_line(ctx, -40, 612, W + 40, 612, 61, boil, amp=1.2, lw=2.6, alpha=0.55)
    for i in range(10):
        x = (i * 190 - tt * RUN_SPEED) % (10 * 190) - 190
        col(ctx, (0.55, 0.55, 0.62), 0.35)
        rrect(ctx, x, 690, 96, 6, 3)
        ctx.fill()
    # streetlights
    for i in range(4):
        x = (i * 520 - tt * RUN_SPEED) % 2080 - 220
        g = cairo.LinearGradient(0, 330, 0, 640)
        g.add_color_stop_rgba(0, 1.0, 0.78, 0.4, 0.26)
        g.add_color_stop_rgba(1, 1.0, 0.78, 0.4, 0.02)
        ctx.set_source(g)
        ctx.move_to(x + 46, 330)
        ctx.line_to(x + 140, 640)
        ctx.line_to(x - 60, 640)
        ctx.close_path()
        ctx.fill()
        ell(ctx, x + 40, 640, 120, 14)
        col(ctx, (1.0, 0.8, 0.45), 0.13)
        ctx.fill()
        col(ctx, (0.17, 0.17, 0.21))
        ctx.set_line_width(8)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x, 614)
        ctx.line_to(x, 318)
        ctx.curve_to(x, 300, x + 20, 296, x + 46, 308)
        ctx.stroke()
        glow(ctx, x + 46, 314, 100, (1.0, 0.8, 0.45), 0.55)
        ell(ctx, x + 46, 312, 17, 8)
        fill_ink(ctx, (1.0, 0.92, 0.7), 2.4)
    # characters
    phi = 2 * math.pi * RUN_CAD * tt
    fl = 1.0
    face = dict(eye="determined", mouth="grit", brow=0.9, browY=1, gx=9.0)
    o = boy(ctx, 520, 662, 0.95, 1, pose=run_pose(phi), face=face, t=t, shirt=film["shirt"], band=True, flutter=fl)
    d = dog(ctx, 850, 666, 0.86, 1, mode="run", t=t, phi=phi * 1.0 + 1.0, eye="happy", tongue=0.9,
            bandana=False, perk=-0.3, coat=film["coat"])
    leash_between(ctx, o["hand_n"], d["collar"], phi)
    # rain + speed lines (over everything for depth)
    for i in range(150):
        near = i % 3 == 0
        sp = 900 if near else 640
        x = (h01(81, i, 1) * (W + 300) - tt * 260 - 40) % (W + 300) - 60
        yy = (h01(81, i, 2) * (H + 120) + tt * sp) % (H + 120) - 60
        ln = (34 if near else 22) * (0.7 + h01(81, i, 3) * 0.6)
        col(ctx, (0.72, 0.82, 1.0), 0.34 if near else 0.2)
        ctx.set_line_width(1.8 if near else 1.2)
        ctx.move_to(x, yy)
        ctx.line_to(x - ln * 0.28, yy + ln)
        ctx.stroke()
    for i in range(14):
        sp = 1700 + h01(91, i, 1) * 900
        ln = 160 + h01(91, i, 2) * 260
        x = W - ((h01(91, i, 3) * (W + 400) + tt * sp) % (W + 400)) + 200
        yy = 80 + h01(91, i, 4) * 560
        col(ctx, (1, 1, 1), 0.10 + 0.10 * h01(91, i, 5))
        ctx.set_line_width(1.8)
        ctx.move_to(x, yy)
        ctx.line_to(x + ln, yy)
        ctx.stroke()
    day_label(ctx, film, t)
    vignette(ctx, 0.5)


def day_label(ctx, film, t):
    a = sstep(T_RUN, T_RUN + 0.5, t) * (1 - sstep(T_TITLE0, T_TITLE0 + 0.6, t))
    if a <= 0:
        return
    draw_text(ctx, "DAY %d" % film["day"], 44, 62, 36, (0.84, 0.84, 0.88), alpha=a * 0.9, spacing=2.0)
    wavy(ctx, 44, 44 + 112, 78, 3.0, 24, 1.0, 3.6, RED, alpha=a, phase=t * 2)


def ground_y(x):
    return 604 + 12 * math.sin(x * 0.004 + 1.0)


def hills(ctx, base, amp, f1, f2, ph, color, alpha=1.0):
    ctx.new_path()
    ctx.move_to(-10, H + 10)
    x = -10
    while x <= W + 10:
        y = base + amp * math.sin(x * f1 + ph) + amp * 0.45 * math.sin(x * f2 + ph * 1.7)
        ctx.line_to(x, y)
        x += 8
    ctx.line_to(W + 10, H + 10)
    ctx.close_path()
    col(ctx, color, alpha)
    ctx.fill()


def sc_sunrise(ctx, t, film):
    tt = t - T_SUN
    g = cairo.LinearGradient(0, 0, 0, 520)
    g.add_color_stop_rgb(0, 0.13, 0.10, 0.28)
    g.add_color_stop_rgb(0.5, 0.78, 0.36, 0.30)
    g.add_color_stop_rgb(0.85, 1.0, 0.64, 0.26)
    g.add_color_stop_rgb(1, 1.0, 0.82, 0.45)
    ctx.set_source(g)
    ctx.rectangle(0, 0, W, 620)
    ctx.fill()
    sx, sy = 700, 430 - 26 * sstep(0, 8, tt)
    glow(ctx, sx, sy, 520, (1.0, 0.75, 0.35), 0.55)
    for i in range(7):                                                # slow god rays
        a = -1.2 + i * 0.4 + tt * 0.02
        col(ctx, (1.0, 0.82, 0.5), 0.07)
        ctx.move_to(sx, sy)
        ctx.line_to(sx + 900 * math.cos(a - 0.07), sy + 900 * math.sin(a - 0.07))
        ctx.line_to(sx + 900 * math.cos(a + 0.07), sy + 900 * math.sin(a + 0.07))
        ctx.close_path()
        ctx.fill()
    col(ctx, (1.0, 0.95, 0.75))
    ctx.arc(sx, sy, 66, 0, 2 * math.pi)
    ctx.fill()
    hills(ctx, 470, 26, 0.0045, 0.011, 0.3, (0.62, 0.30, 0.34))
    hills(ctx, 520, 30, 0.0050, 0.013, 1.9, (0.42, 0.20, 0.27))
    hills(ctx, 566, 26, 0.0060, 0.015, 3.6, (0.26, 0.12, 0.20))
    for i in range(9):                                                # birds
        bx = (i * 170 + tt * (30 + 6 * i)) % (W + 200) - 100
        by = 140 + (i % 4) * 36 + 10 * math.sin(tt * 2 + i)
        fl = math.sin(tt * 9 + i * 1.7) * 6
        col(ctx, (0.12, 0.06, 0.12), 0.8)
        ctx.set_line_width(2.4)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(bx - 10, by - fl)
        ctx.curve_to(bx - 6, by - 4, bx - 2, by - 2, bx, by)
        ctx.curve_to(bx + 2, by - 2, bx + 6, by - 4, bx + 10, by - fl)
        ctx.stroke()
    # foreground ground (near-black => crisp cream silhouettes) with warm rim light
    ctx.new_path()
    ctx.move_to(-10, H + 10)
    x = -10
    while x <= W + 10:
        ctx.line_to(x, ground_y(x))
        x += 8
    ctx.line_to(W + 10, H + 10)
    ctx.close_path()
    col(ctx, (0.055, 0.04, 0.06))
    ctx.fill_preserve()
    ctx.set_line_width(3.2)
    col(ctx, (1.0, 0.62, 0.30), 0.55)
    ctx.stroke()
    for i in range(26):                                               # grass blades
        gx = 20 + i * 50 + h01(3, i) * 20
        gyy = ground_y(gx)
        col(ctx, (0.055, 0.04, 0.06))
        ctx.set_line_width(3)
        ctx.move_to(gx, gyy + 2)
        ctx.curve_to(gx + 2, gyy - 10, gx + 6, gyy - 18, gx + 10 + 5 * math.sin(tt * 1.4 + i), gyy - 24)
        ctx.stroke()

    # brushing
    ox, dx = 520, 668
    gyo, gyd = ground_y(ox) + 2, ground_y(dx) + 2
    brush_u = lerp(-0.5, 0.35, 0.5 + 0.5 * math.sin(tt * 3.0))
    dg = dog(ctx, dx, gyd, 1.0, 1, mode="sit", t=t, tilt=0.06 * math.sin(tt * 1.3), wag_amp=0.55, wag_rate=15.0,
             eye="happy", tongue=0.85, bandana=True, hope=0.0, coat=film["coat"])
    tgt = dg["back"](brush_u)
    sh_world = (ox + 1.05 * 24, gyo - 24 - 66)
    ddx, ddy = tgt[0] - sh_world[0], tgt[1] - sh_world[1]
    L = math.hypot(ddx, ddy) + 1e-6
    ux, uy = ddx / L, ddy / L
    hand_t = (tgt[0] - ux * 50, tgt[1] - uy * 50)
    sit = dict(lean=0.30, bob=0.0, hipY=26.0, hipN=2.2, kneeN=1.9, hipF=2.0, kneeF=1.8, shF=0.8, elF=0.6, tilt=0.05)
    face = dict(eye="happy", mouth="smile", brow=0.0, browY=0.0, gx=8.0)
    ob = boy(ctx, ox, gyo, 1.05, 1, pose=sit, face=face, t=t, shirt=film["shirt"], band=True, flutter=0.3,
             reach=hand_t)
    paper_brush(ctx, ob["hand_n"], tgt)
    # fur tufts + hearts
    for k in range(max(0, int((tt - 1.5) / 0.21)), int(tt / 0.21) + 1):
        tk = k * 0.21
        age = tt - tk
        if age < 0 or age > 1.5:
            continue
        pu = lerp(-0.5, 0.35, 0.5 + 0.5 * math.sin(tk * 3.0))
        px, py = dg["back"](pu)
        px += -12 * age + (h01(k, 1) - 0.5) * 14
        py += -46 * age + 22 * age * age
        r = 4.5 * (1 - age / 1.5) + 1
        ell(ctx, px, py, r * 1.5, r)
        col(ctx, CREAM, 0.9 * (1 - age / 1.5))
        ctx.fill()
    for j in range(5):
        tb = 47.6 + j * 0.85
        age = t - tb
        if 0 <= age < 2.4 and t < 53.2:
            hx, hy = dg["head"]
            heart(ctx, hx + 20 + 18 * math.sin(age * 3 + j), hy - 60 - age * 38, 9 + 4 * math.sin(age * 4), RED,
                  alpha=1 - sstep(1.6, 2.4, age))
    dust(ctx, t, 61, (80, 80, 1200, 600), 55, (1.0, 0.86, 0.55), 0.55, spot=(700, 420, 520))
    day_label(ctx, film, t)
    vignette(ctx, 0.38)


def sc_title(ctx, t, film):
    title, l1, l2 = film["title"]
    tt = t - T_TITLE1
    ctx.set_source_rgb(0.03, 0.03, 0.04)
    ctx.paint()
    g = cairo.LinearGradient(0, 560, 0, H)
    g.add_color_stop_rgba(0, 1.0, 0.55, 0.25, 0.0)
    g.add_color_stop_rgba(1, 1.0, 0.55, 0.25, 0.20)
    ctx.set_source(g)
    ctx.rectangle(0, 560, W, H - 560)
    ctx.fill()
    glow(ctx, 640, 330, 620, (1.0, 0.95, 0.85), 0.07)
    dust(ctx, t, 71, (0, 0, W, H), 50, (1, 0.95, 0.88), 0.45, spot=(640, 330, 520))
    u = sstep(0.0, 0.7, tt)
    draw_text(ctx, title, 640, 330, 190, CREAM, align="center", alpha=u, reveal=seg(tt, 0.0, 0.8),
              glow_c=(1, 0.9, 0.8), glow_w=2.0)
    wid = text_width(ctx, title, 190) * 0.5
    wavy(ctx, 640 - wid, 640 + wid, 372, 7, 60, seg(tt, 0.7, 1.5), 9, RED, phase=t * 2.4)
    draw_text(ctx, l1, 640, 468, 44, (0.9, 0.9, 0.92), align="center", reveal=seg(t, 55.0, 56.4), alpha=sstep(55.0, 55.3, t))
    draw_text(ctx, l2, 640, 528, 52, CREAM, align="center", reveal=seg(t, 57.2, 58.6), alpha=sstep(57.2, 57.5, t),
              glow_c=RED, glow_w=2.2)
    vignette(ctx, 0.55)


def render(ctx, t, film):
    if t < T_CLOSE:
        sc_bedroom(ctx, t, film)
    elif t < T_CARD:
        sc_closeup(ctx, t, film)
    elif t < T_RUN:
        sc_daycard(ctx, t, film)
    elif t < T_X0:
        sc_run(ctx, t, film)
    elif t < T_X1:
        sc_run(ctx, t, film)
        layer(ctx, lambda c: sc_sunrise(c, t, film), sstep(T_X0, T_X1, t))
    elif t < T_TITLE0:
        sc_sunrise(ctx, t, film)
    elif t < T_TITLE1:
        sc_sunrise(ctx, t, film)
        layer(ctx, lambda c: sc_title(c, t, film), sstep(T_TITLE0, T_TITLE1, t))
    else:
        sc_title(ctx, t, film)
    # global overlays: slam flash, fade in / out
    if T_SLAM <= t < T_SLAM + 0.45:
        col(ctx, (1, 1, 1), 0.95 * (1 - sstep(T_SLAM, T_SLAM + 0.45, t)))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
    fade = (1 - sstep(0.0, 1.1, t)) + sstep(FILM_SECS - 0.7, FILM_SECS, t)
    if fade > 0.002:
        col(ctx, (0, 0, 0), clamp(fade))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()


# ----------------------------------------------------------------------------- film variants (scaling hooks)
SHIRTS = [(0.27, 0.33, 0.48), (0.42, 0.30, 0.30), (0.28, 0.42, 0.38)]
COATS = [CREAM, (0.94, 0.87, 0.74), (0.90, 0.88, 0.86)]
TITLES = [
    ("LOYALTY", "Motivation gets you started.", "Loyalty keeps you going."),
    ("TRUST", "Fear makes you hesitate.", "Trust makes you move."),
    ("PATIENCE", "Talent gets you noticed.", "Patience gets you there."),
    ("DISCIPLINE", "Mood comes and goes.", "Discipline shows up anyway."),
]
NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def lines_for(idx):
    day = idx + 1
    dw = NUMW[day] if day < len(NUMW) else str(day)
    title, l1, l2 = TITLES[idx % len(TITLES)]
    alt = idx % 3
    n5 = ["But he's still here.", "And still, he's here.", "He hasn't moved."][alt]
    n7 = ["Not for the motivation.", "Not because it was easy.", "Not for the applause."][alt]
    n8 = ["For the one who never skipped a morning.", "For the one who never stopped believing.",
          "For the one waiting at the door."][alt]
    n9 = ["Some days you will want to quit.", "Some days it will rain.", "Some days you will doubt it."][alt]
    n10 = ["Then you remember who is waiting.", "Then you remember who believes in you.",
           "Then you remember why you started."][alt]
    return [
        dict(id="n1", t=1.4, text="Every morning at five...", kind="narr"),
        dict(id="n2", t=3.9, text="...someone is already waiting.", kind="narr"),
        dict(id="n3", t=7.0, text="He doesn't bark. He doesn't beg.", kind="narr"),
        dict(id="n4", t=11.2, text="He just waits.", kind="narr"),
        dict(id="s1", t=17.0, text="You're tired.", kind="shadow"),
        dict(id="s2", t=22.0, text="Tomorrow.", kind="shadow"),
        dict(id="n5", t=24.7, text=n5, kind="narr"),
        dict(id="s3", t=26.6, text="Tomorrow.", kind="shadow"),
        dict(id="n6", t=32.4, text="Day %s." % dw, kind="narr"),
        dict(id="n7", t=36.0, text=n7, kind="narr"),
        dict(id="n8", t=39.8, text=n8, kind="narr"),
        dict(id="n9", t=46.0, text=n9, kind="narr"),
        dict(id="n10", t=50.0, text=n10, kind="narr"),
        dict(id="n11", t=55.0, text=l1, kind="narr"),
        dict(id="n12", t=57.2, text=l2, kind="narr"),
    ]


def make_film(idx):
    return dict(idx=idx, day=idx + 1, seed=1000 + idx * 37, shirt=SHIRTS[idx % len(SHIRTS)],
                coat=COATS[idx % len(COATS)], title=TITLES[idx % len(TITLES)], lines=lines_for(idx))


# ----------------------------------------------------------------------------- audio
def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.stderr.write("CMD FAILED: %s\n%s\n" % (" ".join(map(str, cmd)), r.stderr[-1800:]))
        raise RuntimeError("command failed")
    return r


def write_wav(path, arr):
    pcm = (np.clip(arr, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def read_audio(path, af=None):
    tmp = BUILD / ("_tmp_%d.wav" % int(time.time() * 1000))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path)]
    if af:
        cmd += ["-af", af]
    cmd += ["-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(tmp)]
    run(cmd)
    with wave.open(str(tmp), "rb") as w:
        raw = w.readframes(w.getnframes())
    tmp.unlink()
    return (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0).reshape(-1, 2)


class Stem:
    def __init__(self, n):
        self.n = n
        self.buf = np.zeros((n, 2), np.float32)

    def add(self, mono, t, gain=1.0, pan=0.0):
        i0 = int(t * SR)
        if i0 >= self.n or i0 + len(mono) <= 0:
            return
        s0 = max(0, -i0)
        i0 = max(0, i0)
        seg_ = mono[s0:s0 + (self.n - i0)]
        ang = (pan + 1.0) * math.pi / 4.0
        self.buf[i0:i0 + len(seg_), 0] += seg_ * gain * math.cos(ang)
        self.buf[i0:i0 + len(seg_), 1] += seg_ * gain * math.sin(ang)

    def add_stereo(self, st, t, gain=1.0):
        i0 = int(t * SR)
        if i0 >= self.n:
            return
        seg_ = st[:self.n - i0]
        self.buf[i0:i0 + len(seg_)] += seg_ * gain


def tvec(dur):
    return np.arange(int(SR * dur)) / SR


def mtof(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def piano_note(freq, dur, vel=0.5, seed=0):
    t = tvec(dur)
    rng = np.random.default_rng(seed)
    sig = np.zeros_like(t)
    for k, (amp, dec) in enumerate([(1.0, 1.1), (0.55, 1.7), (0.32, 2.4), (0.2, 3.2), (0.12, 4.0), (0.07, 5.0)], 1):
        f = freq * k * (1 + 0.0004 * k * k)
        sig += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 0.4)) * np.exp(-t * dec)
    sig *= (1 - np.exp(-t / 0.004))
    ham = rng.standard_normal(len(t)) * np.exp(-t * 90) * 0.05
    sig = sig + ham
    sig *= np.minimum(1.0, (dur - t) / 0.12)
    return (sig / (np.abs(sig).max() + 1e-9) * vel).astype(np.float32)


def alarm_beep(dur=0.24, freq=1046.5):
    t = tvec(dur)
    sig = (np.sin(2 * np.pi * freq * t) + 0.45 * np.sin(2 * np.pi * freq * 2.0 * t + 0.3) * np.exp(-t * 14)
           + 0.22 * np.sin(2 * np.pi * freq * 3.01 * t) * np.exp(-t * 22))
    env = (1 - np.exp(-t / 0.006)) * np.exp(-t * 9.0)
    return np.tanh(sig * env * 1.2).astype(np.float32) * 0.8


def click_snd(seed=1):
    rng = np.random.default_rng(seed)
    t = tvec(0.16)
    n = rng.standard_normal(len(t)) * np.exp(-t * 420)
    th = np.sin(2 * np.pi * 110 * t) * np.exp(-t * 48)
    n2 = np.zeros_like(t)
    j = int(0.085 * SR)
    n2[j:] = (rng.standard_normal(len(t) - j) * np.exp(-t[:len(t) - j] * 520)) * 0.5
    return ((n * 0.7 + th * 0.9 + n2) * 0.8).astype(np.float32)


def footstep(seed, soft=1.0, bright=0.0):
    rng = np.random.default_rng(seed)
    t = tvec(0.13)
    n = rng.standard_normal(len(t))
    k = 6 if bright < 0.5 else 3
    n = np.convolve(n, np.ones(k) / k, mode="same")
    sig = n * np.exp(-t * 42) * 0.9 + np.sin(2 * np.pi * (95 + 25 * bright) * t) * np.exp(-t * 34) * (1 - 0.5 * bright)
    return (sig * 0.55 * soft).astype(np.float32)


def heart_snd():
    t = tvec(0.6)
    lub = np.sin(2 * np.pi * 54 * t) * np.exp(-t * 26)
    dub = np.zeros_like(t)
    j = int(0.21 * SR)
    td = t[:len(t) - j]
    dub[j:] = 0.7 * np.sin(2 * np.pi * 46 * td) * np.exp(-td * 30)
    return ((lub + dub) * 0.9).astype(np.float32)


def bass_drop():
    t = tvec(2.6)
    f = 34 + (150 - 34) * np.exp(-t * 3.4)
    ph = 2 * np.pi * np.cumsum(f) / SR
    sig = np.sin(ph) * np.exp(-t * 1.25) + 0.6 * np.sin(2 * np.pi * 38 * t) * np.exp(-t * 0.8)
    rng = np.random.default_rng(5)
    n = rng.standard_normal(len(t))
    n = np.convolve(n, np.ones(5) / 5, mode="same")
    sig += n * np.exp(-t * 15) * 0.5
    return (np.tanh(sig * 1.5) * 0.95).astype(np.float32)


def riser(dur=1.0):
    t = tvec(dur)
    rng = np.random.default_rng(8)
    n = rng.standard_normal(len(t))
    n = np.diff(n, prepend=0.0)
    return (n * (t / dur) ** 2.2 * 0.35).astype(np.float32)


def brush_snd(seed, dur=0.9):
    rng = np.random.default_rng(seed)
    t = tvec(dur)
    n = rng.standard_normal(len(t))
    n = np.diff(n, prepend=0.0)
    n = np.convolve(n, np.ones(3) / 3, mode="same")
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
    return (n * env * 0.22).astype(np.float32)


def cricket(seed):
    rng = np.random.default_rng(seed)
    out = np.zeros(int(SR * 0.7), np.float32)
    for p in range(4):
        t0 = int(p * 0.085 * SR)
        t = tvec(0.04)
        out[t0:t0 + len(t)] += (np.sin(2 * np.pi * (4400 + 80 * rng.random()) * t) * np.hanning(len(t)) * 0.5).astype(np.float32)
    return out


def paw_tap(seed):
    rng = np.random.default_rng(seed)
    t = tvec(0.05)
    n = np.convolve(rng.standard_normal(len(t)), np.ones(3) / 3, mode="same") * np.exp(-t * 130)
    return (n * 0.5).astype(np.float32)


def duck_curve(voice_mono, depth=0.55, att=0.05, rel=0.35):
    hop = 441
    m = len(voice_mono) // hop
    e = np.abs(voice_mono[:m * hop]).reshape(m, hop).mean(1)
    e = e / (e.max() + 1e-9)
    g = np.zeros(m)
    cur, dt = 0.0, hop / SR
    for i in range(m):
        tgt = 1.0 if e[i] > 0.06 else 0.0
        a = att if tgt > cur else rel
        cur += (tgt - cur) * (1 - math.exp(-dt / a))
        g[i] = cur
    gain = 1 - depth * g
    return np.interp(np.arange(len(voice_mono)), np.arange(m) * hop + hop / 2, gain).astype(np.float32)


NARR_AF = ("aresample=44100,highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=5:release=80,"
           "aecho=0.85:0.5:45:0.18,volume=1.0")
SHADOW_AF = ("aresample=44100,asplit=2[a][b];"
             "[a]asetrate=44100*0.80,aresample=44100,atempo=1.25[a1];"
             "[b]asetrate=44100*0.62,aresample=44100,atempo=1.6129[b1];"
             "[a1][b1]amix=inputs=2:weights=1 0.7:normalize=0,lowpass=f=4200,highpass=f=70,"
             "aecho=0.8:0.9:80|170|290:0.55|0.4|0.3,acompressor=threshold=-20dB:ratio=4,volume=1.5")


async def _edge(text, voice, rate, pitch, out):
    import edge_tts
    com = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await com.save(str(out))


def tts(text, kind, tag):
    """edge-tts first (3 tries), espeak-ng fallback so a CI hiccup never kills the render."""
    raw = BUILD / ("tts_%s.mp3" % tag)
    ok = False
    voice, rate, pitch = (("en-US-GuyNeural", "-6%", "-2Hz") if kind == "narr"
                          else ("en-US-ChristopherNeural", "-18%", "-8Hz"))
    for attempt in range(3):
        try:
            asyncio.run(_edge(text, voice, rate, pitch, raw))
            ok = raw.exists() and raw.stat().st_size > 1000
            if ok:
                break
        except Exception as e:  # network / service hiccup
            sys.stderr.write("edge-tts attempt %d failed: %s\n" % (attempt + 1, e))
            time.sleep(2 + attempt * 2)
    if not ok:
        raw = BUILD / ("tts_%s.wav" % tag)
        sp = "130" if kind == "narr" else "110"
        run(["espeak-ng", "-v", "en-us+m3", "-s", sp, "-p", "30", "-w", str(raw), text])
    return read_audio(raw, NARR_AF if kind == "narr" else SHADOW_AF)


def piano_bed(stem, film):
    prog = [(33.0, "Am"), (37.0, "F"), (41.0, "C"), (45.0, "G"), (49.0, "Am"), (53.0, "F"), (55.0, "C")]
    chords = {"Am": (45, [57, 60, 64, 69]), "F": (41, [53, 57, 60, 65]), "C": (48, [55, 60, 64, 67]),
              "G": (43, [55, 59, 62, 67])}
    seed = film["seed"]
    for bi, (t0, name) in enumerate(prog):
        bass, tones = chords[name]
        last = name == "C" and t0 >= 55.0
        stem.add(piano_note(mtof(bass), 4.5 if not last else 5.2, 0.42, seed + bi), t0, 0.9, -0.15)
        pattern = [0, 1, 2, 3, 2, 1]
        for j, pi_ in enumerate(pattern):
            tj = t0 + 0.55 + j * 0.5
            if last and j > 1:
                break
            stem.add(piano_note(mtof(tones[pi_]), 2.6, 0.26 + 0.05 * (t0 >= 45), seed + bi * 10 + j), tj, 0.8,
                     0.1 + 0.05 * j)
        if last:
            for q, m in enumerate(tones):
                stem.add(piano_note(mtof(m), 5.0, 0.3, seed + 900 + q), t0 + 0.04 * q, 0.7, -0.2 + 0.13 * q)
    for t0, m in ((15.0, 33), (21.0, 33), (26.0, 32)):                  # dark low notes under the whispers
        stem.add(piano_note(mtof(m), 7.0, 0.5, seed + int(t0)), t0, 0.8, 0.0)


def build_audio(film, out_wav):
    BUILD.mkdir(exist_ok=True)
    n = int(SR * FILM_SECS)
    rng = np.random.default_rng(film["seed"])
    voice, sfx, amb, mus = Stem(n), Stem(n), Stem(n), Stem(n)

    # ---- voices
    for ln in film["lines"]:
        if ln["kind"] == "narr":
            continue
        clip = tts(ln["text"], ln["kind"], ln["id"])
        voice.add_stereo(clip, ln["t"], 1.0 if ln["kind"] == "narr" else 1.05)

    # ---- ambience: room tone, crickets, rain
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         "anoisesrc=d=%d:c=brown:r=%d:a=0.8:seed=3" % (int(FILM_SECS), SR), "-af", "lowpass=f=170,volume=0.5",
         "-ac", "2", str(BUILD / "room.wav")])
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         "anoisesrc=d=%d:c=white:r=%d:a=0.9:seed=7" % (int(FILM_SECS), SR), "-af",
         "highpass=f=700,lowpass=f=8500,volume=0.55", "-ac", "2", str(BUILD / "rain.wav")])
    room, rain = read_audio(BUILD / "room.wav"), read_audio(BUILD / "rain.wav")
    m = min(len(room), n)
    tt = np.arange(m) / SR
    room_env = (1 - sstep_np(0, 2, tt)) * 0 + 1.0
    room_env *= (1 - sstep_np(29.0, 31.0, tt))
    amb.buf[:m] += room[:m] * room_env[:, None] * 0.45
    m = min(len(rain), n)
    tt = np.arange(m) / SR
    renv = sstep_np(31.0, 34.0, tt) * (1 - sstep_np(44.0, 48.0, tt))
    amb.buf[:m] += rain[:m] * renv[:, None] * 0.85
    for k in range(0, 11):
        amb.add(cricket(k), 0.6 + k * 1.37, 0.05 + 0.02 * (k % 3), pan=-0.4 + 0.15 * (k % 6))

    # ---- sfx
    base = alarm_beep()
    tcur = T_ALARM_ON
    while tcur < T_SLAM - 0.05:
        ramp = 0.30 + 0.55 * clamp((tcur - T_ALARM_ON) / 12.0)
        for b in range(4):
            tb = tcur + b * 0.19
            if tb < T_SLAM - 0.02:
                sfx.add(base, tb, ramp, pan=0.25)
        tcur += 1.5
    for i, tb in enumerate(HEART_T):
        sfx.add(heart_snd(), tb, 0.25 + 0.75 * clamp((tb - T_HEART_ON) / (T_HEART_OFF - T_HEART_ON)))
    sfx.add(riser(0.95), T_SLAM - 0.95, 0.9)
    sfx.add(click_snd(2), T_SLAM + 0.035, 1.0)
    sfx.add(bass_drop(), T_SLAM + 0.03, 1.0)
    for tp in (6.1, 13.6):                                              # dog shifting on the floor
        for q in range(3):
            sfx.add(paw_tap(int(tp) + q), tp + q * 0.14, 0.35, pan=-0.4)
    step = 0.5 / RUN_CAD
    k, ts = 0, T_RUN + 0.25 * step
    while ts < T_X0 + 0.6:
        sfx.add(footstep(100 + k, 1.0), ts, 0.55, pan=-0.2 + 0.1 * (k % 2))
        sfx.add(footstep(500 + k, 0.45, bright=1.0), ts + 0.11, 0.38, pan=0.3)
        ts += step
        k += 1
    for j in range(6):                                                  # brush strokes
        sfx.add(brush_snd(40 + j), T_SUN + 0.4 + j * 1.05, 0.9, pan=0.0)

    # ---- music
    piano_bed(mus, film)
    mb = mus.buf.copy()
    for dly, g in ((0.09, 0.35), (0.17, 0.25), (0.29, 0.18), (0.47, 0.10)):
        d = int(dly * SR)
        mus.buf[d:] += mb[:-d] * g

    # ---- mix with ducking under all voices
    vmono = voice.buf.mean(axis=1)
    duck = duck_curve(vmono)
    master = (voice.buf * 1.0 + sfx.buf * 0.9 + mus.buf * 0.55 * duck[:, None] + amb.buf * 0.55 * duck[:, None])
    peak = float(np.abs(master).max())
    if peak > 0.95:
        master *= 0.95 / peak
    raw = BUILD / ("audio_raw_%d.wav" % film["idx"])
    write_wav(raw, master)
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af",
         "loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.95", "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le",
         str(out_wav)])


def sstep_np(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------- CLI commands
def _surface():
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    return surf, ctx


def cmd_plan(a):
    films = list(range(a.films))
    amatrix = {"film": films}
    vmatrix = {"include": [{"film": f, "part": p} for f in films for p in range(a.parts)]}
    lines = ["films=%s" % json.dumps(films), "amatrix=%s" % json.dumps(amatrix), "vmatrix=%s" % json.dumps(vmatrix)]
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a") as fh:
            fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_stills(a):
    film = make_film(a.film)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    surf, ctx = _surface()
    for ts in [float(x) for x in a.times.split(",")]:
        ctx.save()
        render(ctx, ts, film)
        ctx.restore()
        surf.flush()
        p = outdir / ("still_f%d_%05.1fs.png" % (a.film, ts))
        surf.write_to_png(str(p))
        print("wrote", p)


def cmd_video(a):
    film = make_film(a.film)
    f0, f1 = a.part * FILM_FRAMES // a.parts, (a.part + 1) * FILM_FRAMES // a.parts
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", "%dx%d" % (W, H),
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
           "-pix_fmt", "yuv420p", "-g", str(FPS), "-keyint_min", str(FPS), "-sc_threshold", "0",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    surf, ctx = _surface()
    t0 = time.time()
    for fi in range(f0, f1):
        ctx.save()
        render(ctx, fi / FPS, film)
        ctx.restore()
        surf.flush()
        proc.stdin.write(surf.get_data())
        if (fi - f0) % 120 == 0:
            print("film %d part %d: frame %d/%d  (%.1fs elapsed)" % (a.film, a.part, fi - f0, f1 - f0, time.time() - t0),
                  flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg encode failed")
    print("wrote", out)


def cmd_audio(a):
    film = make_film(a.film)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    build_audio(film, out)
    print("wrote", out)


def cmd_assemble(a):
    BUILD.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    film_files = []
    for f in range(a.films):
        parts = [BUILD / ("video_%d_%d.mp4" % (f, p)) for p in range(a.parts)]
        for p in parts:
            if not p.exists():
                raise SystemExit("missing %s" % p)
        lst = BUILD / ("parts_%d.txt" % f)
        lst.write_text("".join("file '%s'\n" % str(p.resolve()) for p in parts))
        silent = BUILD / ("film_%d_silent.mp4" % f)
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(silent)])
        final = BUILD / ("film_%d.mp4" % f)
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(BUILD / ("audio_%d.wav" % f)),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
             "-movflags", "+faststart", str(final)])
        film_files.append(final)
    ep = OUT / ("%s.mp4" % a.name)
    if len(film_files) == 1:
        shutil.copyfile(film_files[0], ep)
    else:
        lst = BUILD / "films.txt"
        lst.write_text("".join("file '%s'\n" % str(p.resolve()) for p in film_files))
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
             "-movflags", "+faststart", str(ep)])
    print("episode:", ep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--films", type=int, default=1)
    p.add_argument("--parts", type=int, default=4)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("stills")
    p.add_argument("--film", type=int, default=0)
    p.add_argument("--times", default="3,12,17,24,30.2,31.4,36,41,48,51,56,58.5")
    p.add_argument("--outdir", default="build/stills")
    p.set_defaults(fn=cmd_stills)
    p = sub.add_parser("video")
    p.add_argument("--film", type=int, default=0)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_video)
    p = sub.add_parser("audio")
    p.add_argument("--film", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_audio)
    p = sub.add_parser("assemble")
    p.add_argument("--films", type=int, default=1)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--name", default="dog-day1")
    p.set_defaults(fn=cmd_assemble)
    a = ap.parse_args()
    if a.cmd in ("stills", "video", "audio") and (cairo is None or np is None):
        raise SystemExit("pycairo + numpy required: sudo apt-get install -y python3-cairo python3-numpy")
    a.fn(a)


if __name__ == "__main__":
    main()

