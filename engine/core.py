"""
HE STOPPED. - Shared Cinematic Core Library (PyCairo)
Provides easing, color blending, vignette, grounded shadows,
and articulated 2D human/dog drawing helpers for all 10 chapters.
"""

import math
import cairo

W, H = 1280, 720


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * clamp(t)


def smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / max(1e-6, edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def ease_in_out(t):
    t = clamp(t)
    return 0.5 * (1.0 - math.cos(math.pi * t))


def lerp_color(c1, c2, t):
    return tuple(lerp(c1[i], c2[i], t) for i in range(len(c1)))


def draw_vignette(ctx, strength=0.45):
    pat = cairo.RadialGradient(W * 0.5, H * 0.5, H * 0.25, W * 0.5, H * 0.5, W * 0.72)
    pat.add_color_stop_rgba(0.0, 0, 0, 0, 0.0)
    pat.add_color_stop_rgba(1.0, 0, 0, 0, strength)
    ctx.set_source(pat)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()


def draw_ground_shadow(ctx, x, y, rx, ry, alpha=0.32):
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(rx, ry)
    pat = cairo.RadialGradient(0, 0, 0.1, 0, 0, 1.0)
    pat.add_color_stop_rgba(0.0, 0, 0, 0, alpha)
    pat.add_color_stop_rgba(1.0, 0, 0, 0, 0.0)
    ctx.set_source(pat)
    ctx.arc(0, 0, 1.0, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()


def draw_chapter_title(ctx, title, subtitle, local_t, dur=5.5, y_pos=110, size=36):
    if local_t >= dur:
        return
    if local_t < 1.2:
        alpha = smoothstep(0.0, 1.2, local_t)
    elif local_t > dur - 1.5:
        alpha = 1.0 - smoothstep(dur - 1.5, dur, local_t)
    else:
        alpha = 1.0

    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    ext = ctx.text_extents(title)
    ctx.set_source_rgba(1.0, 1.0, 1.0, alpha * 0.94)
    ctx.move_to((W - ext.width) / 2.0, y_pos)
    ctx.show_text(title)

    if subtitle:
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(18)
        sub_ext = ctx.text_extents(subtitle)
        ctx.set_source_rgba(0.85, 0.90, 0.98, alpha * 0.78)
        ctx.move_to((W - sub_ext.width) / 2.0, y_pos + 32)
        ctx.show_text(subtitle)
    ctx.restore()


def draw_blink_eye(ctx, x, y, r, t_sec, seed=0.0):
    cycle = (t_sec + seed) % 4.6
    is_blinking = 4.35 < cycle < 4.52
    ctx.save()
    ctx.set_source_rgba(0.05, 0.06, 0.08, 1.0)
    if is_blinking:
        ctx.set_line_width(max(1.5, r * 0.7))
        ctx.move_to(x - r, y)
        ctx.line_to(x + r, y)
        ctx.stroke()
    else:
        ctx.arc(x, y, r, 0, 2 * math.pi)
        ctx.fill()
        ctx.set_source_rgba(1.0, 1.0, 1.0, 0.85)
        ctx.arc(x + r * 0.3, y - r * 0.3, r * 0.32, 0, 2 * math.pi)
        ctx.fill()
    ctx.restore()


def draw_dog_articulated(ctx, x, y, t_sec, mood="calm", scale=1.0):
    """Articulated dog with breathing, blinking, wagging tail, and floppy ear."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(scale, scale)

    if mood == "sleep":
        breathe = math.sin(t_sec * 1.4) * 1.8
        ctx.set_source_rgba(0.92, 0.94, 0.97, 1.0)
        ctx.save()
        ctx.scale(1.35, 0.85 + breathe * 0.015)
        ctx.arc(0, 16, 22, 0, 2 * math.pi)
        ctx.fill()
        ctx.restore()
        # Closed sleeping eye
        ctx.set_source_rgba(0.10, 0.12, 0.16, 1.0)
        ctx.set_line_width(2.2)
        ctx.arc(20, 12, 5, 0.15, math.pi - 0.15)
        ctx.stroke()
        ctx.restore()
        return

    bob = math.sin(t_sec * (7.5 if mood == "pull" else 3.0)) * (4.5 if mood == "pull" else 1.8)
    if mood == "sit":
        bob = math.sin(t_sec * 1.6) * 0.8
    ctx.translate(0, bob)

    # Wagging tail
    wag_spd = 12.0 if mood == "happy" else (16.0 if mood == "pull" else 6.0)
    wag = math.sin(t_sec * wag_spd) * 14.0
    ctx.set_source_rgba(0.90, 0.92, 0.96, 1.0)
    ctx.set_line_width(5.5)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(-28, -8)
    ctx.quadratic_curve_to(-40, -18 + wag * 0.3, -46, -24 + wag * 0.6) if hasattr(ctx, "quadratic_curve_to") else ctx.line_to(-45, -22 + wag * 0.6)
    ctx.stroke()

    # Legs
    ctx.set_line_width(7.0)
    ctx.set_source_rgba(0.84, 0.87, 0.92, 1.0)
    swing = 0.0 if mood == "sit" else math.sin(t_sec * (9.5 if mood == "pull" else 6.2)) * 12.0
    ctx.move_to(-18, 12); ctx.line_to(-18 - swing, 36); ctx.stroke()
    ctx.move_to(18, 12);  ctx.line_to(18 + swing, 36);  ctx.stroke()

    # Torso (rounded)
    ctx.set_source_rgba(0.94, 0.95, 0.98, 1.0)
    ctx.save()
    ctx.scale(1.45, 0.85)
    ctx.arc(0, -2, 22, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()

    # Collar accent
    ctx.set_source_rgba(0.86, 0.16, 0.16, 1.0)
    ctx.set_line_width(5.0)
    ctx.move_to(16, -12)
    ctx.line_to(26, -6)
    ctx.stroke()

    # Head
    ctx.set_source_rgba(0.95, 0.96, 0.99, 1.0)
    ctx.arc(30, -18, 16, 0, 2 * math.pi)
    ctx.fill()

    # Floppy ear
    ear_flop = math.sin(t_sec * 4.5) * 2.5
    ctx.set_source_rgba(0.18, 0.22, 0.28, 1.0)
    ctx.save()
    ctx.translate(21, -20)
    ctx.rotate(0.25 + ear_flop * 0.04)
    ctx.scale(0.65, 1.2)
    ctx.arc(0, 6, 8, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()

    # Snout & nose
    ctx.set_source_rgba(0.96, 0.97, 0.99, 1.0)
    ctx.arc(43, -15, 7, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgba(0.08, 0.09, 0.12, 1.0)
    ctx.arc(48, -17, 3.0, 0, 2 * math.pi)
    ctx.fill()

    # Blinking eye
    draw_blink_eye(ctx, 36, -22, 2.7, t_sec, seed=1.3)
    ctx.restore()


def draw_human_articulated(ctx, x, y, t_sec, walking=False, head_tilt=0.0, scale=1.0):
    """Articulated human silhouette with breathing, headband, blinking, and arm swing."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(scale, scale)

    bob = math.sin(t_sec * 6.0) * 3.0 if walking else math.sin(t_sec * 1.4) * 1.2
    ctx.translate(0, bob)

    leg_swing = math.sin(t_sec * 6.0) * 18.0 if walking else 0.0
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)

    # Back leg
    ctx.set_line_width(11)
    ctx.set_source_rgba(0.06, 0.08, 0.12, 1.0)
    ctx.move_to(-4, 4); ctx.line_to(-4 - leg_swing, 58); ctx.stroke()
    # Front leg
    ctx.set_source_rgba(0.10, 0.13, 0.18, 1.0)
    ctx.move_to(5, 4); ctx.line_to(5 + leg_swing, 58); ctx.stroke()

    # Torso (jacket)
    ctx.set_source_rgba(0.12, 0.16, 0.24, 1.0)
    ctx.save()
    ctx.scale(0.85, 1.0)
    ctx.arc(0, -32, 26, 0, 2 * math.pi)
    ctx.fill()
    ctx.rectangle(-22, -62, 44, 56)
    ctx.fill()
    ctx.restore()

    # Head
    ctx.save()
    ctx.translate(0, -84)
    ctx.rotate(head_tilt)
    ctx.set_source_rgba(0.94, 0.82, 0.70, 1.0)
    ctx.arc(0, 0, 18, 0, 2 * math.pi)
    ctx.fill()

    # Red headband accent
    ctx.set_source_rgba(0.86, 0.14, 0.14, 1.0)
    ctx.rectangle(-18, -11, 36, 7)
    ctx.fill()

    # Blinking eye
    draw_blink_eye(ctx, 8, -1, 2.4, t_sec, seed=0.2)
    ctx.restore()

    # Front arm
    arm_swing = -leg_swing * 0.5
    ctx.set_line_width(9)
    ctx.set_source_rgba(0.16, 0.21, 0.30, 1.0)
    ctx.move_to(8, -50)
    ctx.line_to(14 + arm_swing, -20)
    ctx.stroke()

    ctx.restore()
