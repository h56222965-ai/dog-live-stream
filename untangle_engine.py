import sys
import math
import datetime
import numpy as np
import cv2

W, H, FPS = 1280, 720, 24

EPISODES = [
    {
        "coat": "Double Coat",
        "problem": "Undercoat Mats",
        "right_tool": "Undercoat Rake + Slicker",
        "wrong_tool": "Shaving Clippers",
        "wrong_reason": "Damages thermal undercoat protection!",
        "base_color": (135, 165, 195),
        "strand_color": (175, 205, 230),
        "tips": [
            "1/5 Separate coat layers down to the skin.",
            "2/5 Mist lightly with detangling spray—never brush bone dry.",
            "3/5 Hold hair at the base to avoid pulling sensitive skin.",
            "4/5 Sweep outward in short, gentle line-brushing strokes.",
            "5/5 Follow up with a steel greyhound comb to verify zero mats."
        ],
        "quiz_q": "Should you shave a healthy Double Coat in summer?",
        "quiz_a": "NO — it actually keeps them cooler by insulating heat!"
    },
    {
        "coat": "Curly Coat (Poodle/Doodle)",
        "problem": "Tight Friction Mats",
        "right_tool": "Long-Pin Slicker + Comb",
        "wrong_tool": "Fine Plastic Comb First",
        "wrong_reason": "Snags curls tightly and hurts the dog!",
        "base_color": (110, 125, 145),
        "strand_color": (160, 178, 200),
        "tips": [
            "1/5 Check high-friction spots: behind ears, collar, armpits.",
            "2/5 Use the pat-and-pull slicker motion gently.",
            "3/5 Work from the hair tips slowly toward the roots.",
            "4/5 Never bathe a matted curly coat—water tightens knots!",
            "5/5 Finish with a wide-toothed metal comb glide test."
        ],
        "quiz_q": "What happens if you bathe a matted Doodle before brushing?",
        "quiz_a": "The mats tighten like felt and become much harder to remove."
    },
    {
        "coat": "Silky Coat (Yorkie/Maltese)",
        "problem": "Tangles & Split Ends",
        "right_tool": "Pin Brush + Conditioning Mist",
        "wrong_tool": "Stiff Wire Rake",
        "wrong_reason": "Breaks fine silky strands easily!",
        "base_color": (140, 148, 162),
        "strand_color": (205, 212, 224),
        "tips": [
            "1/5 Lightly mist with leave-in conditioner first.",
            "2/5 Part the hair down the spine in thin sections.",
            "3/5 Brush downwards gently along the natural flow.",
            "4/5 Use your fingers to separate stubborn ear tangles.",
            "5/5 Keep brushing sessions short and reward calmly."
        ],
        "quiz_q": "Which tool protects delicate silky hair from breakage?",
        "quiz_a": "A soft pin brush used with light conditioning mist."
    }
]

def build_static_coat(ep, seed=42):
    rng = np.random.default_rng(seed)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = (26, 22, 20)

    y0, y1 = 100, 560
    bg = np.full((y1 - y0, W, 3), ep["base_color"], dtype=np.uint8)
    yy = np.linspace(0.75, 1.0, y1 - y0)[:, None, None]
    bg = np.clip(bg * yy, 0, 255).astype(np.uint8)
    canvas[y0:y1, :] = bg

    b, g, r = ep["strand_color"]
    for _ in range(950):
        sx = int(rng.integers(0, W))
        sy = int(rng.integers(y0, y0 + 25))
        length = int(rng.integers(240, 440))
        amp = float(rng.uniform(4.0, 14.0))
        freq = float(rng.uniform(0.012, 0.028))
        phase = float(rng.uniform(0, 2 * math.pi))
        shade = float(rng.uniform(0.78, 1.18))
        col = (
            int(np.clip(b * shade, 0, 255)),
            int(np.clip(g * shade, 0, 255)),
            int(np.clip(r * shade, 0, 255)),
        )
        pts = []
        for dy in range(0, min(length, y1 - sy), 18):
            px = int(sx + math.sin(dy * freq + phase) * amp)
            pts.append([px, sy + dy])
        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, 1, cv2.LINE_AA)

    return canvas

def draw_ui(frame, ep, elapsed_ep, ep_dur):
    cv2.rectangle(frame, (0, 0), (W, 74), (18, 16, 15), -1)
    cv2.line(frame, (0, 74), (W, 74), (65, 195, 255), 2)
    title = f"COAT OF THE HOUR  |  {ep['coat']}  —  {ep['problem']}"
    cv2.putText(frame, title, (32, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (245, 245, 245), 2, cv2.LINE_AA)

    rem = max(0, int(ep_dur - elapsed_ep))
    mm, ss = divmod(rem, 60)
    cv2.putText(frame, f"Next Coat: {mm:02d}:{ss:02d}", (W - 265, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (110, 230, 180), 2, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 560), (W, H), (18, 16, 15), -1)
    cv2.line(frame, (0, 560), (W, 560), (55, 55, 60), 1)

    phase = elapsed_ep / ep_dur
    if phase < 0.25:
        badge, main_txt, col = "MEET THE COAT", f"Right Tool: {ep['right_tool']}", (110, 230, 180)
    elif phase < 0.45:
        badge, main_txt, col = "WRONG TOOL MISTAKE  X", f"{ep['wrong_tool']}: {ep['wrong_reason']}", (80, 95, 255)
    elif phase < 0.83:
        tip_idx = min(4, int(((phase - 0.45) / 0.38) * 5))
        badge, main_txt, col = f"TECHNIQUE  {tip_idx+1}/5", ep["tips"][tip_idx], (255, 210, 95)
    else:
        badge, main_txt, col = "QUICK QUIZ", f"Q: {ep['quiz_q']}  |  A: {ep['quiz_a']}", (130, 215, 255)

    cv2.putText(frame, badge, (34, 605), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
    cv2.putText(frame, main_txt, (34, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, "Educational Grooming Visuals  •  Not veterinary advice", (34, 695),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 150, 155), 1, cv2.LINE_AA)

    px = int((elapsed_ep / ep_dur) * W)
    cv2.rectangle(frame, (0, H - 6), (px, H), (65, 195, 255), -1)

def main():
    duration_sec = int(sys.argv[1]) if len(sys.argv) > 1 else 14400
    ep_dur = 720
    total_frames = duration_sec * FPS

    day_seed = int(datetime.datetime.utcnow().strftime("%Y%m%d"))
    current_ep_idx = -1
    static_coat = None

    rng = np.random.default_rng(day_seed)
    mats = [(int(rng.integers(220, W - 220)), int(rng.integers(210, 450))) for _ in range(3)]

    out = sys.stdout.buffer
    for f in range(total_frames):
        t = f / FPS
        ep_idx = (day_seed + int(t // ep_dur)) % len(EPISODES)
        elapsed_ep = t % ep_dur

        if ep_idx != current_ep_idx:
            current_ep_idx = ep_idx
            static_coat = build_static_coat(EPISODES[ep_idx], seed=day_seed + ep_idx)

        ep = EPISODES[current_ep_idx]
        frame = static_coat.copy()

        brush_x = int((math.sin(t * 0.9) * 0.42 + 0.5) * W)
        brush_y = int(320 + math.sin(t * 0.45) * 95)

        for mx, my in mats:
            untangle = min(1.0, max(0.0, (elapsed_ep % 60) / 50.0))
            radius = int(max(4, 34 * (1.0 - untangle * 0.85)))
            if radius > 5:
                overlay = frame.copy()
                cv2.circle(overlay, (mx, my), radius, (65, 72, 85), -1)
                cv2.circle(overlay, (mx, my), int(radius * 0.65), (90, 98, 112), 2)
                cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        bx1, by1 = brush_x - 52, brush_y - 18
        bx2, by2 = brush_x + 52, brush_y + 18
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (48, 52, 62), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (185, 200, 220), 2)
        for pin in range(bx1 + 8, bx2 - 4, 10):
            cv2.line(frame, (pin, by2), (pin, by2 + 12), (220, 225, 235), 2)

        draw_ui(frame, ep, elapsed_ep, ep_dur)
        out.write(frame.tobytes())

if __name__ == "__main__":
    main()
