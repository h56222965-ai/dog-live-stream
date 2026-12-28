import os
import sys
import math
import wave
import asyncio
import subprocess
import numpy as np
import cv2
import edge_tts

W, H, FPS = 1280, 720, 24
SR = 44100

SCENES = [
    {
        "title": "Scene 1 — The Rainy Corner",
        "narration": "Every afternoon after school, Leo walked past the quiet corner of the neighborhood. Today, the rain was falling harder than usual... and something small was shivering beneath the wooden awning.",
        "mood": "rain",
        "bg_top": (32, 42, 62),
        "bg_bot": (58, 72, 95),
        "accent": (110, 175, 255)
    },
    {
        "title": "Scene 2 — First Trust",
        "narration": "It was a little black-and-white pup, soaked and tangled in mats from the storm. Leo crouched down slowly, speaking softly so he would not scare him. For the first time, the pup looked up with hopeful eyes.",
        "mood": "rain_soft",
        "bg_top": (45, 58, 78),
        "bg_bot": (82, 98, 120),
        "accent": (140, 205, 255)
    },
    {
        "title": "Scene 3 — Warm Care & Brushing",
        "narration": "Back home, under the warm kitchen light, Leo wrapped him in a dry towel. He held the fur gently at the base, misted the tangles with care, and brushed slowly—never pulling, never rushing.",
        "mood": "warm",
        "bg_top": (95, 72, 52),
        "bg_bot": (155, 118, 82),
        "accent": (255, 210, 130)
    },
    {
        "title": "Scene 4 — A New Beginning",
        "narration": "By morning, the storm had cleared. The little pup stepped into the sunlight—clean, soft, and wagging his tail. Sometimes, a little patience is all it takes to change a life.",
        "mood": "sunny",
        "bg_top": (195, 218, 135),
        "bg_bot": (245, 238, 185),
        "accent": (255, 240, 160)
    }
]

def draw_gradient(frame, top_bgr, bot_bgr):
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    grad = top_bgr * (1.0 - yy) + bot_bgr * yy
    frame[:] = np.clip(grad, 0, 255).astype(np.uint8)

def draw_dog(canvas, cx, cy, scale, mood, t):
    # Subtle breathing & head tilt
    breath = math.sin(t * 2.2) * 3.0 * scale
    tilt = math.sin(t * 1.4) * (4.0 if mood == "sunny" else 1.5)
    ear_bob = math.sin(t * 3.0) * 3.0 * scale

    # Body (cute black & white pup)
    bw, bh = int(68 * scale), int(44 * scale + breath)
    cv2.ellipse(canvas, (cx, cy + int(55 * scale)), (bw, bh), 0, 0, 360, (242, 242, 240), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy + int(55 * scale)), (bw, bh), 0, 0, 360, (30, 30, 32), 3, cv2.LINE_AA)

    # Wagging tail in sunny mood
    tail_ang = math.sin(t * (12.0 if mood == "sunny" else 2.0)) * (0.45 if mood == "sunny" else 0.12)
    tx1, ty1 = cx + int(60 * scale), cy + int(50 * scale)
    tx2 = tx1 + int(math.cos(-0.6 + tail_ang) * 42 * scale)
    ty2 = ty1 + int(math.sin(-0.6 + tail_ang) * 42 * scale)
    cv2.line(canvas, (tx1, ty1), (tx2, ty2), (30, 30, 32), int(10 * scale), cv2.LINE_AA)

    # Head
    hx, hy = cx - int(10 * scale), cy - int(10 * scale + breath * 0.5)
    # Floppy black ears
    cv2.ellipse(canvas, (hx - int(58 * scale), hy + int(8 * scale + ear_bob)), (int(26 * scale), int(48 * scale)), 18 + tilt, 0, 360, (28, 28, 30), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (hx + int(58 * scale), hy + int(8 * scale - ear_bob)), (int(26 * scale), int(48 * scale)), -18 + tilt, 0, 360, (28, 28, 30), -1, cv2.LINE_AA)

    # White head circle
    cv2.circle(canvas, (hx, hy), int(56 * scale), (248, 248, 245), -1, cv2.LINE_AA)
    cv2.circle(canvas, (hx, hy), int(56 * scale), (28, 28, 30), 3, cv2.LINE_AA)

    # Cute orange blush
    cv2.circle(canvas, (hx + int(32 * scale), hy + int(12 * scale)), int(9 * scale), (95, 130, 245), -1, cv2.LINE_AA)

    # Blinking eyes
    blink = (t % 3.8) > 3.65
    if blink:
        cv2.line(canvas, (hx - int(28 * scale), hy - int(8 * scale)), (hx - int(12 * scale), hy - int(8 * scale)), (28, 28, 30), 3, cv2.LINE_AA)
        cv2.line(canvas, (hx + int(12 * scale), hy - int(8 * scale)), (hx + int(28 * scale), hy - int(8 * scale)), (28, 28, 30), 3, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (hx - int(20 * scale), hy - int(8 * scale)), (int(8 * scale), int(11 * scale)), 0, 0, 360, (28, 28, 30), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (hx + int(20 * scale), hy - int(8 * scale)), (int(8 * scale), int(11 * scale)), 0, 0, 360, (28, 28, 30), -1, cv2.LINE_AA)
        cv2.circle(canvas, (hx - int(18 * scale), hy - int(12 * scale)), int(3 * scale), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (hx + int(22 * scale), hy - int(12 * scale)), int(3 * scale), (255, 255, 255), -1, cv2.LINE_AA)

    # Nose & mouth
    cv2.ellipse(canvas, (hx, hy + int(12 * scale)), (int(12 * scale), int(8 * scale)), 0, 0, 360, (28, 28, 30), -1, cv2.LINE_AA)
    if mood == "sunny":
        cv2.ellipse(canvas, (hx, hy + int(25 * scale)), (int(16 * scale), int(10 * scale)), 0, 0, 180, (28, 28, 30), 3, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (hx, hy + int(32 * scale)), (int(12 * scale), int(6 * scale)), 0, 180, 360, (28, 28, 30), 3, cv2.LINE_AA)

def draw_boy(canvas, cx, cy, scale, mood, t):
    bob = math.sin(t * 1.8) * 3.0 * scale
    # Red shirt torso
    pts = np.array([
        [cx - int(45 * scale), cy + int(45 * scale + bob)],
        [cx + int(45 * scale), cy + int(45 * scale + bob)],
        [cx + int(56 * scale), cy + int(145 * scale + bob)],
        [cx - int(56 * scale), cy + int(145 * scale + bob)],
    ], np.int32)
    cv2.fillPoly(canvas, [pts], (55, 65, 225), cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (28, 28, 30), 3, cv2.LINE_AA)

    # Gentle brushing arm in warm scene
    if mood == "warm":
        arm_x = cx - int(95 * scale) + int(math.sin(t * 3.2) * 28 * scale)
        arm_y = cy + int(115 * scale)
        cv2.line(canvas, (cx - int(40 * scale), cy + int(75 * scale)), (arm_x, arm_y), (185, 205, 240), int(18 * scale), cv2.LINE_AA)
        cv2.rectangle(canvas, (arm_x - 22, arm_y - 10), (arm_x + 22, arm_y + 10), (65, 72, 85), -1)

    # Head
    hx, hy = cx, cy - int(12 * scale + bob)
    cv2.circle(canvas, (hx, hy), int(58 * scale), (195, 212, 245), -1, cv2.LINE_AA)
    cv2.circle(canvas, (hx, hy), int(58 * scale), (28, 28, 30), 3, cv2.LINE_AA)

    # Fluffy brown hair
    for ox, oy, rad in [(-38, -32, 26), (-12, -48, 32), (22, -45, 30), (42, -26, 24), (0, -34, 34)]:
        cv2.circle(canvas, (hx + int(ox * scale), hy + int(oy * scale)), int(rad * scale), (78, 92, 128), -1, cv2.LINE_AA)

    # Eyes & smile
    cv2.circle(canvas, (hx - int(20 * scale), hy - int(4 * scale)), int(6 * scale), (28, 28, 30), -1, cv2.LINE_AA)
    cv2.circle(canvas, (hx + int(20 * scale), hy - int(4 * scale)), int(6 * scale), (28, 28, 30), -1, cv2.LINE_AA)
    cv2.circle(canvas, (hx - int(32 * scale), hy + int(10 * scale)), int(8 * scale), (125, 138, 245), -1, cv2.LINE_AA)
    cv2.circle(canvas, (hx + int(32 * scale), hy + int(10 * scale)), int(8 * scale), (125, 138, 245), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (hx, hy + int(14 * scale)), (int(16 * scale), int(10 * scale)), 0, 0, 180, (28, 28, 30), 3, cv2.LINE_AA)

def generate_cinematic_audio(total_dur, out_wav):
    t = np.linspace(0, total_dur, int(SR * total_dur), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(123)

    # Warm gentle piano-like chords (Am - F - C - G progression)
    chords = [(220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (261.6, 329.6, 392.0), (196.0, 246.9, 293.7)]
    music = np.zeros_like(t)
    seg_len = total_dur / 4.0
    for i, chord in enumerate(chords):
        m = (t >= i * seg_len) & (t < (i + 1) * seg_len)
        lt = t[m] - i * seg_len
        env = np.minimum(lt / 0.8, 1.0) * np.exp(-0.18 * lt)
        val = sum(np.sin(2 * np.pi * f * lt) for f in chord) / 3.0
        music[m] = val * env * 0.14

    # Soft rain for first half fading out in warm/sunny scenes
    noise = rng.normal(0, 1, len(t)).astype(np.float32)
    kernel = np.ones(12, dtype=np.float32) / 12.0
    rain = np.convolve(noise, kernel, mode="same")
    rain_env = np.clip(1.0 - (t / (total_dur * 0.65)), 0.0, 1.0) * 0.09
    audio = np.clip(music + rain * rain_env, -0.95, 0.95)
    pcm = (audio * 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

def main():
    scene_dur = int(sys.argv[1]) if len(sys.argv) > 1 else 15  # 15s x 4 scenes = 60s
    out_mp4 = sys.argv[2] if len(sys.argv) > 2 else "drama_preview_1min.mp4"
    total_dur = scene_dur * len(SCENES)
    os.makedirs("/tmp/drama", exist_ok=True)

    # 1. Generate Voiceover for each scene
    tts_files = []
    for i, sc in enumerate(SCENES):
        mp3 = f"/tmp/drama/vo_{i}.mp3"
        asyncio.run(edge_tts.Communicate(sc["narration"], "en-US-AriaNeural").save(mp3))
        tts_files.append(mp3)

    # 2. Generate cinematic rain + piano bed
    bed_wav = "/tmp/drama/bed.wav"
    generate_cinematic_audio(total_dur, bed_wav)

    # 3. Render HD 2D animated frames
    raw_mp4 = "/tmp/drama/raw.mp4"
    cmd_vid = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-b:v", "3000k", "-pix_fmt", "yuv420p",
        raw_mp4
    ]
    proc = subprocess.Popen(cmd_vid, stdin=subprocess.PIPE)
    rng = np.random.default_rng(77)
    raindrops = [(float(rng.uniform(0, W)), float(rng.uniform(0, H)), float(rng.uniform(14, 24))) for _ in range(110)]

    for si, sc in enumerate(SCENES):
        frames = scene_dur * FPS
        for f in range(frames):
            t = si * scene_dur + f / FPS
            prog = f / max(1, frames - 1)
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            draw_gradient(canvas, np.array(sc["bg_top"], np.float32), np.array(sc["bg_bot"], np.float32))

            # Ground / horizon
            cv2.rectangle(canvas, (0, 505), (W, H), (35, 38, 45) if "rain" in sc["mood"] else (68, 92, 62), -1)

            # Warm lamp glow in scene 3
            if sc["mood"] == "warm":
                ov = canvas.copy()
                cv2.circle(ov, (W // 2, 260), 360, (120, 210, 255), -1)
                cv2.addWeighted(ov, 0.18, canvas, 0.82, 0, canvas)

            # Characters move naturally closer as story progresses
            if si == 0:
                draw_dog(canvas, 440, 440, 1.0, sc["mood"], t)
            elif si == 1:
                boy_x = int(960 - prog * 230)
                draw_dog(canvas, 460, 440, 1.05, sc["mood"], t)
                draw_boy(canvas, boy_x, 360, 1.05, sc["mood"], t)
            elif si == 2:
                draw_dog(canvas, 500, 440, 1.15, sc["mood"], t)
                draw_boy(canvas, 730, 360, 1.12, sc["mood"], t)
            else:
                draw_dog(canvas, 530 + int(math.sin(t * 2.0) * 18), 435, 1.15, sc["mood"], t)
                draw_boy(canvas, 725, 355, 1.12, sc["mood"], t)

            # Falling rain for scenes 1 & 2
            if "rain" in sc["mood"]:
                count = len(raindrops) if sc["mood"] == "rain" else len(raindrops) // 2
                for i in range(count):
                    rx, ry, sp = raindrops[i]
                    ry_cur = int((ry + f * sp) % (H - 120))
                    rx_cur = int((rx - f * 3.5) % W)
                    cv2.line(canvas, (rx_cur, ry_cur), (rx_cur - 6, ry_cur + 22), (205, 220, 240), 1, cv2.LINE_AA)

            # Subtle cinematic letterbox & title subtitle bar
            cv2.rectangle(canvas, (0, 0), (W, 62), (14, 14, 16), -1)
            cv2.putText(canvas, sc["title"], (32, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, sc["accent"], 2, cv2.LINE_AA)

            cv2.rectangle(canvas, (0, H - 95), (W, H), (14, 14, 16), -1)
            words = sc["narration"].split()
            line1 = " ".join(words[:14])
            line2 = " ".join(words[14:])
            cv2.putText(canvas, line1, (36, H - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 242, 242), 2, cv2.LINE_AA)
            cv2.putText(canvas, line2, (36, H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (215, 215, 220), 1, cv2.LINE_AA)

            proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()

    # 4. Mix all 4 voiceovers sequentially at scene starts + music/rain bed
    inputs = ["-i", raw_mp4, "-i", bed_wav]
    filters = []
    for i, vf in enumerate(tts_files):
        inputs.extend(["-i", vf])
        delay_ms = i * scene_dur * 1000 + 600
        filters.append(f"[{i+2}:a]adelay={delay_ms}|{delay_ms},volume=1.7[vo{i}]")
    amix_in = "[1:a]" + "".join(f"[vo{i}]" for i in range(len(tts_files)))
    filters.append(f"{amix_in}amix=inputs={len(tts_files)+1}:duration=first:dropout_transition=2[aout]")

    cmd_mix = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        out_mp4
    ]
    subprocess.run(cmd_mix, check=True)
    print(f"[OK] Rendered {out_mp4} ({total_dur}s)")

if __name__ == "__main__":
    main()
