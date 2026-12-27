import os
import sys
import math
import time
import asyncio
import datetime
import subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
import edge_tts

W, H, FPS = 1280, 720, 24
SR = 44100

EPISODES = [
    {
        "coat": "Double Coat",
        "problem": "Undercoat Mats",
        "right_tool": "Undercoat Rake + Slicker",
        "wrong_tool": "Shaving Clippers",
        "wrong_reason": "Damages thermal undercoat protection!",
        "base_color": (135, 165, 195),
        "strand_color": (175, 205, 230),
        "segments": [
            ("MEET THE COAT", "Welcome to Coat of the Hour. Today we are looking at a Double Coat with undercoat mats. Always start with an undercoat rake and a gentle slicker brush."),
            ("WRONG TOOL MISTAKE  X", "Avoid using shaving clippers on a healthy double coat. Shaving damages the insulating undercoat that protects your dog from both heat and cold."),
            ("TECHNIQUE  1/3", "First, separate the coat layers gently down to the skin and lightly mist with detangling spray. Never brush a matted coat bone dry."),
            ("TECHNIQUE  2/3", "Hold the hair firmly at the base near the skin to prevent pulling, and sweep outward in short, calm line-brushing strokes."),
            ("QUIZ & RECAP", "Quick quiz! Should you shave a healthy double coat in summer? No! It actually keeps them cooler by insulating against the heat. Finish with a steel comb check.")
        ]
    },
    {
        "coat": "Curly Coat (Poodle/Doodle)",
        "problem": "Tight Friction Mats",
        "right_tool": "Long-Pin Slicker + Metal Comb",
        "wrong_tool": "Fine Plastic Comb First",
        "wrong_reason": "Snags curls tightly and hurts the dog!",
        "base_color": (110, 125, 145),
        "strand_color": (160, 178, 200),
        "segments": [
            ("MEET THE COAT", "Welcome back! Now we are exploring a Curly Coat with tight friction mats. The best tools here are a long-pin slicker brush and a steel greyhound comb."),
            ("WRONG TOOL MISTAKE  X", "Never start with a fine plastic comb on tight curls. It snags knots immediately, causes pain, and makes brushing stressful for your dog."),
            ("TECHNIQUE  1/3", "Check high-friction zones first: behind the ears, under the collar, and inside the armpits. Work from the tips slowly toward the roots."),
            ("TECHNIQUE  2/3", "Never bathe a matted curly coat before brushing. Water causes tight knots to shrink and felt even closer to the skin."),
            ("QUIZ & RECAP", "Quick quiz! What happens if you bathe a matted Doodle before brushing? The mats tighten like felt and become much harder to remove.")
        ]
    }
]

def build_static_coat(ep, seed=42):
    rng = np.random.default_rng(seed)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = (26, 22, 20)
    y0, y1 = 100, 560
    bg = np.full((y1 - y0, W, 3), ep["base_color"], dtype=np.uint8)
    yy = np.linspace(0.75, 1.0, y1 - y0)[:, None, None]
    canvas[y0:y1, :] = np.clip(bg * yy, 0, 255).astype(np.uint8)

    b, g, r = ep["strand_color"]
    for _ in range(950):
        sx = int(rng.integers(0, W))
        sy = int(rng.integers(y0, y0 + 25))
        length = int(rng.integers(240, 440))
        amp = float(rng.uniform(4.0, 14.0))
        freq = float(rng.uniform(0.012, 0.028))
        phase = float(rng.uniform(0, 2 * math.pi))
        shade = float(rng.uniform(0.78, 1.18))
        col = (int(np.clip(b * shade, 0, 255)), int(np.clip(g * shade, 0, 255)), int(np.clip(r * shade, 0, 255)))
        pts = [[int(sx + math.sin(dy * freq + phase) * amp), sy + dy] for dy in range(0, min(length, y1 - sy), 18)]
        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, 1, cv2.LINE_AA)
    return canvas

def generate_ambient_and_chime(dur_sec, out_wav):
    t = np.linspace(0, dur_sec, int(SR * dur_sec), endpoint=False, dtype=np.float32)
    # Soft warm pad
    pad = 0.03 * np.sin(2 * np.pi * 174.6 * t) + 0.025 * np.sin(2 * np.pi * 220.0 * t)
    # Synced brush stroke ASMR envelope (matches brush_x sin(t * 0.9))
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, len(t)).astype(np.float32)
    # Simple moving average for softer brush sound
    kernel = np.ones(18, dtype=np.float32) / 18.0
    soft_noise = np.convolve(noise, kernel, mode="same")
    brush_env = np.abs(np.cos(t * 0.9)) * 0.14
    brush = soft_noise * brush_env
    # Gentle opening chime
    chime_env = np.exp(-3.0 * t)
    chime = 0.09 * chime_env * (np.sin(2 * np.pi * 523.25 * t) + 0.5 * np.sin(2 * np.pi * 659.25 * t))
    audio = np.clip(pad + brush + chime, -0.95, 0.95)
    pcm = (audio * 32767).astype(np.int16)
    import wave
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

def render_chunk(args):
    ep_idx, chunk_idx, chunk_dur, work_dir = args
    ep = EPISODES[ep_idx % len(EPISODES)]
    badge, narration = ep["segments"][chunk_idx]
    out_mp4 = os.path.join(work_dir, f"chunk_{chunk_idx}.mp4")
    raw_mp4 = os.path.join(work_dir, f"raw_{chunk_idx}.mp4")
    tts_mp3 = os.path.join(work_dir, f"tts_{chunk_idx}.mp3")
    amb_wav = os.path.join(work_dir, f"amb_{chunk_idx}.wav")

    # 1. Generate Voiceover (edge-tts)
    asyncio.run(edge_tts.Communicate(narration, "en-US-AriaNeural").save(tts_mp3))

    # 2. Generate Synced Brush ASMR + Chime + Pad
    generate_ambient_and_chime(chunk_dur, amb_wav)

    # 3. Render video frames for this 2-minute chunk
    static_coat = build_static_coat(ep, seed=100 + ep_idx * 10 + chunk_idx)
    total_frames = int(chunk_dur * FPS)
    rng = np.random.default_rng(42 + ep_idx)
    mats = [(int(rng.integers(220, W - 220)), int(rng.integers(210, 450))) for _ in range(3)]

    cmd_vid = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-b:v", "2200k", "-pix_fmt", "yuv420p",
        raw_mp4
    ]
    proc = subprocess.Popen(cmd_vid, stdin=subprocess.PIPE)
    for f in range(total_frames):
        t = chunk_idx * chunk_dur + f / FPS
        frame = static_coat.copy()

        brush_x = int((math.sin(t * 0.9) * 0.42 + 0.5) * W)
        brush_y = int(320 + math.sin(t * 0.45) * 95)

        for mx, my in mats:
            untangle = min(1.0, max(0.0, (f / max(1, total_frames)) * 0.9))
            radius = int(max(4, 34 * (1.0 - untangle * 0.85)))
            if radius > 5:
                ov = frame.copy()
                cv2.circle(ov, (mx, my), radius, (65, 72, 85), -1)
                cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)

        bx1, by1, bx2, by2 = brush_x - 52, brush_y - 18, brush_x + 52, brush_y + 18
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (48, 52, 62), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (185, 200, 220), 2)
        for pin in range(bx1 + 8, bx2 - 4, 10):
            cv2.line(frame, (pin, by2), (pin, by2 + 12), (220, 225, 235), 2)

        # UI
        cv2.rectangle(frame, (0, 0), (W, 74), (18, 16, 15), -1)
        cv2.line(frame, (0, 74), (W, 74), (65, 195, 255), 2)
        cv2.putText(frame, f"COAT OF THE HOUR  |  {ep['coat']}  —  {ep['problem']}", (32, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Part {chunk_idx+1}/5", (W - 150, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (110, 230, 180), 2, cv2.LINE_AA)

        cv2.rectangle(frame, (0, 560), (W, H), (18, 16, 15), -1)
        col = (80, 95, 255) if "WRONG" in badge else (110, 230, 180)
        cv2.putText(frame, badge, (34, 608), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
        cv2.putText(frame, narration[:88] + ("..." if len(narration) > 88 else ""), (34, 652),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (238, 238, 238), 2, cv2.LINE_AA)
        cv2.putText(frame, "Educational Grooming Visuals  •  Not veterinary advice", (34, 695),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 155), 1, cv2.LINE_AA)

        px = int(((chunk_idx + f / total_frames) / 5.0) * W)
        cv2.rectangle(frame, (0, H - 6), (px, H), (65, 195, 255), -1)
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()

    # 4. Mix video + ASMR ambient + Voiceover (delayed 1s)
    cmd_mix = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", raw_mp4, "-i", amb_wav, "-i", tts_mp3,
        "-filter_complex", "[2:a]adelay=1000|1000,volume=1.6[vo];[1:a][vo]amix=inputs=2:duration=first:dropout_transition=2[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
        out_mp4
    ]
    subprocess.run(cmd_mix, check=True)
    return out_mp4

def build_episode(ep_idx, chunk_dur, out_path):
    work_dir = f"/tmp/ep_{ep_idx}"
    os.makedirs(work_dir, exist_ok=True)
    t0 = time.time()
    tasks = [(ep_idx, i, chunk_dur, work_dir) for i in range(5)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        chunk_files = list(ex.map(render_chunk, tasks))

    concat_txt = os.path.join(work_dir, "list.txt")
    with open(concat_txt, "w") as f:
        for cf in chunk_files:
            f.write(f"file '{cf}'\n")

    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-c", "copy", out_path
    ], check=True)
    print(f"[OK] Built {out_path} ({chunk_dur*5}s) in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    ep_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    chunk_dur = int(sys.argv[2]) if len(sys.argv) > 2 else 120  # 120s x 5 = 10 min
    out_path = sys.argv[3] if len(sys.argv) > 3 else f"episode_{ep_idx}.mp4"
    build_episode(ep_idx, chunk_dur, out_path)
