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
DUR = 60  # 1 full minute

def add_glow(canvas, layer, ksize=35, strength=0.65):
    blur = cv2.GaussianBlur(layer, (ksize, ksize), 0)
    cv2.addWeighted(canvas, 1.0, blur, strength, 0, canvas)

def draw_minimal_dog(layer, cx, cy, scale, t, mode="wait"):
    col = (242, 242, 245)
    # Breathing / running motion
    bob = abs(math.sin(t * 9.0)) * 8.0 * scale if mode == "run" else math.sin(t * 2.5) * 3.0 * scale
    leg_swing = math.sin(t * 9.0) * 18.0 * scale if mode == "run" else 0.0
    tilt = math.sin(t * 1.6) * (0.28 if mode == "wait" else 0.06)

    # Tail
    tail_speed = 14.0 if mode == "sunrise" else (8.0 if mode == "run" else 2.2)
    tail_ang = math.sin(t * tail_speed) * (0.6 if mode == "sunrise" else 0.25)
    tx1, ty1 = int(cx - 42 * scale), int(cy - 8 * scale - bob)
    tx2 = int(tx1 - math.cos(0.7 + tail_ang) * 36 * scale)
    ty2 = int(ty1 - math.sin(0.7 + tail_ang) * 36 * scale)
    cv2.line(layer, (tx1, ty1), (tx2, ty2), col, max(2, int(7 * scale)), cv2.LINE_AA)

    # Legs
    cv2.line(layer, (int(cx - 28 * scale), int(cy + 16 * scale - bob)),
             (int(cx - 28 * scale - leg_swing), int(cy + 50 * scale)), col, max(2, int(8 * scale)), cv2.LINE_AA)
    cv2.line(layer, (int(cx + 28 * scale), int(cy + 16 * scale - bob)),
             (int(cx + 28 * scale + leg_swing), int(cy + 50 * scale)), col, max(2, int(8 * scale)), cv2.LINE_AA)

    # Body
    cv2.ellipse(layer, (int(cx), int(cy + 4 * scale - bob)), (int(44 * scale), int(22 * scale)), 0, 0, 360, col, -1, cv2.LINE_AA)

    # Head
    hx, hy = int(cx + 38 * scale), int(cy - 26 * scale - bob)
    cv2.circle(layer, (hx, hy), int(22 * scale), col, -1, cv2.LINE_AA)

    # Floppy ear (tilts emotionally in shadow scene)
    ex = int(hx - 14 * scale + math.sin(tilt) * 8 * scale)
    ey = int(hy + 4 * scale)
    cv2.ellipse(layer, (ex, ey), (int(9 * scale), int(18 * scale)), math.degrees(tilt) + 15, 0, 360, col, -1, cv2.LINE_AA)

    # Leash hanging from mouth in wait scene
    if mode == "wait":
        lx, ly = int(hx + 16 * scale), int(hy + 8 * scale)
        pts = np.array([[lx, ly], [lx + int(12 * scale), ly + int(28 * scale)], [lx + int(34 * scale), ly + int(42 * scale)]], np.int32)
        cv2.polylines(layer, [pts], False, (95, 110, 255), max(2, int(4 * scale)), cv2.LINE_AA)

def draw_minimal_human(layer, cx, cy, scale, t, mode="run"):
    col = (242, 242, 245)
    if mode == "sleep":
        # Lying silhouette on bed
        cv2.ellipse(layer, (int(cx), int(cy + 28 * scale)), (int(95 * scale), int(22 * scale)), 0, 0, 360, (140, 140, 150), -1, cv2.LINE_AA)
        cv2.circle(layer, (int(cx - 88 * scale), int(cy + 14 * scale)), int(22 * scale), col, -1, cv2.LINE_AA)
        return

    bob = abs(math.sin(t * 9.0)) * 10.0 * scale if mode == "run" else math.sin(t * 2.0) * 3.0 * scale
    lean = 18 * scale if mode == "run" else 0
    swing = math.sin(t * 9.0) * 34 * scale if mode == "run" else 0

    hx, hy = int(cx + lean), int(cy - 98 * scale - bob)
    cv2.circle(layer, (hx, hy), int(22 * scale), col, -1, cv2.LINE_AA)

    # Torso
    sx, sy = int(cx + lean * 0.6), int(cy - 72 * scale - bob)
    px, py = int(cx), int(cy - 8 * scale - bob)
    cv2.line(layer, (sx, sy), (px, py), col, max(3, int(14 * scale)), cv2.LINE_AA)

    # Legs
    cv2.line(layer, (px, py), (int(cx + swing), int(cy + 58 * scale)), col, max(3, int(11 * scale)), cv2.LINE_AA)
    cv2.line(layer, (px, py), (int(cx - swing), int(cy + 58 * scale)), col, max(3, int(11 * scale)), cv2.LINE_AA)

    # Arms (brushing gently in sunrise scene)
    if mode == "sunrise":
        bx = int(cx + 55 * scale + math.sin(t * 4.5) * 18 * scale)
        by = int(cy - 20 * scale)
        cv2.line(layer, (sx, sy + int(10 * scale)), (bx, by), col, max(3, int(9 * scale)), cv2.LINE_AA)
        cv2.rectangle(layer, (bx - 10, by - 5), (bx + 10, by + 5), (110, 215, 255), -1)
    else:
        cv2.line(layer, (sx, sy + int(10 * scale)), (int(sx - swing * 0.7), int(sy + 48 * scale)), col, max(3, int(9 * scale)), cv2.LINE_AA)
        cv2.line(layer, (sx, sy + int(10 * scale)), (int(sx + swing * 0.7), int(sy + 48 * scale)), col, max(3, int(9 * scale)), cv2.LINE_AA)

def draw_red_shadow(layer, cx, cy, scale, t, alpha=1.0):
    pulse = math.sin(t * 3.5) * 6.0 * scale
    col = (int(35 * alpha), int(40 * alpha), int(255 * alpha))
    # Looming dark-red excuse figure
    cv2.circle(layer, (int(cx), int(cy - 110 * scale + pulse)), int(36 * scale), col, -1, cv2.LINE_AA)
    pts = np.array([
        [int(cx - 58 * scale), int(cy - 65 * scale)],
        [int(cx + 58 * scale), int(cy - 65 * scale)],
        [int(cx + 95 * scale), int(cy + 120 * scale)],
        [int(cx - 95 * scale), int(cy + 120 * scale)],
    ], np.int32)
    cv2.fillPoly(layer, [pts], col, cv2.LINE_AA)
    # Glowing white eyes inside red shadow
    cv2.ellipse(layer, (int(cx - 14 * scale), int(cy - 112 * scale + pulse)), (int(9 * scale), int(4 * scale)), -12, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.ellipse(layer, (int(cx + 14 * scale), int(cy - 112 * scale + pulse)), (int(9 * scale), int(4 * scale)), 12, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)

def build_sound_design(out_wav):
    t = np.linspace(0, DUR, int(SR * DUR), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(42)
    audio = np.zeros_like(t)

    # 1. Alarm beeps at 0:01 - 0:07
    for bt in [1.0, 2.2, 3.4, 4.6]:
        m = (t >= bt) & (t < bt + 0.18)
        audio[m] += 0.22 * np.sin(2 * np.pi * 1046.5 * (t[m] - bt))
        m2 = (t >= bt + 0.24) & (t < bt + 0.42)
        audio[m2] += 0.22 * np.sin(2 * np.pi * 1046.5 * (t[m2] - bt - 0.24))

    # 2. Heartbeat in Scene 2 (15s - 30s)
    for ht in np.arange(15.5, 29.5, 0.95):
        for off, amp in [(0.0, 0.35), (0.22, 0.22)]:
            m = (t >= ht + off) & (t < ht + off + 0.18)
            lt = t[m] - (ht + off)
            audio[m] += amp * np.sin(2 * np.pi * 52.0 * lt) * np.exp(-18.0 * lt)

    # 3. Massive bass drop at 30.0s ("DAY 1.")
    m_drop = (t >= 30.0) & (t < 32.5)
    lt = t[m_drop] - 30.0
    freq_sweep = 110.0 * np.exp(-1.5 * lt) + 34.0
    audio[m_drop] += 0.48 * np.sin(2 * np.pi * freq_sweep * lt) * np.exp(-1.2 * lt)

    # 4. Rain sound during Scene 3 (30s - 45s)
    noise = rng.normal(0, 1, len(t)).astype(np.float32)
    kernel = np.ones(10, dtype=np.float32) / 10.0
    rain = np.convolve(noise, kernel, mode="same")
    rain_env = np.zeros_like(t)
    m_rain = (t >= 29.8) & (t < 46.0)
    rain_env[m_rain] = 0.11
    audio += rain * rain_env

    # 5. Uplifting piano chords in Scene 3 & 4 (30s - 60s)
    chords = [
        (30.0, 37.5, (146.8, 220.0, 293.7)),  # D
        (37.5, 45.0, (164.8, 246.9, 329.6)),  # Em
        (45.0, 52.5, (196.0, 246.9, 392.0)),  # G
        (52.5, 60.0, (220.0, 277.2, 440.0)),  # A
    ]
    for s, e, freqs in chords:
        m = (t >= s) & (t < e)
        lt = t[m] - s
        env = np.minimum(lt / 0.6, 1.0) * np.exp(-0.22 * lt)
        val = sum(np.sin(2 * np.pi * f * lt) for f in freqs) / 3.0
        audio[m] += val * env * 0.18

    audio = np.clip(audio, -0.95, 0.95)
    pcm = (audio * 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

def main():
    out_mp4 = sys.argv[1] if len(sys.argv) > 1 else "discipline_dog_1min.mp4"
    os.makedirs("/tmp/disc", exist_ok=True)

    # 1. Generate Voiceover lines
    vo_lines = [
        ("/tmp/disc/vo_0.mp3", "en-US-ChristopherNeural", "Five A.M. Every morning starts the same. Just five more minutes...", 1200),
        ("/tmp/disc/vo_1.mp3", "en-US-ChristopherNeural", "It is too cold. Stay in bed. Tomorrow.", 16200),
        ("/tmp/disc/vo_2.mp3", "en-US-AriaNeural", "Day one. No more excuses. He is waiting for you.", 30800),
        ("/tmp/disc/vo_3.mp3", "en-US-AriaNeural", "Motivation gets you started. Loyalty keeps you going.", 47500),
    ]
    for path, voice, txt, _ in vo_lines:
        asyncio.run(edge_tts.Communicate(txt, voice).save(path))

    # 2. Build sound design WAV
    bed_wav = "/tmp/disc/bed.wav"
    build_sound_design(bed_wav)

    # 3. Render 1440 frames (60s @ 24fps)
    raw_mp4 = "/tmp/disc/raw.mp4"
    cmd_vid = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-b:v", "3200k", "-pix_fmt", "yuv420p",
        raw_mp4
    ]
    proc = subprocess.Popen(cmd_vid, stdin=subprocess.PIPE)
    rng = np.random.default_rng(99)
    rain = [(float(rng.uniform(0, W)), float(rng.uniform(0, H)), float(rng.uniform(22, 34))) for _ in range(130)]

    for f in range(DUR * FPS):
        t = f / FPS
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        glow = np.zeros((H, W, 3), dtype=np.uint8)

        if t < 15.0:
            # SCENE 1: 5:00 AM Alarm + Waiting Dog
            canvas[:] = (12, 12, 15)
            cv2.line(canvas, (0, 560), (W, 560), (40, 40, 48), 2)
            # Red digital clock
            if int(t * 2.0) % 2 == 0 or t > 6.5:
                clock_txt = "05:00" if t < 7.0 else "05:05"
                cv2.putText(glow, clock_txt, (120, 210), cv2.FONT_HERSHEY_DUPLEX, 3.2, (40, 45, 255), 8, cv2.LINE_AA)
                cv2.putText(canvas, clock_txt, (120, 210), cv2.FONT_HERSHEY_DUPLEX, 3.2, (80, 90, 255), 5, cv2.LINE_AA)

            draw_minimal_human(canvas, 340, 500, 1.35, t, mode="sleep")
            draw_minimal_dog(glow, 880, 500, 1.25, t, mode="wait")
            draw_minimal_dog(canvas, 880, 500, 1.25, t, mode="wait")
            if t > 2.5:
                cv2.putText(canvas, "Just 5 more minutes...", (120, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (150, 150, 165), 2, cv2.LINE_AA)
            add_glow(canvas, glow, ksize=35, strength=0.6)

        elif t < 30.0:
            # SCENE 2: Red Excuse Shadow + Loyal Dog
            canvas[:] = (10, 10, 13)
            fade = min(1.0, (t - 15.0) / 2.5)
            draw_red_shadow(glow, 420, 380, 1.55, t, alpha=fade)
            draw_red_shadow(canvas, 420, 380, 1.55, t, alpha=fade)
            draw_minimal_dog(canvas, 890, 505, 1.3, t, mode="wait")
            cv2.line(canvas, (0, 570), (W, 570), (50, 50, 58), 2)
            if t > 18.0:
                cv2.putText(canvas, "IT'S TOO COLD.", (220, 130), cv2.FONT_HERSHEY_DUPLEX, 1.6, (70, 75, 255), 4, cv2.LINE_AA)
            if t > 22.0:
                cv2.putText(canvas, "TOMORROW.", (290, 195), cv2.FONT_HERSHEY_DUPLEX, 1.8, (240, 240, 245), 4, cv2.LINE_AA)
            add_glow(canvas, glow, ksize=45, strength=0.75)

        elif t < 45.0:
            # SCENE 3: DAY 1 — Running through the storm
            if t < 30.18:
                canvas[:] = (255, 255, 255)  # Impact flash
            else:
                canvas[:] = (14, 16, 22)
                # Moving ground dashes
                cv2.line(canvas, (0, 550), (W, 550), (75, 85, 105), 3)
                for gi in range(14):
                    gx = int((gi * 120 - (t * 460)) % (W + 120)) - 60
                    cv2.line(canvas, (gx, 565), (gx + 55, 565), (105, 118, 140), 3)

                draw_minimal_human(canvas, 540, 490, 1.25, t, mode="run")
                draw_minimal_dog(glow, 790, 498, 1.15, t, mode="run")
                draw_minimal_dog(canvas, 790, 498, 1.15, t, mode="run")

                # Heavy angled rain
                for rx, ry, sp in rain:
                    ry_c = int((ry + f * sp) % H)
                    rx_c = int((rx - f * 12.0) % W)
                    cv2.line(canvas, (rx_c, ry_c), (rx_c - 10, ry_c + 26), (175, 195, 225), 1, cv2.LINE_AA)

                cv2.putText(glow, "DAY 1.", (W // 2 - 140, 160), cv2.FONT_HERSHEY_DUPLEX, 2.4, (255, 255, 255), 6, cv2.LINE_AA)
                cv2.putText(canvas, "DAY 1.", (W // 2 - 140, 160), cv2.FONT_HERSHEY_DUPLEX, 2.4, (255, 255, 255), 4, cv2.LINE_AA)
                add_glow(canvas, glow, ksize=35, strength=0.65)

        else:
            # SCENE 4: Golden Sunrise + Gentle Grooming + Final Message
            prog = (t - 45.0) / 15.0
            top = np.array([25, 32, 48], np.float32) * (1 - prog) + np.array([115, 145, 205], np.float32) * prog
            bot = np.array([50, 58, 72], np.float32) * (1 - prog) + np.array([165, 210, 255], np.float32) * prog
            yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
            canvas[:] = np.clip(top * (1 - yy) + bot * yy, 0, 255).astype(np.uint8)

            # Rising sun glow
            sun_y = int(520 - prog * 190)
            cv2.circle(glow, (W // 2, sun_y), 140, (120, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (W // 2, sun_y), 85, (215, 245, 255), -1, cv2.LINE_AA)
            cv2.rectangle(canvas, (0, 540), (W, H), (22, 24, 30), -1)

            draw_minimal_human(canvas, 560, 485, 1.25, t, mode="sunrise")
            draw_minimal_dog(canvas, 735, 492, 1.2, t, mode="sunrise")
            add_glow(canvas, glow, ksize=65, strength=0.75)

            if t > 47.5:
                cv2.putText(canvas, "Motivation gets you started.", (280, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (245, 245, 250), 3, cv2.LINE_AA)
            if t > 51.0:
                cv2.putText(canvas, "Loyalty keeps you going.", (305, 230), cv2.FONT_HERSHEY_DUPLEX, 1.45, (185, 235, 255), 3, cv2.LINE_AA)

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()

    # 4. Mix sound design + voiceovers
    inputs = ["-i", raw_mp4, "-i", bed_wav]
    filters = []
    for i, (vf, _, _, delay_ms) in enumerate(vo_lines):
        inputs.extend(["-i", vf])
        if i == 1:
            # Deep dramatic shadow voice
            filters.append(f"[{i+2}:a]asetrate=44100*0.80,aresample=44100,adelay={delay_ms}|{delay_ms},volume=1.9[vo{i}]")
        else:
            filters.append(f"[{i+2}:a]adelay={delay_ms}|{delay_ms},volume=1.7[vo{i}]")
    amix_in = "[1:a]" + "".join(f"[vo{i}]" for i in range(len(vo_lines)))
    filters.append(f"{amix_in}amix=inputs={len(vo_lines)+1}:duration=first:dropout_transition=2[aout]")

    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        out_mp4
    ], check=True)
    print(f"[OK] Rendered {out_mp4}")

if __name__ == "__main__":
    main()
