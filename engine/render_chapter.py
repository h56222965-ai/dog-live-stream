"""
HE STOPPED. — Chapter Renderer (PyCairo + Per-Chapter Stereo Audio + FFmpeg)
Renders a single 60-second chapter (1..10) directly to MP4 by piping raw
BGRA frames into FFmpeg (fast, zero temp PNG disk bloat).
Usage: python engine/render_chapter.py --chapter 1 --fps 24
"""

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cairo
from engine.core import W, H


def render_chapter(chapter_num, fps=24, out_dir="output/chapters"):
    os.makedirs(out_dir, exist_ok=True)
    mod_name = f"engine.scenes.scene_{chapter_num:02d}"
    scene_mod = importlib.import_module(mod_name)

    audio_wav = f"output/audio_ch{chapter_num:02d}.wav"
    print(f"[{chapter_num:02d}/10] Synthesizing 60s stereo soundtrack -> {audio_wav}")
    scene_mod.build_audio(audio_wav)

    out_mp4 = os.path.join(out_dir, f"chapter_{chapter_num:02d}.mp4")
    total_frames = int(60 * fps)
    print(f"[{chapter_num:02d}/10] Rendering {total_frames} frames ({fps} fps) -> {out_mp4}")

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgra",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-i", audio_wav,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surface)

    for i in range(total_frames):
        t_local = i / float(fps)
        ctx.save()
        ctx.set_source_rgba(0, 0, 0, 1)
        ctx.paint()
        scene_mod.render_frame(ctx, t_local)
        ctx.restore()
        surface.flush()
        proc.stdin.write(surface.get_data())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret} for chapter {chapter_num}")
    print(f"✅ Completed Chapter {chapter_num:02d}: {out_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chapter", type=int, required=True, help="1..10")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    render_chapter(args.chapter, fps=args.fps)
