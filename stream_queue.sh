#!/usr/bin/env bash
set -euo pipefail

STREAM_KEY="${1:-${YOUTUBE_STREAM_KEY:-}}"
if [ -z "$STREAM_KEY" ]; then
  echo "Error: YOUTUBE_STREAM_KEY is not set."
  exit 1
fi

RTMP_URL="rtmp://a.rtmp.youtube.com/live2/${STREAM_KEY}"
TOTAL_EPISODES=24   # 24 x 10 min = 4 hours
CHUNK_DUR=120       # 5 x 120s = 600s (10 min)

echo "[Queue] Building initial episode 0..."
python3 untangle_parallel.py 0 "$CHUNK_DUR" "/tmp/episode_0.mp4"

for ((ep=0; ep<TOTAL_EPISODES; ep++)); do
  CUR_FILE="/tmp/episode_${ep}.mp4"
  NEXT_EP=$((ep + 1))
  NEXT_FILE="/tmp/episode_${NEXT_EP}.mp4"

  # Start building the NEXT episode in the background while current one streams
  BG_PID=""
  if [ "$NEXT_EP" -lt "$TOTAL_EPISODES" ]; then
    echo "[Queue] Starting background render for episode ${NEXT_EP}..."
    python3 untangle_parallel.py "$NEXT_EP" "$CHUNK_DUR" "$NEXT_FILE" > "/tmp/render_${NEXT_EP}.log" 2>&1 &
    BG_PID=$!
  fi

  echo "[Stream] Streaming episode ${ep} -> YouTube Live..."
  ffmpeg -re -hide_banner -loglevel warning \
    -i "$CUR_FILE" \
    -c:v libx264 -preset veryfast -b:v 2200k -maxrate 2200k -bufsize 4400k \
    -pix_fmt yuv420p -g 48 -r 24 \
    -c:a aac -b:a 128k -ar 44100 \
    -f flv "$RTMP_URL"

  # Clean up current episode to save disk space
  rm -f "$CUR_FILE"

  # Wait for next episode if it's still finishing
  if [ -n "$BG_PID" ]; then
    wait "$BG_PID"
  fi
done

echo "[Queue] Finished 4-hour broadcast!"
