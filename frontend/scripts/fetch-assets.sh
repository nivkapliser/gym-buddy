#!/usr/bin/env bash
# Fetches the MediaPipe pose-landmarker assets the app serves locally.
# Run from the frontend/ directory after `npm install`.
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p public/mediapipe/wasm public/models

cp node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_internal.js \
   node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_internal.wasm \
   node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_nosimd_internal.js \
   node_modules/@mediapipe/tasks-vision/wasm/vision_wasm_nosimd_internal.wasm \
   public/mediapipe/wasm/

if [ ! -f public/models/pose_landmarker_full.task ]; then
  curl -sL -o public/models/pose_landmarker_full.task \
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
fi

echo "MediaPipe assets ready."
