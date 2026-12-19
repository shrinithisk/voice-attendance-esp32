#!/bin/bash
cd "$(dirname "$0")"
echo "=== [1/2] Preparing audio clips ==="
.venv/bin/python code/prepare_data.py || { echo "Prepare failed!"; read -p "Enter to close"; exit 1; }
echo
echo "=== [2/2] Training FP32 -> Prune -> PTQ -> QAT ==="
TF_USE_LEGACY_KERAS=1 .venv/bin/python code/train.py || { echo "Train failed!"; read -p "Enter to close"; exit 1; }
open results
echo
echo "TRAIN DONE! Now double-click STEP 3 to flash ESP32."
read -p "Press Enter to close..."
