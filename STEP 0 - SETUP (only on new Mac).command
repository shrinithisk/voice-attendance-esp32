#!/bin/bash
cd "$(dirname "$0")"
[ -L .venv ] && rm -f .venv
[ -L tools/arduino-cli ] && rm -f tools/arduino-cli
set -e
echo "== Finding Python 3.9-3.13 =="
PY=""
for v in 3.12 3.11 3.10 3.13 3.9; do
  for c in "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v" \
           "/Library/Frameworks/Python.framework/Versions/$v/bin/python3" \
           $HOME/.pyenv/versions/$v*/bin/python3 "$(command -v python$v 2>/dev/null)"; do
    if [ -x "$c" ]; then PY="$c"; break 2; fi
  done
done
[ -z "$PY" ] && [ -x /usr/bin/python3 ] && PY=/usr/bin/python3
[ -z "$PY" ] && { echo "No Python found. Install Python 3.12 from python.org and run again."; read -p "Enter to close"; exit 1; }
echo "Using $PY ($($PY --version))"

echo "== Python packages (TensorFlow etc.) =="
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r code/requirements.txt

echo "== Arduino CLI =="
mkdir -p tools
if [ ! -x tools/arduino-cli ]; then
  A=ARM64; [ "$(uname -m)" = "x86_64" ] && A=64bit
  curl -fsSL "https://downloads.arduino.cc/arduino-cli/arduino-cli_latest_macOS_${A}.tar.gz" | tar -xz -C tools arduino-cli
fi
CLI=tools/arduino-cli
URL=https://espressif.github.io/arduino-esp32/package_esp32_index.json
$CLI config init --overwrite >/dev/null 2>&1 || true
$CLI config set board_manager.additional_urls "$URL"
$CLI core update-index
$CLI core install esp32:esp32@2.0.17
$CLI lib install "Adafruit SSD1306" "Adafruit GFX Library" "TensorFlowLite_ESP32@1.0.0"

echo; echo "SETUP DONE. Next: put recordings in data/recordings and run 2 - TRAIN."
read -p "Enter to close"
