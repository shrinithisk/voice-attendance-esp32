#!/bin/bash
cd "$(dirname "$0")"
CLI=tools/arduino-cli
echo "=== Compiling firmware + new model ==="
$CLI compile --fqbn esp32:esp32:esp32:PartitionScheme=huge_app firmware/attendance || { read -p "Compile failed! Enter to close"; exit 1; }
PORT=$(ls /dev/cu.usbserial* /dev/cu.SLAB_USBtoUART* /dev/cu.wchusbserial* 2>/dev/null | head -1)
if [ -z "$PORT" ]; then
  echo "NO ESP32 FOUND! Plug in USB cable and run STEP 3 again."
  read -p "Enter to close..."
  exit 1
fi
echo "=== Flashing ESP32 on $PORT ==="
$CLI upload --fqbn esp32:esp32:esp32:PartitionScheme=huge_app -p "$PORT" firmware/attendance && echo "FLASH DONE! Press YES on device and say PRESENT." || echo "Upload failed: hold BOOT on ESP32 when Connecting... shows and run again."
read -p "Press Enter to close..."
