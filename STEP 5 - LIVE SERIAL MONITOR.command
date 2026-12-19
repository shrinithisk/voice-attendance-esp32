#!/bin/bash
cd "$(dirname "$0")"
PORT=$(ls /dev/cu.usbserial* /dev/cu.SLAB_USBtoUART* /dev/cu.wchusbserial* 2>/dev/null | head -1)
if [ -z "$PORT" ]; then
  echo "NO ESP32 FOUND! Plug in USB cable and try again."
  read -p "Enter to close..."
  exit 1
fi
echo "Connected to $PORT (921600 baud). Press Ctrl+C to exit."
.venv/bin/python -c "
import serial, sys
ser = serial.Serial()
ser.port = '$PORT'
ser.baudrate = 921600
ser.dtr = False
ser.rts = False
ser.timeout = 0.2
ser.open()
try:
    while True:
        line = ser.readline().decode(errors='replace')
        if line: sys.stdout.write(line); sys.stdout.flush()
except KeyboardInterrupt:
    ser.close()
"
