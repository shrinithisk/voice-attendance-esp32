#!/bin/bash
cd "$(dirname "$0")"
.venv/bin/python code/record_from_device.py
echo
read -p "Done! Now run STEP 2. Press Enter to close..."
