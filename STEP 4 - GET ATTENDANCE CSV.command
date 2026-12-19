#!/bin/bash
cd "$(dirname "$0")"
.venv/bin/python code/get_attendance.py
open results
read -p "Press Enter to close..."
