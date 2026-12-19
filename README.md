# Voice-Based Student Attendance (Speaker Recognition, TinyML on ESP32)

## 3 steps (double-click each file)

| Step | File | When | Time |
|---|---|---|---|
| 1 | `1 - SETUP (run once).command` | Now (needs internet) | ~10 min |
| 2 | `2 - TRAIN (after recordings).command` | After recordings are in `data/recordings/` | ~5-10 min |
| 3 | `3 - FLASH ESP32 (after wiring).command` | After wiring (see WIRING.md) | ~2 min |

Optional:

| File | Use |
|---|---|
| `4 - RECORD voice from ESP32 mic (optional).command` | Record a person through the INMP441 itself (better accuracy). Then run 2 and 3 again. |
| `5 - GET attendance CSV.command` | Download today's attendance as CSV into `results/` |

If macOS blocks a file: right-click → Open → Open.

## Folders

| Folder | What |
|---|---|
| `data/recordings/` | Put phone recordings here (naming in README.txt inside) |
| `data/clips/` | Auto-made 1 s "present" clips |
| `results/` | Accuracy table (FP32 / Pruned / PTQ / QAT), size, latency, curves, confusion matrix, CSVs |
| `code/` | Python: data cutting, features, training, export |
| `firmware/attendance/` | ESP32 code (model gets written here by step 2) |

## On the device

| Screen / Button | Action |
|---|---|
| Home "Say PRESENT" | Speak "present" 20-30 cm from mic |
| ≥ 90% | Auto marked present |
| 60-90% | Asks "You are X?" → YES / NO |
| < 60% or stranger | "Not recognised" |
| MODE (tap) | Show list of who is present. Tap MODE / NO = back |
| YES (in list) | Next page |
| MODE (hold 2 s) | Reset attendance → YES confirm |
| Hold MODE while powering on | Test screen (mic level, buttons, model size, RAM, inference ms) |

Attendance stays in ESP32 flash after power off. New day: hold MODE → YES.

## Hardware Setup

<img src="images/hardware_connection.jpg" alt="ESP32 Hardware Setup" width="400" />
