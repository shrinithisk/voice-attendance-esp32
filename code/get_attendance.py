"""Download today's attendance from the ESP32 as a CSV."""
import os, time
from serial_port import open_port

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = open_port()
time.sleep(0.5); s.reset_input_buffer()
s.write(b"CSV\n")
rows, inside = [], False
for _ in range(500):
    l = s.readline().decode(errors="ignore").strip()
    if l == "#CSV_BEGIN": inside = True; continue
    if l == "#CSV_END": break
    if inside and l: rows.append(l)
s.close()
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
path = os.path.join(ROOT, "results", time.strftime("attendance_%Y-%m-%d_%H%M.csv"))
open(path, "w").write("\n".join(rows) + "\n")
print("\n".join(rows)); print("\nSaved", path)
