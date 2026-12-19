"""Record a person through the ESP32 mic and save it in data/recordings/<Name>/."""
import os, sys, time, wave
from serial_port import open_port

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = input("Name (same as phone file, e.g. Shrinithi): ").strip()
if not name:
    sys.exit("No name given.")
secs = input("Seconds to record [60]: ").strip() or "60"

s = open_port()
time.sleep(0.5); s.reset_input_buffer()
s.write(f"REC {int(secs)}\n".encode())
print(f"Recording {secs}s. Say PRESENT with 1-2 s gaps...")

n = 0
while True:
    l = s.readline().decode(errors="ignore").strip()
    if l.startswith("#REC_BEGIN"):
        n = int(l.split()[1]); break
s.timeout = int(secs) + 10
raw = s.read(n * 2)
s.close()

out_dir = os.path.join(ROOT, "data", "recordings", name)
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, time.strftime("esp32_%Y%m%d_%H%M%S.wav"))
with wave.open(path, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(raw)
print("Saved", path, f"({len(raw)//32000} s). Run 2 - TRAIN again to use it.")
