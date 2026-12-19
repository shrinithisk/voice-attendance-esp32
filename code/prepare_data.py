"""
Step 1 of training: turn raw phone recordings into 1-second clips.

Input  : data/recordings/
           Sundar Ram R.m4a            <- one file per person (any phone format)
           Roopa - 230200024.opus      <- optional " - PRN" after the name
           Shrinithi/  (a folder)      <- or a folder per person with many files
           noise.m4a                   <- empty room / background (optional)
           unknown/  or  unknown*.m4a  <- people NOT in the class (optional)
Output : data/clips/<label>/*.wav  +  data/clips/manifest.json
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from features import SR, CLIP_LEN, E_FRAME, PRE_ROLL, frame_db

ROOT = Path(__file__).resolve().parent.parent
REC_DIR = ROOT / "data" / "recordings"
CLIP_DIR = ROOT / "data" / "clips"

AUDIO_EXT = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".amr", ".3gp", ".flac",
             ".webm", ".mp4", ".mov", ".caf", ".wma", ".m4v"}
NOISE_WORDS = ("noise", "background", "silence", "empty")
UNKNOWN_WORDS = ("unknown", "stranger", "others", "other people")


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


def load_audio(path):
    """Decode any audio/video file to 16 kHz mono float32."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="ignore").strip()[:300])
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def parse_label(raw):
    """'Roopa - 230200024 (2)' -> ('roopa', 'Roopa', '230200024')"""
    raw = raw.strip()
    prn = ""
    m = re.match(r"^(.*?)\s*[-_]\s*(\d{6,12})\b.*$", raw)
    if m:
        raw, prn = m.group(1), m.group(2)
    name = re.sub(r"[\s_\-]*\(?\d{1,2}\)?$", "", raw).strip(" _-") or raw
    name = re.sub(r"\s+", " ", name.replace("_", " "))
    key = name.lower()
    if key.startswith(NOISE_WORDS):
        return "_noise", "noise", ""
    if key.startswith(UNKNOWN_WORDS):
        return "_unknown", "unknown", ""
    return key, name, prn


def find_inputs():
    """Return {label_key: {"name", "prn", "files": [...]}}."""
    people = {}
    if not REC_DIR.exists():
        return people
    for p in sorted(REC_DIR.iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_dir():
            files = [f for f in sorted(p.rglob("*")) if f.suffix.lower() in AUDIO_EXT]
            key, name, prn = parse_label(p.name)
        elif p.suffix.lower() in AUDIO_EXT:
            files = [p]
            key, name, prn = parse_label(p.stem)
        else:
            continue
        if not files:
            continue
        e = people.setdefault(key, {"name": name, "prn": prn, "files": []})
        e["files"] += files
        if prn and not e["prn"]:
            e["prn"] = prn
    return people


def find_words(x):
    """Find each spoken word -> list of (onset_sample, end_sample)."""
    db = frame_db(x)
    if len(db) == 0:
        return [], db, None
    thr = max(np.percentile(db, 20) + 12.0, db.max() - 35.0, -70.0)
    active = db > thr
    segs, i, n = [], 0, len(active)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        gap = 0
        k = i
        while k < n:
            if active[k]:
                j = k
                gap = 0
            else:
                gap += 1
                if gap > 7:          # 140 ms of silence ends the word
                    break
            k += 1
        if (j - i + 1) >= 8:         # at least 160 ms long
            segs.append((i * E_FRAME, (j + 1) * E_FRAME))
        i = k + 1
    return segs, db, thr


def cut_clip(x, start):
    out = np.zeros(CLIP_LEN, dtype=np.float32)
    s, e = max(0, start), min(len(x), start + CLIP_LEN)
    if e > s:
        out[s - start:e - start] = x[s:e]
    return out


def word_clips(x):
    segs, db, thr = find_words(x)
    clips = [cut_clip(x, on - PRE_ROLL) for on, _ in segs]
    # Background: 1 s windows that contain no speech (the gaps between words)
    noise = []
    if thr is not None:
        active = db > thr
        win = CLIP_LEN // E_FRAME
        step = win // 2
        for f in range(0, len(active) - win, step):
            if not active[max(0, f - 5): f + win + 5].any():
                noise.append(x[f * E_FRAME: f * E_FRAME + CLIP_LEN].copy())
    return clips, noise


def noise_clips(x):
    step = CLIP_LEN // 2
    return [x[s:s + CLIP_LEN].copy() for s in range(0, max(0, len(x) - CLIP_LEN), step)]


def main():
    people = find_inputs()
    students = {k: v for k, v in people.items() if not k.startswith("_")}
    if not students:
        print("\n[!] No recordings found.")
        print(f"    Put each person's recording in: {REC_DIR}")
        print("    Example file names:  Sundar Ram R.m4a   Roopa - 230200024.opus   noise.m4a")
        sys.exit(1)

    if CLIP_DIR.exists():
        shutil.rmtree(CLIP_DIR)
    CLIP_DIR.mkdir(parents=True)

    counts, gap_noise = {}, []
    manifest = {"students": [], "has_unknown": False, "noise_from_files": False}
    for key in sorted(people):
        info = people[key]
        all_clips = []
        for f in info["files"]:
            try:
                x = load_audio(f)
            except Exception as ex:
                print(f"  [skip] {f.name}: {ex}")
                continue
            if len(x) < SR // 2:
                print(f"  [skip] {f.name}: too short")
                continue
            peak = np.max(np.abs(x)) + 1e-9
            x = x / peak * 0.9
            if key == "_noise":
                all_clips += noise_clips(x)
            else:
                c, n = word_clips(x)
                all_clips += c
                gap_noise += n
        if not all_clips:
            print(f"  [!] {info['name']}: no usable audio")
            continue
        folder = CLIP_DIR / key
        folder.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(all_clips):
            sf.write(folder / f"{i:04d}.wav", c, SR, subtype="PCM_16")
        counts[key] = len(all_clips)
        if key == "_noise":
            manifest["noise_from_files"] = True
        elif key == "_unknown":
            manifest["has_unknown"] = True
        else:
            manifest["students"].append({"key": key, "name": info["name"], "prn": info["prn"]})

    # Noise class: recorded noise files + the silent gaps between words
    if gap_noise:
        rng = np.random.default_rng(0)
        rng.shuffle(gap_noise)
        avg = int(np.mean([counts[s["key"]] for s in manifest["students"]])) if manifest["students"] else 50
        need = max(0, int(avg * 1.5) - counts.get("_noise", 0))
        folder = CLIP_DIR / "_noise"
        folder.mkdir(parents=True, exist_ok=True)
        start = counts.get("_noise", 0)
        for i, c in enumerate(gap_noise[:need]):
            sf.write(folder / f"gap_{start + i:04d}.wav", c, SR, subtype="PCM_16")
        counts["_noise"] = start + min(need, len(gap_noise))

    (CLIP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\n  Clips found per person:")
    for s in manifest["students"]:
        n = counts[s["key"]]
        warn = "   <-- low, record more (aim 20+)" if n < 15 else ""
        prn = f" ({s['prn']})" if s["prn"] else ""
        print(f"    {s['name']}{prn}: {n}{warn}")
    print(f"    noise: {counts.get('_noise', 0)}")
    if manifest["has_unknown"]:
        print(f"    unknown (strangers): {counts['_unknown']}")
    print(f"\n  Clips saved in {CLIP_DIR} (open any .wav to check)")


if __name__ == "__main__":
    main()
