"""
Step 2 of training: build the TinyML model and compress it.

  1. FP32 baseline CNN
  2. Pruning (50% of weights removed, magnitude-based)
  3. Post-Training Quantization  (INT8)
  4. Quantization-Aware Training (INT8)

Writes results/results.md (+csv, plots) and exports the best INT8 model
into firmware/attendance/ so it is ready to flash.
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import gzip
import warnings
warnings.filterwarnings("ignore")
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import tensorflow as tf
import tensorflow_model_optimization as tfmot

from features import CLIP_LEN, N_FRAMES, N_MEL, log_mel

tf.get_logger().setLevel("ERROR")
keras = tf.keras

ROOT = Path(__file__).resolve().parent.parent
CLIP_DIR = ROOT / "data" / "clips"
RES_DIR = ROOT / "results"
FW_DIR = ROOT / "firmware" / "attendance"

SEED = 42
EPOCHS = int(os.environ.get("EPOCHS", 40))
PRUNE_EPOCHS = int(os.environ.get("PRUNE_EPOCHS", 12))
QAT_EPOCHS = int(os.environ.get("QAT_EPOCHS", 10))
SPARSITY = 0.5
AUG_COPIES = 3
rng = np.random.default_rng(SEED)
tf.random.set_seed(SEED)


# ---------------------------------------------------------------- data
def load_classes():
    man = json.loads((CLIP_DIR / "manifest.json").read_text())
    keys, names, prns = [], [], []
    for s in man["students"]:
        keys.append(s["key"]); names.append(s["name"]); prns.append(s["prn"])
    keys.append("_noise"); names.append("noise"); prns.append("")
    if man["has_unknown"]:
        keys.append("_unknown"); names.append("unknown"); prns.append("")
    return keys, names, prns


def read_clips(key):
    folder = CLIP_DIR / key
    out = []
    if folder.exists():
        for f in sorted(folder.glob("*.wav")):
            x, _ = sf.read(f, dtype="float32")
            out.append(x[:CLIP_LEN] if len(x) >= CLIP_LEN else np.pad(x, (0, CLIP_LEN - len(x))))
    return out


def augment(x, noise_pool, is_noise):
    y = np.roll(x, int(rng.integers(-1280, 1281)))
    y = y * rng.uniform(0.6, 1.4)
    if noise_pool and not is_noise and rng.random() < 0.6:
        n = noise_pool[rng.integers(len(noise_pool))]
        ps, pn = np.mean(y ** 2) + 1e-9, np.mean(n ** 2) + 1e-9
        snr = rng.uniform(5, 25)
        y = y + n * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    return np.clip(y, -1, 1).astype(np.float32)


def build_dataset(keys):
    raw = {k: read_clips(k) for k in keys}
    noise_pool = raw.get("_noise", [])
    tr_x, tr_y, te_x, te_y = [], [], [], []
    for ci, k in enumerate(keys):
        clips = list(raw[k])
        if not clips:
            print(f"[!] class '{k}' has no clips"); sys.exit(1)
        order = rng.permutation(len(clips))
        n_test = max(1, int(round(len(clips) * 0.2))) if len(clips) >= 3 else 0
        test_idx, train_idx = order[:n_test], order[n_test:]
        for i in train_idx:
            tr_x.append(log_mel(clips[i])); tr_y.append(ci)
            for _ in range(AUG_COPIES):
                tr_x.append(log_mel(augment(clips[i], noise_pool, k == "_noise"))); tr_y.append(ci)
        for i in test_idx:
            te_x.append(log_mel(clips[i])); te_y.append(ci)
    tr_x, te_x = np.stack(tr_x), np.stack(te_x) if te_x else np.zeros((0, N_FRAMES, N_MEL), np.float32)
    scale = float(np.std(tr_x)) or 1.0
    tr_x = (tr_x / scale)[..., None].astype(np.float32)
    te_x = (te_x / scale)[..., None].astype(np.float32)
    return tr_x, np.array(tr_y), te_x, np.array(te_y), scale


# ---------------------------------------------------------------- model
def build_model(n_classes):
    return keras.Sequential([
        keras.layers.Input(shape=(N_FRAMES, N_MEL, 1)),
        keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Flatten(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(n_classes, activation="softmax"),
    ])


def compile_model(m, lr):
    m.compile(optimizer=keras.optimizers.Adam(lr),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# ---------------------------------------------------------------- tflite helpers
def to_tflite(model, rep_x=None, int8=False):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if int8:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        def rep():
            for i in rng.permutation(len(rep_x))[:300]:
                yield [rep_x[i:i + 1]]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def eval_tflite(tfl, x, y):
    it = tf.lite.Interpreter(model_content=tfl)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    preds, t0 = [], time.perf_counter()
    for i in range(len(x)):
        xi = x[i:i + 1]
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            xi = np.clip(np.round(xi / s + z), -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], xi)
        it.invoke()
        preds.append(int(np.argmax(it.get_tensor(out["index"])[0])))
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(x))
    preds = np.array(preds)
    acc = float(np.mean(preds == y)) if len(y) else float("nan")
    return acc, ms, preds


def gz_kb(b):
    return len(gzip.compress(b)) / 1024


def sparsity_of(model):
    w = [l.get_weights()[0] for l in model.layers if l.get_weights()]
    tot = sum(a.size for a in w)
    return sum(np.sum(a == 0) for a in w) / max(1, tot)


# ---------------------------------------------------------------- export
def c_array(data, name):
    lines = []
    for i in range(0, len(data), 12):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) + ",")
    return (f'#include "model_data.h"\n\n'
            f"// Auto-generated by code/train.py - do not edit\n"
            f"alignas(16) const unsigned char {name}[] = {{\n" + "\n".join(lines) + "\n};\n"
            f"const unsigned int {name}_len = {len(data)};\n")


def cstr(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def export_firmware(tfl, names, prns, keys, scale, model_type, acc):
    FW_DIR.mkdir(parents=True, exist_ok=True)
    (FW_DIR / "model_data.cpp").write_text(c_array(tfl, "g_model"))
    noise_idx = keys.index("_noise")
    unk_idx = keys.index("_unknown") if "_unknown" in keys else -1
    n = len(keys)
    cfg = [
        "// Auto-generated by code/train.py - do not edit",
        "#pragma once",
        "#define MODEL_READY 1",
        f"#define NUM_CLASSES {n}",
        f"#define NOISE_CLASS {noise_idx}",
        f"#define UNKNOWN_CLASS {unk_idx}",
        f"#define FEATURE_SCALE {scale:.6f}f",
        f'#define MODEL_TYPE "{model_type}"',
        f'#define MODEL_TEST_ACC "{acc * 100:.1f}%"',
        "static const char* const CLASS_NAMES[NUM_CLASSES] = {" + ", ".join(cstr(x) for x in names) + "};",
        "static const char* const CLASS_PRNS[NUM_CLASSES] = {" + ", ".join(cstr(x) for x in prns) + "};",
        "",
    ]
    (FW_DIR / "model_config.h").write_text("\n".join(cfg))


# ---------------------------------------------------------------- plots
def save_plots(hist, cm, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist.history["accuracy"], label="train"); ax[0].plot(hist.history.get("val_accuracy", []), label="test")
    ax[0].set_title("Accuracy (FP32)"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist.history["loss"], label="train"); ax[1].plot(hist.history.get("val_loss", []), label="test")
    ax[1].set_title("Loss (FP32)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(RES_DIR / "training_curves.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(1.2 + 0.6 * len(names), 1 + 0.6 * len(names)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (deployed INT8 model)")
    fig.tight_layout(); fig.savefig(RES_DIR / "confusion_matrix.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    if not (CLIP_DIR / "manifest.json").exists():
        print("[!] Run prepare_data.py first."); sys.exit(1)
    RES_DIR.mkdir(exist_ok=True)
    (RES_DIR / "models").mkdir(exist_ok=True)

    keys, names, prns = load_classes()
    print(f"\n  Classes ({len(keys)}): {', '.join(names)}")
    tr_x, tr_y, te_x, te_y, scale = build_dataset(keys)
    print(f"  Training samples (with augmentation): {len(tr_x)} | Test samples: {len(te_x)}")
    val = (te_x, te_y) if len(te_x) else None
    n = len(keys)
    steps = int(np.ceil(len(tr_x) / 32))

    # 1. FP32 baseline
    print("\n  [1/4] Training FP32 baseline ...")
    base = build_model(n)
    compile_model(base, 1e-3)
    cb = [keras.callbacks.EarlyStopping(monitor="val_accuracy" if val else "accuracy",
                                        patience=10, restore_best_weights=True)]
    hist = base.fit(tr_x, tr_y, validation_data=val, epochs=EPOCHS, batch_size=32, verbose=2, callbacks=cb)
    tfl_fp32 = to_tflite(base)

    # 2. Pruning
    print(f"\n  [2/4] Pruning {int(SPARSITY * 100)}% of weights ...")
    sched = tfmot.sparsity.keras.PolynomialDecay(0.0, SPARSITY, 0, steps * max(1, PRUNE_EPOCHS - 2),
                                                 frequency=max(1, steps // 4))
    pruned = tfmot.sparsity.keras.prune_low_magnitude(base, pruning_schedule=sched)
    compile_model(pruned, 5e-4)
    pruned.fit(tr_x, tr_y, validation_data=val, epochs=PRUNE_EPOCHS, batch_size=32, verbose=2,
               callbacks=[tfmot.sparsity.keras.UpdatePruningStep()])
    pruned = tfmot.sparsity.keras.strip_pruning(pruned)
    compile_model(pruned, 5e-4)
    tfl_pruned = to_tflite(pruned)

    # 3. PTQ
    print("\n  [3/4] Post-Training Quantization (INT8) ...")
    tfl_ptq = to_tflite(pruned, tr_x, int8=True)

    # 4. QAT
    print("\n  [4/4] Quantization-Aware Training (INT8) ...")
    qat = tfmot.quantization.keras.quantize_model(pruned)
    compile_model(qat, 2e-4)
    qat.fit(tr_x, tr_y, validation_data=val, epochs=QAT_EPOCHS, batch_size=32, verbose=2)
    tfl_qat = to_tflite(qat, tr_x, int8=True)

    # Evaluate
    rows = []
    variants = [("FP32 baseline", tfl_fp32), (f"Pruned {int(SPARSITY*100)}% (FP32)", tfl_pruned),
                ("PTQ INT8", tfl_ptq), ("QAT INT8", tfl_qat)]
    preds_by = {}
    for label, tfl in variants:
        acc, ms, preds = eval_tflite(tfl, te_x, te_y)
        preds_by[label] = preds
        rows.append((label, len(tfl) / 1024, gz_kb(tfl), acc, ms))
        (RES_DIR / "models" / (label.split(" ")[0].lower() + ".tflite")).write_bytes(tfl)

    acc_ptq, acc_qat = rows[2][3], rows[3][3]
    deploy_label, deploy_tfl = ("QAT INT8", tfl_qat) if acc_qat >= acc_ptq - 0.01 else ("PTQ INT8", tfl_ptq)
    deploy_acc = acc_qat if deploy_label == "QAT INT8" else acc_ptq

    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(te_y, preds_by[deploy_label]):
        cm[t, p] += 1

    fp32_kb = rows[0][1]
    md = ["# Results – Voice Attendance (TinyML)", "",
          f"Classes: {', '.join(names)}  ",
          f"Test clips: {len(te_x)} (not used for training)  ",
          f"Weights pruned: {sparsity_of(pruned) * 100:.0f}%  ", "",
          "| Model | Size (KB) | Zipped size (KB) | Size vs FP32 | Test accuracy | Laptop inference (ms) |",
          "|---|---|---|---|---|---|"]
    for label, kb, gkb, acc, ms in rows:
        md.append(f"| {label} | {kb:.1f} | {gkb:.1f} | {kb / fp32_kb * 100:.0f}% | {acc * 100:.1f}% | {ms:.2f} |")
    md += ["", f"**Deployed on ESP32:** {deploy_label} ({len(deploy_tfl) / 1024:.1f} KB, {deploy_acc * 100:.1f}% test accuracy)", "",
           "ESP32 inference time and RAM (tensor arena) are printed on the Serial Monitor at boot "
           "and shown on the OLED test screen.", "",
           "![Training curves](training_curves.png)", "", "![Confusion matrix](confusion_matrix.png)", ""]
    (RES_DIR / "results.md").write_text("\n".join(md))
    with open(RES_DIR / "results.csv", "w") as f:
        f.write("model,size_kb,zipped_kb,test_accuracy,laptop_ms\n")
        for label, kb, gkb, acc, ms in rows:
            f.write(f"{label},{kb:.1f},{gkb:.1f},{acc:.4f},{ms:.3f}\n")
    save_plots(hist, cm, names)

    export_firmware(deploy_tfl, names, prns, keys, scale, deploy_label, deploy_acc)

    print("\n" + "\n".join(md[6:8 + len(rows)]))
    print(f"\n  Deployed: {deploy_label}  ->  firmware/attendance/model_data.cpp")
    print(f"  Full results: {RES_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
