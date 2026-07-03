import os
import cv2
import numpy as np

MODEL_PATH = "waste_sorter_bun_v2.tflite"
TEST_FOLDER = "testnou"
LABELS = ["metal", "hartie", "plastic", "unknown"]

CONF_THRESHOLD = 0.65
SAVE_CSV = "tflite_results_thresh_old0.csv"

# -------- interpreter --------
try:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
except Exception:
    from tflite_runtime.interpreter import Interpreter

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]
_, H, W, C = inp["shape"]

print("Model:", MODEL_PATH)
print("Confidence threshold:", CONF_THRESHOLD)

# -------- preprocesare --------
def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (W, H))
    img = img.astype(np.float32)
    img = (img / 127.5) - 1.0
    return np.expand_dims(img, axis=0)

def predict(img):
    x = preprocess(img)
    interpreter.set_tensor(inp["index"], x.astype(inp["dtype"]))
    interpreter.invoke()
    y = interpreter.get_tensor(out["index"])
    y = np.squeeze(y).astype(np.float32)

    s = float(np.sum(y))
    if not ((0.95 <= s <= 1.05) and np.all(y >= 0) and np.all(y <= 1)):
        e = np.exp(y - np.max(y))
        y = e / np.sum(e)

    idx = int(np.argmax(y))
    conf = float(y[idx])
    return idx, conf, y

def is_img(f):
    return f.lower().endswith((".jpg", ".jpeg", ".png"))

# -------- evaluare --------
rows = []
cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)

total = correct = 0

for root, _, files in os.walk(TEST_FOLDER):
    true_label = os.path.basename(root)

    for file in files:
        if not is_img(file):
            continue

        path = os.path.join(root, file)
        img = cv2.imread(path)
        if img is None:
            continue

        idx, conf, probs = predict(img)
        raw_label = LABELS[idx]
        final_label = raw_label if conf >= CONF_THRESHOLD else "unknown"

        ok = None
        if true_label in LABELS:
            ok = (final_label == true_label)
            total += 1
            if ok:
                correct += 1

            ti = LABELS.index(true_label)
            pi = LABELS.index(final_label)
            cm[ti, pi] += 1

        rows.append({
            "file": os.path.relpath(path, TEST_FOLDER),
            "true": true_label,
            "raw_pred": raw_label,
            "final_pred": final_label,
            "conf": conf,
            "ok": "" if ok is None else ("YES" if ok else "NO")
        })

# -------- metrici --------
def safe_div(a, b):
    return float(a) / float(b) if b else 0.0

tp = np.diag(cm).astype(float)
support = cm.sum(axis=1).astype(float)
pred_cnt = cm.sum(axis=0).astype(float)

precision = np.array([safe_div(tp[i], pred_cnt[i]) for i in range(len(LABELS))])
recall    = np.array([safe_div(tp[i], support[i]) for i in range(len(LABELS))])

accuracy = safe_div(correct, total)

# -------- FALSE POSITIVE RATE --------
fpr = []

for i in range(len(LABELS)):
    FP = pred_cnt[i] - tp[i]
    FN = support[i] - tp[i]
    TN = np.sum(cm) - tp[i] - FP - FN
    fpr.append(safe_div(FP, FP + TN))

fpr = np.array(fpr)
macro_fpr = float(np.mean(fpr))

# -------- macro  unknown --------
macro_p_all = float(np.mean(precision))
macro_r_all = float(np.mean(recall))


# -------- accuracy fara unknown --------
idx_known = [i for i, l in enumerate(LABELS) if l != "unknown"]

cm_known = cm[np.ix_(idx_known, idx_known)]
correct_known = np.trace(cm_known)
total_known = np.sum(cm[idx_known, :])
accuracy_no_unknown = safe_div(correct_known, total_known)

precision_known = precision[idx_known]
recall_known = recall[idx_known]


macro_p_known = float(np.mean(precision_known))
macro_r_known = float(np.mean(recall_known))


# -------- print --------
print("\n=== CONFUSION MATRIX ===")
print(" " * 10 + " ".join([f"{l:>8s}" for l in LABELS]))
for i, tl in enumerate(LABELS):
    row = " ".join([f"{cm[i, j]:8d}" for j in range(len(LABELS))])
    print(f"{tl:>10s} {row}")

print("\n=== PER CLASS ===")
for i, l in enumerate(LABELS):
    print(
        f"{l:>8s}  P={precision[i]:.3f}  R={recall[i]:.3f}  "
        f"  FPR={fpr[i]:.3f}  support={int(support[i])}"
    )

print("\n--- SUMMARY ---")
print(f"Accuracy overall: {accuracy:.3f}")
print(f"Accuracy FARA unknown: {accuracy_no_unknown:.3f}")

print("\nMacro CU unknown:")
print(f"P={macro_p_all:.3f}  R={macro_r_all:.3f}  FPR={macro_fpr:.3f}")

print("\nMacro FARA unknown:")
print(f"P={macro_p_known:.3f}  R={macro_r_known:.3f}")

# -------- save csv --------
try:
    import pandas as pd
    df = pd.DataFrame(rows)
    if SAVE_CSV:
        df.to_csv(SAVE_CSV, index=False)
        print("\nSaved CSV:", SAVE_CSV)
except:
    pass
