import os
import random
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# ==================== CONFIG ====================
DATASET_PATH = "dataset"
MODEL_PATH = "output/model_tiny_int8.tflite"
SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 256
N_MELS = 40
N_MFCC = 40
MAX_LEN = 188
LABELS = ["motosserra", "ruido", "cachorro"]
OUTPUT_IMG = "output/confusion_matrix.png"

# ==================== FUNÇÕES ====================
def zscore_per_frame(M):
    mean = M.mean(axis=0, keepdims=True)
    std = M.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (M - mean) / std

def load_mfcc(fp):
    y, sr = librosa.load(fp, sr=SAMPLE_RATE)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        window='hamming', power=2.0, n_mels=N_MELS,
        fmin=0.0, fmax=sr/2, htk=True
    )
    logS = np.log(S + 1e-6)
    mfcc = librosa.feature.mfcc(S=logS, n_mfcc=N_MFCC, dct_type=2, norm='ortho')
    mfcc = zscore_per_frame(mfcc)
    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(mfcc, ((0,0),(0,MAX_LEN-mfcc.shape[1])), mode="constant")
    else:
        mfcc = mfcc[:, :MAX_LEN]
    return mfcc.astype(np.float32)

# ==================== MODELO ====================
print(f"📦 Carregando modelo TFLite: {MODEL_PATH}")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

in_det  = interpreter.get_input_details()[0]
out_det = interpreter.get_output_details()[0]

in_scale, in_zp = in_det["quantization"]
out_scale, out_zp = out_det["quantization"]

print(f"Input scale={in_scale:.6f}, zp={in_zp}")
print(f"Output scale={out_scale:.6f}, zp={out_zp}")

# ==================== TESTE ====================
y_true, y_pred = [], []
total, correct = 0, 0

for lbl in LABELS:
    folder = os.path.join(DATASET_PATH, lbl)
    wavs = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".wav")]
    if not wavs:
        continue
    samples = random.sample(wavs, min(100, len(wavs)))
    for fp in samples:
        M = load_mfcc(fp)
        M = M[..., np.newaxis][np.newaxis, ...]
        q = (M / in_scale + in_zp).round().clip(-128, 127).astype(np.int8)
        interpreter.set_tensor(in_det["index"], q)
        interpreter.invoke()
        out_i8 = interpreter.get_tensor(out_det["index"])[0]
        out = (out_i8.astype(np.float32) - out_zp) * out_scale
        pred = int(np.argmax(out))
        total += 1
        correct += int(LABELS[pred] == lbl)
        y_true.append(lbl)
        y_pred.append(LABELS[pred])
        print(f"🎧 {os.path.basename(fp)} → predito: {LABELS[pred]} | real: {lbl}")

# ==================== RESULTADOS ====================
acc = 100 * correct / total
print(f"\n✅ Acurácia total: {acc:.2f}%")
print("\n📄 Relatório por classe:")
print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))

# Matriz de confusão
cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize="true")
plt.figure(figsize=(6,5))
plt.imshow(cm, interpolation='nearest', aspect='auto', cmap='Blues')
plt.title(f"Acurácia global — {acc:.2f}%")
plt.colorbar()
tick_marks = np.arange(len(LABELS))
plt.xticks(tick_marks, LABELS, rotation=45, ha='right')
plt.yticks(tick_marks, LABELS)
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="black")
plt.xlabel("Predito")
plt.ylabel("Correto")
plt.tight_layout()
plt.savefig(OUTPUT_IMG, dpi=200)
plt.close()
print(f"📊 Matriz salva em: {OUTPUT_IMG}")
