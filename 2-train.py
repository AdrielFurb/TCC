import os
import json
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ==============================
# CONFIG
# ==============================
DATASET_PATH = "dataset"
SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 256
N_MELS = 40
N_MFCC = 40
MAX_LEN = 188
LABELS = {"motosserra": 0, "ruido": 1, "cachorro": 2}
EPOCHS = 40
BATCH = 16
REP_SAMPLES = 400

os.makedirs("output", exist_ok=True)

# ==============================
# FUNÇÕES AUXILIARES
# ==============================
def zscore_per_frame(mfcc_40xT: np.ndarray) -> np.ndarray:
    X = mfcc_40xT.copy()
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (X - mean) / std


def extract_features(file_path: str) -> np.ndarray:
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window='hamming',
        power=2.0,         
        n_mels=N_MELS,
        fmin=0.0,
        fmax=sr/2,
        htk=True           
    )
    logS = np.log(S + 1e-6) 
    mfcc = librosa.feature.mfcc(
        S=logS,
        n_mfcc=N_MFCC,
        dct_type=2,
        norm='ortho'
    )
    mfcc = zscore_per_frame(mfcc)

    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_LEN - mfcc.shape[1])), mode="constant")
    else:
        mfcc = mfcc[:, :MAX_LEN]

    return mfcc.astype(np.float32)


def load_dataset():
    X, y = [], []
    for name, idx in LABELS.items():
        folder = os.path.join(DATASET_PATH, name)
        if not os.path.isdir(folder):
            print(f"⚠️ Pasta ausente: {folder}")
            continue
        for f in os.listdir(folder):
            if f.lower().endswith(".wav"):
                path = os.path.join(folder, f)
                X.append(extract_features(path))
                y.append(idx)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    return X, y

# ==============================
# PROCESSO PRINCIPAL
# ==============================
print("🔍 Extraindo MFCCs...")
X, y = load_dataset()
if len(X) == 0:
    raise RuntimeError("Dataset vazio.")

X = X[..., np.newaxis]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

print("🧱 Montando modelo Tiny CNN...")
model = models.Sequential([
    layers.Input(shape=(N_MFCC, MAX_LEN, 1)),
    layers.Conv2D(8, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(16, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.GlobalAveragePooling2D(),
    layers.Dense(32, activation="relu"),
    layers.Dense(len(LABELS), activation="softmax"),
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

print("🚀 Treinando...")
history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH,
                    validation_data=(X_test, y_test), verbose=1)

print("💾 Salvando modelo Keras e H5...")
model.save("output/audio_tiny_esp32s3.keras")
model.save("output/audio_tiny_esp32s3.h5")

# ==============================
# CONVERSÃO TFLITE INT8
# ==============================
print("⚙️ Convertendo TFLite INT8 (quantização real)...")
TEMP_SAVED = "output/temp_saved_model"
try:
    model.export(TEMP_SAVED)
except Exception:
    tf.saved_model.save(model, TEMP_SAVED)

rng = np.random.default_rng(1234)
def representative_dataset_gen():
    n = min(REP_SAMPLES, len(X_train))
    idxs = rng.choice(len(X_train), size=n, replace=True)
    for i in idxs:
        yield [X_train[i:i+1].astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_saved_model(TEMP_SAVED)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite_int8 = converter.convert()

OUT_TFLITE = "output/model_tiny_int8.tflite"
with open(OUT_TFLITE, "wb") as f:
    f.write(tflite_int8)

interp = tf.lite.Interpreter(model_path=OUT_TFLITE)
interp.allocate_tensors()
in_det, out_det = interp.get_input_details()[0], interp.get_output_details()[0]

diag = {
    "input_scale": float(in_det["quantization"][0]),
    "input_zero_point": int(in_det["quantization"][1]),
    "output_scale": float(out_det["quantization"][0]),
    "output_zero_point": int(out_det["quantization"][1]),
    "labels": list(LABELS.keys())
}
with open("output/quant_diag.json", "w", encoding="utf-8") as f:
    json.dump(diag, f, indent=2, ensure_ascii=False)

print("✅ Quantização concluída.")

# Plotar Acurácia
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Treino')
plt.plot(history.history['val_accuracy'], label='Validação')
plt.title('Curva de Aprendizado - Acurácia')
plt.xlabel('Épocas')
plt.ylabel('Acurácia')
plt.legend()
plt.grid(True)

# Plotar Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Treino')
plt.plot(history.history['val_loss'], label='Validação')
plt.title('Curva de Aprendizado - Perda (Loss)')
plt.xlabel('Épocas')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("output/grafico_resultados.png") # Salva a imagem para o artigo
plt.show()
