import os
import random
import numpy as np
import librosa
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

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

# Quantos arquivos pegar aleatoriamente por classe para o gráfico
MAX_FILES_PER_CLASS = 200 

# Cores para o gráfico (Motosserra=Vermelho, Ruido=Cinza, Cachorro=Azul)
COLORS = ['red', 'gray', 'blue']

# ==============================
# FUNÇÕES DE EXTRAÇÃO
# ==============================
def zscore_per_frame(mfcc_40xT: np.ndarray) -> np.ndarray:
    X = mfcc_40xT.copy()
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (X - mean) / std

def extract_features_flat(file_path: str) -> np.ndarray:
    """Extrai MFCC e achata para 1D (vetor longo)"""
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        window='hamming', power=2.0, n_mels=N_MELS,
        fmin=0.0, fmax=sr/2, htk=True        
    )
    logS = np.log(S + 1e-6) 
    mfcc = librosa.feature.mfcc(S=logS, n_mfcc=N_MFCC, dct_type=2, norm='ortho')
    mfcc = zscore_per_frame(mfcc)

    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_LEN - mfcc.shape[1])), mode="constant")
    else:
        mfcc = mfcc[:, :MAX_LEN]

    return mfcc.flatten() 

# ==============================
# PROCESSO PRINCIPAL
# ==============================
print("📂 Carregando dataset (Amostragem Aleatória)...")
X = []
y = []

for label_name, label_idx in LABELS.items():
    folder = os.path.join(DATASET_PATH, label_name)
    if not os.path.isdir(folder):
        continue
        
    # Lista todos os arquivos
    files = [f for f in os.listdir(folder) if f.lower().endswith('.wav')]
    
    # --- MUDANÇA AQUI: SORTEIO ALEATÓRIO ---
    if len(files) > MAX_FILES_PER_CLASS:
        selected_files = random.sample(files, MAX_FILES_PER_CLASS)
        print(f"   🎲 Sorteados {MAX_FILES_PER_CLASS} arquivos de '{label_name}' (Total disponível: {len(files)})")
    else:
        selected_files = files
        print(f"   ⚠️ Pegando todos os {len(files)} arquivos de '{label_name}' (Menos que o limite)")
    
    # Processa os arquivos sorteados
    for f in selected_files:
        path = os.path.join(folder, f)
        try:
            feat = extract_features_flat(path)
            X.append(feat)
            y.append(label_idx)
        except Exception as e:
            print(f"Erro em {f}: {e}")

X = np.array(X)
y = np.array(y)

print(f"📊 Shape dos dados processados: {X.shape}")

# Passo A: PCA
print("📉 Aplicando PCA (reduzindo dimensões)...")
pca = PCA(n_components=50, random_state=42)
X_pca = pca.fit_transform(X)

# Passo B: t-SNE (Configuração segura)
print("🎲 Aplicando t-SNE (clusterização 3D)...")
try:
    # Configuração padrão moderna
    tsne = TSNE(n_components=3, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_3d = tsne.fit_transform(X_pca)
except TypeError:
    # Fallback para versões antigas (remove parâmetros novos)
    print("⚠️ Ajustando parâmetros para versão antiga do sklearn...")
    tsne = TSNE(n_components=3, perplexity=30, random_state=42, init='pca')
    X_3d = tsne.fit_transform(X_pca)

# ==============================
# PLOTAGEM
# ==============================
print("🎨 Gerando gráfico 3D...")
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

for label_name, label_idx in LABELS.items():
    indices = np.where(y == label_idx)
    ax.scatter(
        X_3d[indices, 0], X_3d[indices, 1], X_3d[indices, 2],
        c=COLORS[label_idx], label=label_name,
        s=40, alpha=0.7, edgecolors='k'
    )

ax.set_title(f"Clusterização 3D (Amostra Aleatória de {MAX_FILES_PER_CLASS}/classe)", fontsize=15)
ax.legend()

os.makedirs("output", exist_ok=True)
output_img = "output/clusters_3d_random.png"
plt.savefig(output_img, dpi=150)
print(f"✅ Imagem salva em: {output_img}")
plt.show()