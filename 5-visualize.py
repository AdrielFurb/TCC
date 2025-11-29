import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import random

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

# Configurações de Saída
SAMPLES_PER_CLASS = 3
OUTPUT_IMG_DIR = os.path.join("output", "MFCC")
MOSAIC_FILE = os.path.join("output", "mosaico_comparativo.png")

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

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

# ==============================
# PROCESSO PRINCIPAL
# ==============================
print(f"📊 Gerando {SAMPLES_PER_CLASS} amostras individuais e preparando o Mosaico...")

# Estrutura para guardar os dados para o Mosaico:
# Formato: { "motosserra": [ (mfcc_array, nome_arquivo), ... ], "ruido": ... }
mosaic_data = {k: [] for k in LABELS.keys()}

# Configura figura para plot individual
plt.figure(figsize=(10, 4))

for class_name in LABELS.keys():
    print(f"\n--- Processando classe: {class_name} ---")
    class_folder = os.path.join(DATASET_PATH, class_name)
    
    if not os.path.isdir(class_folder):
        print(f"⚠️ Pasta ausente, pulando: {class_folder}")
        continue

    # 1. Lista arquivos
    all_wav_files = [f for f in os.listdir(class_folder) if f.lower().endswith(".wav")]
    
    if len(all_wav_files) == 0:
        print(f"⚠️ Nenhum .wav encontrado em {class_folder}")
        continue

    # 2. Seleciona aleatórios
    num_to_pick = min(SAMPLES_PER_CLASS, len(all_wav_files))
    selected_files = random.sample(all_wav_files, num_to_pick)
    print(f"Arquivos: {selected_files}")

    # 3. Processa
    for i, file_name in enumerate(selected_files):
        file_path = os.path.join(class_folder, file_name)
        
        try:
            # Extrai Features
            mfcc_data = extract_features(file_path)
            
            # >>> GUARDA DADOS PARA O MOSAICO (AQUI É O PULO DO GATO) <<<
            mosaic_data[class_name].append((mfcc_data, file_name))

            # --- PLOT INDIVIDUAL (Código original mantido) ---
            plt.clf() 
            plt.imshow(mfcc_data, aspect='auto', origin='lower', cmap='viridis')
            plt.colorbar(format='%+2.0f')
            plt.title(f"MFCC (Input da CNN) - Classe: {class_name}\nArquivo: {file_name}")
            plt.ylabel(f"Coeficientes MFCC (0-{N_MFCC-1})")
            plt.xlabel(f"Quadros de Tempo (0-{MAX_LEN-1})")
            
            output_filename = f"{class_name}_{i+1}.png"
            output_path = os.path.join(OUTPUT_IMG_DIR, output_filename)
            plt.savefig(output_path, bbox_inches='tight')
            print(f"✅ Individual salva: {output_path}")

        except Exception as e:
            print(f"❌ Erro ao processar {file_path}: {e}")

plt.close() # Fecha a figura individual

# ==============================
# GERAÇÃO DO MOSAICO (Usando os mesmos dados)
# ==============================
print("\n🖼️ Montando o Mosaico Comparativo...")

fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 10), constrained_layout=True)
display_names = {"motosserra": "Motosserra", "ruido": "Ruído", "cachorro": "Cachorro"}

# Itera sobre as classes na ordem definida em LABELS
for i, (class_key, _) in enumerate(LABELS.items()):
    samples = mosaic_data[class_key]
    
    # Preenche as colunas (amostras)
    for j in range(3):
        ax = axes[i, j]
        
        # Se tivermos amostra suficiente capturada no passo anterior
        if j < len(samples):
            data, fname = samples[j]
            im = ax.imshow(data, aspect='auto', origin='lower', cmap='viridis')
            
            # Títulos das colunas (apenas 1ª linha)
            if i == 0: ax.set_title(f"Amostra {j+1}", fontsize=12, fontweight='bold')
            
            # Labels laterais (apenas 1ª coluna)
            if j == 0: 
                ax.set_ylabel(f"{display_names[class_key]}\n(MFCC)", fontsize=12, fontweight='bold')
            else:
                ax.set_yticks([]) # Limpa eixo Y
            
            # Labels inferiores (apenas última linha)
            if i == 2:
                ax.set_xlabel("Frames", fontsize=10)
            else:
                ax.set_xticks([]) # Limpa eixo X
        else:
            ax.axis('off') # Desliga o plot se não tiver amostra (ex: pasta vazia)

# Barra de cores compartilhada
cbar = fig.colorbar(im, ax=axes[:, 2], shrink=0.6)
cbar.set_label('Amplitude (Z-Score)', rotation=270, labelpad=15)

# Salva o mosaico
plt.savefig(MOSAIC_FILE, dpi=300, bbox_inches='tight')
print(f"🎉 Mosaico salvo com sucesso em: {MOSAIC_FILE}")
plt.show()