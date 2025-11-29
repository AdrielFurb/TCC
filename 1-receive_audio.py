import serial
import wave
import time
import os
import re

# --- Configurações ---
SERIAL_PORT = 'COM7' 
BAUD_RATE = 921600  

# Parâmetros do áudio
SAMPLE_RATE = 16000
BITS_PER_SAMPLE = 16
NUM_CHANNELS = 1 # Mono
RECORD_DURATION_S = 3

# --- CATEGORIAS ---
OUTPUT_DIR = "dataset"
CATEGORIES = ['motosserra', 'ruido', 'cachorro']


# =================================================================
# ===== FUNÇÃO PARA ENCONTRAR O PRÓXIMO ÍNDICE DE ARQUIVO =========
# =================================================================
def get_next_file_index(directory, category_label):
    """
    Verifica um diretório por arquivos no formato 'label_XX.wav',
    encontra o maior número XX e retorna XX + 1.
    """
    category_path = os.path.join(directory, category_label)
    if not os.path.exists(category_path):
        return 1

    # Expressão regular para encontrar o número no nome do arquivo
    pattern = re.compile(f"^{re.escape(category_label)}_(\d+)\.wav$")
    
    max_index = 0
    for filename in os.listdir(category_path):
        match = pattern.match(filename)
        if match:
            index = int(match.group(1))
            if index > max_index:
                max_index = index
                
    return max_index + 1
# =================================================================


# --- Lógica Principal ---
# Calcula o número total de bytes a serem recebidos por gravação
bytes_to_receive = SAMPLE_RATE * (BITS_PER_SAMPLE // 8) * NUM_CHANNELS * RECORD_DURATION_S

print("--- Receptor de Áudio Categórico para Treinamento de IA ---")
print(f"Porta Serial: {SERIAL_PORT}")
print(f"Baud Rate: {BAUD_RATE}")
print(f"Pressione Ctrl+C para sair.")

# --- Cria os diretórios para o dataset se não existirem ---
try:
    for category in CATEGORIES:
        os.makedirs(os.path.join(OUTPUT_DIR, category), exist_ok=True)
    print(f"Diretórios do dataset prontos em '{OUTPUT_DIR}/'")
except OSError as e:
    print(f"Erro ao criar diretórios: {e}")
    exit()

# --- Inicialização dos contadores para todas as categorias ---
file_counters = {category: get_next_file_index(OUTPUT_DIR, category) for category in CATEGORIES}

print("\nStatus inicial do dataset:")
for category, next_index in file_counters.items():
    print(f"-> Próximo arquivo '{category}' será salvo como: {category}_{next_index}.wav")


ser = None
try:
    # Abre a porta serial uma única vez
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=None)
    
    time.sleep(2) # Aguarda a conexão serial estabilizar
    
    while True:
        # --- 1. Seleção da Categoria ---
        label = ""
        while not label:
            choice = input("\nSelecione: [M] Motosserra | [R] Ruído | [C] Cachorro, e depois Enter: ").lower()
            if choice == 'm':
                label = 'motosserra'
            elif choice == 'r':
                label = 'ruido'
            elif choice == 'c':
                label = 'cachorro'
            else:
                print("Opção inválida. Tente novamente.")
        
        # --- 2. Preparação do Arquivo ---
        file_index = file_counters[label]
        file_name = f"{label}_{file_index}.wav"
        full_path = os.path.join(OUTPUT_DIR, label, file_name)
        
        print(f"-> Categoria '{label}' selecionada. Aguardando áudio para salvar como '{file_name}'...")
        print("   Pressione o botão no ESP32 para iniciar a gravação de 3 segundos.")
        
        # --- 3. Aguarda e Recebe o Áudio ---
        audio_data = ser.read(bytes_to_receive)
        
        # --- 4. Salva o Arquivo ---
        if len(audio_data) == bytes_to_receive:
            print(f"   Recebidos {len(audio_data)} bytes. Salvando em '{full_path}'...")
            
            with wave.open(full_path, 'wb') as wf:
                wf.setnchannels(NUM_CHANNELS)
                wf.setsampwidth(BITS_PER_SAMPLE // 8)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_data)
                
            print(f"   Arquivo salvo com sucesso!")
            
            # --- 5. Incrementa o contador da categoria correspondente ---
            file_counters[label] += 1
        else:
            print(f"   Erro: Dados incompletos recebidos. Foram recebidos {len(audio_data)} de {bytes_to_receive} bytes.")

except serial.SerialException as e:
    print(f"Erro ao abrir a porta serial: {e}")
except KeyboardInterrupt:
    print("\nPrograma interrompido pelo usuário.")
except Exception as e:
    print(f"Ocorreu um erro inesperado: {e}")
finally:
    if ser and ser.is_open:
        ser.close()
        print("Porta serial fechada.")