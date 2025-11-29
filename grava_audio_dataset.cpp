#include <Arduino.h>
#include <driver/i2s.h>

// --- Configurações do Projeto ---
// Pinos I2S para o microfone INMP441
#define I2S_WS_PIN      12
#define I2S_SCK_PIN     13
#define I2S_SD_PIN      14

// Pino de gatilho para iniciar a gravação
#define TRIGGER_PIN     4

// Parâmetros de Gravação
#define SAMPLE_RATE     (16000)
#define RECORD_DURATION_S (3) // Duração da gravação em segundos
#define BITS_PER_SAMPLE (16)

// --- AJUSTE DE VOLUME ---
#define VOLUME_GAIN     (4.0f)

// --- Variáveis Globais ---
const i2s_port_t I2S_PORT = I2S_NUM_0;
const int recordBufferSize = SAMPLE_RATE * (BITS_PER_SAMPLE / 8) * RECORD_DURATION_S;
uint8_t* recordBuffer;
volatile bool startRecordingFlag = false;
bool isRecording = false;

// --- Protótipos de Funções ---
void configureI2S();
void configureTriggerPin();
void recordAudio();
void sendAudioViaSerial();

void IRAM_ATTR triggerISR() {
  if (!isRecording) {
    startRecordingFlag = true;
  }
}

void setup() {
  // Inicia a comunicação serial para a transferência de dados binários
  Serial.begin(921600);

  recordBuffer = (uint8_t*)malloc(recordBufferSize);
  if (!recordBuffer) {
    while (1); // Trava se a alocação falhar
  }
  configureTriggerPin();
  configureI2S();
}

void loop() {
  if (startRecordingFlag) {
    startRecordingFlag = false;
    isRecording = true;
    
    recordAudio();
    sendAudioViaSerial();
    
    isRecording = false;
  }
  delay(100);
}

void configureI2S() {
  i2s_config_t i2s_config = {
  .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
  .sample_rate = SAMPLE_RATE,
  .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
  .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
  .communication_format = I2S_COMM_FORMAT_STAND_I2S,
  .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
  .dma_buf_count = 8,
  .dma_buf_len = 256,
  .use_apll = false,
  .tx_desc_auto_clear = false,
  .fixed_mclk = 0
  };

  i2s_pin_config_t pin_config = {
  .bck_io_num = I2S_SCK_PIN,
  .ws_io_num = I2S_WS_PIN,
  .data_out_num = I2S_PIN_NO_CHANGE,
  .data_in_num = I2S_SD_PIN
  };

  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
}

void configureTriggerPin() {
  pinMode(TRIGGER_PIN, INPUT_PULLDOWN);
  attachInterrupt(digitalPinToInterrupt(TRIGGER_PIN), triggerISR, RISING);
}

void recordAudio() {
  // Buffer temporário para as amostras brutas de 32 bits lidas do I2S
  int32_t* raw_samples = (int32_t*)malloc(recordBufferSize * 2); 
  if (!raw_samples) {
      return;
  }

  size_t bytesRead = 0;
  i2s_read(I2S_PORT, raw_samples, recordBufferSize * 2, &bytesRead, portMAX_DELAY);

  // Converte amostras de 32 bits para 16 bits
  int16_t* dest_buffer = (int16_t*)recordBuffer;
  for (int i = 0; i < recordBufferSize / 2; i++) {
    dest_buffer[i] = (int16_t)(raw_samples[i] >> 16);
  }

  free(raw_samples);

  // --- APLICAÇÃO DO GANHO DE VOLUME ---
  for (int i = 0; i < recordBufferSize / 2; i++) {
    // Usa um int32_t para o cálculo para evitar estouro (overflow)
    int32_t amplified_sample = (int32_t)dest_buffer[i] * VOLUME_GAIN;

    // Limita o valor ao intervalo de um int16_t para evitar distorção por clipping
    if (amplified_sample > 32767) {
      amplified_sample = 32767;
    } else if (amplified_sample < -32768) {
      amplified_sample = -32768;
    }
    
    dest_buffer[i] = (int16_t)amplified_sample;
  }
}

void sendAudioViaSerial() {
  // Envia o buffer de áudio como dados binários brutos
  Serial.write(recordBuffer, recordBufferSize);
  Serial.flush(); // Garante que todos os dados foram enviados antes de continuar
}