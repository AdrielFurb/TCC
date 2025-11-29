#include <Arduino.h>
#include <driver/i2s.h>
#include <arduinoFFT.h>
#include "TensorFlowLite_ESP32.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"

#include <Wire.h>
#include <Adafruit_BMP280.h>

#include <LoRa_E220.h>
#include <ArduinoJson.h>
#include <DHTesp.h>
#include "esp_system.h"

// ==================== CONFIGURAÇÕES REDE ====================
#define HISTORY_SIZE 20   // Tamanho do buffer circular
struct PacketSignature {
  uint8_t mac[6];
  uint16_t msgId;
};

// Buffer circular de histórico
PacketSignature msgHistory[HISTORY_SIZE];
int historyIndex = 0;

// ==================== PINOS ====================
#define I2S_WS_PIN   12
#define I2S_SCK_PIN  13
#define I2S_SD_PIN   14

#define PIN_DHT      10
#define PIN_MQ135    3

#define LORA_RX      18
#define LORA_TX      17
#define LORA_AUX     16
#define LORA_M0      5
#define LORA_M1      6

#define PIN_ENVIA    7
#define LED_RX       2
#define LED_RGB_G    48

#define I2C_SDA      8
#define I2C_SCL      9

// ==================== ÁUDIO / MODELO ====================
#define SAMPLE_RATE  16000
#define MIC_GAIN     6.0f
#define N_FFT        512
#define HOP_LENGTH   256
#define N_MELS       40
#define N_MFCC       40
#define N_FRAMES     188
#define N_CLASSES    3
static const char* LABELS[N_CLASSES] = {"motosserra", "ruido", "cachorro"};

// ==================== GLOBAIS ====================
LoRa_E220 e220(&Serial1, LORA_AUX, LORA_M0, LORA_M1, UART_BPS_RATE_9600);
DHTesp dht;
Adafruit_BMP280 bmp;
bool g_bmp_ok = false;

static uint8_t  g_mac[6]    = {0};
static uint16_t g_msgId     = 0;

// Sensores (última leitura local)
float    g_lastTempDht  = 0.0f;
float    g_lastHumDht   = 0.0f;
float    g_lastTempBmp  = 0.0f;
float    g_lastPressBmp = 0.0f;
uint16_t g_lastMq135    = 0;

// Buffers DSP
static float vReal[N_FFT];
static float vImag[N_FFT];
ArduinoFFT<float> FFT(vReal, vImag, N_FFT, SAMPLE_RATE);
static float mel_fb[N_MELS][(N_FFT/2)+1];
static float dct_mat[N_MFCC][N_MELS];
static int16_t frame_buf[N_FFT];
static float   mfcc_row[N_MFCC];
static int32_t i2s_raw[HOP_LENGTH];

// TFLite
tflite::MicroErrorReporter micro_error_reporter;
tflite::AllOpsResolver     resolver;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
constexpr int kTensorArenaSize = 170 * 1024;
static uint8_t tensor_arena[kTensorArenaSize];

// FreeRTOS
QueueHandle_t qClasse;
TaskHandle_t  hAudioTask;
TaskHandle_t  hCommTask;

// ==================== HELPERS DSP (Compactados) ====================
static inline float hz_to_mel(float hz){ return 2595.0f * log10f(1.0f + hz / 700.0f); }
static inline float mel_to_hz(float mel){ return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f); }
static inline void apply_hamming(float* x){
  for(int i=0;i<N_FFT;i++) x[i] *= (0.54f - 0.46f * cosf(2.0f * M_PI * i / (N_FFT - 1)));
}
void build_mel_filterbank(float fmin=0.0f, float fmax=8000.0f){
  const int n_fft_bins = (N_FFT/2) + 1;
  const float mel_min = hz_to_mel(fmin);
  const float mel_max = hz_to_mel(fmax);
  float mel_points[N_MELS+2]; int bins[N_MELS+2];
  for(int m=0;m<N_MELS+2;m++) mel_points[m] = mel_min + (mel_max - mel_min) * m / (N_MELS + 1);
  for(int m=0;m<N_MELS+2;m++){
    float hz = mel_to_hz(mel_points[m]);
    int b = (int)floorf((N_FFT + 1) * hz / SAMPLE_RATE);
    if(b < 0) b = 0; if(b >= n_fft_bins) b = n_fft_bins-1;
    bins[m] = b;
  }
  memset(mel_fb, 0, sizeof(mel_fb));
  for(int m=1;m<=N_MELS;m++){
    int b0=bins[m-1], b1=bins[m], b2=bins[m+1];
    for(int k=b0;k<b1;k++) if(b1!=b0) mel_fb[m-1][k] = float(k - b0) / float(b1 - b0);
    for(int k=b1;k<b2;k++) if(b2!=b1) mel_fb[m-1][k] = float(b2 - k) / float(b2 - b1);
  }
}
void build_dct_matrix(){
  const float scale0 = sqrtf(1.0f / (float)N_MELS);
  const float scale  = sqrtf(2.0f / (float)N_MELS);
  for(int k=0;k<N_MFCC;k++){
    for(int n=0;n<N_MELS;n++){
      float val = cosf((float)M_PI / (float)N_MELS * (n + 0.5f) * k);
      dct_mat[k][n] = (k==0 ? scale0 : scale) * val;
    }
  }
}
void frame_to_mfcc_row(const int16_t* frame, float* mfcc40_out){
  for(int i=0;i<N_FFT;i++){ vReal[i] = (float)frame[i] * (MIC_GAIN / 32768.0f); vImag[i] = 0.0f; }
  apply_hamming(vReal);
  FFT.compute(vReal, vImag, N_FFT, FFT_FORWARD);
  FFT.complexToMagnitude(vReal, vImag, N_FFT);
  for(int k=0;k<=N_FFT/2;k++) vReal[k] = vReal[k] * vReal[k];
  static float melE[N_MELS];
  for(int m=0;m<N_MELS;m++){
    float acc = 0.0f;
    for(int k=0;k<=(N_FFT/2);k++) acc += vReal[k] * mel_fb[m][k];
    melE[m] = logf(acc + 1e-6f);
  }
  for(int k=0;k<N_MFCC;k++){
    float s = 0.0f;
    for(int n=0;n<N_MELS;n++) s += dct_mat[k][n] * melE[n];
    mfcc40_out[k] = s;
  }
  float mean = 0.0f, var = 0.0f;
  for(int k=0;k<N_MFCC;k++) mean += mfcc40_out[k];
  mean /= N_MFCC;
  for(int k=0;k<N_MFCC;k++){ float d = mfcc40_out[k] - mean; var += d*d; }
  float stdv = sqrtf(var / N_MFCC);
  if(stdv < 1e-6f) stdv = 1.0f;
  for(int k=0;k<N_MFCC;k++) mfcc40_out[k] = (mfcc40_out[k] - mean) / stdv;
}

// ==================== I2S ====================
static const i2s_port_t I2S_PORT = I2S_NUM_0;
void i2s_init(){
  i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 8, .dma_buf_len = 256, 
    .use_apll = true, .tx_desc_auto_clear = false, .fixed_mclk = 0
  };
  i2s_pin_config_t pins = {
    .bck_io_num = I2S_SCK_PIN, .ws_io_num = I2S_WS_PIN,
    .data_out_num = I2S_PIN_NO_CHANGE, .data_in_num = I2S_SD_PIN
  };
  i2s_driver_install(I2S_PORT, &cfg, 0, NULL);
  i2s_set_pin(I2S_PORT, &pins);
  i2s_zero_dma_buffer(I2S_PORT);
  Serial.println("✅ I2S configurado.");
}

// ==================== LÓGICA BROADCAST / LORA ====================

// Envio Binário Básico (usado pelo local e pela retransmissão)
static inline void sendBinary(const uint8_t* buf, uint8_t len){
  e220.sendMessage((uint8_t*)buf, len);
  Serial.print("📡 TX/Relay: ");
  for (uint8_t i=0;i<len;i++) Serial.printf("%02X ", buf[i]);
  Serial.println();
}

// Verifica se o pacote deve ser retransmitido
bool shouldRelay(const uint8_t* data) {
  // 1. Filtro Narcisismo
  if (memcmp(data, g_mac, 6) == 0) return false;

  uint16_t rcvMsgId = (data[6] << 8) | data[7];

  // 2. Filtro Duplicidade
  for (int i = 0; i < HISTORY_SIZE; i++) {
    if (memcmp(msgHistory[i].mac, data, 6) == 0 && msgHistory[i].msgId == rcvMsgId) {
      return false; 
    }
  }

  // 3. Salva no histórico
  memcpy(msgHistory[historyIndex].mac, data, 6);
  msgHistory[historyIndex].msgId = rcvMsgId;
  historyIndex++;
  if (historyIndex >= HISTORY_SIZE) historyIndex = 0;

  return true; 
}

// ==================== Leitura Sensores Local ====================
void atualizarSensores(bool lerDht, bool lerBmp, bool lerMq){
  if (lerDht) {
    TempAndHumidity d = dht.getTempAndHumidity();
    if (!isnan(d.temperature) && !isnan(d.humidity)) {
      g_lastTempDht = d.temperature; g_lastHumDht = d.humidity;
    }
  }
  if (lerBmp && g_bmp_ok) {
    float t = bmp.readTemperature(); float p = bmp.readPressure();
    if (!isnan(t) && !isnan(p)) { g_lastTempBmp = t; g_lastPressBmp = p; }
  }
  if (lerMq) g_lastMq135 = analogRead(PIN_MQ135);
}

// Cria pacote com dados locais (18 bytes)
void buildAndSendPacket(uint8_t detCode) {
  atualizarSensores(true, true, true);

  int8_t  tempDht   = (int8_t)roundf(g_lastTempDht);
  uint8_t umidDht   = (uint8_t)roundf(g_lastHumDht);
  int16_t tempBmp10 = (int16_t)roundf(g_lastTempBmp * 10.0f);
  uint16_t press10  = (uint16_t)roundf(g_lastPressBmp / 10.0f);

  uint8_t p[18];
  memcpy(p, g_mac, 6);
  p[6]  = (uint8_t)((g_msgId >> 8) & 0xFF);
  p[7]  = (uint8_t)(g_msgId & 0xFF);
  p[8]  = (uint8_t)tempDht;
  p[9]  = umidDht;
  p[10] = (uint8_t)((tempBmp10 >> 8) & 0xFF);
  p[11] = (uint8_t)(tempBmp10 & 0xFF);
  p[12] = (uint8_t)((press10 >> 8) & 0xFF);
  p[13] = (uint8_t)(press10 & 0xFF);
  p[14] = (uint8_t)((g_lastMq135 >> 8) & 0xFF);
  p[15] = (uint8_t)(g_lastMq135 & 0xFF);
  p[16] = detCode;
  p[17] = 18;

  sendBinary(p, 18);
  g_msgId++;
}

// ==================== TASK: Áudio (Core 0) ====================
void AudioTask(void*){
  build_mel_filterbank(); build_dct_matrix(); i2s_init();
  model = tflite::GetModel(model_data);
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize, &micro_error_reporter);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) { Serial.println("❌ Erro Alloc TFLite"); for(;;) vTaskDelay(1000); }

  TfLiteTensor* in = interpreter->input_tensor(0);
  TfLiteTensor* out = interpreter->output_tensor(0);
  const float in_scale = in->params.scale; const int in_zp = in->params.zero_point;

  for(;;){
    int8_t* in_ptr = in->data.int8;
    memset(in_ptr, (uint8_t)in_zp, N_MFCC * N_FRAMES * sizeof(int8_t));
    for(int t=0;t<N_FRAMES;t++){
      size_t br = 0; i2s_read(I2S_PORT, (void*)i2s_raw, sizeof(i2s_raw), &br, portMAX_DELAY);
      if(br != sizeof(i2s_raw)) break;
      memmove(&frame_buf[0], &frame_buf[HOP_LENGTH], sizeof(int16_t)*(N_FFT - HOP_LENGTH));
      for(int i=0;i<HOP_LENGTH;i++) frame_buf[N_FFT - HOP_LENGTH + i] = (int16_t)(i2s_raw[i] >> 16);
      frame_to_mfcc_row(frame_buf, mfcc_row);
      for(int m=0;m<N_MFCC;m++){
        const int idx = m * N_FRAMES + t;
        int q = (int)lrintf(mfcc_row[m] / in_scale) + in_zp;
        if(q>127) q=127; if(q<-128) q=-128; in_ptr[idx] = (int8_t)q;
      }
    }
    if (interpreter->Invoke() != kTfLiteOk) continue;

    const float out_scale = out->params.scale; const int out_zp = out->params.zero_point;
    const int8_t* out_i8 = out->data.int8;
    float probs[N_CLASSES]; int argmax = 0; float best = -1e9f;

    for(int i=0;i<N_CLASSES;i++){
      probs[i] = ((float)out_i8[i] - (float)out_zp) * out_scale;
      if(probs[i] > best){ best = probs[i]; argmax = i; }
    }
    
    Serial.printf("🎧 %s | score=%.3f | [", LABELS[argmax], probs[argmax]);
    for(int i=0;i<N_CLASSES;i++) Serial.printf("%s=%.3f%s", LABELS[i], probs[i], (i==N_CLASSES-1?"]\n":"; "));
    
    int cls = argmax;
    xQueueSend(qClasse, &cls, 0);
  }
}

// ==================== TASK: Comunicação (Core 1) ====================
void CommTask(void*){
  pinMode(LED_RX, OUTPUT); digitalWrite(LED_RX, LOW);
  pinMode(LED_RGB_G, OUTPUT); digitalWrite(LED_RGB_G, LOW);
  pinMode(PIN_ENVIA, INPUT);
  pinMode(PIN_MQ135, INPUT); analogReadResolution(12);
  pinMode(LORA_M0, OUTPUT); pinMode(LORA_M1, OUTPUT);
  digitalWrite(LORA_M0, LOW); digitalWrite(LORA_M1, LOW);

  Serial1.begin(9600, SERIAL_8N1, LORA_RX, LORA_TX);
  e220.begin();

  Wire.begin(I2C_SDA, I2C_SCL);
  if (bmp.begin(0x76)) g_bmp_ok = true; else if (bmp.begin(0x77)) g_bmp_ok = true;
  else { Serial.println("❌ BMP280 FALHOU"); g_bmp_ok = false; }

  dht.setup(PIN_DHT, DHTesp::DHT11);
  esp_read_mac(g_mac, ESP_MAC_WIFI_STA);

  memset(msgHistory, 0, sizeof(msgHistory));

  atualizarSensores(true, true, true);
  unsigned long tLastDht = 0, tLastSend = 0, tLed = 0;
  int currentClass = 1; 

  for(;;){
    // 1. Leitura Audio
    int newClass;
    if (xQueueReceive(qClasse, &newClass, 0) == pdPASS) currentClass = newClass;

    // 2. REDE RX/TX
    if (e220.available() > 1) {
      ResponseContainer rc = e220.receiveMessageRSSI();
      if (rc.status.code == 1) {
        const uint8_t* rcvBuf = (const uint8_t*)rc.data.c_str();
        int len = rc.data.length();
        if (len == 18) {
          if (shouldRelay(rcvBuf)) {
            digitalWrite(LED_RX, HIGH); tLed = millis();
            int rssi = -(256 - rc.rssi);
            Serial.printf("📢 Mesh RX (RSSI %d). Retransmitindo...\n", rssi);
            vTaskDelay(pdMS_TO_TICKS(random(200, 1000))); // Jitter
            sendBinary(rcvBuf, 18);
          } else {
            Serial.println("🛑 Mesh: Pacote ignorado.");
          }
        }
      }
    }
    if (millis() - tLed > 100) digitalWrite(LED_RX, LOW);

    unsigned long now = millis();

    // 3. Botão Manual
    if (digitalRead(PIN_ENVIA) == HIGH && (now - tLastSend) > 3000) {
      Serial.println("🔘 Botão: Enviando...");
      buildAndSendPacket(0); 
      tLastSend = now; tLastDht = now;
    }

    // 4. Envio Automático
    if (strcmp(LABELS[currentClass], "ruido") == 0) {
      // >>> NORMAL: 10 Minutos (600000 ms) <<<
      if (now - tLastDht > 600000) { 
        buildAndSendPacket(0); 
        tLastDht = now; tLastSend = now; 
      }
    } else {
      // >>> ALERTA: Resfriamento 1 Minuto (60000 ms) <<<
      if (now - tLastSend > 60000) {
        uint8_t det = (strcmp(LABELS[currentClass], "motosserra") == 0) ? 1 : 2;
        Serial.printf("🚨 ALERTA Local: %s detectado!\n", LABELS[currentClass]);
        buildAndSendPacket(det); 
        tLastSend = now;
      }
    }
    vTaskDelay(10 / portTICK_PERIOD_MS);
  }
}

void setup(){
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== ESP32 Mesh Node (Flooding v2) ===");
  esp_random(); 

  pinMode(LED_RGB_G, OUTPUT); digitalWrite(LED_RGB_G, LOW);
  qClasse = xQueueCreate(8, sizeof(int));
  
  xTaskCreatePinnedToCore(AudioTask, "AudioTask", 8192, nullptr, 2, &hAudioTask, 0);
  xTaskCreatePinnedToCore(CommTask,  "CommTask",  8192, nullptr, 2, &hCommTask,  1);
}

void loop(){ vTaskDelay(1000); }