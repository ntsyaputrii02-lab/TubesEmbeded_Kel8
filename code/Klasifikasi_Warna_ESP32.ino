#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_TCS34725.h>
#include <Preferences.h>
#include <math.h>
#include <string.h>

// ============================================================================
// DATASET.H DIGABUNGKAN KE DALAM PROGRAM UTAMA
// ============================================================================

// KONFIGURASI 9 KELAS WARNA DAN MODEL KNN
#define NUM_CLASSES  9
#define NUM_FEATURES 4
#define MAX_SAMPLES  180
#define KNN_K        3

#define MIN_CLEAR_RAW     60
#define CLEAR_REF_MAX     10240.0f
#define BRIGHTNESS_WEIGHT 0.75f
#define MAX_KNN_DISTANCE  0.38f

enum ColorId : int8_t {
  COLOR_UNKNOWN = -1,
  COLOR_MERAH   = 0,
  COLOR_HIJAU   = 1,
  COLOR_BIRU    = 2,
  COLOR_ORANGE  = 3,
  COLOR_PINK    = 4,
  COLOR_KUNING  = 5,
  COLOR_UNGU    = 6,
  COLOR_PUTIH   = 7,
  COLOR_HITAM   = 8
};

struct ColorInfo {
  const char* name;
  uint8_t ledR;
  uint8_t ledG;
  uint8_t ledB;
};

static const ColorInfo COLOR_TABLE[NUM_CLASSES] = {
  {"Merah",  255,   0,   0},
  {"Hijau",    0, 255,   0},
  {"Biru",     0,   0, 255},
  {"Orange", 255,  70,   0},
  {"Pink",   255,  30, 120},
  {"Kuning", 255, 210,   0},
  {"Ungu",   150,   0, 255},
  {"Putih",  255, 255, 255},
  {"Hitam",   15,  15,  15}
};

struct ColorSample {
  float f[NUM_FEATURES];
  int8_t label;
};

// DATASET DEFAULT AWAL (27 SAMPEL)
static const ColorSample DEFAULT_DATASET[] = {
  // 0: MERAH
  {{0.68f, 0.17f, 0.15f, 0.25f}, COLOR_MERAH},
  {{0.64f, 0.19f, 0.17f, 0.28f}, COLOR_MERAH},
  {{0.71f, 0.15f, 0.14f, 0.22f}, COLOR_MERAH},

  // 1: HIJAU
  {{0.22f, 0.56f, 0.22f, 0.30f}, COLOR_HIJAU},
  {{0.20f, 0.59f, 0.21f, 0.28f}, COLOR_HIJAU},
  {{0.24f, 0.53f, 0.23f, 0.33f}, COLOR_HIJAU},

  // 2: BIRU
  {{0.16f, 0.26f, 0.58f, 0.26f}, COLOR_BIRU},
  {{0.15f, 0.24f, 0.61f, 0.24f}, COLOR_BIRU},
  {{0.18f, 0.27f, 0.55f, 0.29f}, COLOR_BIRU},

  // 3: ORANGE
  {{0.57f, 0.31f, 0.12f, 0.42f}, COLOR_ORANGE},
  {{0.55f, 0.33f, 0.12f, 0.45f}, COLOR_ORANGE},
  {{0.59f, 0.29f, 0.12f, 0.40f}, COLOR_ORANGE},

  // 4: PINK
  {{0.49f, 0.22f, 0.29f, 0.52f}, COLOR_PINK},
  {{0.47f, 0.23f, 0.30f, 0.55f}, COLOR_PINK},
  {{0.51f, 0.21f, 0.28f, 0.49f}, COLOR_PINK},

  // 5: KUNING
  {{0.45f, 0.43f, 0.12f, 0.65f}, COLOR_KUNING},
  {{0.44f, 0.44f, 0.12f, 0.68f}, COLOR_KUNING},
  {{0.46f, 0.42f, 0.12f, 0.62f}, COLOR_KUNING},

  // 6: UNGU
  {{0.39f, 0.19f, 0.42f, 0.22f}, COLOR_UNGU},
  {{0.37f, 0.20f, 0.43f, 0.24f}, COLOR_UNGU},
  {{0.41f, 0.18f, 0.41f, 0.20f}, COLOR_UNGU},

  // 7: PUTIH
  {{0.34f, 0.34f, 0.32f, 0.88f}, COLOR_PUTIH},
  {{0.33f, 0.34f, 0.33f, 0.92f}, COLOR_PUTIH},
  {{0.35f, 0.33f, 0.32f, 0.84f}, COLOR_PUTIH},

  // 8: HITAM
  {{0.35f, 0.33f, 0.32f, 0.06f}, COLOR_HITAM},
  {{0.34f, 0.34f, 0.32f, 0.08f}, COLOR_HITAM},
  {{0.36f, 0.32f, 0.32f, 0.05f}, COLOR_HITAM}
};

static const uint16_t DEFAULT_DATASET_COUNT = sizeof(DEFAULT_DATASET) / sizeof(DEFAULT_DATASET[0]);

// ============================================================================
// KONFIGURASI PIN ESP32-S3
// ============================================================================

#define PIN_I2C_SDA 8
#define PIN_I2C_SCL 9

#define PIN_LED_R 4
#define PIN_LED_G 5
#define PIN_LED_B 6

#define PWM_FREQ_HZ  5000
#define PWM_RES_BITS 8

// ============================================================================
// KONFIGURASI PERIODE DAN DEADLINE
// ============================================================================

#define PERIOD_SENSOR_MS  100
#define PERIOD_MONITOR_MS 1000

// Jeda antar-percobaan menyambung ulang saat sensor tercabut.
#define RECONNECT_SENSOR_MS 500

// Batas tunggu I2C, agar SensorTask tidak tertahan lama saat kabel dicabut.
#define I2C_TIMEOUT_MS 10

#define DEADLINE_SENSOR_US 80000UL
#define DEADLINE_PRE_US    20000UL
#define DEADLINE_KNN_US    30000UL
#define DEADLINE_LED_US    10000UL
#define DEADLINE_MON_US    100000UL

// ============================================================================
// OBJEK GLOBAL DAN RTOS HANDLES
// ============================================================================

Adafruit_TCS34725 tcs = Adafruit_TCS34725(TCS34725_INTEGRATIONTIME_24MS, TCS34725_GAIN_4X);

Preferences prefs;

QueueHandle_t queueSensorToPre = NULL;
QueueHandle_t queuePreToKNN = NULL;
QueueHandle_t queueKNNToLED = NULL;

SemaphoreHandle_t mutexDataset = NULL;

portMUX_TYPE statsMux = portMUX_INITIALIZER_UNLOCKED;

// ============================================================================
// STRUKTUR DATA ANTAR-TASK
// ============================================================================

struct RawSensorData {
  uint16_t r;
  uint16_t g;
  uint16_t b;
  uint16_t c;
  bool sensorOk;
  uint32_t seqId;
};

struct PreprocessedData {
  float features[NUM_FEATURES];
  bool validObject;
  uint16_t rawR, rawG, rawB, rawC;
  uint32_t seqId;
};

struct ClassificationResult {
  int8_t predictedClass;
  float minDistance;
  float confidence;
  bool validObject;
  uint16_t rawR, rawG, rawB, rawC;
  uint32_t seqId;
};

struct TaskTimingStats {
  uint32_t minUs;
  uint32_t maxUs;
  uint64_t sumUs;
  uint32_t count;
  uint32_t missCount;
  uint32_t deadlineUs;
};

// ============================================================================
// INDEKS STATISTIK TASK
// ============================================================================

enum StatIdx {
  STAT_SENSOR = 0,
  STAT_PRE = 1,
  STAT_KNN = 2,
  STAT_LED = 3,
  STAT_MON = 4
};

static TaskTimingStats taskStats[5];

static const char* TASK_NAMES[5] = {"Sensor Task", "Preprocessing Task", "KNN Classification Task",
                                    "LED Output Task", "System Monitor Task"};

// ============================================================================
// DATASET AKTIF DI RAM
// ============================================================================

static ColorSample activeDataset[MAX_SAMPLES];
static uint16_t activeDatasetCount = 0;

// ============================================================================
// SNAPSHOT HASIL TERBARU
// ============================================================================

static volatile bool gSensorConnected = false;

static ClassificationResult gLatestResult = {COLOR_UNKNOWN, 99.0f, 0.0f, false, 0, 0, 0, 0, 0};

static PreprocessedData gLatestFeatures = {{0, 0, 0, 0}, false, 0, 0, 0, 0, 0};

static TaskHandle_t hTaskHandles[5] = {NULL, NULL, NULL, NULL, NULL};

// ============================================================================
// HELPER: PWM LED RGB
// KOMPATIBEL ESP32 ARDUINO CORE 2.x DAN 3.x
// ============================================================================

void setupLedPwm() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  ledcAttach(PIN_LED_R, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttach(PIN_LED_G, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttach(PIN_LED_B, PWM_FREQ_HZ, PWM_RES_BITS);
#else
  ledcSetup(0, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcSetup(1, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcSetup(2, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttachPin(PIN_LED_R, 0);
  ledcAttachPin(PIN_LED_G, 1);
  ledcAttachPin(PIN_LED_B, 2);
#endif
}

void writeLedRgb(uint8_t r, uint8_t g, uint8_t b) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  ledcWrite(PIN_LED_R, r);
  ledcWrite(PIN_LED_G, g);
  ledcWrite(PIN_LED_B, b);
#else
  ledcWrite(0, r);
  ledcWrite(1, g);
  ledcWrite(2, b);
#endif
}

// ============================================================================
// HELPER: DETEKSI SENSOR TCS34725 TERPASANG / TERCABUT
// ============================================================================

void startI2C() {
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(400000);
  Wire.setTimeOut(I2C_TIMEOUT_MS);
}

// Membaca 1 register langsung lewat I2C. Hasil false berarti sensor tidak menjawab.
// getRawData() dari library tidak memberi tahu jika pembacaan gagal.
bool readSensorRegister(uint8_t reg, uint8_t& value) {
  Wire.beginTransmission(TCS34725_ADDRESS);
  Wire.write((uint8_t)(TCS34725_COMMAND_BIT | reg));

  if (Wire.endTransmission() != 0) {
    return false;
  }

  if (Wire.requestFrom((uint8_t)TCS34725_ADDRESS, (uint8_t)1) != 1) {
    return false;
  }

  value = (uint8_t)Wire.read();
  return true;
}

// Sensor terpasang: menjawab dengan ID chip yang benar.
bool isSensorPresent() {
  uint8_t id = 0;

  if (!readSensorRegister(TCS34725_ID, id)) {
    return false;
  }

  return (id == 0x44 || id == 0x4D || id == 0x10);
}

// Sensor siap: terpasang dan masih aktif. Setelah dicabut lalu dipasang lagi,
// register ENABLE kembali ke 0 sehingga sensor perlu diinisialisasi ulang.
bool isSensorReady() {
  const uint8_t activeBits = TCS34725_ENABLE_PON | TCS34725_ENABLE_AEN;
  uint8_t enableReg = 0;

  if (!isSensorPresent() || !readSensorRegister(TCS34725_ENABLE, enableReg)) {
    return false;
  }

  return (enableReg & activeBits) == activeBits;
}

// Memulai ulang bus I2C, lalu menginisialisasi sensor jika sudah terpasang lagi.
bool reconnectSensor() {
  Wire.end();
  startI2C();
  return isSensorPresent() && tcs.begin(TCS34725_ADDRESS, &Wire);
}

// ============================================================================
// HELPER: STATISTIK WAKTU EKSEKUSI DAN DEADLINE
// ============================================================================

void initAllStats() {
  uint32_t deadlines[5] = {DEADLINE_SENSOR_US, DEADLINE_PRE_US, DEADLINE_KNN_US, DEADLINE_LED_US,
                           DEADLINE_MON_US};

  portENTER_CRITICAL(&statsMux);

  for (int i = 0; i < 5; i++) {
    taskStats[i].minUs = UINT32_MAX;
    taskStats[i].maxUs = 0;
    taskStats[i].sumUs = 0;
    taskStats[i].count = 0;
    taskStats[i].missCount = 0;
    taskStats[i].deadlineUs = deadlines[i];
  }

  portEXIT_CRITICAL(&statsMux);
}

void recordTaskDuration(StatIdx idx, uint32_t durationUs) {
  portENTER_CRITICAL(&statsMux);
  TaskTimingStats& s = taskStats[idx];

  if (durationUs < s.minUs) {
    s.minUs = durationUs;
  }

  if (durationUs > s.maxUs) {
    s.maxUs = durationUs;
  }

  s.sumUs += durationUs;
  s.count++;

  if (durationUs > s.deadlineUs) {
    s.missCount++;
  }

  portEXIT_CRITICAL(&statsMux);
}

// ============================================================================
// HELPER: MANAJEMEN DATASET
// LOAD DAN SAVE KE NVS FLASH
// ============================================================================

void loadDefaultDataset() {
  xSemaphoreTake(mutexDataset, portMAX_DELAY);
  activeDatasetCount = min((uint16_t)MAX_SAMPLES, DEFAULT_DATASET_COUNT);

  for (uint16_t i = 0; i < activeDatasetCount; i++) {
    activeDataset[i] = DEFAULT_DATASET[i];
  }

  xSemaphoreGive(mutexDataset);
}

// SAVE DATASET KE NVS
void saveDatasetToNVS() {
  if (!prefs.begin("knn_color", false)) {
    Serial.println("[ERR] Gagal membuka NVS untuk penyimpanan.");
    return;
  }

  xSemaphoreTake(mutexDataset, portMAX_DELAY);
  uint16_t count = activeDatasetCount;
  prefs.putUShort("count", count);

  if (count > 0) {
    prefs.putBytes("samples", activeDataset, count * sizeof(ColorSample));
  } else {
    // Hapus data sampel lama saat dataset dikosongkan.
    prefs.remove("samples");
  }

  xSemaphoreGive(mutexDataset);

  prefs.end();
}

// LOAD DATASET DARI NVS
bool loadDatasetFromNVS() {
  if (!prefs.begin("knn_color", true)) {
    return false;
  }

  // Jika belum ada key count, artinya belum ada dataset tersimpan.
  if (!prefs.isKey("count")) {
    prefs.end();
    return false;
  }

  uint16_t cnt = prefs.getUShort("count", 0);

  if (cnt > MAX_SAMPLES) {
    prefs.end();
    return false;
  }

  // Dataset kosong tetap dianggap sebagai data tersimpan.
  // Hal ini membuat perintah clear tetap berlaku setelah reset.
  if (cnt == 0) {
    xSemaphoreTake(mutexDataset, portMAX_DELAY);
    activeDatasetCount = 0;
    xSemaphoreGive(mutexDataset);

    prefs.end();
    return true;
  }

  size_t expectedBytes = cnt * sizeof(ColorSample);
  size_t storedBytes = prefs.getBytesLength("samples");

  if (storedBytes != expectedBytes) {
    prefs.end();
    return false;
  }

  xSemaphoreTake(mutexDataset, portMAX_DELAY);
  size_t bytesRead = prefs.getBytes("samples", activeDataset, expectedBytes);

  if (bytesRead == expectedBytes) {
    activeDatasetCount = cnt;
  }

  xSemaphoreGive(mutexDataset);

  prefs.end();
  return (bytesRead == expectedBytes);
}

// ============================================================================
// HELPER: PREPROCESSING DAN ALGORITMA KNN
// ============================================================================

// EKSTRAKSI FITUR RGBC
void extractFeatures(uint16_t r, uint16_t g, uint16_t b, uint16_t c, float out[NUM_FEATURES]) {
  float sum = (float)r + (float)g + (float)b;

  if (sum < 1.0f) {
    sum = 1.0f;
  }

  out[0] = (float)r / sum;
  out[1] = (float)g / sum;
  out[2] = (float)b / sum;
  float cNorm = (float)c / CLEAR_REF_MAX;

  if (cNorm > 1.0f) {
    cNorm = 1.0f;
  }

  if (cNorm < 0.0f) {
    cNorm = 0.0f;
  }

  out[3] = cNorm;
}

// PERHITUNGAN EUCLIDEAN DISTANCE
float computeEuclideanDistance(const float a[NUM_FEATURES], const float b[NUM_FEATURES]) {
  float sumSq = 0.0f;

  for (int i = 0; i < 3; i++) {
    float d = a[i] - b[i];
    sumSq += d * d;
  }

  float dc = (a[3] - b[3]) * BRIGHTNESS_WEIGHT;
  sumSq += dc * dc;
  return sqrtf(sumSq);
}

// ============================================================================
// KNN CLASSIFICATION
// ============================================================================

void classifyKNN(const float features[NUM_FEATURES], int8_t& outClass, float& outMinDist,
                 float& outConf) {
  struct Neighbor {
    float dist;
    int8_t label;
  };
  Neighbor topK[KNN_K];

  for (int k = 0; k < KNN_K; k++) {
    topK[k].dist = 1e9f;
    topK[k].label = COLOR_UNKNOWN;
  }

  xSemaphoreTake(mutexDataset, portMAX_DELAY);
  uint16_t n = activeDatasetCount;

  for (uint16_t i = 0; i < n; i++) {
    float d = computeEuclideanDistance(features, activeDataset[i].f);

    if (d < topK[KNN_K - 1].dist) {
      topK[KNN_K - 1].dist = d;
      topK[KNN_K - 1].label = activeDataset[i].label;

      // Insertion sort untuk K tetangga terdekat.
      for (int j = KNN_K - 1; j > 0 && topK[j].dist < topK[j - 1].dist; j--) {
        Neighbor tmp = topK[j];
        topK[j] = topK[j - 1];
        topK[j - 1] = tmp;
      }
    }
  }

  xSemaphoreGive(mutexDataset);

  outMinDist = topK[0].dist;

  if (n == 0 || outMinDist > MAX_KNN_DISTANCE) {
    outClass = COLOR_UNKNOWN;
    outConf = 0.0f;
    return;
  }

  // Jumlah tetangga valid tidak boleh melebihi jumlah dataset.
  uint8_t neighborCount = (n < KNN_K) ? (uint8_t)n : (uint8_t)KNN_K;

  // MAJORITY VOTING
  uint8_t votes[NUM_CLASSES] = {0};

  for (int k = 0; k < neighborCount; k++) {
    if (topK[k].label >= 0 && topK[k].label < NUM_CLASSES) {
      votes[topK[k].label]++;
    }
  }

  // Tie-breaker menggunakan tetangga terdekat.
  int8_t bestLabel = topK[0].label;
  uint8_t bestVotes = 0;

  for (int c = 0; c < NUM_CLASSES; c++) {
    if (votes[c] > bestVotes) {
      bestVotes = votes[c];
      bestLabel = (int8_t)c;
    } else if (votes[c] == bestVotes && bestVotes > 0) {
      for (int k = 0; k < neighborCount; k++) {
        if (topK[k].label == bestLabel) {
          break;
        }

        if (topK[k].label == c) {
          bestLabel = (int8_t)c;
          break;
        }
      }
    }
  }

  outClass = bestLabel;
  outConf = (neighborCount > 0) ? (float)bestVotes / (float)neighborCount : 0.0f;
}

// ============================================================================
// TASK 1: SENSOR TASK
// PERIODE 100 ms, DEADLINE 80 ms
// ============================================================================

void SensorTask(void* pvParameters) {
  TickType_t lastWake = xTaskGetTickCount();
  uint32_t seq = 0;
  uint32_t lastReconnectMs = 0;

  for (;;) {
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(PERIOD_SENSOR_MS));
    uint32_t t0 = micros();

    RawSensorData pkt;
    pkt.seqId = ++seq;
    pkt.r = 0;
    pkt.g = 0;
    pkt.b = 0;
    pkt.c = 0;
    pkt.sensorOk = false;

    const bool wasConnected = gSensorConnected;

    if (wasConnected) {
      // Dicek sebelum dan sesudah membaca, agar data yang diambil tepat saat
      // kabel dicabut tidak ikut diklasifikasikan.
      if (isSensorReady()) {
        tcs.getRawData(&pkt.r, &pkt.g, &pkt.b, &pkt.c);
        pkt.sensorOk = isSensorReady();
      }

      if (!pkt.sensorOk) {
        pkt.r = 0;
        pkt.g = 0;
        pkt.b = 0;
        pkt.c = 0;
        gSensorConnected = false;
      }
    } else if (millis() - lastReconnectMs >= RECONNECT_SENSOR_MS) {
      lastReconnectMs = millis();
      gSensorConnected = reconnectSensor();
    }

    // sensorOk = false membuat LEDOutputTask mematikan lampu RGB.
    xQueueOverwrite(queueSensorToPre, &pkt);

    recordTaskDuration(STAT_SENSOR, micros() - t0);

    if (wasConnected && !gSensorConnected) {
      Serial.println("[ERROR] Sensor TCS34725 TERCABUT! Lampu RGB dimatikan.");
    } else if (!wasConnected && gSensorConnected) {
      Serial.println("[INFO] Sensor TCS34725 terhubung kembali.");
    }
  }
}

// ============================================================================
// TASK 2: PREPROCESSING TASK
// EVENT-DRIVEN QUEUE, DEADLINE 20 ms
// ============================================================================

void PreprocessingTask(void* pvParameters) {
  RawSensorData raw;

  for (;;) {
    if (xQueueReceive(queueSensorToPre, &raw, portMAX_DELAY) == pdTRUE) {
      uint32_t t0 = micros();

      PreprocessedData pre;
      pre.seqId = raw.seqId;
      pre.rawR = raw.r;
      pre.rawG = raw.g;
      pre.rawB = raw.b;
      pre.rawC = raw.c;
      uint32_t rgbSum = (uint32_t)raw.r + raw.g + raw.b;

      if (raw.sensorOk && raw.c >= MIN_CLEAR_RAW && rgbSum > 0) {
        pre.validObject = true;
        extractFeatures(raw.r, raw.g, raw.b, raw.c, pre.features);
      } else {
        pre.validObject = false;
        memset(pre.features, 0, sizeof(pre.features));
      }

      portENTER_CRITICAL(&statsMux);
      gLatestFeatures = pre;
      portEXIT_CRITICAL(&statsMux);

      xQueueOverwrite(queuePreToKNN, &pre);

      recordTaskDuration(STAT_PRE, micros() - t0);
    }
  }
}

// ============================================================================
// TASK 3: KNN CLASSIFICATION TASK
// EVENT-DRIVEN QUEUE, DEADLINE 30 ms
// ============================================================================

void KNNClassificationTask(void* pvParameters) {
  PreprocessedData pre;

  for (;;) {
    if (xQueueReceive(queuePreToKNN, &pre, portMAX_DELAY) == pdTRUE) {
      uint32_t t0 = micros();

      ClassificationResult res;
      res.seqId = pre.seqId;
      res.rawR = pre.rawR;
      res.rawG = pre.rawG;
      res.rawB = pre.rawB;
      res.rawC = pre.rawC;
      res.validObject = pre.validObject;

      if (pre.validObject) {
        classifyKNN(pre.features, res.predictedClass, res.minDistance, res.confidence);
      } else {
        res.predictedClass = COLOR_UNKNOWN;
        res.minDistance = 99.0f;
        res.confidence = 0.0f;
      }

      portENTER_CRITICAL(&statsMux);
      gLatestResult = res;
      portEXIT_CRITICAL(&statsMux);

      xQueueOverwrite(queueKNNToLED, &res);

      recordTaskDuration(STAT_KNN, micros() - t0);
    }
  }
}

// ============================================================================
// TASK 4: LED OUTPUT TASK
// EVENT-DRIVEN QUEUE, DEADLINE 10 ms
// ============================================================================

void LEDOutputTask(void* pvParameters) {
  ClassificationResult res;

  for (;;) {
    if (xQueueReceive(queueKNNToLED, &res, portMAX_DELAY) == pdTRUE) {
      uint32_t t0 = micros();

      if (res.validObject && res.predictedClass >= 0 && res.predictedClass < NUM_CLASSES) {
        const ColorInfo& info = COLOR_TABLE[res.predictedClass];
        writeLedRgb(info.ledR, info.ledG, info.ledB);
      } else {
        // Tidak ada objek atau warna tidak dikenal.
        writeLedRgb(0, 0, 0);
      }

      recordTaskDuration(STAT_LED, micros() - t0);
    }
  }
}

// ============================================================================
// HELPER SERIAL COMMANDS
// KALIBRASI, RESET, DUMP, BENCHMARK
// ============================================================================

void printHelp() {
  Serial.println("\n=== MENU KALIBRASI & PENGUJIAN (9 WARNA KNN) ===");
  Serial.println("Daftar ID Warna:");

  for (int i = 0; i < NUM_CLASSES; i++) {
    Serial.printf("  %d = %s\n", i, COLOR_TABLE[i].name);
  }

  Serial.println("Perintah Serial:");
  Serial.println("  cal <id>   -> Rekam 5 sampel warna");
  Serial.println("  clear      -> Kosongkan dataset kustom");
  Serial.println("  default    -> Kembalikan dataset bawaan");
  Serial.println("  dump       -> Cetak seluruh dataset");
  Serial.println("  stats      -> Tampilkan statistik waktu eksekusi");
  Serial.println("  resetstats -> Reset statistik timing");
  Serial.println("  help       -> Tampilkan menu ini\n");
}

// ============================================================================
// CETAK LAPORAN WAKTU EKSEKUSI
// ============================================================================

void printTimingReport() {
  Serial.println("\n=== LAPORAN WAKTU EKSEKUSI & DEADLINE ===");
  Serial.printf("%-24s | %-10s | %-9s | %-9s | %-9s | %-6s | %-8s\n", "Task", "Deadline", "Min(us)",
                "Avg(us)", "Max(us)", "Miss", "StackMin");
  Serial.println(
      "------------------------------------------------------------------------------------------");

  for (int i = 0; i < 5; i++) {
    TaskTimingStats s;

    portENTER_CRITICAL(&statsMux);
    s = taskStats[i];
    portEXIT_CRITICAL(&statsMux);

    uint32_t avgUs = (s.count > 0) ? (uint32_t)(s.sumUs / s.count) : 0;
    uint32_t minUs = (s.count > 0) ? s.minUs : 0;
    UBaseType_t stackLeft = hTaskHandles[i] ? uxTaskGetStackHighWaterMark(hTaskHandles[i]) : 0;
    Serial.printf("%-24s | %6lu ms | %9lu | %9lu | %9lu | %6lu | %8lu\n", TASK_NAMES[i],
                  (unsigned long)(s.deadlineUs / 1000), (unsigned long)minUs, (unsigned long)avgUs,
                  (unsigned long)s.maxUs, (unsigned long)s.missCount, (unsigned long)stackLeft);
  }

  Serial.println(
      "==========================================================================================\n");
}

// ============================================================================
// PENANGANAN PERINTAH SERIAL
// ============================================================================

void handleSerialCommand(String cmd) {
  cmd.trim();

  if (cmd.length() == 0) {
    return;
  }

  if (cmd.equalsIgnoreCase("help")) {
    // HELP
    printHelp();
  } else if (cmd.equalsIgnoreCase("stats")) {
    // STATS
    printTimingReport();
  } else if (cmd.equalsIgnoreCase("resetstats")) {
    // RESET STATS
    initAllStats();
    Serial.println("[INFO] Statistik waktu di-reset. Tunggu >= 30 detik lalu ketik stats.");
  } else if (cmd.equalsIgnoreCase("default")) {
    // DEFAULT DATASET
    loadDefaultDataset();
    saveDatasetToNVS();
    Serial.printf("[INFO] Dataset dikembalikan ke bawaan (%u sampel) dan disimpan ke Flash.\n",
                  activeDatasetCount);
  } else if (cmd.equalsIgnoreCase("clear")) {
    // CLEAR DATASET
    xSemaphoreTake(mutexDataset, portMAX_DELAY);
    activeDatasetCount = 0;
    xSemaphoreGive(mutexDataset);

    saveDatasetToNVS();
    Serial.println("[INFO] Dataset dikosongkan dan disimpan ke Flash.");
    Serial.println("[INFO] Gunakan cal <id> untuk merekam sampel warna baru.");
  } else if (cmd.equalsIgnoreCase("dump")) {
    // DUMP DATASET
    xSemaphoreTake(mutexDataset, portMAX_DELAY);
    Serial.printf("\n// Total sampel aktif: %u\n", activeDatasetCount);

    for (uint16_t i = 0; i < activeDatasetCount; i++) {
      int8_t label = activeDataset[i].label;
      Serial.printf("  {{%.4ff, %.4ff, %.4ff, %.4ff}, %d},", activeDataset[i].f[0],
                    activeDataset[i].f[1], activeDataset[i].f[2], activeDataset[i].f[3], label);

      if (label >= 0 && label < NUM_CLASSES) {
        Serial.printf(" // %s\n", COLOR_TABLE[label].name);
      } else {
        Serial.println(" // Label tidak valid");
      }
    }

    xSemaphoreGive(mutexDataset);

    Serial.println();
  } else if (cmd.startsWith("cal ")) {
    // KALIBRASI WARNA
    int id = cmd.substring(4).toInt();

    if (id < 0 || id >= NUM_CLASSES) {
      Serial.printf("[ERR] ID warna harus 0..%d.\n", NUM_CLASSES - 1);
      return;
    }

    if (!gSensorConnected) {
      Serial.println("[ERR] Sensor TCS34725 tidak terdeteksi.");
      return;
    }

    Serial.printf("[CAL] Merekam 5 sampel untuk warna %d (%s)...\n", id, COLOR_TABLE[id].name);
    uint8_t added = 0;

    for (int s = 0; s < 5; s++) {
      delay(120);
      PreprocessedData snap;

      portENTER_CRITICAL(&statsMux);
      snap = gLatestFeatures;
      portEXIT_CRITICAL(&statsMux);

      if (!snap.validObject) {
        Serial.printf("  Sampel %d dilewati (C=%u terlalu rendah / objek tidak terbaca).\n", s + 1,
                      snap.rawC);
        continue;
      }

      xSemaphoreTake(mutexDataset, portMAX_DELAY);

      if (activeDatasetCount < MAX_SAMPLES) {
        ColorSample cs;
        memcpy(cs.f, snap.features, sizeof(cs.f));
        cs.label = (int8_t)id;
        activeDataset[activeDatasetCount++] = cs;
        added++;
      }

      xSemaphoreGive(mutexDataset);

      Serial.printf("  Sampel %d: R=%u G=%u B=%u C=%u -> f=[%.3f, %.3f, %.3f, %.3f]\n", s + 1,
                    snap.rawR, snap.rawG, snap.rawB, snap.rawC, snap.features[0], snap.features[1],
                    snap.features[2], snap.features[3]);
    }

    saveDatasetToNVS();
    Serial.printf("[CAL] Selesai. %u sampel ditambahkan (Total=%u) dan tersimpan di Flash.\n",
                  added, activeDatasetCount);
  } else {
    // PERINTAH TIDAK DIKENAL
    Serial.printf("[ERR] Perintah tidak dikenal: '%s'. Ketik help untuk daftar perintah.\n",
                  cmd.c_str());
  }
}

// ============================================================================
// TASK 5: SYSTEM MONITOR TASK
// PERIODE 1000 ms, DEADLINE 100 ms
// ============================================================================

void SystemMonitorTask(void* pvParameters) {
  TickType_t lastWake = xTaskGetTickCount();
  uint32_t reportCount = 0;

  for (;;) {
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(PERIOD_MONITOR_MS));
    uint32_t t0 = micros();

    // PROSES INPUT SERIAL
    bool ranSerialCmd = false;

    while (Serial.available() > 0) {
      String line = Serial.readStringUntil('\n');
      line.trim();

      if (line.length() > 0) {
        ranSerialCmd = true;
        handleSerialCommand(line);
      }
    }

    // AMBIL SNAPSHOT HASIL KLASIFIKASI
    ClassificationResult snap;

    portENTER_CRITICAL(&statsMux);
    snap = gLatestResult;
    portEXIT_CRITICAL(&statsMux);

    const char* labelStr = "Tidak Dikenal / Tidak Ada Objek";

    if (snap.validObject && snap.predictedClass >= 0 && snap.predictedClass < NUM_CLASSES) {
      labelStr = COLOR_TABLE[snap.predictedClass].name;
    }

    // CETAK MONITORING
    reportCount++;

    if (!gSensorConnected) {
      Serial.printf("[MON #%lu] Sensor=ERROR | SENSOR TCS34725 TERCABUT | Lampu RGB mati\n",
                    (unsigned long)reportCount);
    } else {
      Serial.printf(
          "[MON #%lu] Sensor=OK | RGBC=(%u,%u,%u,%u) | Prediksi=%-10s | Dist=%.3f | Conf=%.0f%% | Samples=%u\n",
          (unsigned long)reportCount, snap.rawR, snap.rawG, snap.rawB, snap.rawC, labelStr,
          snap.minDistance, snap.confidence * 100.0f, activeDatasetCount);
    }

    // CETAK STATISTIK SETIAP 30 DETIK
    if (reportCount % 30 == 0) {
      printTimingReport();
    }

    if (!ranSerialCmd) {
      recordTaskDuration(STAT_MON, micros() - t0);
    }
  }
}

// ============================================================================
// SETUP
// ============================================================================

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\n============================================================");
  Serial.println("SISTEM KLASIFIKASI WARNA 9 KELAS (KNN + ESP32-S3 + FreeRTOS)");
  Serial.println("============================================================");

  // 1. INISIALISASI PWM LED RGB COMMON CATHODE
  setupLedPwm();
  writeLedRgb(0, 0, 0);

  // 2. INISIALISASI I2C DAN SENSOR TCS34725
  startI2C();
  gSensorConnected = tcs.begin(TCS34725_ADDRESS, &Wire);

  if (gSensorConnected) {
    Serial.println("[INIT] Sensor TCS34725 terdeteksi pada I2C (GPIO 8/9).");
  } else {
    Serial.println("[WARN] TCS34725 tidak terdeteksi! Periksa SDA(8), SCL(9), 3V3, GND.");
  }

  // 3. INISIALISASI RTOS QUEUE, MUTEX, DAN STATISTIK
  mutexDataset = xSemaphoreCreateMutex();
  queueSensorToPre = xQueueCreate(1, sizeof(RawSensorData));
  queuePreToKNN = xQueueCreate(1, sizeof(PreprocessedData));
  queueKNNToLED = xQueueCreate(1, sizeof(ClassificationResult));

  if (mutexDataset == NULL || queueSensorToPre == NULL || queuePreToKNN == NULL ||
      queueKNNToLED == NULL) {
    Serial.println("[FATAL] Gagal membuat FreeRTOS Queue atau Mutex.");

    while (true) {
      delay(1000);
    }
  }

  initAllStats();

  // 4. MEMUAT DATASET DARI NVS FLASH
  if (loadDatasetFromNVS()) {
    Serial.printf("[INIT] Memuat %u sampel dari Flash NVS.\n", activeDatasetCount);
  } else {
    loadDefaultDataset();
    Serial.printf("[INIT] Memuat %u sampel bawaan (9 warna). Ketik help untuk kalibrasi.\n",
                  activeDatasetCount);
  }

  printHelp();

  // 5. MEMBUAT 5 TASK FREERTOS
  BaseType_t taskResult;
  taskResult = xTaskCreatePinnedToCore(SensorTask, "SensorTask", 4096, NULL, 3,
                                       &hTaskHandles[STAT_SENSOR], 1);

  if (taskResult != pdPASS) {
    Serial.println("[FATAL] Gagal membuat SensorTask.");
  }

  taskResult = xTaskCreatePinnedToCore(PreprocessingTask, "PreprocTask", 4096, NULL, 4,
                                       &hTaskHandles[STAT_PRE], 1);

  if (taskResult != pdPASS) {
    Serial.println("[FATAL] Gagal membuat PreprocessingTask.");
  }

  taskResult = xTaskCreatePinnedToCore(KNNClassificationTask, "KNNTask", 4096, NULL, 4,
                                       &hTaskHandles[STAT_KNN], 1);

  if (taskResult != pdPASS) {
    Serial.println("[FATAL] Gagal membuat KNNClassificationTask.");
  }

  taskResult =
      xTaskCreatePinnedToCore(LEDOutputTask, "LEDTask", 2048, NULL, 5, &hTaskHandles[STAT_LED], 1);

  if (taskResult != pdPASS) {
    Serial.println("[FATAL] Gagal membuat LEDOutputTask.");
  }

  taskResult = xTaskCreatePinnedToCore(SystemMonitorTask, "MonitorTask", 6144, NULL, 1,
                                       &hTaskHandles[STAT_MON], 1);

  if (taskResult != pdPASS) {
    Serial.println("[FATAL] Gagal membuat SystemMonitorTask.");
  }

  Serial.println("[INIT] Inisialisasi sistem selesai.");
}

// ============================================================================
// LOOP
// ============================================================================

void loop() {
  // Seluruh proses berjalan di dalam 5 task FreeRTOS.
  vTaskDelay(portMAX_DELAY);
}

// ============================================================================
// AKHIR PROGRAM
// ============================================================================
