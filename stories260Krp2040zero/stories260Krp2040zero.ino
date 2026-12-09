#include <Arduino.h>
#include <math.h>
#include <string.h>
#include "stories260Kq4.h"

#define MAX_CTX 192
#define TEMPERATURE 0.3f

inline int8_t get_nibble(const uint8_t* arr, int idx) {
  uint8_t byte_val = arr[idx >> 1];
  uint8_t nib = (idx & 1) ? (byte_val >> 4) : (byte_val & 0x0F);
  return (int8_t)nib - 7;
}

inline float get_w_q4(const uint8_t* w_arr, const float* s_arr, int idx) {
  return (float)get_nibble(w_arr, idx) * s_arr[idx / Q_GROUP_SIZE];
}

float x[DIM];
float xb[DIM];
float xb2[DIM];
float hb[HIDDEN_DIM];
float hb2[HIDDEN_DIM];
float q[DIM];
int16_t in_q16[HIDDEN_DIM > DIM ? HIDDEN_DIM : DIM]; // Reusable quantized input buffer
int16_t k_cache[N_LAYERS][MAX_CTX][(DIM * N_KV_HEADS) / N_HEADS];
int16_t v_cache[N_LAYERS][MAX_CTX][(DIM * N_KV_HEADS) / N_HEADS];
float att[N_HEADS][MAX_CTX];
float logits[VOCAB_SIZE];

void rmsnorm(float* o, const float* in, const float* weight, int size) {
  float ss = 0.0f;
  for (int j = 0; j < size; j++) ss += in[j] * in[j];
  ss = 1.0f / sqrtf(ss / size + 1e-5f);
  for (int j = 0; j < size; j++) {
    o[j] = weight[j] * (ss * in[j]);
  }
}

void softmax(float* arr, int size) {
  float max_val = arr[0];
  for (int i = 1; i < size; i++) if (arr[i] > max_val) max_val = arr[i];
  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    arr[i] = expf(arr[i] - max_val);
    sum += arr[i];
  }
  float inv_sum = 1.0f / sum;
  for (int i = 0; i < size; i++) arr[i] *= inv_sum;
}

void matmul_q4_int32(float* out, const float* in, const uint8_t* w_arr, const float* s_arr, int offset, int n, int d) {
  float max_abs = 0.0f;
  for (int j = 0; j < n; j++) {
    float a = fabsf(in[j]);
    if (a > max_abs) max_abs = a;
  }
  if (max_abs == 0.0f) {
    memset(out, 0, d * sizeof(float));
    return;
  }
  float in_scale = max_abs / 32767.0f;
  float inv_in_scale = 32767.0f / max_abs;
  for (int j = 0; j < n; j++) {
    in_q16[j] = (int16_t)roundf(in[j] * inv_in_scale);
  }

  // 2. Pure int32_t dot products across 32-weight groups
  for (int i = 0; i < d; i++) {
    float val = 0.0f;
    int row_idx = offset + i * n;
    for (int g = 0; g < n; g += Q_GROUP_SIZE) {
      int base = row_idx + g;
      const uint8_t* w_ptr = w_arr + (base >> 1);
      const int16_t* x_ptr = in_q16 + g;

      int32_t acc = 0;
      for (int b = 0; b < (Q_GROUP_SIZE >> 1); b++) {
        uint8_t packed = w_ptr[b];
        int32_t w0 = (int32_t)(packed & 0x0F) - 7;
        int32_t w1 = (int32_t)(packed >> 4) - 7;
        acc += w0 * (int32_t)x_ptr[b * 2];
        acc += w1 * (int32_t)x_ptr[b * 2 + 1];
      }
      val += (float)acc * s_arr[base >> 5]; // base / 32
    }
    out[i] = val * in_scale;
  }
}

float* forward(int token, int pos) {
  int kv_dim = (DIM * N_KV_HEADS) / N_HEADS;
  int kv_mul = N_HEADS / N_KV_HEADS;
  int head_size = DIM / N_HEADS;
  float inv_sqrt_head = 1.0f / sqrtf((float)head_size);

  for (int i = 0; i < DIM; i++) {
    x[i] = get_w_q4(W_TOKEN_EMBEDDING, S_TOKEN_EMBEDDING, token * DIM + i);
  }

  float k[DIM];
  float v[DIM];

  for (int l = 0; l < N_LAYERS; l++) {
    rmsnorm(xb, x, F_RMS_ATT + l * DIM, DIM);

    matmul_q4_int32(q, xb, W_WQ, S_WQ, l * DIM * DIM, DIM, DIM);
    matmul_q4_int32(k, xb, W_WK, S_WK, l * DIM * kv_dim, DIM, kv_dim);
    matmul_q4_int32(v, xb, W_WV, S_WV, l * DIM * kv_dim, DIM, kv_dim);

    for (int i = 0; i < DIM; i += 2) {
      int head_dim = i % head_size;
      int freq_idx = pos * (head_size / 2) + (head_dim / 2);
      float fcr = F_FREQ_CIS_REAL[freq_idx];
      float fci = F_FREQ_CIS_IMAG[freq_idx];
      int rotn = i < kv_dim ? 2 : 1;
      for (int vec = 0; vec < rotn; vec++) {
        float* target = (vec == 0) ? q : k;
        float v0 = target[i];
        float v1 = target[i + 1];
        target[i]     = v0 * fcr - v1 * fci;
        target[i + 1] = v0 * fci + v1 * fcr;
      }
    }

    int16_t* k_i16 = k_cache[l][pos];
    int16_t* v_i16 = v_cache[l][pos];
    for (int i = 0; i < kv_dim; i++) {
      k_i16[i] = (int16_t)(k[i] * 1024.0f);
      v_i16[i] = (int16_t)(v[i] * 1024.0f);
    }

    // Integer-accelerated attention dot products
    for (int h = 0; h < N_HEADS; h++) {
      float* q_h = q + h * head_size;
      int16_t q_i16[head_size];
      for (int i = 0; i < head_size; i++) q_i16[i] = (int16_t)(q_h[i] * 1024.0f);

      float* att_h = att[h];
      float qk_scale = (1.0f / (1024.0f * 1024.0f)) * inv_sqrt_head;
      for (int t = 0; t <= pos; t++) {
        int16_t* k_t = k_cache[l][t] + (h / kv_mul) * head_size;
        int32_t score = 0;
        for (int i = 0; i < head_size; i++) score += (int32_t)q_i16[i] * (int32_t)k_t[i];
        att_h[t] = (float)score * qk_scale;
      }
      softmax(att_h, pos + 1);

      float* xb_h = xb + h * head_size;
      memset(xb_h, 0, head_size * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        int16_t* v_t = v_cache[l][t] + (h / kv_mul) * head_size;
        float a = att_h[t] * (1.0f / 1024.0f);
        for (int i = 0; i < head_size; i++) xb_h[i] += a * (float)v_t[i];
      }
    }

    matmul_q4_int32(xb2, xb, W_WO, S_WO, l * DIM * DIM, DIM, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb2[i];

    rmsnorm(xb, x, F_RMS_FFN + l * DIM, DIM);

    matmul_q4_int32(hb, xb, W_W1, S_W1, l * HIDDEN_DIM * DIM, DIM, HIDDEN_DIM);
    matmul_q4_int32(hb2, xb, W_W3, S_W3, l * HIDDEN_DIM * DIM, DIM, HIDDEN_DIM);
    for (int i = 0; i < HIDDEN_DIM; i++) {
      float val = hb[i];
      val *= (1.0f / (1.0f + expf(-val)));
      hb[i] = val * hb2[i];
    }
    matmul_q4_int32(xb, hb, W_W2, S_W2, l * DIM * HIDDEN_DIM, HIDDEN_DIM, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb[i];
  }

  rmsnorm(x, x, F_RMS_FINAL, DIM);
  matmul_q4_int32(logits, x, W_TOKEN_EMBEDDING, S_TOKEN_EMBEDDING, 0, DIM, VOCAB_SIZE);
  return logits;
}

int str_lookup(const char* str) {
  for (int i = 0; i < VOCAB_SIZE; i++) {
    if (strcmp(str, VOCAB[i]) == 0) return i;
  }
  return -1;
}

int encode_prompt(const char* text, int* tokens, int max_tokens) {
  int n_tokens = 0;
  tokens[n_tokens++] = 1;

  char str_buf[64];
  if (text[0] != '\0') {
    int sp = str_lookup(" ");
    if (sp != -1 && n_tokens < max_tokens) tokens[n_tokens++] = sp;
  }

  for (const char* c = text; *c != '\0' && n_tokens < max_tokens; c++) {
    str_buf[0] = *c;
    str_buf[1] = '\0';
    int id = str_lookup(str_buf);
    if (id != -1) {
      tokens[n_tokens++] = id;
    } else {
      tokens[n_tokens++] = (uint8_t)(*c) + 3;
    }
  }

  while (true) {
    float best_score = -1e10f;
    int best_id = -1;
    int best_idx = -1;

    for (int i = 0; i < n_tokens - 1; i++) {
      if (strlen(VOCAB[tokens[i]]) + strlen(VOCAB[tokens[i + 1]]) >= sizeof(str_buf)) continue;
      strcpy(str_buf, VOCAB[tokens[i]]);
      strcat(str_buf, VOCAB[tokens[i + 1]]);
      int id = str_lookup(str_buf);
      if (id != -1 && VOCAB_SCORES[id] > best_score) {
        best_score = VOCAB_SCORES[id];
        best_id = id;
        best_idx = i;
      }
    }

    if (best_idx == -1) break;
    tokens[best_idx] = best_id;
    for (int i = best_idx + 1; i < n_tokens - 1; i++) {
      tokens[i] = tokens[i + 1];
    }
    n_tokens--;
  }
  return n_tokens;
}

int sample_temp(float* p, int n, float temp) {
  if (temp <= 0.0f) {
    int max_i = 0;
    for (int i = 1; i < n; i++) if (p[i] > p[max_i]) max_i = i;
    return max_i;
  }
  for (int i = 0; i < n; i++) p[i] /= temp;
  softmax(p, n);
  float r = (float)random(0, 1000000) / 1000000.0f;
  float cdf = 0.0f;
  for (int i = 0; i < n; i++) {
    cdf += p[i];
    if (r < cdf) return i;
  }
  return n - 1;
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  randomSeed(analogRead(26));
  Serial.println("\nRP2040-Zero stories260K q4_0");
  Serial.println("Type a prompt and press Enter (or empty Enter for random story):");
}

void loop() {
  Serial.print("\n> ");
  while (!Serial.available()) delay(10);

  String input = Serial.readStringUntil('\n');
  input.trim();
  Serial.println(input);

  int prompt_tokens[MAX_CTX];
  int num_prompt = encode_prompt(input.c_str(), prompt_tokens, MAX_CTX);

  int token = prompt_tokens[0];
  int generated = 0;
  uint32_t t0 = millis();

  for (int pos = 0; pos < MAX_CTX; pos++) {
    float* out_logits = forward(token, pos);
    int next;
    if (pos < num_prompt - 1) {
      next = prompt_tokens[pos + 1];
    } else {
      next = sample_temp(out_logits, VOCAB_SIZE, TEMPERATURE);
      if (next == 1 || next == 2) break;
      Serial.print(VOCAB[next]);
      generated++;
    }
    token = next;
  }

  uint32_t dt = millis() - t0;
  int total_steps = num_prompt + generated;
  float tok_per_sec = (total_steps * 1000.0f) / (dt > 0 ? dt : 1);
  Serial.print("\n\n[Prompt: ");
  Serial.print(num_prompt);
  Serial.print(" tok | Generated: ");
  Serial.print(generated);
  Serial.print(" tok | ");
  Serial.print(dt);
  Serial.print(" ms | ");
  Serial.print(tok_per_sec, 1);
  Serial.println(" tok/s]");
}
