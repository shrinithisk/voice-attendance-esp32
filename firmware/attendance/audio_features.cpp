#include "audio_features.h"
#include <math.h>
#include <string.h>

static float s_window[FE_FRAME_LEN];
static float s_cos[FE_N_FFT / 2];
static float s_sin[FE_N_FFT / 2];
static uint16_t s_rev[FE_N_FFT];
static float s_re[FE_N_FFT];
static float s_im[FE_N_FFT];
static float s_power[FE_N_FFT / 2 + 1];

void features_init() {
  for (int i = 0; i < FE_FRAME_LEN; i++)
    s_window[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * i / (FE_FRAME_LEN - 1));
  for (int i = 0; i < FE_N_FFT / 2; i++) {
    s_cos[i] = cosf(2.0f * (float)M_PI * i / FE_N_FFT);
    s_sin[i] = -sinf(2.0f * (float)M_PI * i / FE_N_FFT);
  }
  int bits = 0;
  while ((1 << bits) < FE_N_FFT) bits++;
  for (int i = 0; i < FE_N_FFT; i++) {
    int r = 0;
    for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
    s_rev[i] = r;
  }
}

// In-place iterative radix-2 FFT on s_re/s_im
static void fft() {
  for (int i = 0; i < FE_N_FFT; i++) {
    int j = s_rev[i];
    if (j > i) {
      float t = s_re[i]; s_re[i] = s_re[j]; s_re[j] = t;
      t = s_im[i]; s_im[i] = s_im[j]; s_im[j] = t;
    }
  }
  for (int len = 2; len <= FE_N_FFT; len <<= 1) {
    int half = len >> 1, step = FE_N_FFT / len;
    for (int i = 0; i < FE_N_FFT; i += len) {
      for (int k = 0; k < half; k++) {
        float wr = s_cos[k * step], wi = s_sin[k * step];
        int a = i + k, b = a + half;
        float xr = s_re[b] * wr - s_im[b] * wi;
        float xi = s_re[b] * wi + s_im[b] * wr;
        s_re[b] = s_re[a] - xr; s_im[b] = s_im[a] - xi;
        s_re[a] += xr; s_im[a] += xi;
      }
    }
  }
}

void features_compute(const int16_t* audio, float* out) {
  // Peak-normalize clip to 0.9 (matches prepare_data.py phone recordings)
  float peak = 1e-6f;
  for (int i = 0; i < FE_CLIP_LEN; i++) {
    float a = fabsf(audio[i] / 32768.0f);
    if (a > peak) peak = a;
  }
  float gain = (peak > 0.005f) ? (0.9f / peak) : 1.0f;
  for (int f = 0; f < FE_N_FRAMES; f++) {
    const int16_t* src = audio + f * FE_HOP_LEN;
    for (int i = 0; i < FE_N_FFT; i++) {
      s_re[i] = (i < FE_FRAME_LEN) ? (src[i] / 32768.0f) * gain * s_window[i] : 0.0f;
      s_im[i] = 0.0f;
    }
    fft();
    for (int i = 0; i <= FE_N_FFT / 2; i++) s_power[i] = s_re[i] * s_re[i] + s_im[i] * s_im[i];
    int w = 0;
    float* row = out + f * FE_N_MEL;
    for (int m = 0; m < FE_N_MEL; m++) {
      float acc = 0.0f;
      for (int k = 0; k < MEL_LEN[m]; k++) acc += s_power[MEL_START[m] + k] * MEL_WEIGHTS[w++];
      row[m] = logf(acc + FE_LOG_EPS);
    }
  }
  // Subtract the mean of each mel band over time (removes mic / volume differences)
  for (int m = 0; m < FE_N_MEL; m++) {
    float mean = 0.0f;
    for (int f = 0; f < FE_N_FRAMES; f++) mean += out[f * FE_N_MEL + m];
    mean /= FE_N_FRAMES;
    for (int f = 0; f < FE_N_FRAMES; f++) out[f * FE_N_MEL + m] -= mean;
  }
}
