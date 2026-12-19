#pragma once
#include <stdint.h>
#include "mel_filters.h"

// Same steps as code/features.py:
// 49 frames x 512 samples (hop 320) -> Hann -> FFT 512 -> power -> 40 mel -> log -> subtract band mean
// out: FE_N_FRAMES * FE_N_MEL floats (row = frame)
void features_init();
void features_compute(const int16_t* audio, float* out);
