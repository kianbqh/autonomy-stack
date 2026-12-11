/* Deterministic synthetic sensors (no hardware): clean signal + LCG noise. Host-testable. */
#pragma once
#include <stdint.h>

typedef struct {
  uint32_t phase_q24;   /* phase accumulator, 2^24 per 256 table entries */
  uint32_t step_q24;    /* phase increment per sample */
  int16_t amplitude;    /* Q15 amplitude scale */
  int16_t noise_amp;    /* peak noise */
  uint32_t lcg;
} sensor_sim_t;

/* freq_mhz: tone frequency in milli-Hz; fs_hz: sample rate. */
void sensor_init(sensor_sim_t* s, uint32_t freq_mhz, uint32_t fs_hz, int16_t amplitude, int16_t noise_amp,
                 uint32_t seed);
/* Returns the noisy sample; *clean receives the noise-free value (for SNR measurement). */
int16_t sensor_sample(sensor_sim_t* s, int16_t* clean);
