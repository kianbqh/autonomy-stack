#include "sensor_sim.h"

#include "fixed_filter.h"
#include "sine_table.h"

void sensor_init(sensor_sim_t* s, uint32_t freq_mhz, uint32_t fs_hz, int16_t amplitude, int16_t noise_amp,
                 uint32_t seed) {
  s->phase_q24 = 0;
  /* step = freq/fs * 256 entries * 2^16 sub-steps = freq_mhz * 2^24 / (1000 * fs) */
  s->step_q24 = (uint32_t)(((uint64_t)freq_mhz << 24) / (1000ull * fs_hz));
  s->amplitude = amplitude;
  s->noise_amp = noise_amp;
  s->lcg = seed ? seed : 1;
}

int16_t sensor_sample(sensor_sim_t* s, int16_t* clean) {
  uint32_t idx = (s->phase_q24 >> 16) & 0xFF;
  s->phase_q24 += s->step_q24;
  int32_t c = ((int32_t)kSineQ15[idx] * s->amplitude) >> 15;
  s->lcg = s->lcg * 1664525u + 1013904223u;
  /* uniform noise in [-noise_amp, noise_amp] */
  int32_t n = (int32_t)((((s->lcg >> 16) & 0xFFFF) * (uint32_t)(2 * s->noise_amp + 1)) >> 16) - s->noise_amp;
  if (clean) *clean = (int16_t)c;
  return sat16(c + n);
}
