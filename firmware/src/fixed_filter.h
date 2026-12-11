/* Fixed-point (Q15) DSP primitives. Pure C, no RTOS dependencies -> unit-tested on the host. */
#pragma once
#include <stdint.h>

static inline int16_t sat16(int32_t x) {
  if (x > 32767) return 32767;
  if (x < -32768) return -32768;
  return (int16_t)x;
}

/* First-order IIR low-pass (exponential moving average): y += alpha * (x - y). */
typedef struct {
  int32_t y_q15;     /* state: sample value << 16 (extra fraction bits stop rounding bias) */
  int16_t alpha_q15; /* 0..32767 */
} ema_q15_t;

void ema_init(ema_q15_t* f, int16_t alpha_q15);
int16_t ema_step(ema_q15_t* f, int16_t x);

/* Biquad, Direct Form I, coefficients in Q14 (range [-2, 2)), 32-bit accumulator, saturating output. */
typedef struct {
  int16_t b0, b1, b2, a1, a2; /* y = b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2 */
  int16_t x1, x2, y1, y2;
} biquad_q14_t;

void biquad_init(biquad_q14_t* f, int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2);
int16_t biquad_step(biquad_q14_t* f, int16_t x);

/* N-tap moving average (N must be a power of two, <= 64). */
typedef struct {
  int16_t buf[64];
  int32_t sum;
  uint8_t idx, log2n;
} movavg_t;

void movavg_init(movavg_t* f, uint8_t log2n);
int16_t movavg_step(movavg_t* f, int16_t x);

/* Butterworth low-pass, fs = 1000 Hz, fc = 50 Hz (scipy.signal.butter(2, 0.1)), Q14. */
#define LPF50_B0 329
#define LPF50_B1 658
#define LPF50_B2 329
#define LPF50_A1 (-25576)
#define LPF50_A2 10508
