#include "fixed_filter.h"

void ema_init(ema_q15_t* f, int16_t alpha_q15) {
  f->y_q15 = 0;
  f->alpha_q15 = alpha_q15;
}

int16_t ema_step(ema_q15_t* f, int16_t x) {
  int64_t err = ((int64_t)x << 16) - f->y_q15;
  f->y_q15 += (int32_t)((err * f->alpha_q15) >> 15);
  return sat16((f->y_q15 + (1 << 15)) >> 16);
}

void biquad_init(biquad_q14_t* f, int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2) {
  f->b0 = b0; f->b1 = b1; f->b2 = b2; f->a1 = a1; f->a2 = a2;
  f->x1 = f->x2 = f->y1 = f->y2 = 0;
}

int16_t biquad_step(biquad_q14_t* f, int16_t x) {
  int32_t acc = (int32_t)f->b0 * x + (int32_t)f->b1 * f->x1 + (int32_t)f->b2 * f->x2
              - (int32_t)f->a1 * f->y1 - (int32_t)f->a2 * f->y2;
  int16_t y = sat16((acc + (1 << 13)) >> 14);
  f->x2 = f->x1; f->x1 = x;
  f->y2 = f->y1; f->y1 = y;
  return y;
}

void movavg_init(movavg_t* f, uint8_t log2n) {
  for (int i = 0; i < 64; ++i) f->buf[i] = 0;
  f->sum = 0;
  f->idx = 0;
  f->log2n = log2n > 6 ? 6 : log2n;
}

int16_t movavg_step(movavg_t* f, int16_t x) {
  uint8_t n = (uint8_t)(1u << f->log2n);
  f->sum += x - f->buf[f->idx];
  f->buf[f->idx] = x;
  f->idx = (uint8_t)((f->idx + 1) & (n - 1));
  return (int16_t)(f->sum >> f->log2n);
}
