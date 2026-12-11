/* Host unit tests for the pure-C DSP / statistics / sensor modules (run with `make host-test`). */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <stdio.h>
#include <stdlib.h>

#include "fixed_filter.h"
#include "sensor_sim.h"
#include "stats.h"

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (cond) {                                  \
      ++g_pass;                                  \
    } else {                                     \
      ++g_fail;                                  \
      printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      printf(__VA_ARGS__);                       \
      printf("\n");                              \
    }                                            \
  } while (0)

static void test_ema(void) {
  ema_q15_t f;
  ema_init(&f, 3277); /* alpha 0.1 */
  int16_t y = 0;
  int n99 = -1;
  for (int i = 0; i < 200; ++i) {
    y = ema_step(&f, 10000);
    if (n99 < 0 && y >= 9900) n99 = i + 1;
  }
  CHECK(abs(y - 10000) <= 1, "EMA DC converge: %d", y);
  /* ideal: ceil(ln(0.01)/ln(0.9)) = 44 samples */
  CHECK(n99 >= 43 && n99 <= 45, "EMA 99%% rise time %d samples", n99);
  ema_init(&f, 3277);
  for (int i = 0; i < 200; ++i) y = ema_step(&f, -12345);
  CHECK(abs(y + 12345) <= 1, "EMA negative DC: %d", y);
}

static void test_biquad_vs_double(void) {
  biquad_q14_t f;
  biquad_init(&f, LPF50_B0, LPF50_B1, LPF50_B2, LPF50_A1, LPF50_A2);
  double b0 = LPF50_B0 / 16384.0, b1 = LPF50_B1 / 16384.0, b2 = LPF50_B2 / 16384.0;
  double a1 = LPF50_A1 / 16384.0, a2 = LPF50_A2 / 16384.0;
  double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  int maxerr = 0;
  srand(1);
  for (int i = 0; i < 20000; ++i) {
    int16_t x = (int16_t)((rand() % 40001) - 20000) / 2;
    int16_t yq = biquad_step(&f, x);
    double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x; y2 = y1; y1 = y;
    int e = abs(yq - (int)lround(y));
    if (e > maxerr) maxerr = e;
  }
  CHECK(maxerr <= 8, "biquad Q14 vs double max error %d LSB", maxerr);
  printf("  biquad fixed-point vs double: max |error| = %d LSB over 20000 random samples\n", maxerr);
}

static double tone_gain(double hz) {
  biquad_q14_t f;
  biquad_init(&f, LPF50_B0, LPF50_B1, LPF50_B2, LPF50_A1, LPF50_A2);
  int peak = 0;
  for (int i = 0; i < 4000; ++i) {
    int16_t x = (int16_t)lround(16000 * sin(2 * M_PI * hz * i / 1000.0));
    int16_t y = biquad_step(&f, x);
    if (i > 2000 && abs(y) > peak) peak = abs(y);
  }
  return peak / 16000.0;
}

static void test_biquad_response(void) {
  double g5 = tone_gain(5), g50 = tone_gain(50), g250 = tone_gain(250);
  printf("  LPF50 gain: 5 Hz %.3f, 50 Hz %.3f (-3 dB expected 0.707), 250 Hz %.4f\n", g5, g50, g250);
  CHECK(g5 > 0.98 && g5 < 1.02, "passband gain %f", g5);
  CHECK(g50 > 0.66 && g50 < 0.75, "cutoff gain %f", g50);
  CHECK(g250 < 0.06, "stopband gain %f", g250);
}

static void test_movavg(void) {
  movavg_t m;
  movavg_init(&m, 3);
  int16_t y = 0;
  for (int i = 0; i < 8; ++i) y = movavg_step(&m, 800);
  CHECK(y == 800, "movavg settles in N samples: %d", y);
  y = movavg_step(&m, 0);
  CHECK(y == 700, "movavg drop: %d", y);
}

static void test_stats(void) {
  lat_stats_t s;
  stats_init(&s, 1);
  for (uint32_t v = 1; v <= 500; ++v) stats_record(&s, v);
  CHECK(s.min == 1 && s.max == 500, "min/max");
  CHECK(stats_mean(&s) == 250, "mean %u", stats_mean(&s));
  CHECK(stats_percentile(&s, 500) == 250, "p50 %u", stats_percentile(&s, 500));
  CHECK(stats_percentile(&s, 990) == 495, "p99 %u", stats_percentile(&s, 990));
  stats_init(&s, 10);
  for (int i = 0; i < 99; ++i) stats_record(&s, 5);
  stats_record(&s, 100000); /* overflow bucket */
  /* percentiles report the upper edge of the bucket: value 5 in a 10-wide bucket -> 9 */
  CHECK(stats_percentile(&s, 990) == 9, "p99 bucketed %u", stats_percentile(&s, 990));
  CHECK(stats_percentile(&s, 1000) == 100000, "p100 -> max %u", stats_percentile(&s, 1000));
}

static void test_sensor_and_noise_reduction(void) {
  sensor_sim_t s;
  sensor_init(&s, 5000, 1000, 16000, 4000, 12345);
  int crossings = 0;
  int16_t prev = 0, clean;
  biquad_q14_t f, fr;
  biquad_init(&f, LPF50_B0, LPF50_B1, LPF50_B2, LPF50_A1, LPF50_A2);
  biquad_init(&fr, LPF50_B0, LPF50_B1, LPF50_B2, LPF50_A1, LPF50_A2);
  double nin = 0, nout = 0;
  for (int i = 0; i < 15000; ++i) {
    int16_t x = sensor_sample(&s, &clean);
    if (i < 1000 && i > 0 && ((prev < 0) != (clean < 0))) ++crossings;
    prev = clean;
    int16_t y = biquad_step(&f, x), yr = biquad_step(&fr, clean);
    if (i > 100) {
      nin += (double)(x - clean) * (x - clean);
      nout += (double)(y - yr) * (y - yr);
    }
  }
  CHECK(crossings >= 9 && crossings <= 11, "5 Hz tone zero crossings in 1 s: %d", crossings);
  double db = 10 * log10(nin / nout);
  printf("  accel noise reduction through LPF50: %.1f dB (white noise, theory ~10 dB)\n", db);
  CHECK(db > 8 && db < 12, "noise reduction %.1f dB", db);
}

int main(void) {
  test_ema();
  test_biquad_vs_double();
  test_biquad_response();
  test_movavg();
  test_stats();
  test_sensor_and_noise_reduction();
  printf("host unit tests: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
