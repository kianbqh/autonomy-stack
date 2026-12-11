#include "stats.h"

void stats_init(lat_stats_t* s, uint32_t bucket_width) {
  s->count = 0;
  s->min = 0xFFFFFFFFu;
  s->max = 0;
  s->sum = 0;
  s->bucket_width = bucket_width ? bucket_width : 1;
  for (int i = 0; i < STATS_BUCKETS; ++i) s->hist[i] = 0;
}

void stats_record(lat_stats_t* s, uint32_t v) {
  s->count++;
  s->sum += v;
  if (v < s->min) s->min = v;
  if (v > s->max) s->max = v;
  uint32_t b = v / s->bucket_width;
  if (b >= STATS_BUCKETS) b = STATS_BUCKETS - 1;
  s->hist[b]++;
}

uint32_t stats_mean(const lat_stats_t* s) { return s->count ? (uint32_t)(s->sum / s->count) : 0; }

uint32_t stats_percentile(const lat_stats_t* s, uint32_t per_mille) {
  if (!s->count) return 0;
  uint64_t target = ((uint64_t)s->count * per_mille + 999) / 1000;
  if (target == 0) target = 1;
  uint64_t acc = 0;
  for (uint32_t i = 0; i < STATS_BUCKETS; ++i) {
    acc += s->hist[i];
    if (acc >= target) {
      if (i == STATS_BUCKETS - 1) return s->max;
      uint32_t edge = (i + 1) * s->bucket_width - 1;
      return edge < s->max ? edge : s->max;
    }
  }
  return s->max;
}
