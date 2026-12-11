/* Latency / jitter statistics with a fixed-size histogram (no malloc, O(1) record). Host-testable. */
#pragma once
#include <stdint.h>

#define STATS_BUCKETS 512

typedef struct {
  uint32_t count;
  uint32_t min, max;
  uint64_t sum;
  uint32_t bucket_width;           /* in timer ticks */
  uint32_t hist[STATS_BUCKETS];    /* last bucket = overflow */
} lat_stats_t;

void stats_init(lat_stats_t* s, uint32_t bucket_width);
void stats_record(lat_stats_t* s, uint32_t v);
uint32_t stats_mean(const lat_stats_t* s);
/* Upper edge of the bucket containing the p-th percentile (p in per-mille, e.g. 990 = p99). */
uint32_t stats_percentile(const lat_stats_t* s, uint32_t per_mille);
