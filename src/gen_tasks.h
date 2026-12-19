/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WG_TASKS_H
#define WG_TASKS_H
#include "gen.h"

/* Caller-owned, non-overlapping double buffers. On failure check wg_error()
   and discard outputs. Survival config contains shape, scale, censor min/max,
   administrative end, change time, second scale, then p coefficients and,
   if change time is nonzero, p second-period coefficients. Optional settings
   use zero when absent. Changes require two exponential periods. */
WG_API int wg_survival_check(const double *config, int32_t p);
/* Output columns, each contiguous: time, event, latent time, random censor
   time (+infinity if disabled), first-period log relative hazard. */
WG_API int wg_survival_sample(const double *config, int32_t p, int32_t n,
    uint32_t seed, uint32_t offset, double *x, double *output);
typedef enum {
    WG_SURVIVAL = 0, WG_CUMULATIVE_HAZARD, WG_HAZARD, WG_EVENT_QUANTILE
} wg_survival_query;
/* Input n*p and output n*count are row-major. Times are nonnegative,
   quantile levels are in (0,1). Hazard at a change uses the new period. */
WG_API int wg_survival_evaluate(const double *config, int32_t p, const double *x,
    int32_t n, int32_t operation, const double *grid, int32_t count, double *output);

/* Query offset counts whole queries. n must equal the sum of sizes.
   x is n*2 row-major. Output is three contiguous n-vectors: grade, group, score. */
WG_API int wg_ranking_sample(const double *sizes, int32_t queries, int32_t n,
    uint32_t seed, uint32_t offset, const double *thresholds, int32_t count,
    double noise, double *x, double *output);

/* Benchmark parameters in order:
   drift: position, width, period between reversals (0 for one), slope, flip
   sequence: length, channels, channel, width, amplitude, noise
   grouped: slope, intercept SD, slope SD, noise
   longitudinal: grouped parameters followed by visits, subject SD, time
   slope, effect, heterogeneity, missing rate, dropout hazard and assignment
   (0 per group, 1 per subject within a group). */
typedef enum { WG_DRIFT, WG_SEQUENCE, WG_GROUPED, WG_LONGITUDINAL } wg_benchmark;
WG_API int wg_benchmark_check(int32_t kind, const double *params, int32_t count);
/* x is row-major. Additional outputs are contiguous n-vectors:
   drift: label, original label, observed class-1 probability, mixing weight
   sequence: label, pair ID, motif start (n = 2*pairs, x is case/time/channel)
   grouped: response, group ID, conditional mean, population mean. */
WG_API int wg_drift_sample(const double *params, int32_t n, uint32_t seed,
    uint32_t offset, double *x, double *out);
/* Accepts the five original parameters or seven doubles: position, width,
   period, kind, then three parameters specific to the mechanism.
   1 threshold: threshold, next threshold, flip. Three X columns.
   2 regression: slope, next slope, noise SD. One X column. Outputs are
     response, conditional mean, current slope and mixing weight.
   3 covariate: slope, feature mean shift, flip. One X column. */
WG_API int wg_drift_extended(const double *params, int32_t count, int32_t n,
    int32_t cols, uint32_t seed, uint32_t offset, double *x, double *out);
WG_API int wg_sequence_sample(const double *params, int32_t pairs, uint32_t seed,
    uint32_t offset, double *x, double *out);
/* Six sequence parameters followed by delay (0 for reversal), distractor
   count and distractor amplitude. A delayed response uses the next channel
   cyclically. The output buffer has the same three columns as above. */
WG_API int wg_sequence_extended(const double *params, int32_t pairs, uint32_t seed,
    uint32_t offset, double *x, double *out);
WG_API int wg_grouped_sample(const double *params, const double *sizes, int32_t groups,
    int32_t n, uint32_t seed, uint32_t offset, double *x, double *out);
/* Sizes count subjects per group. n = sum(sizes) * visits. X has two
   columns (baseline, visit). The 13 n-vectors are y, group, subject,
   treatment, population/group/subject means, Y(0), Y(1), effect, missing,
   dropped and observation probability. Offset counts whole groups. */
WG_API int wg_longitudinal_sample(const double *params, const double *sizes,
    int32_t groups, int32_t n, uint32_t seed, uint32_t offset, double *x, double *out);
#endif
