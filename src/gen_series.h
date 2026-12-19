/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WG_SERIES_H
#define WG_SERIES_H
#include "gen.h"

/* Configuration doubles: count mode (0 or 1), level, slope, phi, SD, shared
   correlation, order probability, mean positive size, order persistence,
   number of series K, cycles C, events E, faults F. Followed by K distinct
   uint32 stream IDs, C triples (period, amplitude, phase in radians),
   E tuples (0 step/1 hinge/2 pulse, at, duration, every, effect, known)
   and F tuples (kind, at, duration, effect). Kinds 0 spike, 1 gap and 2
   additive bias affect all series. Add 3 to the kind and append a fifth
   value (an existing uint32 stream ID) to select one series instead.
   Optional extension:
   kind (0 AR1/1 ARMA/2 VAR), MA coefficient, log link, volatility changes V,
   renewal ages A, then V pairs (at, SD), A hazards, and for VAR a K*K lag
   matrix in row-major order. For a stochastic trend append two nonnegative
   SDs (level, slope) after the dynamics data. Length is in doubles. */
WG_API int wg_series_check(const double *config, int32_t length);
/* Each successful sample owns its buffers until wg_series_free. All fields
   are series-major, then chronological. Forecasts condition on the true
   origin state and complete event schedule, before measurement faults. */
typedef struct wg_series_batch wg_series_batch;
typedef enum {
    /* K*(history+horizon) values per timeline field */
    WG_CLEAN, WG_OBSERVED, WG_SIGNAL, WG_MISSING, WG_SPIKE,
    /* (history+horizon) rows, one column per known event, shared by series */
    WG_COVARIATES,
    /* K*horizon rows, one column per level for quantiles */
    WG_OUTCOMES, WG_MEAN, WG_VARIANCE, WG_QUANTILES,
    /* horizon rows for the total, Gaussian panels only */
    WG_SUM_OUTCOMES, WG_SUM_MEAN, WG_SUM_VARIANCE, WG_SUM_QUANTILES,
    WG_ARRIVAL_PROBABILITY, /* K*horizon, demand only */
    WG_COVARIANCE, /* horizon*K*K, VAR only, on the linear predictor scale */
    /* With bias or targeted faults only. Intervals are clipped absolute
       [start,end) ticks per fault in recipe order, empty if start == end. */
    WG_BIAS, /* K*(history+horizon) injection mask */
    WG_FAULT_INTERVALS, /* F*2 */
    WG_LATENT, /* 1 if forecast conditions on hidden state or events, else 0 */
    WG_TREND_LEVEL, WG_TREND_SLOPE, /* K*(history+horizon), local trend only */
    WG_SERIES_FIELDS
} wg_series_field;
WG_API wg_series_batch *wg_series_sample(const double *config, int32_t length,
    int32_t history, int32_t horizon, uint32_t seed, uint32_t offset,
    const double *levels, int32_t nlevels);
/* Returns NULL for absent fields, invalid IDs or an unexpected element count. */
WG_API const double *wg_series_data(const wg_series_batch *, int32_t field, int32_t count);
WG_API void wg_series_free(wg_series_batch *);
#endif
