/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WG_TABLE_H
#define WG_TABLE_H
#include "gen.h"
/* Fixed-width ABI: integers occupy bytes 0..15 and 56..63. */
typedef struct {
    int32_t distribution, function, driver, missing;
    double location, scale, rate, missing_rate, missing_strength;
    int32_t weight_offset, weight_count;
} wg_column_config;
typedef struct wg_table wg_table;
typedef struct wg_table_batch wg_table_batch;
/* Distributions: normal, uniform, lognormal, exponential, poisson, binary,
   ordinal, categorical. Functions: linear, quadratic, sine, step, product.
   Missingness: none, MCAR, MAR, MNAR. Effects are strictly lower triangular.
   Correlation describes Gaussian innovations, not transformed observations. */
WG_API wg_table *wg_table_new(const wg_column_config *, int32_t, const double *effects,
                      const double *correlation, const double *weights, int32_t);
/* Optional p distinct stream IDs fix independent innovations and masks across
   schema edits. Correlated innovations still depend on the Cholesky ordering. */
WG_API wg_table *wg_table_new_streams(const wg_column_config *, int32_t,
    const double *, const double *, const double *, int32_t, const uint32_t *streams);
WG_API void wg_table_free(wg_table *);
/* NaN intervention entries mean no intervention. Row streams depend only on
   (seed, offset + row), so partitioning a draw does not change its values. */
WG_API wg_table_batch *wg_table_sample(const wg_table *, int32_t, uint32_t, uint32_t,
                                const double *interventions);
/* Fields: 0 complete values/codes, 1 structural means (NaN for nominal
   categories), 2 missing probabilities. Structural means are equation means,
   not E[target|X] when X includes descendants or innovations are correlated. */
WG_API const double *wg_table_data(const wg_table_batch *, int32_t field);
WG_API const uint8_t *wg_table_mask(const wg_table_batch *);
WG_API void wg_table_batch_free(wg_table_batch *);
#endif
