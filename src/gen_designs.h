/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WG_DESIGNS_H
#define WG_DESIGNS_H
#include "gen.h"

/* Stateless, caller-owned buffers. All configurations and outputs are doubles.
   Function: p, informative, terms, max interaction, nonlinear variance fraction,
   basis family (mixed/additive/Fourier/polynomial/piecewise), seed, task
   (0 regression/1 classification), target R2 or log-odds SD. */
WG_API int wg_function_check(const double *c, int32_t count);
/* X is rows*p, output contains y, score, then row-major probability pairs,
   terms is row-major rows*terms, features is terms*max interaction padded by -1. */
WG_API int wg_function_sample(const double *c, int32_t rows, uint32_t seed,
    uint32_t offset, double *x, double *out, double *terms, double *features);
/* 0 mean, 1 probabilities, 2 contributions. Row-major widths 1, 2, p. */
WG_API int wg_function_query(const double *c, int32_t rows, const double *x,
    int32_t operation, double *out);

/* Sparse: p, informative, density, distribution (uniform/power law), seed,
   task, noise SD or logit multiplier. Returns nonzeros per row or zero on error. */
WG_API int32_t wg_sparse_width(const double *c, int32_t count);
/* Sorted unique indices and values each take rows*width cells. The row
   pointers are multiples of width. Output as above, beta has informative cells. */
WG_API int wg_sparse_sample(const double *c, int32_t rows, int32_t width,
    uint32_t seed, uint32_t offset, double *indices, double *values,
    double *out, double *beta);

/* Shift: kind, domain (0 source/1 target), source value, target value.
   X is rows*2. Output blocks: y, row-major probability pairs, original y, original P1,
   missing second feature, flip probability. */
WG_API int wg_shift_check(const double *c, int32_t count);
WG_API int wg_shift_sample(const double *c, int32_t rows, uint32_t seed,
    uint32_t offset, double *x, double *out);
#endif
