/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WG_INTERNAL_H
#define WG_INTERNAL_H
#include "gen.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#define PI 3.14159265358979323846264338327950288
#define MAX_BYTES ((size_t)256 * 1024 * 1024)
int wg_fail(const char *message);
/* PCG-XSH-RR 64/32 transition, independently expressed from the published
   algorithm. Fixed stream and seeding are part of recipe version 1.
   https://www.pcg-random.org/ (O'Neill, 2014). Not cryptographic. */
typedef struct { uint64_t state; } rng;
static inline uint32_t next(rng *r) {
    uint64_t previous = r->state;
    r->state = previous * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    uint32_t bits = (uint32_t)(((previous >> 18) ^ previous) >> 27);
    uint32_t rotation = (uint32_t)(previous >> 59);
    return (bits >> rotation) | (bits << ((0u - rotation) & 31));
}
static inline rng seeded(uint32_t seed) {
    rng r = {0};
    next(&r);
    r.state += seed;
    next(&r);
    return r;
}
static inline double uniform(rng *r) { return ((double)next(r) + 0.5) / 4294967296.0; }
static inline double normal(rng *r) {
    double radius = sqrt(-2 * log(uniform(r)));
    return radius * cos(2 * PI * uniform(r));
}
static inline uint32_t bounded(rng *r, uint32_t n) {
    uint32_t value, threshold = (0u - n) % n;
    do { value = next(r); } while (value < threshold);
    return value % n;
}
static inline int integer(double value, double lo, double hi) {
    return isfinite(value) && value >= lo && value <= hi && floor(value) == value;
}

/* SplitMix64 finalizer separates row identities before initializing PCG. */
static inline rng row_rng(uint32_t seed, uint32_t row, uint64_t domain) {
    uint64_t x = (((uint64_t)seed << 32) | row) + domain;
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    rng r = {x ^ (x >> 31)};
    next(&r);
    return r;
}

/* IDs select an independent stream per field or series, separate from row
   identity. Mix before adding to the domain so adjacent IDs do not shift time. */
static inline rng stream_rng(uint32_t seed, uint32_t row, uint64_t domain, uint32_t id) {
    return row_rng(seed, row, domain ^ (UINT64_C(0x9e3779b97f4a7c15) * id));
}

static inline double wg_sigmoid(double x) {
    return x >= 0 ? 1 / (1 + exp(-x)) : exp(x) / (1 + exp(x));
}
int wg_check_sizes(const double *sizes, int groups, int n);
double wg_normal_quantile(double u);
/* Validates symmetric positive-semidefinite covariance, including zero pivots. */
double wg_gamma_shape(rng *r, double shape);
double wg_poisson_quantile(double u, double rate);
double wg_student_quantile(double u, double df);
int wg_cholesky(const double *matrix, int p, double *lower);
#endif
