/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_internal.h"
#include "gen_tasks.h"
#include <float.h>

enum { SHAPE, SCALE, CENSOR_MIN, CENSOR_MAX, END, CHANGE, AFTER_SCALE, BETA };

int wg_survival_check(const double *c, int32_t p) {
    if (!c || p < 1 || p > 128) return wg_fail("Expected 1..128 coefficients");
    for (int j = 0; j < BETA; ++j)
        if (!isfinite(c[j])) return wg_fail("Survival parameters must be finite");
    if (c[SHAPE] <= 0 || c[SCALE] <= 0 || c[END] < 0 ||
        c[CENSOR_MIN] < 0 || c[CENSOR_MAX] < c[CENSOR_MIN] ||
        (c[CENSOR_MAX] && c[CENSOR_MAX] == c[CENSOR_MIN]))
        return wg_fail("Invalid shape, scale or follow-up");
    if (c[CHANGE] ? (c[CHANGE] < 0 || c[SHAPE] != 1 || c[AFTER_SCALE] <= 0)
                  : c[AFTER_SCALE] != 0)
        return wg_fail("A rate change requires two exponential periods");
    int count = c[CHANGE] ? 2*p : p;
    for (int j = 0; j < count; ++j)
        if (!isfinite(c[BETA+j])) return wg_fail("Survival coefficients must be finite");
    return 1;
}

static double predictor(const double *beta, const double *x, int p) {
    double sum = 0;
    for (int j = 0; j < p; ++j) sum += beta[j] * x[j];
    return sum;
}

static double log_ratio(double t, double scale) {
    double ratio = t / scale;
    return ratio >= DBL_MIN && isfinite(ratio) ? log(ratio) : log(t) - log(scale);
}

/* Invert cumulative hazard e. Sampling and quantiles must consume the
   hazard already accumulated before a change, even after a sign reversal. */
static double event_time(const double *c, double eta, double after, double e) {
    double log_e = log(e);
    if (c[CHANGE]) {
        double log_h = eta + log_ratio(c[CHANGE], c[SCALE]);
        if (log_e > log_h) {
            double residual = log_e + log(-expm1(log_h - log_e));
            return c[CHANGE] + exp(log(c[AFTER_SCALE]) + (residual - after));
        }
    }
    return exp(log(c[SCALE]) + (log_e - eta) / c[SHAPE]);
}

int wg_survival_sample(const double *c, int32_t p, int32_t n, uint32_t seed,
                       uint32_t offset, double *x, double *out) {
    if (!wg_survival_check(c, p)) return 0;
    if (!x || !out || n < 1 || (uint64_t)offset + (uint32_t)n > UINT64_C(4294967296) ||
        (size_t)n > MAX_BYTES / ((p + 5) * sizeof(double)))
        return wg_fail("Invalid survival sample dimensions");
    for (int i = 0; i < n; ++i) {
        uint32_t row = offset + (uint32_t)i;
        rng features = row_rng(seed, row, UINT64_C(0xa6d3959d87b10d33));
        rng events = row_rng(seed, row, UINT64_C(0x78dde6e5fd29f055));
        rng censor = row_rng(seed, row, UINT64_C(0xf1357aea2e62a9c5));
        double *xi = x + (size_t)i*p;
        for (int j = 0; j < p; ++j) xi[j] = normal(&features);
        double eta = predictor(c + BETA, xi, p);
        double after = c[CHANGE] ? predictor(c + BETA + p, xi, p) : 0;
        double t = event_time(c, eta, after, -log(uniform(&events)));
        double u = c[CENSOR_MAX] ? c[CENSOR_MIN] + uniform(&censor) * (c[CENSOR_MAX] - c[CENSOR_MIN]) : INFINITY;
        if (!isfinite(eta) || !isfinite(after) || !(t > 0) || !isfinite(t) ||
            (c[CENSOR_MAX] && (!(u > 0) || !isfinite(u))))
            return wg_fail("Survival draw outside representable range");
        double limit = c[END] ? fmin(c[END], u) : u;
        out[i] = fmin(t, limit);
        out[n+i] = t <= limit;
        out[2*n+i] = t;
        out[3*n+i] = u;
        out[4*n+i] = eta;
    }
    return 1;
}

static double hazard(const double *c, double eta, double after, double t) {
    if (c[CHANGE] && t >= c[CHANGE]) return exp(after - log(c[AFTER_SCALE]));
    if (c[SHAPE] == 1) return exp(eta - log(c[SCALE]));
    if (!t) return c[SHAPE] > 1 ? 0 : INFINITY;
    return exp(eta + log(c[SHAPE]) - log(c[SCALE]) + (c[SHAPE] - 1) * log_ratio(t, c[SCALE]));
}

static double interval(double t, double eta, double scale) {
    double rate = exp(eta) / scale;
    if (rate >= DBL_MIN && isfinite(rate) && eta >= log(DBL_MIN))
        return t * rate;
    return exp(eta + log_ratio(t, scale));
}

static double cumulative(const double *c, double eta, double after, double t) {
    if (!t) return 0;
    if (c[CHANGE] && t > c[CHANGE])
        return interval(c[CHANGE], eta, c[SCALE]) +
               interval(t - c[CHANGE], after, c[AFTER_SCALE]);
    if (c[SHAPE] == 1) return interval(t, eta, c[SCALE]);
    return exp(eta + c[SHAPE] * log_ratio(t, c[SCALE]));
}

int wg_survival_evaluate(const double *c, int32_t p, const double *x, int32_t n,
                         int32_t op, const double *grid, int32_t count, double *out) {
    if (!wg_survival_check(c, p)) return 0;
    if (!x || !grid || !out || n < 1 || count < 1 || count > 1024 ||
        op < WG_SURVIVAL || op > WG_EVENT_QUANTILE ||
        (size_t)n > MAX_BYTES / ((p + count) * sizeof(double)))
        return wg_fail("Invalid survival query dimensions");
    for (int l = 0; l < count; ++l) {
        double v = grid[l];
        if (!isfinite(v) || v < 0 || (op == WG_EVENT_QUANTILE && (v == 0 || v >= 1)))
            return wg_fail("Expected nonnegative times or levels strictly between zero and one");
        if (op == WG_HAZARD && v == 0 && c[SHAPE] < 1)
            return wg_fail("Hazard diverges at zero for shape below one");
    }
    for (int i = 0; i < n; ++i) {
        const double *xi = x + (size_t)i*p;
        double eta = predictor(c + BETA, xi, p);
        double after = c[CHANGE] ? predictor(c + BETA + p, xi, p) : 0;
        if (!isfinite(eta) || !isfinite(after)) return wg_fail("Nonfinite survival predictor");
        for (int l = 0; l < count; ++l) {
            double v = grid[l], result;
            if (op == WG_EVENT_QUANTILE) result = event_time(c, eta, after, -log1p(-v));
            else if (op == WG_HAZARD) result = hazard(c, eta, after, v);
            else {
                double h = cumulative(c, eta, after, v);
                result = op == WG_SURVIVAL ? exp(-h) : h;
            }
            if (!isfinite(result) || (op == WG_EVENT_QUANTILE && result <= 0))
                return wg_fail("Survival query outside representable range");
            out[(size_t)i*count+l] = result;
        }
    }
    return 1;
}

int wg_check_sizes(const double *sizes, int queries, int n) {
    int remaining = n;
    for (int j = 0; j < queries; ++j) {
        if (!integer(sizes[j], 1, remaining)) return wg_fail("Invalid group size");
        remaining -= (int)sizes[j];
    }
    if (remaining) return wg_fail("Group sizes must sum to the row count");
    return 1;
}

int wg_ranking_sample(const double *sizes, int32_t queries, int32_t n,
                      uint32_t seed, uint32_t offset, const double *thresholds,
                      int32_t count, double noise, double *x, double *out) {
    if (!sizes || !thresholds || !x || !out || queries < 1 || queries > n ||
        (uint64_t)offset + (uint32_t)queries > UINT64_C(2147483648) ||
        (size_t)n > MAX_BYTES / (6 * sizeof(double)) ||
        count < 1 || count > 31 || !isfinite(noise) || noise < 0)
        return wg_fail("Invalid ranking dimensions or noise");
    for (int j = 0; j < count; ++j)
        if (!isfinite(thresholds[j]) || (j && thresholds[j] <= thresholds[j-1]))
            return wg_fail("Expected increasing relevance thresholds");
    if (!wg_check_sizes(sizes, queries, n)) return 0;
    int i = 0;
    for (int j = 0; j < queries; ++j) {
        uint32_t group = offset + (uint32_t)j;
        rng features = row_rng(seed, group, UINT64_C(0x8cb92baa3f3d8dd7));
        rng errors = row_rng(seed, group, UINT64_C(0xdb4f0b9175ae2165));
        double query = normal(&features);
        for (int k = 0; k < (int)sizes[j]; ++k, ++i) {
            double doc = normal(&features);
            double score = query > 0 ? doc : -doc;
            double observed = noise ? score + noise * normal(&errors) : score;
            if (!isfinite(observed)) return wg_fail("Ranking score overflow");
            int grade = 0;
            while (grade < count && observed > thresholds[grade]) ++grade;
            x[2*i] = query;
            x[2*i+1] = doc;
            out[i] = grade;
            out[n+i] = group;
            out[2*n+i] = score;
        }
    }
    return 1;
}
