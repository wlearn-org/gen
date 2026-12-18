/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_internal.h"
#include "gen_cloud.h"
int wg_cholesky(const double *a, int p, double *l) {
    if (p < 1 || p > 128) return 0;
    double sd[128];
    for (int j = 0; j < p; ++j) {
        if (!isfinite(a[j*p+j]) || a[j*p+j] < 0) return 0;
        sd[j] = sqrt(a[j*p+j]);
    }
    memset(l, 0, (size_t)p*p*sizeof(double));
    for (int j = 0; j < p; ++j) for (int k = 0; k <= j; ++k) {
        /* Bound roundoff in this pair's units, independent of other variances. */
        double tolerance = (sd[j] * 1e-12) * sd[k];
        double v = a[j*p+k];
        if (!isfinite(v) || !isfinite(a[k*p+j]) || fabs(v-a[k*p+j]) > tolerance) return 0;
        for (int i = 0; i < k; ++i) v -= l[j*p+i]*l[k*p+i];
        if (j == k) {
            if (v < -tolerance) return 0;
            l[j*p+k] = sqrt(fmax(0, v));
        } else if (l[k*p+k] > 0) l[j*p+k] = v/l[k*p+k];
        else if (fabs(v) > tolerance) return 0;
    }
    return 1;
}
struct wg_cluster { int k, p; double df; double *centers, *lower, *cdf, *lines; };
void wg_cluster_free(wg_cluster *g) {
    if (!g) return;
    free(g->centers); free(g->lower); free(g->cdf); free(g->lines); free(g);
}
wg_cluster *wg_cluster_new(int32_t k, int32_t p, const double *centers,
                          const double *covariances, const double *weights,
                          const double *lines, double df) {
    if (k < 1 || k > 128 || p < 1 || p > 128 || !centers || !covariances || !weights || !lines ||
        !isfinite(df) || (df != 0 && (df <= 2 || df > 1e6))) {
        wg_fail("Invalid cluster configuration"); return NULL;
    }
    wg_cluster *g = calloc(1, sizeof(*g));
    if (!g) { wg_fail("Allocation failed"); return NULL; }
    g->k = k; g->p = p; g->df = df;
    g->centers = malloc((size_t)k*p*sizeof(double));
    g->lines = malloc((size_t)k*p*sizeof(double));
    g->lower = calloc((size_t)k*p*p, sizeof(double));
    g->cdf = malloc((size_t)k*sizeof(double));
    if (!g->centers || !g->lines || !g->lower || !g->cdf) {
        wg_fail("Allocation failed"); wg_cluster_free(g); return NULL;
    }
    double maximum = 0, sum = 0;
    for (int j = 0; j < k; ++j) {
        if (!isfinite(weights[j]) || weights[j] < 0) goto invalid;
        maximum = fmax(maximum, weights[j]);
        if (!wg_cholesky(covariances+(size_t)j*p*p, p, g->lower+(size_t)j*p*p)) goto invalid;
        for (int a = 0; a < p; ++a) {
            if (!isfinite(centers[j*p+a]) || fabs(centers[j*p+a]) > 1e100 ||
                !isfinite(lines[j*p+a]) || fabs(lines[j*p+a]) > 1e100) goto invalid;
            g->centers[j*p+a] = centers[j*p+a]; g->lines[j*p+a] = lines[j*p+a];
        }
    }
    if (!maximum) goto invalid;
    for (int j = 0; j < k; ++j) sum += weights[j]/maximum;
    double cumulative = 0;
    for (int j = 0; j < k; ++j) g->cdf[j] = cumulative += (weights[j]/maximum)/sum;
    g->cdf[k-1] = 1;
    return g;
invalid:
    wg_fail("Expected finite centers/lines, PSD covariance matrices and nonnegative weights");
    wg_cluster_free(g); return NULL;
}
int wg_cluster_sample(const wg_cluster *g, int32_t n, uint32_t seed, uint32_t offset,
                      double *x, double *labels, double *locations) {
    if (!g || !x || !labels || !locations || n < 1 ||
        (uint64_t)offset+(uint32_t)n > UINT64_C(4294967296) ||
        (size_t)n > MAX_BYTES / ((size_t)(2*g->p+1)*8)) return wg_fail("Invalid cluster sample dimensions");
    int p = g->p;
    for (int i = 0; i < n; ++i) {
        rng r = row_rng(seed, offset+(uint32_t)i, UINT64_C(0x94d049bb133111eb));
        double u = uniform(&r); int component = 0;
        while (component < g->k-1 && u >= g->cdf[component]) ++component;
        labels[i] = component;
        double t = uniform(&r)-.5, z[128];
        for (int j = 0; j < p; ++j) z[j] = normal(&r);
        double scale = g->df ? sqrt(g->df/(2*wg_gamma_shape(&r, .5*g->df))) : 1;
        const double *lower = g->lower+(size_t)component*p*p;
        for (int j = 0; j < p; ++j) {
            size_t at = (size_t)i*p+j;
            locations[at] = g->centers[component*p+j]+t*g->lines[component*p+j];
            double noise = 0;
            for (int k = 0; k <= j; ++k) noise += lower[j*p+k]*z[k];
            x[at] = locations[at]+scale*noise;
            if (!isfinite(x[at])) return wg_fail("Nonfinite cluster sample");
        }
    }
    return 1;
}
int wg_contaminate(const double *x, int32_t n, int32_t p, int32_t mode,
                   double rate, double magnitude, uint32_t seed,
                   double *out, uint8_t *affected) {
    if (!x || !out || !affected || n < 2 || p < 1 || p > 128 || mode < 0 || mode > 3 ||
        !isfinite(rate) || rate < 0 || rate > 1 || !isfinite(magnitude) || magnitude <= 0 ||
        magnitude > 1e6 || (size_t)n > MAX_BYTES/((size_t)p*17)) return wg_fail("Invalid contamination configuration");
    double mean[128] = {0}, m2[128] = {0};
    for (int i = 0; i < n; ++i) for (int j = 0; j < p; ++j) {
        double value = x[(size_t)i*p+j];
        if (!isfinite(value)) return wg_fail("Contamination requires finite numeric input");
        double delta = value-mean[j];
        mean[j] += delta/(i+1); m2[j] += delta*(value-mean[j]);
    }
    for (int j = 0; j < p; ++j) {
        m2[j] = sqrt(fmax(0, m2[j]/n));
        /* A constant column has no empirical scale: use one explicitly. */
        if (m2[j] == 0) m2[j] = 1;
        if (!isfinite(mean[j]) || !isfinite(m2[j])) return wg_fail("Input scale overflow");
    }
    memcpy(out, x, (size_t)n*p*sizeof(double));
    memset(affected, 0, (size_t)n*p);
    for (int i = 0; i < n; ++i) {
        rng r = row_rng(seed, (uint32_t)i, UINT64_C(0xd6e8feb86659fd93));
        if (uniform(&r) >= rate) continue;
        int feature = (int)bounded(&r, (uint32_t)p);
        int source = (i+1+(int)bounded(&r, (uint32_t)n-1)) % n;
        for (int j = 0; j < p; ++j) {
            if ((mode == 1 || mode == 2) && j != feature) continue;
            size_t at = (size_t)i*p+j;
            affected[at] = 1;
            if (mode == 0) out[at] += (uniform(&r) < .5 ? -1 : 1)*magnitude*m2[j];
            else if (mode == 1) out[at] += magnitude*m2[j]*normal(&r);
            else if (mode == 2) out[at] = x[(size_t)source*p+j];
            else out[at] = mean[j]+magnitude*m2[j]+.1*m2[j]*normal(&r);
            if (!isfinite(out[at])) return wg_fail("Contamination overflow");
        }
    }
    return 1;
}
