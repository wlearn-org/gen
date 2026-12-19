/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_internal.h"
#include "gen_table.h"
#include <float.h>
_Static_assert(sizeof(wg_column_config) == 64, "column ABI size");
_Static_assert(offsetof(wg_column_config, location) == 16, "column ABI alignment");
struct wg_table {
    int32_t p;
    uint32_t *streams;
    wg_column_config *columns;
    double *effects, *lower, *weights;
};
struct wg_table_batch {
    double *values, *means, *probabilities;
    uint8_t *mask;
};
void wg_table_free(wg_table *g) {
    if (!g) return;
    free(g->streams);
    free(g->columns); free(g->effects); free(g->lower); free(g->weights); free(g);
}
wg_table *wg_table_new(const wg_column_config *columns, int32_t p,
                      const double *effects, const double *correlation,
                      const double *weights, int32_t count) {
    return wg_table_new_streams(columns, p, effects, correlation, weights, count, NULL);
}
wg_table *wg_table_new_streams(const wg_column_config *columns, int32_t p,
                      const double *effects, const double *correlation,
                      const double *weights, int32_t count, const uint32_t *streams) {
    if (!columns || !effects || !correlation || p < 1 || p > 128 || count < 0 ||
        count > 65536 || (count && !weights)) {
        wg_fail("Invalid table configuration dimensions"); return NULL;
    }
    wg_table *g = calloc(1, sizeof(*g));
    if (!g) { wg_fail("Allocation failed"); return NULL; }
    g->p = p;
    if (streams) {
        g->streams = malloc((size_t)p * sizeof(*streams));
        if (!g->streams) goto allocation;
        memcpy(g->streams, streams, (size_t)p * sizeof(*streams));
        for (int j = 0; j < p; ++j)
            for (int k = 0; k < j; ++k)
                if (streams[j] == streams[k]) goto invalid;
    }
    g->columns = malloc((size_t)p * sizeof(*columns));
    g->effects = malloc((size_t)p * p * sizeof(double));
    g->lower = calloc((size_t)p * p, sizeof(double));
    g->weights = calloc((size_t)(count ? count : 1), sizeof(double));
    if (!g->columns || !g->effects || !g->lower || !g->weights) goto allocation;
    memcpy(g->columns, columns, (size_t)p * sizeof(*columns));
    memcpy(g->effects, effects, (size_t)p * p * sizeof(double));
    for (int j = 0; j < p; ++j) {
        const wg_column_config *c = columns + j;
        if (c->distribution < 0 || c->distribution > 7 || c->function < 0 || c->function > 4 ||
            c->missing < 0 || c->missing > 3 || !isfinite(c->location) || fabs(c->location) > 1e6 ||
            !isfinite(c->scale) || c->scale < 0 || c->scale > 1e6 ||
            !isfinite(c->rate) || c->rate <= 0 || c->rate > 100 || (c->distribution != 4 && c->rate != 1) ||
            !isfinite(c->missing_rate) || c->missing_rate < 0 || c->missing_rate > 1 ||
            !isfinite(c->missing_strength) || fabs(c->missing_strength) > 1e6 ||
            (c->missing == 0 && c->missing_rate != 0) ||
            (c->missing == 2 && (c->driver < 0 || c->driver >= p ||
                                columns[c->driver].missing_rate != 0))) goto invalid;
        int has_parent = 0;
        for (int k = 0; k < p; ++k) {
            double e = effects[j*p+k], v = correlation[j*p+k];
            if (!isfinite(e) || fabs(e) > 1e6 || (k >= j && e != 0) ||
                !isfinite(v) || fabs(v) > 1 || fabs(v-correlation[k*p+j]) > 1e-12 ||
                (k == j && v != 1)) goto invalid;
            has_parent |= e != 0;
        }
        if (c->distribution >= 4 && c->distribution != 5 &&
            (has_parent || c->location != 0 || c->scale != 1)) goto invalid;
        if (c->distribution == 5 && c->scale != 1) goto invalid;
        if (c->distribution >= 6) {
            if (c->weight_offset < 0 || c->weight_count < 2 ||
                c->weight_count > count || c->weight_offset > count-c->weight_count) goto invalid;
            double maximum = 0, sum = 0;
            for (int k = 0; k < c->weight_count; ++k) {
                double w = weights[c->weight_offset+k];
                if (!isfinite(w) || w < 0) goto invalid;
                if (w > maximum) maximum = w;
            }
            if (!maximum) goto invalid;
            for (int k = 0; k < c->weight_count; ++k) sum += weights[c->weight_offset+k]/maximum;
            double cumulative = 0;
            for (int k = 0; k < c->weight_count; ++k) {
                cumulative += (weights[c->weight_offset+k]/maximum)/sum;
                g->weights[c->weight_offset+k] = cumulative;
            }
            g->weights[c->weight_offset+c->weight_count-1] = 1;
        } else if (c->weight_count) goto invalid;
    }
    if (!wg_cholesky(correlation, p, g->lower)) goto invalid;
    return g;
invalid:
    wg_fail("Invalid column, missingness, dependency or correlation configuration");
    wg_table_free(g); return NULL;
allocation:
    wg_fail("Allocation failed"); wg_table_free(g); return NULL;
}
void wg_table_batch_free(wg_table_batch *b) {
    if (!b) return;
    free(b->values); free(b->means); free(b->probabilities); free(b->mask); free(b);
}
const double *wg_table_data(const wg_table_batch *b, int32_t field) {
    if (!b) return NULL;
    return field == 0 ? b->values : field == 1 ? b->means : field == 2 ? b->probabilities : NULL;
}
const uint8_t *wg_table_mask(const wg_table_batch *b) { return b ? b->mask : NULL; }
wg_table_batch *wg_table_sample(const wg_table *g, int32_t n, uint32_t seed,
                                uint32_t offset, const double *interventions) {
    if (!g || n < 1 || (uint64_t)offset + (uint32_t)n > UINT64_C(4294967296) ||
        (size_t)n > MAX_BYTES / ((size_t)g->p * 25)) {
        wg_fail("Invalid row range or table exceeds 256 MiB allocation limit"); return NULL;
    }
    const int p = g->p;
    for (int j = 0; interventions && j < p; ++j) {
        double x = interventions[j];
        if (isnan(x)) continue;
        const wg_column_config *c = g->columns + j;
        if (!isfinite(x) || (c->distribution >= 4 &&
            (!integer(x, 0, c->distribution == 5 ? 1 :
                     c->distribution >= 6 ? c->weight_count-1 : 1e9)))) {
            wg_fail("Invalid intervention value"); return NULL;
        }
    }
    size_t cells = (size_t)n * p;
    wg_table_batch *b = calloc(1, sizeof(*b));
    if (!b) { wg_fail("Allocation failed"); return NULL; }
    b->values = malloc(cells * sizeof(double));
    b->means = malloc(cells * sizeof(double));
    b->probabilities = malloc(cells * sizeof(double));
    b->mask = malloc(cells);
    if (!b->values || !b->means || !b->probabilities || !b->mask) goto allocation;
    for (int i = 0; i < n; ++i) {
        rng r = row_rng(seed, offset + (uint32_t)i, UINT64_C(0x9e3779b97f4a7c15));
        rng masks = row_rng(seed, offset + (uint32_t)i, UINT64_C(0xd1b54a32d192ed03));
        double independent[128], z[128];
        double *v = b->values + (size_t)i*p, *mean = b->means + (size_t)i*p;
        for (int j = 0; j < p; ++j) {
            if (g->streams) r = stream_rng(seed, offset + (uint32_t)i,
                UINT64_C(0x5bcd339d180154bb), g->streams[j]);
            independent[j] = normal(&r);
        }
        for (int j = 0; j < p; ++j) {
            const wg_column_config *c = g->columns+j;
            z[j] = 0;
            for (int k = 0; k <= j; ++k) z[j] += g->lower[j*p+k] * independent[k];
            double contribution = c->function == 4 ? 1 : 0;
            int parents = 0;
            for (int k = 0; k < j; ++k) if (g->effects[j*p+k] != 0) {
                double term = g->effects[j*p+k] * v[k];
                if (c->function == 4) contribution *= term;
                else contribution += term;
                ++parents;
            }
            if (!parents) contribution = 0;
            else if (c->function == 1) contribution *= contribution;
            else if (c->function == 2) contribution = sin(contribution);
            else if (c->function == 3) contribution = contribution > 0 ? 1 : 0;
            double location = c->location + contribution;
            double u = fmin(1-DBL_EPSILON, fmax(DBL_MIN, .5*erfc(-z[j]/sqrt(2.0))));
            if (c->distribution == 0) { mean[j] = location; v[j] = location+c->scale*z[j]; }
            else if (c->distribution == 1) { mean[j] = location+c->scale*.5; v[j] = location+c->scale*u; }
            else if (c->distribution == 2) { mean[j] = exp(location+.5*c->scale*c->scale); v[j] = exp(location+c->scale*z[j]); }
            else if (c->distribution == 3) { mean[j] = location+c->scale; v[j] = location-c->scale*log1p(-u); }
            else if (c->distribution == 4) {
                mean[j] = c->rate; v[j] = wg_poisson_quantile(u, c->rate);
            } else if (c->distribution == 5) { mean[j] = wg_sigmoid(location); v[j] = u > 1-mean[j]; }
            else {
                int k = 0;
                const double *cdf = g->weights + c->weight_offset;
                while (k < c->weight_count-1 && u >= cdf[k]) ++k;
                v[j] = k;
                mean[j] = 0;
                for (int a = 1; a < c->weight_count; ++a) mean[j] += a*(cdf[a]-cdf[a-1]);
            }
            if (interventions && !isnan(interventions[j])) mean[j] = v[j] = interventions[j];
            /* Nominal category codes have no numeric expectation, even under do().
               Ordinal codes remain numeric. Values still drive descendants. */
            if (c->distribution == 7) mean[j] = NAN;
            if (!isfinite(v[j]) || (c->distribution != 7 && !isfinite(mean[j]))) {
                wg_fail("Table process produced a nonfinite value"); wg_table_batch_free(b); return NULL;
            }
        }
        for (int j = 0; j < p; ++j) {
            const wg_column_config *c = g->columns+j;
            double probability = c->missing_rate;
            if (probability > 0 && probability < 1 && c->missing >= 2) {
                double driver = c->missing == 2 ? v[c->driver] : v[j];
                probability = wg_sigmoid(log(probability)-log1p(-probability)+c->missing_strength*driver);
            }
            size_t at = (size_t)i*p+j;
            b->probabilities[at] = probability;
            if (g->streams) masks = stream_rng(seed, offset + (uint32_t)i,
                UINT64_C(0x32dd9e456db00599), g->streams[j]);
            b->mask[at] = uniform(&masks) < probability;
        }
    }
    return b;
allocation:
    wg_fail("Allocation failed"); wg_table_batch_free(b); return NULL;
}
