/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_designs.h"
#include "gen_internal.h"

enum { WIDTH, ACTIVE, DENSITY, POWER, SEED, TASK, SCALE, CONFIG };

int32_t wg_sparse_width(const double *c, int32_t count) {
    if (!c || count != CONFIG || !integer(c[WIDTH], 2, 16777216) ||
        !integer(c[ACTIVE], 1, fmin(c[WIDTH], 65536)) ||
        !(c[DENSITY] > 0 && c[DENSITY] <= .5) ||
        !integer(c[POWER], 0, 1) || !integer(c[SEED], 0, UINT32_MAX) ||
        !integer(c[TASK], 0, 1) || !(c[SCALE] >= 0 && c[SCALE] <= 1e6))
        return wg_fail("Invalid sparse dimensions, distribution or difficulty");
    double width = floor(c[DENSITY]*c[WIDTH]+.5);
    if (width < 1 || width > 4096)
        return wg_fail("Density must round to 1..4096 nonzeros per row");
    return (int32_t)width;
}

static int compare_index(const void *a, const void *b) {
    return (int)*(const double *)a - (int)*(const double *)b;
}

int wg_sparse_sample(const double *c, int32_t n, int32_t width,
    uint32_t seed, uint32_t offset, double *indices, double *values, double *out, double *beta) {
    int w = wg_sparse_width(c, CONFIG);
    if (!w) return 0;
    int p = (int)c[WIDTH], k = (int)c[ACTIVE], slots = 2;
    while (slots < 2*w) slots *= 2;
    if (!indices || !values || !out || !beta || width != w || n < 1 ||
        (uint64_t)offset+(uint32_t)n > UINT64_C(4294967296) ||
        (int64_t)n*(2*w+4)+k+slots/2 > (int64_t)(MAX_BYTES/sizeof(double)))
        return wg_fail("Invalid CSR shape, row range or allocation exceeds 256 MiB");
    int32_t *seen = malloc((size_t)slots*sizeof(int32_t));
    if (!seen) return wg_fail("Allocation failed");
    rng coefficients = seeded((uint32_t)c[SEED]);
    for (int j = 0; j < k; ++j) beta[j] = normal(&coefficients)/sqrt((double)k);
    const double limit = log1p(p);
    for (int i = 0; i < n; ++i) {
        uint32_t row = offset+(uint32_t)i;
        rng keys = row_rng(seed, row, UINT64_C(0xb61caa504e24cf53));
        rng data = row_rng(seed, row, UINT64_C(0x355d7a29be5c875b));
        rng noise = row_rng(seed, row, UINT64_C(0xcacd5c29752d4670));
        /* Each proposal selects a column uniformly or by the mass of
           [j,j+1) under 1/(1+x). Only the row's accepted indices need storage. */
        memset(seen, 0, (size_t)slots*sizeof(int32_t));
        double *ix = indices+i*w;
        for (int t = 0; t < w;) {
            int j = c[POWER] ? (int)expm1(uniform(&keys)*limit) : (int)bounded(&keys, (uint32_t)p);
            int h = j & (slots-1);
            while (seen[h] && seen[h] != j+1) h = (h+1) & (slots-1);
            if (seen[h]) continue;
            seen[h] = j+1;
            ix[t++] = j;
        }
        qsort(ix, (size_t)w, sizeof(*ix), compare_index);
        double s = 0;
        for (int t = 0; t < w; ++t) {
            double v = normal(&data);
            values[i*w+t] = v;
            if (ix[t] < k) s += v*beta[(int)ix[t]];
        }
        out[n+i] = s;
        if (c[TASK]) {
            double pr = wg_sigmoid(c[SCALE]*s);
            out[i] = uniform(&noise) < pr;
            out[2*n+2*i] = 1-pr;
            out[2*n+2*i+1] = pr;
        } else out[i] = s+c[SCALE]*normal(&noise);
    }
    free(seen);
    return 1;
}

enum { COVARIATE, CONCEPT, LABEL, SHORTCUT, EXTRAPOLATION, MISSINGNESS, CORRUPTION };

int wg_shift_check(const double *c, int32_t count) {
    if (!c || count != 4 || !integer(c[0], COVARIATE, CORRUPTION) || !integer(c[1], 0, 1))
        return wg_fail("Invalid shift kind or domain");
    for (int j = 2; j < 4; ++j) {
        double v = c[j];
        if (!(fabs(v) <= 100) || (c[0] == LABEL && !(v > 0 && v < 1)) ||
            (c[0] >= MISSINGNESS && (v < 0 || v > 1)))
            return wg_fail("Invalid source or target shift value");
    }
    return 1;
}

int wg_shift_sample(const double *c, int32_t n, uint32_t seed, uint32_t offset,
                    double *x, double *out) {
    if (!wg_shift_check(c, 4)) return 0;
    if (!x || !out || n < 1 || (size_t)n > MAX_BYTES/sizeof(double)/9 ||
        (uint64_t)offset+(uint32_t)n > UINT64_C(4294967296))
        return wg_fail("Invalid shift row range or allocation exceeds 256 MiB");
    int kind = (int)c[0];
    double v = c[2+(int)c[1]];
    for (int i = 0; i < n; ++i) {
        rng r = row_rng(seed, offset+(uint32_t)i, UINT64_C(0xc66a9a4be4a48ca7));
        double a = kind == EXTRAPOLATION ? v+2*uniform(&r)-1 : normal(&r);
        double b = normal(&r);
        if (kind == COVARIATE) a += v;
        double logit = (kind == CONCEPT ? v : 2)*a;
        int label = uniform(&r) < (kind == LABEL ? v : wg_sigmoid(logit));
        if (kind == LABEL) {
            /* The class-conditional laws N(+/-1,1) stay fixed. */
            a += label ? 1 : -1;
            logit = log(v)-log1p(-v)+2*a;
        }
        int missing = kind == MISSINGNESS && uniform(&r) < v;
        if (kind == SHORTCUT || kind == MISSINGNESS) {
            double gain = kind == SHORTCUT ? v : 1;
            b += label ? gain : -gain;
            /* Integrate out an absent proxy instead of using its hidden value. */
            if (!missing) logit += 2*gain*b;
        }
        double raw = wg_sigmoid(logit);
        double flip = kind == CORRUPTION && a > 0 ? v : 0;
        double pr = (1-flip)*raw + flip*(1-raw);
        x[2*i] = a;
        x[2*i+1] = missing ? NAN : b;
        out[i] = label ^ (uniform(&r) < flip);
        out[n+2*i] = 1-pr;
        out[n+2*i+1] = pr;
        out[3*n+i] = label;
        out[4*n+i] = raw;
        out[5*n+i] = missing;
        out[6*n+i] = flip;
    }
    return 1;
}
