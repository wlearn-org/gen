/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_internal.h"
#include "gen_designs.h"

enum { WIDTH, ACTIVE, TERMS, ARITY, FRACTION, FAMILY, SEED, TASK, SCALE, CONFIG };
enum { MIXED, ADDITIVE, FOURIER, POLYNOMIAL, PIECEWISE };
enum { MAX_TERMS = 256, MAX_ARITY = 6 };

int wg_function_check(const double *c, int32_t count) {
    if (!c || count != CONFIG || !integer(c[WIDTH], 1, 4096) ||
        !integer(c[ACTIVE], 1, fmin(128, c[WIDTH])) ||
        !integer(c[TERMS], c[ACTIVE], fmin(MAX_TERMS, 16*c[ACTIVE])) ||
        !integer(c[ARITY], 1, fmin(MAX_ARITY, c[ACTIVE])) ||
        !(c[FRACTION] >= 0 && c[FRACTION] <= 1) || !integer(c[FAMILY], MIXED, PIECEWISE) ||
        (c[FAMILY] == ADDITIVE && c[ARITY] != 1) || !integer(c[SEED], 0, UINT32_MAX) ||
        !integer(c[TASK], 0, 1) || !(c[TASK] ? c[SCALE] >= 0 && c[SCALE] <= 100 :
                                      c[SCALE] >= 1e-12 && c[SCALE] <= 1))
        return wg_fail("Invalid random function dimensions, family or difficulty");
    return 1;
}

typedef struct {
    int index[MAX_ARITY], size, basis, order;
    double linear, nonlinear;
} term;

/* Each primary coordinate uses a single family of mutually orthogonal,
   centered, even functions on U[-1,1]. Secondary factors are odd and
   centered. Distinct terms therefore have zero covariance, even if they
   share some coordinates. The first active terms also carry a linear part. */
static void plan(const double *c, term *terms) {
    int k = (int)c[ACTIVE], count = (int)c[TERMS], arity = (int)c[ARITY];
    double linear = 0, nonlinear = 0;
    for (int j = 0; j < count; ++j) {
        term *a = terms+j;
        int primary = j%k;
        rng r = row_rng((uint32_t)c[SEED], (uint32_t)j, UINT64_C(0xbeba82a4c0c6171d));
        a->basis = (int)c[FAMILY] < FOURIER ?
            (j < k ? FOURIER+(int)bounded(&r,3) : terms[primary].basis) : (int)c[FAMILY];
        a->order = j/k+1;
        a->linear = j < k ? normal(&r) : 0;
        a->nonlinear = normal(&r);
        linear += a->linear*a->linear;
        nonlinear += a->nonlinear*a->nonlinear;
        a->index[0] = primary;
        a->size = j < k || arity == 1 ? 1 : 2+(int)bounded(&r, (uint32_t)arity-1);
        for (int i = 1; i < a->size; ++i) {
            /* Choose a rank among unused coordinates without rejection. */
            int rank = (int)bounded(&r, (uint32_t)(k-i));
            for (int col = 0; col < k; ++col) {
                int used = 0;
                for (int l = 0; l < i; ++l) used |= a->index[l] == col;
                if (!used && rank-- == 0) { a->index[i] = col; break; }
            }
        }
    }
    for (int j = 0; j < count; ++j) {
        terms[j].linear *= sqrt((1-c[FRACTION])/linear);
        terms[j].nonlinear *= sqrt(c[FRACTION]/nonlinear);
    }
}

static double basis(const term *a, double x) {
    if (a->basis == FOURIER) return sqrt(2.)*cos(PI*a->order*x);
    if (a->basis == PIECEWISE) {
        /* Walsh functions of |X|. Use the last bin at the right endpoint. */
        int code = (int)fmin(31, floor(32*fabs(x))) & a->order;
        int sign = 1;
        for (; code; code &= code-1) sign = -sign;
        return sign;
    }
    double prev = 1, p = x;
    for (int n = 2; n <= 2*a->order; ++n) {
        double next = ((2*n-1)*x*p-(n-1)*prev)/n;
        prev = p;
        p = next;
    }
    return sqrt(4*a->order+1)*p;
}

static double score(const term *terms, int count, const double *x,
                    double *values, double *contributions) {
    double sum = 0;
    for (int j = 0; j < count; ++j) {
        const term *a = terms+j;
        double v = x[a->index[0]];
        double y = a->linear*sqrt(3.)*v + a->nonlinear*basis(a,v);
        for (int i = 1; i < a->size; ++i) y *= sqrt(3.)*x[a->index[i]];
        sum += y;
        if (values) values[j] = y;
        /* Under independent inputs each centered product vanishes until all
           its factors are known. Each participating feature gets equal credit. */
        if (contributions)
            for (int i = 0; i < a->size; ++i) contributions[a->index[i]] += y/a->size;
    }
    return sum;
}

int wg_function_sample(const double *c, int32_t n, uint32_t seed, uint32_t offset,
                       double *x, double *out, double *values, double *features) {
    if (!wg_function_check(c, CONFIG)) return 0;
    int p = (int)c[WIDTH], k = (int)c[TERMS], a = (int)c[ARITY];
    if (!x || !out || !values || !features || n < 1 ||
        (uint64_t)offset+(uint32_t)n > UINT64_C(4294967296) ||
        (int64_t)n*(p+k+4)+k*a > (int64_t)(MAX_BYTES/sizeof(double)))
        return wg_fail("Invalid function row range or allocation exceeds 256 MiB");
    term terms[MAX_TERMS];
    plan(c, terms);
    for (int j = 0; j < k; ++j)
        for (int l = 0; l < a; ++l)
            features[j*a+l] = l < terms[j].size ? terms[j].index[l] : -1;
    double sd = c[TASK] ? 0 : sqrt((1-c[SCALE])/c[SCALE]);
    for (int i = 0; i < n; ++i) {
        uint32_t row = offset+(uint32_t)i;
        rng inputs = row_rng(seed, row, UINT64_C(0x8754053ce24b60dc));
        rng noise = row_rng(seed, row, UINT64_C(0x6982ce9022924e31));
        double *v = x+i*p;
        for (int j = 0; j < p; ++j) v[j] = 2*uniform(&inputs)-1;
        double s = score(terms, k, v, values+i*k, NULL);
        out[n+i] = s;
        if (c[TASK]) {
            double pr = wg_sigmoid(c[SCALE]*s);
            out[i] = uniform(&noise) < pr;
            out[2*n+2*i] = 1-pr;
            out[2*n+2*i+1] = pr;
        } else out[i] = s + sd*normal(&noise);
    }
    return 1;
}

int wg_function_query(const double *c, int32_t n, const double *x, int32_t op, double *out) {
    if (!wg_function_check(c, CONFIG)) return 0;
    int p = (int)c[WIDTH];
    if (!x || !out || n < 1 || (op != 2 && op != c[TASK]) ||
        (size_t)n > MAX_BYTES/sizeof(double)/(p+(op == 2 ? p : op+1)))
        return wg_fail("Invalid function query or task");
    term terms[MAX_TERMS];
    plan(c, terms);
    for (int i = 0; i < n; ++i) {
        const double *row = x+i*p;
        for (int j = 0; j < p; ++j)
            if (!(fabs(row[j]) <= 1)) return wg_fail("Function inputs must be in [-1,1]");
        double *credit = op == 2 ? out+i*p : NULL;
        if (credit) memset(credit, 0, (size_t)p*sizeof(double));
        double s = score(terms, (int)c[TERMS], row, NULL, credit);
        if (!op) out[i] = s;
        if (op == 1) {
            out[2*i+1] = wg_sigmoid(c[SCALE]*s);
            out[2*i] = 1-out[2*i+1];
        }
    }
    return 1;
}
