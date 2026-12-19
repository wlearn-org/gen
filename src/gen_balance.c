/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_process.h"

/* Work in log odds relative to class zero. The equicorrelated features have
   one shared normal and p independent normals. When p is large, factor the
   covariance of just the k-1 contrasts to keep integration independent of p. */
static int contrasts(wg_process *g, double sd, double *a, double *shared) {
    int p = g->p, m = g->informative, k = g->classes, r = k-1;
    double rho = g->config[5], total = 0;
    for (int j = 0; j < m; ++j) {
        double mean = 0;
        for (int c = 0; c < k; ++c) mean += g->parameters[c*p+j]/k;
        for (int c = 0; c < k; ++c) {
            double v = g->parameters[c*p+j]-mean;
            shared[c] += v;
            total += (1-rho)*v*v;
        }
    }
    for (int c = 0; c < k; ++c) total += rho*shared[c]*shared[c];
    if (!(total > 0)) return wg_fail("Degenerate class contrasts");
    /* Sum of squared pairwise differences is k times the centered sum. */
    double scale = sd/sqrt(2*total/r);
    for (int i = 0; i < g->count; ++i) g->parameters[i] *= scale;
    for (int i = 1; i < k; ++i) shared[i] = sqrt(rho)*scale*(shared[i]-shared[0]);
    if (m <= r) {
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < m; ++j)
                a[i*m+j] = sqrt(1-rho)*(g->parameters[(i+1)*p+j]-g->parameters[j]);
        return 1;
    }
    double *gram = malloc((size_t)r*r*sizeof(double));
    if (!gram) return wg_fail("Allocation failed");
    for (int i = 0; i < r; ++i) for (int j = 0; j <= i; ++j) {
        double s = 0;
        for (int l = 0; l < m; ++l) {
            double ref = g->parameters[l];
            s += (g->parameters[(i+1)*p+l]-ref)*(g->parameters[(j+1)*p+l]-ref);
        }
        gram[i*r+j] = gram[j*r+i] = (1-rho)*s;
    }
    int ok = wg_cholesky(gram, r, a);
    free(gram);
    return ok || wg_fail("Failed to factor logit covariance");
}

static int next_prime(int n) {
    for (;;) {
        int d = 2;
        ++n;
        while (d*d <= n && n%d) ++d;
        if (d*d > n) return n;
    }
}

/* Digit permutations and shifts decorrelate high Halton dimensions. Paired
   signs cancel odd terms. These points never consume process or draw seeds. */
static double halton(int n, int base, int multiplier, double shift) {
    double step = 1.0/base;
    for (; n; n /= base, step /= base)
        shift += ((n%base)*multiplier%base)*step;
    return shift-floor(shift);
}

static void scores(double *rows, int n, int k, int width, const double *a,
                   const double *shared, int tails) {
    int base[MAX_CLASSES], multiplier[MAX_CLASSES];
    double shift[MAX_CLASSES], z[MAX_CLASSES];
    rng stream = seeded(0x291e3c2a);
    int prime = 1;
    /* Omit the common normal when the input covariance is diagonal. */
    int common = 0;
    for (int c = 1; c < k; ++c) common |= shared[c] != 0;
    int dims = width+common;
    for (int j = 0; j < dims; ++j) {
        base[j] = prime = next_prime(prime);
        multiplier[j] = 1+(int)bounded(&stream, (uint32_t)prime-1);
        shift[j] = uniform(&stream);
    }
    int last = next_prime(prime);
    /* Very small classes can be concentrated beyond all ordinary nodes.
       Mix equal numbers of standard and wider normals. Correct by their
       likelihood ratio, keeping the importance weights bounded by two. */
    double sigma = fmin(2, sqrt(1+16.0/dims)), weight_sum = 0;
    double *weights = rows+n*k;
    int step = tails ? 4 : 2;
    for (int i = 0; i < n; i += step) {
        int point = i/step+1;
        double norm = 0;
        for (int j = 0; j < dims; j += 2) {
            double u = halton(point, base[j], multiplier[j], shift[j]);
            double v = j+1 < dims ? halton(point, base[j+1], multiplier[j+1], shift[j+1]) :
                       halton(point, last, 1, .5);
            double radius = sqrt(-2*log(fmax(u, 1e-15)));
            z[j] = radius*cos(2*PI*v);
            if (j+1 < dims) z[j+1] = radius*sin(2*PI*v);
        }
        for (int j = 0; j < dims; ++j) norm += z[j]*z[j];
        double logits[MAX_CLASSES] = {0}, lo = 0, hi = 0;
        for (int c = 1; c < k; ++c) {
            double s = common ? shared[c]*z[0] : 0;
            for (int j = 0; j < width; ++j) s += a[(c-1)*width+j]*z[j+common];
            logits[c] = s;
            hi = fmax(hi, s);
            lo = fmin(lo, s);
        }
        for (int j = 0; j < step; j += 2) {
            double scale = j ? sigma : 1;
            double w = tails ? 2*wg_sigmoid(dims*log(sigma) -
                       .5*norm*scale*scale*(1-1/(sigma*sigma))) : 1;
            weights[i+j] = weights[i+j+1] = w;
            weight_sum += 2*w;
            double *row = rows+(i+j)*k;
            for (int c = 0; c < k; ++c) {
                row[c] = exp(scale*(logits[c]-hi));
                row[k+c] = exp(scale*(lo-logits[c]));
            }
        }
    }
    for (int i = 0; i < n; ++i) weights[i] /= weight_sum;
}

/* Adjust columns to the requested marginal masses and normalize rows to
   conditional probabilities. Multipliers are exp(intercept), up to a common
   factor. Use the same integration nodes for every iteration. */
static int solve(const double *rows, int n, int k, const double *target, double *out) {
    double w[MAX_CLASSES], *mass = out+k;
    const double *weights = rows+n*k;
    memcpy(w, target, (size_t)k*sizeof(double));
    for (int pass = 0; pass < 1024; ++pass) {
        memset(mass, 0, (size_t)k*sizeof(double));
        double risk = 0;
        for (int i = 0; i < n; ++i) {
            const double *row = rows+i*k;
            double sum = 0, best = 0;
            for (int c = 0; c < k; ++c) {
                double v = row[c]*w[c];
                sum += v;
                if (v > best) best = v;
            }
            if (!(sum > 0 && isfinite(sum))) return wg_fail("Unrepresentable class calibration");
            risk += weights[i]*((sum-best)/sum);
            double factor = weights[i]/sum;
            for (int c = 0; c < k; ++c) mass[c] += row[c]*w[c]*factor;
        }
        double error = 0;
        for (int c = 0; c < k; ++c) {
            if (!(mass[c] > 0)) return wg_fail("Unrepresentable class prevalence");
            error = fmax(error, fabs(mass[c]/target[c]-1));
        }
        if (error <= 1e-10) {
            for (int c = 0; c < k; ++c) out[c] = log(w[c])-log(w[0]);
            out[2*k+1] = risk;
            return 1;
        }
        for (int c = 0; c < k; ++c) w[c] *= target[c]/mass[c];
    }
    return wg_fail("Class prevalence calibration did not converge");
}

int wg_multiclass(wg_process *g, const double *target, double sd) {
    int k = g->classes;
    if (g->kind != WG_CLASSIFICATION || k < 3 || !(sd >= 0 && sd <= 16))
        return wg_fail("Expected multiclass classification and strength in [0,16]");
    double sum = 0, largest = 0, smallest = 1;
    for (int c = 0; c < k; ++c) {
        if (!(target[c] >= 1e-6 && target[c] < 1))
            return wg_fail("Class probabilities must be in [1e-6,1)");
        sum += target[c];
        largest = fmax(largest, target[c]);
        smallest = fmin(smallest, target[c]);
    }
    if (fabs(sum-1) > 1e-12) return wg_fail("Class probabilities must sum to one");
    g->multi = calloc((size_t)(2*k+2), sizeof(double));
    if (!g->multi) return wg_fail("Allocation failed");
    g->multi[2*k] = sd;
    if (sd == 0) {
        memset(g->parameters, 0, (size_t)g->count*sizeof(double));
        for (int c = 0; c < k; ++c) {
            g->multi[c] = log(target[c])-log(target[0]);
            g->multi[k+c] = target[c]/sum;
        }
        g->multi[2*k+1] = 1-largest/sum;
        return 1;
    }
    int width = g->informative < k ? g->informative : k-1;
    int n = k <= 8 ? 65536 : k <= 32 ? 32768 : 16384;
    double *a = malloc((size_t)(k-1)*width*sizeof(double));
    int tails = smallest < .005 && sd > 1;
    if (tails && k <= 16) n *= 2;
    double *rows = malloc((size_t)n*(k+1)*sizeof(double));
    double shared[MAX_CLASSES] = {0};
    int ok = 0;
    if (!a || !rows) wg_fail("Allocation failed");
    else if (contrasts(g, sd, a, shared)) {
        scores(rows, n, k, width, a, shared, tails);
        ok = solve(rows, n, k, target, g->multi);
    }
    free(a);
    free(rows);
    return ok;
}
