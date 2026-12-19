/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_process.h"

const double *wg_feature_order(const wg_process *g) { return g ? g->order : NULL; }
const double *wg_calibration(const wg_process *g) {
    return g && g->calibration[0] ? g->calibration : NULL;
}
const double *wg_balance(const wg_process *g) {
    if (!g) return NULL;
    return g->multi ? g->multi : g->balance[2] ? g->balance : NULL;
}

/* The logit contrast of the two linear scores is normal. Integrate over a
   standard normal on [-10,10], splitting the Bayes loss at its kink. */
static double logistic_integral(double a, double b, double intercept, double sd, int panels) {
    if (b <= a) return 0;
    double step = (b-a)/panels, sum = 0;
    for (int j = 0; j <= panels; ++j) {
        double x = a+j*step;
        int w = j == 0 || j == panels ? 1 : (j%2 ? 4 : 2);
        sum += w*exp(-.5*x*x)*wg_sigmoid(intercept+sd*x);
    }
    return sum*step/(3*sqrt(2*PI));
}

static int balance(wg_process *g, double target, double sd) {
    if (g->kind != WG_CLASSIFICATION || g->classes != 2 ||
        !(target >= 1e-6 && target <= 1-1e-6) || !(sd >= 0 && sd <= 16))
        return wg_fail("Expected binary classification, prevalence in [1e-6,1-1e-6] and strength in [0,16]");
    double sum = 0, squares = 0, rho = g->config[5];
    for (int j = 0; j < g->informative; ++j) {
        double d = g->parameters[g->p+j]-g->parameters[j];
        sum += d;
        squares += d*d;
    }
    double scale = sqrt((1-rho)*squares+rho*sum*sum);
    if (!(scale > 0)) return wg_fail("Degenerate class contrast");
    for (int j = 0; j < g->count; ++j) g->parameters[j] *= sd/scale;
    /* Solve the smaller tail to avoid cancellation for rare negatives. */
    double tail = fmin(target, 1-target);
    if (sd == 0) {
        g->balance[0] = log(target)-log1p(-target);
        g->balance[1] = 0;
        g->balance[2] = target;
        g->balance[3] = tail;
        return 1;
    }
    double lo = -200, hi = 0;
    for (int j = 0; target != .5 && j < 52; ++j) {
        double b = (lo+hi)/2;
        if (logistic_integral(-10, 10, b, sd, 2048) < tail) lo = b;
        else hi = b;
    }
    double b = target == .5 ? 0 : (hi+lo)/2;
    if (target > .5) b = -b;
    double split = fmax(-10, fmin(10, -b/sd));
    g->balance[0] = b;
    g->balance[1] = sd;
    g->balance[2] = b == 0 ? .5 : logistic_integral(-10, 10, b, sd, 2048);
    /* At the split the integrand can have a steep one-sided derivative. */
    double risk = logistic_integral(-10, split, b, sd, 16384) +
                  logistic_integral(split, 10, -b, -sd, 16384);
    /* A constant majority prediction bounds the risk even when the two
       quadratures differ by a few ulps for a nearly constant classifier. */
    g->balance[3] = fmin(risk, fmin(g->balance[2], 1-g->balance[2]));
    return 1;
}

/* E[Var(Y|X)] = baseline_sd² E[(1+slope |X0|)²]. Compute this expectation
   under the process law, before any training or evaluation rows exist. */
static int calibrate(wg_process *g, int mode, double target) {
    if (!isfinite(target) || target <= 0 || (mode == 1 && target > 1) || g->config[4])
        return wg_fail("Expected R² in (0,1] or positive SNR without explicit noise");
    double signal, abs_mean, second;
    if (g->kind == WG_REGRESSION) {
        double sum = 0, squares = 0, rho = g->config[5];
        for (int j = 0; j < g->informative; ++j) {
            double b = g->parameters[j];
            sum += b;
            squares += b*b;
        }
        /* Centered Gaussian third moments vanish. Var(X0 X1) = 1+rho². */
        signal = (1-rho)*squares + rho*sum*sum + g->interaction*g->interaction*(1+rho*rho);
        abs_mean = sqrt(2/PI);
        second = 1;
    } else if (g->kind <= WG_FRIEDMAN3) {
        /* Quadrature over the fixed independent uniform domains, reproduced
           independently in the calibration tests. */
        const double variances[] = {23.826463771381, 143595.091828514, .10023814306959};
        signal = variances[g->kind];
        double range = g->kind == WG_FRIEDMAN1 ? 1 : 100;
        abs_mean = range/2;
        second = range*range/3;
    } else if (g->kind == WG_PEAK) {
        /* Radius uniform on [0,3], direction uniform on the unit sphere. */
        double mean = 25*sqrt(PI/2)*erf(3/sqrt(2.0))/3;
        signal = 625*sqrt(PI)*erf(3)/6-mean*mean;
        abs_mean = 1.5*exp(lgamma(.5*g->p)-lgamma(.5*(g->p+1)))/sqrt(PI);
        second = 3.0/g->p;
    } else return wg_fail("Calibration requires a response-noise regression");
    double noise = signal*(mode == 1 ? 1-target : 1)/target;
    double slope = g->noise_slope;
    double sd = sqrt(noise/(1+2*slope*abs_mean+slope*slope*second));
    if (!(signal > 0) || !(sd <= 1e6) || (sd == 0 && !(mode == 1 && target == 1)))
        return wg_fail("Requested calibration is outside the noise range");
    g->config[4] = sd;
    g->calibration[0] = signal;
    g->calibration[1] = noise;
    g->calibration[2] = sd;
    return 1;
}

static int shuffle_columns(wg_process *g, uint32_t seed) {
    int p = g->p;
    g->order = malloc((size_t)p*sizeof(double));
    if (!g->order) return wg_fail("Allocation failed");
    rng r = seeded(seed ^ UINT32_C(0xb4719a5d));
    for (int j = 0; j < p; ++j) g->order[j] = j;
    for (int j = p-1; j > 0; --j) {
        int i = (int)bounded(&r, (uint32_t)j+1);
        double t = g->order[j]; g->order[j] = g->order[i]; g->order[i] = t;
    }
    if (!g->count) return 1;
    g->display_parameters = malloc((size_t)g->count*sizeof(double));
    if (!g->display_parameters) return wg_fail("Allocation failed");
    for (int i = 0; i < g->count; i += p)
        for (int j = 0; j < p; ++j)
            g->display_parameters[i+j] = g->parameters[i+(int)g->order[j]];
    return 1;
}

static int set_transition(wg_process *g, const double *a, int length) {
    int k = g->classes;
    if (!k || length != k*k) return wg_fail("Expected a square class transition matrix");
    g->transition = malloc((size_t)length*sizeof(double));
    if (!g->transition) return wg_fail("Allocation failed");
    for (int i = 0; i < length; i += k) {
        double sum = 0;
        for (int j = i; j < i+k; ++j) {
            if (!(a[j] >= 0 && a[j] <= 1)) return wg_fail("Invalid transition probability");
            sum += a[j];
        }
        if (fabs(sum-1) > 1e-12) return wg_fail("Each transition row must sum to one");
        for (int j = i; j < i+k; ++j) g->transition[j] = a[j]/sum;
    }
    return 1;
}

wg_process *wg_new_controlled(const double *config, int32_t sampling, int32_t distribution,
    double slope, double intercept, double interaction, const double *weights, int32_t count,
    double df, const double *controls, int32_t length) {
    if (!controls || length < 3 || !integer(controls[0], -1, UINT32_MAX) ||
        !integer(controls[1], 0, 4) || (!controls[1] && controls[2] != 0) ||
        (controls[1] == 3 && length < 4)) {
        wg_fail("Invalid generator controls");
        return NULL;
    }
    wg_process *g = wg_new_extended(config, sampling, distribution, slope, intercept,
                                     interaction, weights, count, df);
    if (!g) return NULL;
    int start = controls[1] == 3 ? 4 : 3;
    if (controls[1] == 4) {
        start = 3+g->classes;
        if (length < start) {
            wg_fail("Missing class probabilities");
            wg_free(g);
            return NULL;
        }
    }
    if ((controls[1] == 4 && !wg_multiclass(g, controls+3, controls[2])) ||
        (controls[1] == 3 && !balance(g, controls[2], controls[3])) ||
        (start == 3 && controls[1] && !calibrate(g, (int)controls[1], controls[2])) ||
        (controls[0] >= 0 && !shuffle_columns(g, (uint32_t)controls[0])) ||
        (length > start && !set_transition(g, controls+start, length-start))) {
        wg_free(g);
        return NULL;
    }
    return g;
}

void wg_observed_probabilities(const wg_process *g, const double *original, double *out) {
    int k = g->classes;
    for (int j = 0; j < k; ++j) {
        double sum = 0;
        for (int i = 0; i < k; ++i) sum += original[i]*g->transition[i*k+j];
        out[j] = sum;
    }
}

/* Apply after the existing row shuffle so clean and corrupted runs align
   exactly even when the underlying class sampler has fixed quotas. */
void wg_apply_controls(const wg_process *g, wg_dataset *d, uint32_t seed, int keyed, uint32_t offset) {
    int n = d->rows, p = g->p, k = g->classes;
    if (g->order) {
        double row[MAX_FEATURES];
        for (int i = 0; i < n; ++i) {
            double *x = d->values + (size_t)i*p;
            memcpy(row, x, (size_t)p*sizeof(double));
            for (int j = 0; j < p; ++j) x[j] = row[(int)g->order[j]];
        }
    }
    if (!g->transition) return;
    double *y = d->values + (size_t)n*p, *probs = y+2*n;
    double *original = probs+(size_t)n*d->classes;
    rng r = seeded(seed ^ UINT32_C(0x578ca19d));
    for (int i = 0; i < n; ++i) {
        if (keyed) r = row_rng(seed, offset+(uint32_t)i, UINT64_C(0xb8a218735a1f96ab));
        original[i] = y[i];
        const double *a = g->transition+(int)y[i]*k;
        double u = uniform(&r), mass = 0;
        for (int j = 0; j < k; ++j) {
            mass += a[j];
            if (u < mass) { y[i] = j; break; }
        }
        if (d->classes) {
            double *row = probs+(size_t)i*k, *raw = original+n+(size_t)i*k;
            memcpy(raw, row, (size_t)k*sizeof(double));
            wg_observed_probabilities(g, raw, row);
        }
    }
}
