/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_process.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static _Thread_local char error_message[192];
const char *wg_error(void) { return error_message; }
int wg_fail(const char *message) {
    snprintf(error_message, sizeof(error_message), "%s", message);
    return 0;
}
static int is_regression(int k) { return k <= WG_FRIEDMAN3 || k == WG_PEAK || k == WG_REGRESSION || k == WG_SWISS_ROLL; }
static int has_mean(int k) { return k <= WG_FRIEDMAN3 || k == WG_PEAK || k == WG_REGRESSION; }
static int is_mixture(int k) {
    return k == WG_MOONS || k == WG_SPIRALS || k == WG_RINGNORM || k == WG_CIRCLES || k == WG_BLOBS ||
           k == WG_TWONORM || k == WG_THREENORM || k == WG_WAVEFORM;
}
static int has_probabilities(const wg_process *g) {
    return g->kind == WG_CLASSIFICATION || (g->sampling &&
        (g->kind == WG_RINGNORM || g->kind == WG_BLOBS || g->kind == WG_TWONORM || g->kind == WG_THREENORM));
}
int wg_defaults(int kind, double *c) {
    if (!c || kind < WG_FRIEDMAN1 || kind > WG_WAVEFORM) return wg_fail("Unknown generator");
    const double defaults[CONFIG_SIZE] = {0, 10, 5, 2, 0, 0, 1, 3, 1, 0};
    memcpy(c, defaults, sizeof(defaults));
    c[0] = kind;
    if (kind == WG_FRIEDMAN2 || kind == WG_FRIEDMAN3) c[1] = 4;
    if (kind == WG_MOONS || kind == WG_SPIRALS || kind == WG_CIRCLES) c[1] = 2;
    if (kind == WG_RINGNORM || kind == WG_TWONORM || kind == WG_THREENORM) c[1] = 20;
    if (kind == WG_SWISS_ROLL) c[1] = 3;
    if (kind == WG_WAVEFORM) c[1] = 21;
    if (kind == WG_BLOBS || kind == WG_WAVEFORM) c[3] = 3;
    return 1;
}
wg_process *wg_new(const double *c) {
    error_message[0] = 0;
    if (!c) { wg_fail("Missing configuration"); return NULL; }
    for (int j = 0; j < CONFIG_SIZE; ++j) {
        if (!isfinite(c[j])) { wg_fail("Parameters must be finite"); return NULL; }
    }
    if (!integer(c[0], WG_FRIEDMAN1, WG_WAVEFORM) || !integer(c[1], 1, MAX_FEATURES) ||
        !integer(c[2], 1, MAX_FEATURES) || !integer(c[3], 2, MAX_CLASSES) ||
        !integer(c[9], 0, 4294967295.0)) {
        wg_fail("Invalid generator, dimension, class count or uint32 seed"); return NULL;
    }
    int k = (int)c[0], p = (int)c[1], inf = (int)c[2], classes = (int)c[3];
    if ((k == WG_FRIEDMAN1 && p < 5) || ((k == WG_FRIEDMAN2 || k == WG_FRIEDMAN3) && p != 4) ||
        (k == WG_HASTIE && p != 10) || ((k == WG_MOONS || k == WG_SPIRALS || k == WG_CIRCLES) && p != 2) ||
        (k == WG_XOR && p < 2) || (k == WG_SWISS_ROLL && p != 3) || (k == WG_WAVEFORM && p != 21) ||
        ((k == WG_REGRESSION || k == WG_CLASSIFICATION) && inf > p)) {
        wg_fail("Feature count is incompatible with this generator"); return NULL;
    }
    if (c[4] < 0 || c[4] > 1e6 || c[5] < 0 || c[5] >= 1 ||
        c[6] <= 0 || c[6] > 1e6 || c[7] < 0 || c[7] > 1e6 ||
        c[8] <= 0 || c[8] > 1e6) {
        wg_fail("Invalid noise, correlation, clusterStd, separation or cycles"); return NULL;
    }
    if ((k != WG_REGRESSION && k != WG_CLASSIFICATION && c[5] != 0) ||
        (k == WG_CLASSIFICATION && c[4] != 0)) {
        wg_fail("Correlation requires regression/classification; classification uses intrinsic label noise"); return NULL;
    }
    if (!is_regression(k) && k != WG_BLOBS && k != WG_CLASSIFICATION &&
        classes != (k == WG_WAVEFORM ? 3 : 2)) {
        wg_fail("This generator has a fixed class count"); return NULL;
    }
    /* Resolved recipes contain every default. Nondefault irrelevant settings
       are errors, so replay is accepted without silently ignoring user intent. */
    if ((k != WG_REGRESSION && k != WG_CLASSIFICATION && c[2] != 5) ||
        (is_regression(k) && c[3] != 2) ||
        (k != WG_BLOBS && (c[6] != 1 || c[7] != 3)) ||
        (k != WG_SPIRALS && c[8] != 1)) {
        wg_fail("Parameter is not supported by this generator"); return NULL;
    }
    wg_process *g = calloc(1, sizeof(*g));
    if (!g) { wg_fail("Allocation failed"); return NULL; }
    memcpy(g->config, c, CONFIG_SIZE * sizeof(double));
    g->kind = k; g->p = p; g->informative = inf;
    g->classes = is_regression(k) ? 0 : classes;
    g->count = (k == WG_REGRESSION) ? p : ((k == WG_BLOBS || k == WG_CLASSIFICATION) ? p * classes : 0);
    if (g->count) {
        g->parameters = calloc((size_t)g->count, sizeof(double));
        if (!g->parameters) { wg_free(g); wg_fail("Allocation failed"); return NULL; }
        rng r = seeded((uint32_t)c[9]);
        for (int j = 0; j < g->count; ++j) {
            if (k == WG_BLOBS) g->parameters[j] = c[7] * normal(&r);
            else if (j % p < inf) g->parameters[j] = normal(&r) / sqrt((double)inf);
        }
    }
    return g;
}
wg_process *wg_new_extended(const double *config, int32_t sampling,
    int32_t distribution, double slope, double intercept, double interaction,
    const double *weights, int32_t weight_count, double noise_df) {
    wg_process *g = wg_new(config);
    if (!g) return NULL;
    if ((sampling != 0 && sampling != 1) || distribution < 0 || distribution > 4 ||
        !isfinite(noise_df) || noise_df <= 2 || noise_df > 1000 ||
        (distribution != 4 && noise_df != 5) ||
        !isfinite(slope) || slope < 0 || slope > 1e6 ||
        !isfinite(intercept) || fabs(intercept) > 1e6 ||
        !isfinite(interaction) || fabs(interaction) > 1e6 ||
        weight_count < 0 || (weight_count && !weights)) {
        wg_fail("Invalid extended generator options"); goto invalid;
    }
    if ((sampling && !is_mixture(g->kind)) ||
        ((distribution || slope) && !has_mean(g->kind)) ||
        ((intercept || interaction) && g->kind != WG_REGRESSION) ||
        (interaction && g->informative < 2) ||
        (weight_count && (!sampling || !is_mixture(g->kind)))) {
        wg_fail("Extended option is not supported by this generator"); goto invalid;
    }
    if (weight_count) {
        if (weight_count != g->classes) {
            wg_fail("classWeights must match the number of classes"); goto invalid;
        }
        double maximum = 0, sum = 0;
        for (int c = 0; c < weight_count; ++c) {
            if (!isfinite(weights[c]) || weights[c] < 0) {
                wg_fail("classWeights must be finite and nonnegative"); goto invalid;
            }
            maximum = fmax(maximum, weights[c]);
        }
        if (maximum == 0) { wg_fail("classWeights must have positive mass"); goto invalid; }
        g->class_weights = calloc((size_t)weight_count, sizeof(double));
        if (!g->class_weights) { wg_fail("Allocation failed"); goto invalid; }
        /* Normalize through the largest weight to avoid overflowing the sum. */
        for (int c = 0; c < weight_count; ++c) sum += weights[c]/maximum;
        for (int c = 0; c < weight_count; ++c)
            g->class_weights[c] = (weights[c]/maximum)/sum;
    }
    g->sampling = sampling;
    g->noise_distribution = distribution;
    g->noise_df = noise_df;
    g->noise_slope = slope;
    g->intercept = intercept;
    g->interaction = interaction;
    return g;
invalid:
    wg_free(g);
    return NULL;
}
void wg_free(wg_process *g) {
    if (!g) return;
    free(g->parameters);
    free(g->class_weights);
    free(g->multi);
    free(g->order);
    free(g->display_parameters);
    free(g->transition);
    free(g);
}
int32_t wg_cols(const wg_process *g) { return g ? g->p : 0; }
int32_t wg_classes(const wg_process *g) { return g ? g->classes : 0; }
const double *wg_parameters(const wg_process *g) { return g ? (g->order ? g->display_parameters : g->parameters) : NULL; }
int32_t wg_parameter_count(const wg_process *g) { return g ? g->count : 0; }
double wg_friedman(int k, const double *x) {
    if (!x) return NAN;
    if (k == WG_FRIEDMAN1) return 10 * sin(PI*x[0]*x[1]) + 20*(x[2]-.5)*(x[2]-.5) + 10*x[3] + 5*x[4];
    double numerator = x[1]*x[2] - 1/(x[1]*x[3]);
    if (k == WG_FRIEDMAN2) return hypot(x[0], numerator);
    if (k == WG_FRIEDMAN3) return atan(numerator/x[0]);
    return NAN;
}
static double response_mean(const wg_process *g, const double *x) {
    if (g->kind <= WG_FRIEDMAN3) {
        if (g->kind != WG_FRIEDMAN1 && (x[1] == 0 || x[3] == 0 || (g->kind == WG_FRIEDMAN3 && x[0] == 0))) return NAN;
        return wg_friedman(g->kind, x);
    }
    double value = 0;
    if (g->kind == WG_PEAK) {
        for (int j = 0; j < g->p; ++j) value += x[j]*x[j];
        return 25*exp(-0.5*value);
    }
    for (int j = 0; j < g->p; ++j) value += x[j]*g->parameters[j];
    /* Preserve version1 accumulation, including the signed zero case. */
    if (g->intercept) value += g->intercept;
    if (g->interaction) value += g->interaction*x[0]*x[1];
    return value;
}
static double response_scale(const wg_process *g, const double *x) {
    if (!g->config[4]) return 0;
    return g->config[4]*(1 + g->noise_slope*fabs(x[0]));
}
static double normal_log_tail(double x) {
    if (x < 26) return log(.5*erfc(x/sqrt(2.0)));
    /* Mills-ratio asymptotic series. At x>=26 the first omitted term after
       12 terms is <1e-22; log space preserves subnormal input probabilities. */
    double sum = 1, term = 1;
    for (int k = 1; k <= 12; ++k) {
        term *= -(2*k-1)/(x*x);
        sum += term;
    }
    return -.5*x*x-log(x)-.5*log(2*PI)+log(sum);
}
static double noise_quantile(int distribution, double u, double df) {
    if (distribution == 4) return wg_student_quantile(u, df);
    if (distribution == 1)
        return (u < .5 ? log(2*u) : -log(2*(1-u)))/sqrt(2.0);
    if (distribution == 2) return (log(u)-log1p(-u))*sqrt(3.0)/PI;
    if (distribution == 3) return -log1p(-u)-1;
    return wg_normal_quantile(u);
}
double wg_normal_quantile(double u) {
    if (u == .5) return 0;
    /* Invert the smaller normal tail in log space, avoiding 1-CDF cancellation.
       40 SD covers every positive representable double probability. */
    double target = log(u < .5 ? u : 1-u), lo = 0, hi = 40;
    for (int i = 0; i < 64; ++i) {
        double mid = (lo+hi)/2;
        if (normal_log_tail(mid) > target) lo = mid;
        else hi = mid;
    }
    return (u < .5 ? -1 : 1)*(lo+hi)/2;
}
double wg_bayes_center(double error, int32_t p) {
    if (!(error > 0 && error <= .5) || p < 1 || p > 128) {
        wg_fail("Expected Bayes error in (0, 0.5] and 1..128 features");
        return NAN;
    }
    /* Projecting onto the unit diagonal gives means +/-sqrt(p)*m and SD 1. */
    return -noise_quantile(0, error, 0) / sqrt((double)p);
}
static double normal_log_density(const wg_process *g, const double *x, int label, int sign) {
    double intrinsic_sd = g->kind == WG_BLOBS ? g->config[6] : (g->kind == WG_RINGNORM && label ? 2 : 1);
    double sd = hypot(intrinsic_sd, g->config[4]), distance = 0;
    for (int j = 0; j < g->p; ++j) {
        double center;
        if (g->kind == WG_BLOBS) center = g->parameters[label*g->p+j];
        else if (g->kind == WG_RINGNORM) center = label ? 0 : 1/sqrt((double)g->p);
        else if (g->kind == WG_TWONORM) center = (label ? 2 : -2)/sqrt((double)g->p);
        else center = (label ? (j%2 ? -2 : 2) : 2*sign)/sqrt((double)g->p);
        double z = (x[j]-center)/sd;
        distance += z*z;
    }
    return -g->p*log(sd)-0.5*distance;
}
static int response_probabilities(const wg_process *g, const double *x, double *result) {
    double maximum = -INFINITY, sum = 0;
    for (int c = 0; c < g->classes; ++c) {
        if (g->kind == WG_CLASSIFICATION) {
            result[c] = 0;
            for (int j = 0; j < g->p; ++j) result[c] += x[j]*g->parameters[c*g->p+j];
            if (g->multi) result[c] += g->multi[c];
            else if (c == 1 && g->balance[2]) result[c] += g->balance[0];
            if (!isfinite(result[c])) return wg_fail("Truth calculation overflow");
        } else {
            double prior = g->class_weights ? g->class_weights[c] : 1.0/g->classes;
            double density = normal_log_density(g, x, c, 1);
            if (g->kind == WG_THREENORM && c == 0) {
                double other = normal_log_density(g, x, c, -1), hi = fmax(density, other);
                if (isfinite(hi)) density = hi+log(exp(density-hi)+exp(other-hi))-log(2.0);
            }
            result[c] = prior ? log(prior)+density : -INFINITY;
        }
        maximum = fmax(maximum, result[c]);
    }
    if (!isfinite(maximum)) return wg_fail("Truth calculation overflow");
    for (int c = 0; c < g->classes; ++c) { result[c] = exp(result[c]-maximum); sum += result[c]; }
    for (int c = 0; c < g->classes; ++c) result[c] /= sum;
    return 1;
}
int wg_evaluate(const wg_process *g, const double *x, int32_t rows, int32_t cols,
    int32_t operation, const double *levels, int32_t level_count, double *out) {
    error_message[0] = 0;
    if (!g || !x || !out || rows < 1 || cols != g->p || operation < 0 || operation > 4)
        return wg_fail("Invalid truth query shape or operation");
    int probability = operation == 1 || operation == 4;
    if (probability ? !has_probabilities(g) : !has_mean(g->kind))
        return wg_fail("Truth query is not supported by this generator");
    if ((operation == 2 && (!levels || level_count < 1 || level_count > 1024)) ||
        (operation != 2 && level_count != 0)) return wg_fail("Invalid quantile levels");
    int width = probability ? g->classes : (operation == 2 ? level_count : 1);
    if ((size_t)rows > MAX_BYTES/sizeof(double)/(size_t)cols ||
        (size_t)rows > MAX_BYTES/sizeof(double)/(size_t)width)
        return wg_fail("Truth query exceeds 256 MiB allocation limit");
    for (size_t i = 0; i < (size_t)rows*cols; ++i)
        if (!isfinite(x[i])) return wg_fail("Truth inputs must be finite");
    double quantiles[1024], original[MAX_FEATURES];
    for (int l = 0; l < level_count; ++l) {
        if (!isfinite(levels[l]) || levels[l] <= 0 || levels[l] >= 1)
            return wg_fail("Quantile levels must be strictly between 0 and 1");
        quantiles[l] = noise_quantile(g->noise_distribution, levels[l], g->noise_df);
    }
    for (int i = 0; i < rows; ++i) {
        const double *row = x + (size_t)i*cols;
        double *result = out + (size_t)i*width;
        if (g->order) {
            for (int j = 0; j < cols; ++j) original[(int)g->order[j]] = row[j];
            row = original;
        }
        if (probability) {
            double scratch[MAX_CLASSES];
            double *raw = operation == 1 && g->transition ? scratch : result;
            if (!response_probabilities(g, row, raw)) return 0;
            if (raw != result) wg_observed_probabilities(g, raw, result);
        } else {
            double mean = operation == 3 ? 0 : response_mean(g, row);
            double scale = operation == 0 ? 0 : response_scale(g, row);
            if (!isfinite(mean) || !isfinite(scale)) return wg_fail("Undefined or overflowing truth calculation");
            for (int l = 0; l < width; ++l) {
                result[l] = operation == 3 ? scale : mean + (operation == 2 ? scale*quantiles[l] : 0);
                if (!isfinite(result[l])) return wg_fail("Truth calculation overflow");
            }
        }
    }
    return 1;
}
static wg_dataset *sample_rows(const wg_process *g, int32_t n, uint32_t seed,
                               int keyed, uint32_t offset) {
    error_message[0] = 0;
    if (!g || n < 1) { wg_fail("Rows must be positive"); return NULL; }
    if ((uint64_t)offset+(uint32_t)n > UINT64_C(4294967296)) {
        wg_fail("Row range exceeds uint32"); return NULL;
    }
    int p = g->p, k = g->kind, prob_cols = has_probabilities(g) ? g->classes : 0;
    size_t width = (size_t)p + 2 + (size_t)prob_cols;
    if (g->transition) width += 1 + (size_t)prob_cols;
    if ((size_t)n > MAX_BYTES / sizeof(double) / width) {
        wg_fail("Dataset exceeds 256 MiB allocation limit"); return NULL;
    }
    wg_dataset *d = calloc(1, sizeof(*d));
    if (!d) { wg_fail("Allocation failed"); return NULL; }
    d->values = calloc((size_t)n * width, sizeof(double));
    if (!d->values) { free(d); wg_fail("Allocation failed"); return NULL; }
    d->rows = n; d->cols = p; d->classes = prob_cols; d->transition = g->transition != NULL;
    double *y = d->values + (size_t)n*p, *clean = y + n, *probs = clean + n;
    /* Preserve legacy finite draws. Keyed draws restart each row, so appended
       nuisance columns cannot advance the next row or its label stream. */
    rng rx = seeded(seed), re = seeded(seed ^ UINT32_C(0xa511e9b3));
    rng rs = seeded(seed ^ UINT32_C(0x63d83595));
    rng labels = seeded(seed ^ UINT32_C(0x9e3779b9));
    int permutation[MAX_CLASSES], blocks = keyed && is_mixture(k) && !g->sampling;
    double noise = g->config[4];
    for (int i = 0; i < n; ++i) {
        if (keyed) {
            uint32_t row = offset+(uint32_t)i;
            rx = row_rng(seed, row, UINT64_C(0xbed0c11af8473b23));
            re = row_rng(seed, row, UINT64_C(0x740bd09ca55309ac));
            labels = row_rng(seed, row, UINT64_C(0x4c049ed5482c7d67));
        }
        double *x = d->values + (size_t)i*p;
        int label = g->classes ? (int)((int64_t)i * g->classes / n) : 0;
        if (blocks) {
            /* A permutation per complete block balances every prefix. Recreate
               the first block even when a chunk starts in its interior. */
            uint32_t row = offset+(uint32_t)i;
            int pos = (int)(row%(uint32_t)g->classes);
            if (!i || !pos) {
                rng order = row_rng(seed, row/(uint32_t)g->classes, UINT64_C(0xca842bf9065de031));
                for (int c = 0; c < g->classes; ++c) {
                    int j = (int)bounded(&order, (uint32_t)c+1);
                    if (c != j) permutation[c] = permutation[j];
                    permutation[j] = c;
                }
            }
            label = permutation[pos];
        } else if (g->sampling) {
            double u = uniform(&labels), cumulative = 0;
            label = g->classes-1;
            for (int c = 0; c < g->classes; ++c) {
                cumulative += g->class_weights ? g->class_weights[c] : 1.0/g->classes;
                if (u < cumulative) { label = c; break; }
            }
        }
        if (k <= WG_FRIEDMAN3) {
            for (int j = 0; j < p; ++j) x[j] = uniform(&rx);
            if (k != WG_FRIEDMAN1) { x[0] *= 100; x[1] = 40*PI + 520*PI*x[1]; x[3] = 1+10*x[3]; }
            clean[i] = wg_friedman(k, x);
        } else if (k == WG_MOONS || k == WG_SPIRALS || k == WG_CIRCLES) {
            double u = uniform(&rx), angle = (k == WG_MOONS ? PI : 2*PI)*u;
            if (k == WG_MOONS) {
                x[0] = label ? 1-cos(angle) : cos(angle);
                x[1] = label ? .5-sin(angle) : sin(angle);
            } else if (k == WG_CIRCLES) {
                double radius = label ? .5 : 1;
                x[0] = radius*cos(angle); x[1] = radius*sin(angle);
            } else {
                angle *= g->config[8];
                double radius = (1+2*u*g->config[8])/3;
                x[0] = radius*cos(angle)*(label ? -1 : 1);
                x[1] = radius*sin(angle)*(label ? -1 : 1);
            }
            clean[i] = label;
        } else if (k == WG_SWISS_ROLL) {
            double t = 1.5*PI*(1+2*uniform(&rx));
            x[0] = t*cos(t); x[1] = 21*uniform(&rx); x[2] = t*sin(t);
            clean[i] = t;
        } else if (k == WG_WAVEFORM) {
            double u = uniform(&rx);
            const int shifts[3][2] = {{0, 8}, {0, 4}, {4, 8}};
            for (int j = 0; j < p; ++j) {
                double a = fmax(0, 6-fabs((double)j-6-shifts[label][0]));
                double b = fmax(0, 6-fabs((double)j-6-shifts[label][1]));
                x[j] = u*a + (1-u)*b + normal(&rx);
            }
            clean[i] = label;
        } else {
            double shared = (k == WG_REGRESSION || k == WG_CLASSIFICATION) ? normal(&rx) : 0;
            int mixture_sign = k == WG_THREENORM ? (uniform(&rx) < .5 ? -1 : 1) : 0;
            double norm = 0;
            for (int j = 0; j < p; ++j) {
                double v = normal(&rx);
                if (k == WG_BLOBS) v = g->parameters[label*p+j] + g->config[6]*v;
                if (k == WG_RINGNORM) v = label ? 2*v : v+1/sqrt((double)p);
                if (k == WG_TWONORM) v += (label ? 2 : -2)/sqrt((double)p);
                if (k == WG_THREENORM) {
                    /* The mixture sign is per observation, not per coordinate. */
                    v += (label ? (j%2 ? -2 : 2) : 2*mixture_sign)/sqrt((double)p);
                }
                if (k == WG_REGRESSION || k == WG_CLASSIFICATION) v = sqrt(g->config[5])*shared + sqrt(1-g->config[5])*v;
                x[j] = v;
                norm += v*v;
            }
            if (k == WG_HASTIE) clean[i] = norm > 9.34;
            else if (k == WG_PEAK) {
                double radius = 3*uniform(&rx);
                for (int j = 0; j < p; ++j) x[j] *= radius/sqrt(norm);
                clean[i] = 25*exp(-.5*radius*radius);
            } else if (k == WG_XOR) clean[i] = (x[0] > 0) != (x[1] > 0);
            else if (k == WG_REGRESSION) {
                clean[i] = response_mean(g, x);
            } else if (k == WG_CLASSIFICATION) {
                double *pr = probs + (size_t)i*g->classes;
                if (!response_probabilities(g, x, pr)) { wg_data_free(d); return NULL; }
                double u = uniform(&re), cumulative = 0;
                label = g->classes-1;
                for (int c = 0; c < g->classes; ++c) {
                    if (u >= cumulative && u < cumulative+pr[c]) label = c;
                    cumulative += pr[c];
                }
                /* Compare only normalized probabilities. */
                int best = 0;
                for (int c = 1; c < g->classes; ++c) if (pr[c] > pr[best]) best = c;
                clean[i] = best;
            } else clean[i] = label;
        }
        if (k == WG_CLASSIFICATION) y[i] = label;
        else if (has_mean(k)) {
            double z;
            if (g->noise_distribution == 4) {
                z = normal(&re);
                z *= sqrt((g->noise_df-2)/(2*wg_gamma_shape(&re, g->noise_df*.5)));
            } else z = g->noise_distribution ? noise_quantile(g->noise_distribution, uniform(&re), g->noise_df) : normal(&re);
            y[i] = clean[i] + response_scale(g, x)*z;
        }
        else {
            y[i] = clean[i];
            for (int j = 0; j < p; ++j) x[j] += noise*normal(&re);
        }
        if (prob_cols && k != WG_CLASSIFICATION && !response_probabilities(g, x, probs+(size_t)i*prob_cols)) {
            wg_data_free(d); return NULL;
        }
    }
    for (int i = keyed ? 0 : n-1; i > 0; --i) {
        int j = (int)bounded(&rs, (uint32_t)i+1);
        for (int c = 0; c < p; ++c) {
            double t = d->values[(size_t)i*p+c];
            d->values[(size_t)i*p+c] = d->values[(size_t)j*p+c];
            d->values[(size_t)j*p+c] = t;
        }
        double t = y[i]; y[i] = y[j]; y[j] = t;
        t = clean[i]; clean[i] = clean[j]; clean[j] = t;
        for (int c = 0; c < prob_cols; ++c) {
            t = probs[(size_t)i*prob_cols+c];
            probs[(size_t)i*prob_cols+c] = probs[(size_t)j*prob_cols+c];
            probs[(size_t)j*prob_cols+c] = t;
        }
    }
    if (g->order || g->transition) wg_apply_controls(g, d, seed, keyed, offset);
    return d;
}
wg_dataset *wg_sample(const wg_process *g, int32_t n, uint32_t seed) {
    return sample_rows(g, n, seed, 0, 0);
}
wg_dataset *wg_sample_rows(const wg_process *g, int32_t n, uint32_t seed, uint32_t offset) {
    return sample_rows(g, n, seed, 1, offset);
}
const double *wg_data(const wg_dataset *d, int field) {
    if (!d || field < 0 || field > 5 || (field >= 4 && !d->transition) ||
        ((field == 3 || field == 5) && !d->classes)) return NULL;
    if (!field) return d->values;
    int offset = field <= 3 ? field-1 : 2+d->classes+field-4;
    return d->values + (size_t)d->rows*(d->cols+offset);
}
void wg_data_free(wg_dataset *d) { if (d) { free(d->values); free(d); } }
