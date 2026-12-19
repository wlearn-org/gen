/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_internal.h"
#include "gen_tasks.h"

enum { REVERSAL, THRESHOLD, REGRESSION, COVARIATE };
enum { SLOPE, INTERCEPT_SD, SLOPE_SD, NOISE, VISITS, SUBJECT_SD, TIME_SLOPE,
       EFFECT, HETEROGENEITY, MISSING, DROPOUT, ASSIGNMENT, STUDY_PARAMS };

int wg_benchmark_check(int32_t kind, const double *c, int32_t count) {
    if (!c || (kind == WG_DRIFT && count != 5 && count != 7) ||
        (kind == WG_SEQUENCE && count != 6 && count != 9) ||
        (kind == WG_GROUPED && count != 4) ||
        (kind == WG_LONGITUDINAL && count != STUDY_PARAMS) ||
        kind < WG_DRIFT || kind > WG_LONGITUDINAL)
        return wg_fail("Invalid benchmark configuration size");
    for (int j = 0; j < count; ++j)
        if (!isfinite(c[j]) || fabs(c[j]) > UINT32_MAX)
            return wg_fail("Invalid benchmark parameter");
    switch (kind) {
    case WG_DRIFT:
        if (!integer(c[0], 0, UINT32_MAX) || c[1] < 0 ||
            !integer(c[2], 0, UINT32_MAX))
            return wg_fail("Invalid drift timing");
        if (count == 7 && (!integer(c[3], THRESHOLD, COVARIATE) ||
            (c[3] == THRESHOLD && (c[4] < 0 || c[4] > 20 || c[5] < 0 || c[5] > 20))))
            return wg_fail("Invalid drift kind or thresholds");
        if (c[count-1] < 0 || (c[count-1] > 1 && !(count == 7 && c[3] == REGRESSION)))
            return wg_fail("Invalid flip probability or regression noise");
        break;
    case WG_SEQUENCE:
        if (!integer(c[0], 2, 1048576) || !integer(c[1], 1, 128) ||
            !integer(c[2], 0, c[1]-1) || !integer(c[3], 2, c[0]) || c[5] < 0)
            return wg_fail("Invalid sequence dimensions, channel or noise");
        if (count == 9 && (!integer(c[6], 0, c[0]-c[3]) || (c[6] && c[1] < 2) ||
                           !integer(c[7], 0, 32) || c[8] < 0))
            return wg_fail("Invalid sequence delay or distractors");
        break;
    case WG_GROUPED:
    case WG_LONGITUDINAL:
        if (c[INTERCEPT_SD] < 0 || c[SLOPE_SD] < 0 || c[NOISE] < 0)
            return wg_fail("Expected nonnegative SDs");
        if (kind == WG_LONGITUDINAL && (!integer(c[VISITS], 1, MAX_BYTES/(16*sizeof(double))) ||
            c[SUBJECT_SD] < 0 || c[MISSING] < 0 || c[MISSING] > 1 ||
            c[DROPOUT] < 0 || c[DROPOUT] > 1 || !integer(c[ASSIGNMENT], 0, 1)))
            return wg_fail("Invalid longitudinal design");
        break;
    default: return wg_fail("Unknown benchmark");
    }
    return 1;
}

int wg_drift_sample(const double *c, int32_t n, uint32_t seed, uint32_t offset,
                    double *x, double *out) {
    return wg_drift_extended(c, 5, n, 1, seed, offset, x, out);
}

static double drift_weight(const double *c, uint32_t t) {
    double dt = t-c[0], width = c[1], period = c[2];
    /* Alternate the direction at successive changes. Mirror at the
       midpoint so adjacent sigmoid segments join continuously. */
    int reverse = 0;
    if (period && dt >= 0) {
        reverse = fmod(dt, 2*period) >= period;
        dt = fmod(dt, period);
        dt = fmin(dt, period-dt);
    }
    double w = width ? wg_sigmoid(4*dt/width) : dt >= 0;
    return reverse ? 1-w : w;
}

int wg_drift_extended(const double *c, int32_t count, int32_t n, int32_t cols,
                      uint32_t seed, uint32_t offset, double *x, double *out) {
    if (!wg_benchmark_check(WG_DRIFT, c, count)) return 0;
    int kind = count == 5 ? REVERSAL : (int)c[3];
    if (cols != (kind == THRESHOLD ? 3 : 1) || !x || !out || n < 1 ||
        (size_t)n > MAX_BYTES/((cols+4)*sizeof(double)) ||
        (uint64_t)offset + (uint32_t)n > UINT64_C(4294967296))
        return wg_fail("Invalid drift dimensions or row range");
    for (int i = 0; i < n; ++i) {
        uint32_t t = offset + (uint32_t)i;
        rng r = row_rng(seed, t, UINT64_C(0xb78d43e95c0637e1));
        double w = drift_weight(c, t), p;
        out[3*n+i] = w;
        if (kind == THRESHOLD) {
            for (int j = 0; j < 3; ++j) x[3*i+j] = 10*uniform(&r);
            double sum = x[3*i]+x[3*i+1];
            /* Both concepts have the same X law, so their weights given X
               are the schedule weights. The third input is irrelevant. */
            p = (1-w)*(sum > c[4]) + w*(sum > c[5]);
        } else {
            x[i] = normal(&r);
            if (kind == REGRESSION) {
                double slope = c[4] == c[5] ? c[4] : (1-w)*c[4] + w*c[5];
                out[2*n+i] = slope;
                out[n+i] = slope*x[i];
                out[i] = out[n+i] + c[6]*normal(&r);
                continue;
            }
            if (kind == COVARIATE) {
                x[i] += w*c[5];
                p = wg_sigmoid(c[4]*x[i]);
            } else {
                double base = wg_sigmoid(c[3]*x[i]);
                p = (1-w)*base + w*(1-base);
            }
        }
        double flip = c[count-1];
        int y = uniform(&r) < p;
        out[i] = y ^ (uniform(&r) < flip);
        out[n+i] = y;
        out[2*n+i] = (1-flip)*p + flip*(1-p);
    }
    return 1;
}

int wg_sequence_sample(const double *c, int32_t pairs, uint32_t seed, uint32_t offset,
                       double *x, double *out) {
    if (!c) return wg_fail("Missing sequence parameters");
    double params[9] = {0};
    memcpy(params, c, 6*sizeof(double));
    return wg_sequence_extended(params, pairs, seed, offset, x, out);
}

int wg_sequence_extended(const double *c, int32_t pairs, uint32_t seed, uint32_t offset,
                         double *x, double *out) {
    if (!wg_benchmark_check(WG_SEQUENCE, c, 9)) return 0;
    int delay = (int)c[6], distractors = (int)c[7];
    int length = (int)c[0], channels = (int)c[1], channel = (int)c[2], width = (int)c[3];
    int stride = length*channels;
    if (!x || !out || pairs < 1 || (size_t)pairs > MAX_BYTES/(2*sizeof(double))/(stride+3) ||
        (uint64_t)offset + (uint32_t)pairs > UINT64_C(2147483648))
        return wg_fail("Invalid sequence range or allocation exceeds 256 MiB");
    int n = 2*pairs;
    for (int j = 0; j < pairs; ++j) {
        uint32_t group = offset + (uint32_t)j;
        rng r = row_rng(seed, group, UINT64_C(0xf5c1f46af0a98a01));
        rng noise = row_rng(seed, group, UINT64_C(0x935e7fd6d6c49811));
        int a = 2*j + (int)bounded(&r, 2), b = a ^ 1;
        int start = (int)bounded(&r, (uint32_t)(length-width-delay+1));
        double *left = x+a*stride, *right = x+b*stride;
        for (int t = 0; t < stride; ++t) left[t] = c[5]*normal(&noise);
        rng nuisance = row_rng(seed, group, UINT64_C(0xb22a19acf507802e));
        for (int i = 0; i < distractors; ++i) {
            int at = (int)bounded(&nuisance, (uint32_t)(length-width+1));
            int ch = (int)bounded(&nuisance, (uint32_t)channels);
            double amp = bounded(&nuisance, 2) ? c[8] : -c[8];
            for (int t = 0; t < width; ++t)
                left[(at+t)*channels+ch] += amp*(t+1)/width;
        }
        /* Random polarity keeps each delayed channel marginal label-free.
           Only the relation between the two pulses carries the class. */
        double amp = delay && bounded(&r, 2) ? -c[4] : c[4];
        for (int t = 0; t < width; ++t)
            left[(start+t)*channels+channel] += amp*(t+1)/width;
        if (delay) {
            memcpy(right, left, (size_t)stride*sizeof(double));
            for (int t = 0; t < width; ++t) {
                int at = (start+delay+t)*channels+(channel+1)%channels;
                double response = amp*(t+1)/width;
                left[at] += response;
                right[at] -= response;
            }
        } else {
            for (int t = 0; t < length; ++t)
                memcpy(right+(length-1-t)*channels, left+t*channels, (size_t)channels*sizeof(double));
        }
        out[a] = 0; out[b] = 1;
        out[n+a] = out[n+b] = group;
        out[2*n+a] = start; out[2*n+b] = delay ? start : length-width-start;
    }
    return 1;
}

static void group_effects(const double *c, uint32_t seed, uint32_t group,
                          double *intercept, double *slope) {
    rng r = row_rng(seed, group, UINT64_C(0x136b751ceb2fc4b7));
    *intercept = c[INTERCEPT_SD]*normal(&r);
    *slope = c[SLOPE]+c[SLOPE_SD]*normal(&r);
}

int wg_grouped_sample(const double *c, const double *sizes, int32_t groups, int32_t n,
                      uint32_t seed, uint32_t offset, double *x, double *out) {
    if (!wg_benchmark_check(WG_GROUPED, c, 4)) return 0;
    if (!sizes || !x || !out || groups < 1 || groups > n ||
        (size_t)n > MAX_BYTES/(6*sizeof(double)) ||
        (uint64_t)offset + (uint32_t)groups > UINT64_C(2147483648))
        return wg_fail("Invalid group dimensions");
    if (!wg_check_sizes(sizes, groups, n)) return 0;
    int i = 0;
    for (int j = 0; j < groups; ++j) {
        uint32_t group = offset + (uint32_t)j;
        rng rows = row_rng(seed, group, UINT64_C(0xd38c156985dcfef1));
        double intercept, slope;
        group_effects(c, seed, group, &intercept, &slope);
        for (int k = 0; k < (int)sizes[j]; ++k, ++i) {
            x[i] = normal(&rows);
            double mean = intercept+slope*x[i];
            out[i] = mean+c[NOISE]*normal(&rows);
            out[n+i] = group;
            out[2*n+i] = mean;
            out[3*n+i] = c[SLOPE]*x[i];
        }
    }
    return 1;
}

/* Consecutive units form fixed pairs even when a chunk starts on an odd
   group. Neither the number of visits nor the chunk size affects assignment. */
static int treatment(uint32_t seed, uint32_t group, uint32_t member, int individual) {
    uint32_t unit = individual ? member : group;
    rng r = individual ? stream_rng(seed, group, UINT64_C(0x95313e21a5edb6e4), unit/2)
                       : row_rng(seed, unit/2, UINT64_C(0x79aecaa8238c59c3));
    return (int)(bounded(&r, 2) ^ (unit & 1));
}

int wg_longitudinal_sample(const double *c, const double *sizes, int32_t groups,
                           int32_t n, uint32_t seed, uint32_t offset, double *x, double *out) {
    if (!wg_benchmark_check(WG_LONGITUDINAL, c, STUDY_PARAMS)) return 0;
    int visits = (int)c[VISITS];
    /* Two X columns, thirteen outputs, and at most one group size per row. */
    if (!sizes || !x || !out || groups < 1 || n < 1 || n % visits || groups > n/visits ||
        (size_t)n > MAX_BYTES/(16*sizeof(double)) ||
        (uint64_t)offset + (uint32_t)groups > UINT64_C(2147483648))
        return wg_fail("Invalid study dimensions or group range");
    if (!wg_check_sizes(sizes, groups, n/visits)) return 0;
    int i = 0;
    for (int j = 0; j < groups; ++j) {
        uint32_t group = offset + (uint32_t)j;
        double intercept, slope;
        group_effects(c, seed, group, &intercept, &slope);
        for (uint32_t s = 0; s < (uint32_t)sizes[j]; ++s) {
            rng subject = stream_rng(seed, group, UINT64_C(0x3189437fe6d17b28), s);
            rng errors = stream_rng(seed, group, UINT64_C(0x07c9dc415836ab7e), s);
            rng mask = stream_rng(seed, group, UINT64_C(0x9384c6a52435bf27), s);
            double z = normal(&subject), random_intercept = c[SUBJECT_SD]*normal(&subject);
            double effect = c[EFFECT]+c[HETEROGENEITY]*z;
            int arm = treatment(seed, group, s, (int)c[ASSIGNMENT]);
            int dropped = 0;
            double observed = 1-c[MISSING];
            for (int t = 0; t < visits; ++t, ++i) {
                /* Fixed draws per visit keep both potential outcomes and the
                   transient mask paired across changes to dropout. */
                double loss = uniform(&mask), absent = uniform(&mask);
                if (t && loss < c[DROPOUT]) dropped = 1;
                int missing = dropped || absent < c[MISSING];
                double time = t*c[TIME_SLOPE], gain = arm*effect;
                double group_mean = intercept+slope*z+time;
                double mean = group_mean+random_intercept;
                double y0 = mean+c[NOISE]*normal(&errors), y1 = y0+effect;
                x[2*i] = z;
                x[2*i+1] = t;
                out[i] = missing ? NAN : arm ? y1 : y0;
                out[n+i] = group;
                /* A draw has at most 2^21 subjects. Reserve 21 bits for the
                   within-group index so IDs are stable exact doubles. */
                out[2*n+i] = (double)group*2097152+s;
                out[3*n+i] = arm;
                out[4*n+i] = c[SLOPE]*z+time+gain;
                out[5*n+i] = group_mean+gain;
                out[6*n+i] = mean+gain;
                out[7*n+i] = y0;
                out[8*n+i] = y1;
                out[9*n+i] = effect;
                out[10*n+i] = missing;
                out[11*n+i] = dropped;
                out[12*n+i] = observed;
                observed *= 1-c[DROPOUT];
            }
        }
    }
    return 1;
}
