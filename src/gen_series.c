/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_internal.h"
#include "gen_series.h"

enum { COUNT, LEVEL, SLOPE, PHI, SD, COMMON, ARRIVAL, SIZE, PERSIST,
       SERIES, CYCLES, EVENTS, FAULTS, HEADER };
enum { LIMIT = 1048576 };

enum { AR1, ARMA, VAR, MAX_VAR = 16, MAX_HAZARDS = 64 };
enum { SPIKE, GAP, BIAS, FAULT_KINDS, MAX_FAULTS = 32 };
typedef struct {
    int kind, series;
    double start, end, effect;
} measurement_fault;

typedef struct {
    int kind, log_link, changes, ages;
    double theta;
    const double *volatility, *hazards, *lag, *trend;
    int fault_count, extended_faults;
    measurement_fault faults[MAX_FAULTS];
} dynamics;

static int parse(const double *c, int length, dynamics *d) {
    *d = (dynamics){0};
    if (!c || length < HEADER || length > HEADER + 256 + 16*3 + 32*6 + MAX_FAULTS*5 +
        5 + 2*32 + MAX_HAZARDS + MAX_VAR*MAX_VAR + 2)
        return wg_fail("Invalid series configuration size");
    for (int j = 0; j < length; ++j)
        if (!isfinite(c[j]) || fabs(c[j]) > UINT32_MAX)
            return wg_fail("Invalid series parameter");
    if (!integer(c[COUNT], 0, 1) || !integer(c[SERIES], 1, 256) ||
        !integer(c[CYCLES], 0, 16) || !integer(c[EVENTS], 0, 32) ||
        !integer(c[FAULTS], 0, MAX_FAULTS) ||
        length < HEADER + c[SERIES] + 3*c[CYCLES] + 6*c[EVENTS] + 4*c[FAULTS])
        return wg_fail("Invalid panel or component dimensions");
    if (c[PHI] <= -1 || c[PHI] > 1 || c[SD] < 0 ||
        c[COMMON] < 0 || c[COMMON] > 1 || c[ARRIVAL] < 0 || c[ARRIVAL] > 1 ||
        c[SIZE] < 1 || c[PERSIST] < 0 || c[PERSIST] > 1 ||
        (c[COUNT] && (c[LEVEL] || c[SLOPE] || c[PHI] || c[SD] || c[COMMON] ||
                      c[CYCLES] || c[EVENTS])) ||
        (!c[COUNT] && (c[ARRIVAL] || c[SIZE] != 1 || c[PERSIST])))
        return wg_fail("Invalid residual or demand configuration");
    const double *p = c + HEADER;
    for (int j = 0; j < c[SERIES]; ++j) {
        if (!integer(p[j], 0, UINT32_MAX)) return wg_fail("Invalid series ID");
        for (int k = 0; k < j; ++k)
            if (p[j] == p[k]) return wg_fail("Duplicate series stream");
    }
    p += (int)c[SERIES];
    for (int j = 0; j < c[CYCLES]; ++j, p += 3)
        if (p[0] < 2) return wg_fail("Expected cycle period >= 2");
    for (int j = 0; j < c[EVENTS]; ++j, p += 6)
        if (!integer(p[0], 0, 2) || !integer(p[1], 0, UINT32_MAX) ||
            !integer(p[2], 1, UINT32_MAX) || !integer(p[3], 0, UINT32_MAX) ||
            (p[3] && p[3] < p[2]) || (p[0] != 2 && (p[2] != 1 || p[3])) ||
            !integer(p[5], 0, 1))
            return wg_fail("Invalid step, hinge or pulse");
    d->fault_count = (int)c[FAULTS];
    for (int j = 0; j < d->fault_count; ++j) {
        if (c+length-p < 4 || !integer(p[0], 0, 2*FAULT_KINDS-1) ||
            !integer(p[1], 0, UINT32_MAX) || !integer(p[2], 1, UINT32_MAX))
            return wg_fail("Invalid measurement fault");
        int kind = (int)p[0] % FAULT_KINDS, series = -1;
        if ((kind == SPIKE && p[2] != 1) || (kind == GAP && p[3] != 0))
            return wg_fail("Invalid fault duration or effect");
        if (p[0] >= FAULT_KINDS) {
            if (c+length-p < 5) return wg_fail("Missing fault series ID");
            for (int s = 0; s < c[SERIES]; ++s)
                if (p[4] == c[HEADER+s]) series = s;
            if (series < 0) return wg_fail("Unknown fault series ID");
        }
        d->extended_faults |= series >= 0 || kind == BIAS;
        /* Both endpoints are exact even when the sum exceeds uint32. */
        d->faults[j] = (measurement_fault){kind, series, p[1], p[1]+p[2], p[3]};
        p += series >= 0 ? 5 : 4;
    }
    int remaining = length - (int)(p-c);
    if (!remaining) return 1;
    if (remaining < 5 || !integer(p[0], AR1, VAR) || !integer(p[2], 0, 1) ||
        !integer(p[3], 0, 32) || !integer(p[4], 0, MAX_HAZARDS))
        return wg_fail("Invalid dynamics header");
    d->kind = (int)p[0];
    d->theta = p[1];
    d->log_link = (int)p[2];
    d->changes = (int)p[3];
    d->ages = (int)p[4];
    int k = (int)c[SERIES];
    int base = 5+2*d->changes+d->ages+(d->kind == VAR ? k*k : 0);
    if (remaining == base+2 && !c[COUNT]) {
        d->trend = p+base;
        if (d->trend[0] < 0 || d->trend[1] < 0)
            return wg_fail("Expected nonnegative trend SDs");
    } else if (remaining != base) return wg_fail("Invalid series dynamics length");
    if ((c[COUNT] && (d->kind || d->log_link || d->changes)) ||
        (d->ages && (!c[COUNT] || c[ARRIVAL] || c[PERSIST])) ||
        (d->kind == ARMA ? fabs(d->theta) >= 1 || c[PHI] == 1 : d->theta != 0) ||
        (d->kind == VAR && (k < 2 || k > MAX_VAR || c[PHI])))
        return wg_fail("Incompatible series dynamics");
    p += 5;
    d->volatility = p;
    for (int j = 0; j < d->changes; ++j, p += 2)
        if (!integer(p[0], 0, UINT32_MAX) || (j && p[0] <= p[-2]) || p[1] < 0)
            return wg_fail("Expected increasing volatility times and nonnegative SDs");
    d->hazards = p;
    for (int j = 0; j < d->ages; ++j, ++p)
        if (*p < 0 || *p > 1 || (!*p && j+1 == d->ages))
            return wg_fail("Expected renewal hazards in [0,1] with a positive final hazard");
    if (d->kind == VAR) {
        d->lag = p;
        /* A sufficient stability condition bounds the recurrence even for
           long offsets. Rows are outputs, columns are previous residuals. */
        for (int i = 0; i < k; ++i) {
            double sum = 0;
            for (int j = 0; j < k; ++j) sum += fabs(*p++);
            if (sum >= 1) return wg_fail("VAR lag rows require absolute sum below one");
        }
    }
    return 1;
}

int wg_series_check(const double *c, int32_t length) {
    dynamics d;
    return parse(c, length, &d);
}

/* P(Y > k) = p * (1 - 1/size)^k. Compare adjacent CDFs as well as
   inverting the tail so an exact jump is assigned to its lower endpoint. */
static double demand_quantile(double p, double size, double u) {
    if (u <= 1-p) return 0;
    if (size == 1) return 1;
    double rate = log1p(-1/size);
    double k = fmax(1, ceil((log1p(-u)-log(p))/rate));
    if (k > 1 && u <= -expm1(log(p)+(k-1)*rate)) --k;
    else if (u > -expm1(log(p)+k*rate)) ++k;
    return k;
}

struct wg_series_batch {
    double *field[WG_SERIES_FIELDS];
    int length[WG_SERIES_FIELDS];
    double *ages;
    double storage[];
};

const double *wg_series_data(const wg_series_batch *b, int32_t field, int32_t count) {
    if (!b || field < 0 || field >= WG_SERIES_FIELDS || count <= 0 ||
        b->length[field] != count) {
        wg_fail("Unexpected series output field or length");
        return NULL;
    }
    return b->field[field];
}

void wg_series_free(wg_series_batch *b) { free(b); }

static wg_series_batch *allocate_panel(int k, int n, int h, int known, int nq, int count,
                                        const dynamics *d) {
    /* Use wide sizes before narrowing offsets. Include the expanded copies
       of the shared event schedule that the bindings send to Forecast. */
    int64_t cells = (int64_t)k*n, rows = (int64_t)k*h, total = count || d->log_link ? 0 : h;
    int64_t sizes[WG_SERIES_FIELDS] = {
        cells, cells, cells, cells, cells, (int64_t)n*known,
        rows, rows, rows, rows*nq, total, total, total, total*nq,
        count ? rows : 0, d->kind == VAR ? rows*k : 0,
        d->extended_faults ? cells : 0, d->extended_faults ? 2*d->fault_count : 0, 1,
        d->trend ? cells : 0, d->trend ? cells : 0
    };
    int64_t size = (k+1)*d->ages;
    for (int j = 0; j < WG_SERIES_FIELDS; ++j) size += sizes[j];
    if (size + cells*known > (int64_t)((MAX_BYTES-sizeof(wg_series_batch))/sizeof(double))) {
        wg_fail("Series allocation exceeds 256 MiB");
        return NULL;
    }
    wg_series_batch *b = calloc(1, sizeof(*b)+(size_t)size*sizeof(double));
    if (!b) { wg_fail("Allocation failed"); return NULL; }
    double *ptr = b->storage;
    for (int j = 0; j < WG_SERIES_FIELDS; ++j) {
        b->field[j] = ptr;
        b->length[j] = (int)sizes[j];
        ptr += sizes[j];
    }
    if (d->ages) {
        b->ages = ptr;
        /* Last vector tracks the unconditional renewal mean. */
        ptr[k*d->ages] = 1;
    }
    return b;
}

/* Populate only the intersection with the emitted window. WG_OBSERVED holds
   the sum of additive effects until simulation writes the measured values.
   Masks record all injections, including those hidden by a gap. */
static void prepare_faults(wg_series_batch *b, const dynamics *d, int k, int n,
                           int offset, int history, int hidden_events) {
    int memory = d->kind == ARMA || d->ages;
    int first = memory ? 0 : history-1;
    int latent = hidden_events || (memory && offset > 0) ||
                 (d->trend && (d->trend[0] || d->trend[1]));
    for (int j = 0; j < d->fault_count; ++j) {
        const measurement_fault *f = &d->faults[j];
        int start = (int)fmin(n, fmax(0, f->start-offset));
        int end = (int)fmin(n, fmax(0, f->end-offset));
        if (d->extended_faults) {
            b->field[WG_FAULT_INTERVALS][2*j] = offset+start;
            b->field[WG_FAULT_INTERVALS][2*j+1] = offset+end;
        }
        if (start == end) continue;
        if (start < history && end > first) latent = 1;
        int mask = f->kind == GAP ? WG_MISSING : f->kind == BIAS ? WG_BIAS : WG_SPIKE;
        int lo = f->series < 0 ? 0 : f->series, hi = f->series < 0 ? k : lo+1;
        for (int s = lo; s < hi; ++s) {
            for (int i = s*n+start; i < s*n+end; ++i) {
                b->field[mask][i] = 1;
                b->field[WG_OBSERVED][i] += f->effect;
            }
        }
    }
    b->field[WG_LATENT][0] = latent;
}

static void forecast(wg_series_batch *b, int field, int i, double value, double mean,
                     double variance, double p, double size, const double *q, int count) {
    b->field[field][i] = value;
    b->field[field+1][i] = mean;
    b->field[field+2][i] = variance;
    for (int j = 0; j < count; ++j)
        b->field[field+3][i*count+j] = size ? demand_quantile(p, size, q[j])
                                            : mean + sqrt(variance)*q[j];
}

/* Age zero is the first opportunity following an order. The final bucket
   collects all longer waits. A forecast advances mass, never future draws. */
static double renewal_step(const dynamics *d, double *mass) {
    double arrived = 0, carry = 0, total = 0;
    for (int j = 0; j < d->ages; ++j) {
        double old = mass[j];
        arrived += old*d->hazards[j];
        total += old;
        mass[j] = carry;
        carry = old*(1-d->hazards[j]);
    }
    mass[d->ages-1] += carry;
    mass[0] += arrived;
    for (int j = 0; j < d->ages; ++j) mass[j] /= total;
    return fmin(1, arrived/total);
}

static double dot(const double *x, const double *y, int k) {
    double sum = 0;
    for (int j = 0; j < k; ++j) sum += x[j]*y[j];
    return sum;
}

/* Propagate the full covariance V = A V A' + Q. Diagonals alone would
   underestimate or overestimate uncertainty for the panel total. */
static double var_forecast(int k, const double *lag, double common, double sd,
                           double *means, double *cov, int h) {
    double previous[MAX_VAR], product[MAX_VAR*MAX_VAR] = {0};
    memcpy(previous, means, (size_t)k*sizeof(double));
    for (int i = 0; i < k; ++i) {
        means[i] = dot(lag+i*k, previous, k);
        if (h) {
            const double *old = cov-k*k;
            for (int j = 0; j < k; ++j)
                product[i*k+j] = dot(lag+i*k, old+j*k, k);
        }
    }
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = dot(product+i*k, lag+j*k, k)+sd*sd*(i == j ? 1 : common);
            if (i == j) v = fmax(0, v);
            cov[i*k+j] = cov[j*k+i] = v;
            sum += i == j ? v : 2*v;
        }
    }
    return fmax(0, sum);
}

static int log_forecast(wg_series_batch *b, int i, double value, double m, double v,
                        const double *q, int nq) {
    double mean = exp(m + v/2);
    double variance = v == 0 ? 0 : exp(2*m + v + (v > 50 ? v : log(expm1(v))));
    if (!isfinite(mean) || mean == 0 || !isfinite(variance) || (v && variance == 0)) return 0;
    b->field[WG_OUTCOMES][i] = value;
    b->field[WG_MEAN][i] = mean;
    b->field[WG_VARIANCE][i] = variance;
    for (int j = 0; j < nq; ++j) {
        double quantile = exp(m + sqrt(v)*q[j]);
        if (!isfinite(quantile) || !quantile) return 0;
        b->field[WG_QUANTILES][i*nq+j] = quantile;
    }
    return 1;
}

/* Deviations from the deterministic line. The slope shock at tick t first
   affects level at t+1. Keep both draws fixed when either SD is zero. */
typedef struct { double level, slope; } trend_state;

static void advance_trend(trend_state *state, const double *sd, uint32_t seed,
                          uint32_t tick, uint32_t id) {
    rng r = stream_rng(seed, tick, UINT64_C(0xb92396ac1f5456d2), id);
    state->level += state->slope + sd[0]*normal(&r);
    state->slope += sd[1]*normal(&r);
}

static double trend_variance(const double *sd, double lead) {
    /* Slope innovations enter the forecast error with weights 0..lead-1. */
    return lead*sd[0]*sd[0] + (lead-1)*lead*(2*lead-1)/6*sd[1]*sd[1];
}

wg_series_batch *wg_series_sample(const double *c, int32_t length, int32_t history,
    int32_t horizon, uint32_t seed, uint32_t offset, const double *levels, int32_t nq) {
    dynamics d;
    if (!parse(c, length, &d)) return NULL;
    if (!levels || nq < 1 || nq > 128 || history < 1 || horizon < 1 ||
        (uint64_t)offset + (uint32_t)history + (uint32_t)horizon > LIMIT ||
        c[SERIES]*(offset + history + horizon) > 33554432) {
        wg_fail("Invalid series window or quantile count");
        return NULL;
    }
    const int k = (int)c[SERIES], n = history + horizon;
    const double *ids = c+HEADER, *cycles = ids+k;
    const double *events = cycles+3*(int)c[CYCLES];
    int known = 0;
    for (int j = 0; j < c[EVENTS]; ++j) known += (int)events[6*j+5];
    double q[128];
    for (int j = 0; j < nq; ++j) {
        if (!(levels[j] > 0 && levels[j] < 1)) {
            wg_fail("Expected quantiles in (0,1)");
            return NULL;
        }
        q[j] = c[COUNT] ? levels[j] : wg_normal_quantile(levels[j]);
    }
    wg_series_batch *b = allocate_panel(k, n, horizon, known, nq, (int)c[COUNT], &d);
    if (!b) return NULL;
    prepare_faults(b, &d, k, n, (int)offset, history, known != c[EVENTS]);
    double *x = b->field[WG_COVARIATES];
    double state[256] = {0}, origin[256] = {0};
    trend_state trend[256] = {0}, trend_origin[256];
    const double phi = c[PHI], shared = sqrt(c[COMMON]), local = sqrt(1-c[COMMON]);
    double variance = 0, power = 1, tail = 0, last_var = 0, sd = c[SD];
    double innovation[256] = {0}, previous[MAX_VAR];
    int change = 0;
    /* Replay the residual from zero even when only a suffix is requested.
       Absolute ticks and stable IDs make draws independent of panel order. */
    for (int t = 0; t < (int)offset+n; ++t) {
        int i = t-(int)offset, h = i-history;
        double line = c[LEVEL]+t*c[SLOPE], signal = line;
        int col = 0;
        if (i >= 0) {
            for (int j = 0; j < c[CYCLES]; ++j) {
                const double *v = cycles+3*j;
                signal += v[1]*sin(2*PI*t/v[0]+v[2]);
            }
            for (int j = 0; j < c[EVENTS]; ++j) {
                const double *v = events+6*j;
                double dt = t-v[1], value = 0;
                if (dt >= 0) {
                    if (v[0] == 0) value = 1;
                    else if (v[0] == 1) value = dt;
                    else value = (v[3] ? fmod(dt,v[3]) : dt) < v[2];
                }
                signal += value*v[4];
                if (v[5]) x[i*known+col++] = value;
            }
        }
        if (change < d.changes && t == d.volatility[2*change]) {
            sd = d.volatility[2*change+1];
            ++change;
        }
        if (d.ages) signal = renewal_step(&d, b->ages+k*d.ages)*c[SIZE];
        else if (c[COUNT]) signal = c[ARRIVAL]*c[SIZE];
        if (d.lag) memcpy(previous, state, (size_t)k*sizeof(double));
        rng common = row_rng(seed, (uint32_t)t, UINT64_C(0xb552658fe72a4359));
        double shock = shared ? shared*normal(&common) : 0;
        double total = 0, expectation = 0, total_var = 0, trend_var = 0, *cov = NULL;
        if (h >= 0) {
            if (d.lag) {
                cov = b->field[WG_COVARIANCE]+h*k*k;
                total_var = var_forecast(k, d.lag, c[COMMON], sd, origin, cov, h);
            } else {
                power *= c[COUNT] ? c[PERSIST] : phi;
                /* ARMA impulse weights are 1, phi+theta, phi*(phi+theta), ...
                   Retain the previous innovation variance separately. */
                if (d.kind == ARMA) {
                    tail = phi*phi*tail+(phi+d.theta)*(phi+d.theta)*last_var;
                    last_var = sd*sd;
                    variance = tail+last_var;
                } else variance = phi*phi*variance + sd*sd;
                total_var = variance*k*(1+(k-1)*c[COMMON]);
            }
            if (d.trend) {
                trend_var = trend_variance(d.trend, h+1);
                /* Only residuals share shocks across series. */
                total_var += k*trend_var;
            }
        }
        for (int s = 0; s < k; ++s) {
            rng r = stream_rng(seed, (uint32_t)t, UINT64_C(0x84a4c26c13e5f18e), (uint32_t)ids[s]);
            double y, local_signal = signal;
            if (d.trend) {
                advance_trend(&trend[s], d.trend, seed, (uint32_t)t, (uint32_t)ids[s]);
                local_signal += trend[s].level;
                if (h == -1) trend_origin[s] = trend[s];
            }
            if (c[COUNT]) {
                double p = c[ARRIVAL];
                if (d.ages) p = d.hazards[(int)state[s]];
                else if (t) p += c[PERSIST]*(state[s]-p);
                y = demand_quantile(p, c[SIZE], uniform(&r));
                state[s] = d.ages ? (y ? 0 : fmin(state[s]+1, d.ages-1)) : (y > 0);
            } else {
                double e = sd*(shock+local*normal(&r));
                if (d.lag) state[s] = dot(d.lag+s*k, previous, k)+e;
                else if (d.kind == ARMA) {
                    state[s] = phi*state[s]+e+d.theta*innovation[s];
                    innovation[s] = e;
                } else state[s] = !t && phi != 1 ? e/sqrt(1-phi*phi) : phi*state[s]+e;
                y = local_signal+state[s];
            }
            /* Skipped ticks update state only. The deterministic signal,
               including any cancelling events, is built for emitted ticks. */
            if (i < 0) continue;
            if (d.log_link) {
                y = exp(y);
                if (!isfinite(y) || !y) goto range_error;
            }
            int at = s*n+i;
            b->field[WG_CLEAN][at] = y;
            b->field[WG_OBSERVED][at] = b->field[WG_MISSING][at] ? NAN : y+b->field[WG_OBSERVED][at];
            b->field[WG_SIGNAL][at] = local_signal;
            if (d.trend) {
                b->field[WG_TREND_LEVEL][at] = line+trend[s].level;
                b->field[WG_TREND_SLOPE][at] = c[SLOPE]+trend[s].slope;
            }
            if (h == -1) {
                origin[s] = state[s];
                if (d.ages) b->ages[s*d.ages+(int)state[s]] = 1;
                if (d.kind == ARMA) origin[s] = phi*state[s]+d.theta*innovation[s];
            }
            if (h < 0) continue;
            int row = s*horizon+h;
            if (c[COUNT]) {
                double p = d.ages ? renewal_step(&d, b->ages+s*d.ages)
                                  : c[ARRIVAL]+power*(origin[s]-c[ARRIVAL]);
                double m = p*c[SIZE], v = m*((2-p)*c[SIZE]-1);
                b->field[WG_ARRIVAL_PROBABILITY][row] = p;
                forecast(b, WG_OUTCOMES, row, y, m, v, p, c[SIZE], q, nq);
            } else {
                if (d.kind == ARMA && h) origin[s] *= phi;
                double m = signal+(d.kind == AR1 ? power*origin[s] : origin[s]);
                double v = cov ? cov[s*k+s] : variance;
                if (d.trend) {
                    m += trend_origin[s].level+(h+1)*trend_origin[s].slope;
                    v += trend_var;
                }
                if (d.log_link) {
                    if (!log_forecast(b, row, y, m, v, q, nq)) goto range_error;
                } else {
                    forecast(b, WG_OUTCOMES, row, y, m, v, 0, 0, q, nq);
                    total += y;
                    expectation += m;
                }
            }
        }
        if (h >= 0 && !c[COUNT] && !d.log_link)
            forecast(b, WG_SUM_OUTCOMES, h, total, expectation, total_var, 0, 0, q, nq);
    }
    return b;
range_error:
    wg_series_free(b);
    wg_fail("Log-scale response or forecast outside the representable range");
    return NULL;
}
