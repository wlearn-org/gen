/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_series.h"
#include "gen_tasks.h"
#include "gen_table.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static void check_drift_and_visits(void) {
    double c[] = {2,0,2,1,0,20,0}, x[20], out[8*13];
    assert(!wg_drift_extended(c, 6, 6, 3, 0, 0, x, out));
    assert(!wg_drift_extended(c, 7, 6, 1, 0, 0, x, out));
    assert(!wg_drift_extended(c, 7, 6, 3, 0, UINT32_MAX, x, out));
    assert(!wg_drift_extended(c, 7, INT32_MAX, 3, 0, 0, x, out));
    assert(wg_drift_extended(c, 7, 6, 3, 0, 0, x, out));
    for (int i = 0; i < 6; ++i) {
        assert(out[i] == (i < 2 || i >= 4));
        assert(out[12+i] == out[i] && out[18+i] == 1-out[i]);
    }
    c[3] = 2;
    c[4] = 1;
    c[5] = -2;
    assert(wg_drift_extended(c, 7, 6, 1, 0, 0, x, out));
    assert(out[0] == x[0] && out[2] == -2*x[2]);
    c[3] = 3;
    c[6] = 2;
    assert(!wg_benchmark_check(WG_DRIFT, c, 7));
    c[6] = 0;
    assert(wg_drift_extended(c, 7, 1, 1, 0, UINT32_MAX, x, out));

    double p[] = {1,0,0,0,2,0,.5,2,0,0,1,0}, sizes[] = {1,3};
    assert(!wg_benchmark_check(WG_LONGITUDINAL, p, 11));
    assert(!wg_longitudinal_sample(p, sizes, 2, 7, 0, 0, x, out));
    assert(!wg_longitudinal_sample(p, sizes, 2, 6, 0, 0, x, out));
    assert(!wg_longitudinal_sample(p, sizes, 2, 8, 0, INT32_MAX, x, out));
    assert(!wg_longitudinal_sample(p, sizes, 2, 1<<22, 0, 0, x, out));
    assert(wg_longitudinal_sample(p, sizes, 2, 8, 0, INT32_MAX-1, x, out));
    assert(out[24]+out[26] == 1 && out[18] != out[20]);
    for (int i = 0; i < 8; ++i) {
        assert(out[8+i] == (i < 2 ? INT32_MAX-1 : INT32_MAX));
        assert(out[88+i] == (i%2) && out[96+i] == 1-i%2);
        assert(out[56+i] == x[2*i]+.5*(i%2));
        assert(i%2 ? isnan(out[i]) : out[i] == out[48+i]);
    }
    p[4] = 0;
    assert(!wg_longitudinal_sample(p, sizes, 2, 8, 0, 0, x, out));
}

static void check_local_trend(void) {
    /* Two independent trends over perfectly shared residual shocks.
       The trend variance belongs only on the diagonal of the joint law. */
    double c[] = {0,3,.1,0,1,1,0,1,0,2,0,0,0,7,9, 0,0,0,0,0, .5,.25};
    double q[] = {.05,.95};
    assert(wg_series_check(c, 20));
    assert(!wg_series_check(c, 21));
    c[20] = -1;
    assert(!wg_series_check(c, 22));
    c[20] = .5;
    c[21] = -1;
    assert(!wg_series_check(c, 22));
    c[21] = .25;
    /* The two optional timeline arrays also count toward the allocation cap. */
    double grid[] = {.1,.3,.7,.9};
    assert(!wg_series_sample(c, 22, 1, 1000000, 0, 0, grid, 4));
    int hits = 0;
    for (uint32_t seed = 0; seed < 10000; ++seed) {
        wg_series_batch *b = wg_series_sample(c, 22, 5, 6, seed, 3, q, 2);
        assert(b);
        const double *y = wg_series_data(b, WG_SUM_OUTCOMES, 6);
        const double *v = wg_series_data(b, WG_SUM_VARIANCE, 6);
        const double *band = wg_series_data(b, WG_SUM_QUANTILES, 12);
        const double *level = wg_series_data(b, WG_TREND_LEVEL, 22);
        const double *slope = wg_series_data(b, WG_TREND_SLOPE, 22);
        const double *mean = wg_series_data(b, WG_MEAN, 12);
        assert(y && v && band && level && slope && mean);
        assert(!wg_series_data(b, WG_TREND_LEVEL, 11));
        assert(v[0] == 4.5 && v[5] == 4 + 2*(6*.25 + 55*.0625));
        assert(fabs(mean[5] - (level[4]+6*slope[4])) < 1e-12);
        hits += y[5] >= band[10] && y[5] <= band[11];
        wg_series_free(b);
    }
    printf("90%% local trend total interval hits %d/10000\n", hits);
    assert(hits > 8800 && hits < 9200);
    double demand[] = {1,0,0,0,0,0,.25,2,0,1,0,0,0,8, 0,0,0,0,0, .1,0};
    assert(!wg_series_check(demand, 21));
}

int main(void) {
    check_local_trend();
    check_drift_and_visits();
    double c[] = {0, 0, 0, .7, 1, .6, 0, 1, 0, 5, 0, 0, 0, 1, 2, 3, 4, 5};
    double q[] = {.05, .5, .95};
    int covered = 0, naive = 0;
    for (uint32_t seed = 0; seed < 10000; ++seed) {
        wg_series_batch *b = wg_series_sample(c, 18, 40, 12, seed, 0, q, 3);
        assert(b);
        const double *y = wg_series_data(b, WG_SUM_OUTCOMES, 12);
        const double *v = wg_series_data(b, WG_SUM_VARIANCE, 12);
        const double *band = wg_series_data(b, WG_SUM_QUANTILES, 36);
        assert(y && v && band && fabs(v[0]-17) < 1e-12);
        covered += y[11] >= band[33] && y[11] <= band[35];
        naive += fabs(y[11]-band[34]) <= (band[35]-band[34])/sqrt(3.4);
        assert(!wg_series_data(b, WG_SUM_QUANTILES, 37));
        assert(!wg_series_data(b, -1, 1));
        assert(!wg_series_data(b, WG_COVARIATES, 0));
        wg_series_free(b);
    }
    printf("90%% total interval hits %d/10000, ignoring dependence %d/10000\n", covered, naive);
    assert(covered > 8800 && covered < 9200 && naive > 6000 && naive < 6550);
    assert(!wg_series_check(c, 17));
    assert(!wg_series_sample(c, 18, 1, 1, 0, UINT32_MAX, q, 3));
    assert(!wg_series_sample(c, 18, INT32_MAX, 1, 0, 0, q, 3));
    assert(!wg_series_sample(c, 18, 1, 1048575, 0, 0, q, 3));
    c[14] = c[13];
    assert(!wg_series_check(c, 18));
    c[14] = 2;
    double bad[] = {NAN};
    assert(!wg_series_sample(c, 18, 1, 1, 0, 0, bad, 1));
    wg_series_free(NULL);

    /* Two streams, a targeted bias, a global gap and a targeted spike.
       The selected stream has the largest possible unsigned ID. */
    double faults[] = {0,0,0,0,0,0,0,1,0,2,0,0,3,7,UINT32_MAX,
                       5,0,UINT32_MAX,3,UINT32_MAX, 1,4,1,0, 3,3,1,-1,UINT32_MAX};
    for (int n = 15; n < 29; ++n) assert(!wg_series_check(faults, n));
    wg_series_batch *panel = wg_series_sample(faults, 29, 2, 2, 5, 2, q, 3);
    assert(panel);
    const double *obs = wg_series_data(panel, WG_OBSERVED, 8);
    const double *intervals = wg_series_data(panel, WG_FAULT_INTERVALS, 6);
    assert(obs && !obs[0] && !obs[1] && isnan(obs[2]) && obs[4] == 3 && obs[5] == 2);
    assert(isnan(obs[6]) && obs[7] == 3);
    assert(intervals && intervals[0] == 2 && intervals[1] == 6);
    assert(wg_series_data(panel, WG_BIAS, 8)[6] == 1);
    assert(wg_series_data(panel, WG_LATENT, 1)[0] == 1);
    assert(!wg_series_data(panel, WG_FAULT_INTERVALS, 7));
    wg_series_free(panel);
    faults[28] = 8;
    assert(!wg_series_check(faults, 29));
    faults[28] = 7;
    faults[15] = 6;
    assert(!wg_series_check(faults, 29));

    double demand[] = {1,0,0,0,0,0,.25,2,0,1,0,0,0,8};
    double levels[] = {.75,.875,.9375,.95};
    wg_series_batch *b = wg_series_sample(demand, 14, 1, 1, 0, 0, levels, 4);
    assert(b);
    const double *z = wg_series_data(b, WG_QUANTILES, 4);
    assert(z && z[0] == 0 && z[1] == 1 && z[2] == 2 && z[3] == 3);
    assert(!wg_series_data(b, WG_SUM_MEAN, 1));
    wg_series_free(b);

    double seq[] = {5,2,1,3,2,1}, drift[] = {10,0,0,3,0}, grouped[] = {1,2,0,1};
    double x[20], out[8], sizes[] = {1,1};
    assert(wg_sequence_sample(seq, 1, 0, INT32_MAX, x, out));
    assert(out[0]+out[1] == 1 && out[2] == INT32_MAX);
    for (int i = 0; i < 10; ++i) assert(x[i] == x[10+(4-i/2)*2+i%2]);
    assert(!wg_sequence_sample(seq, INT32_MAX, 0, 0, x, out));
    assert(wg_drift_sample(drift, 2, 0, 9, x, out));
    assert(out[6] == 0 && out[7] == 1);
    assert(!wg_drift_sample(drift, 2, 0, UINT32_MAX, x, out));
    assert(wg_grouped_sample(grouped, sizes, 2, 2, 0, 0, x, out));
    assert(!wg_grouped_sample(grouped, sizes, 2, 1, 0, 0, x, out));
    assert(!wg_grouped_sample(grouped, sizes, 1, 2, 0, 0, x, out));
    assert(!wg_benchmark_check(WG_SEQUENCE, seq, 5));
    return 0;
}
