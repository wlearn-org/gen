/* SPDX-License-Identifier: Apache-2.0 */
#include "gen.h"
#include "gen_designs.h"
#include "gen_series.h"
#include "gen_tasks.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void check_dense(void) {
    double c[10], ctl[] = {42, 0, 0, 0, 1, 1, 0};
    wg_defaults(WG_CLASSIFICATION, c);
    wg_process *g = wg_new_controlled(c, 0, 0, 0, 0, 0, NULL, 0, 5, ctl, 7);
    assert(g && wg_feature_order(g) && !wg_calibration(g));
    ctl[4] = NAN;
    wg_dataset *d = wg_sample(g, 50, 0);
    assert(d && wg_data(d, 5) && !wg_data(d, 6));
    for (int i = 0; i < 50; ++i) {
        assert(wg_data(d, 4)[i] + wg_data(d, 1)[i] == 1);
        assert(wg_data(d, 3)[2*i] == wg_data(d, 5)[2*i+1]);
    }
    double p[100];
    assert(wg_evaluate(g, wg_data(d, 0), 50, 10, 4, NULL, 0, p));
    assert(!memcmp(p, wg_data(d, 5), sizeof(p)));
    wg_data_free(d);
    wg_free(g);
    for (int n = 0; n <= 7; ++n) {
        if (n != 3) assert(!wg_new_controlled(c, 0, 0, 0, 0, 0, NULL, 0, 5, ctl, n));
    }
    wg_defaults(WG_REGRESSION, c);
    c[1] = 4096;
    ctl[1] = 1;
    ctl[2] = .5;
    g = wg_new_controlled(c, 0, 0, 1, 2, -1, NULL, 0, 5, ctl, 3);
    assert(g && wg_calibration(g)[0] == wg_calibration(g)[1]);
    d = wg_sample(g, 2, UINT32_MAX);
    assert(d && !wg_data(d, 4));
    assert(wg_evaluate(g, wg_data(d, 0), 2, 4096, 0, NULL, 0, p));
    assert(!memcmp(p, wg_data(d, 2), 2*sizeof(double)));
    wg_data_free(d);
    wg_free(g);
}

static void check_dynamics(void) {
    double levels[] = {.05, .95};
    double coupled[] = {0,0,0,0,1,.4,0,1,0,2,0,0,0,11,12, 2,0,0,1,0, 9,2, .3,-.4,.65,.2};
    double renewal[] = {1,0,0,0,0,0,0,3,0,1,0,0,0,33, 0,0,0,0,4, 0,.25,.5,1};
    double arma[] = {0,1,0,.7,.15,0,0,1,0,1,0,0,0,44, 1,-.2,1,1,0, 9,.35};
    for (int n = 16; n < 26; ++n) assert(!wg_series_check(coupled, n));
    double grid[] = {.1, .3, .7, .9};
    assert(!wg_series_sample(coupled, 26, 1, 1048575, 0, 0, grid, 4));
    int hits = 0, log_hits = 0;
    double errors = 0, second = 0;
    for (uint32_t seed = 0; seed < 10000; ++seed) {
        wg_series_batch *b = wg_series_sample(coupled, 26, 8, 6, seed, 0, levels, 2);
        assert(b && wg_series_data(b, WG_COVARIANCE, 24));
        assert(!wg_series_data(b, WG_COVARIANCE, 25));
        double y = wg_series_data(b, WG_SUM_OUTCOMES, 6)[5];
        const double *q = wg_series_data(b, WG_SUM_QUANTILES, 12);
        hits += y >= q[10] && y <= q[11];
        wg_series_free(b);
        b = wg_series_sample(arma, 21, 8, 6, seed, 0, levels, 2);
        assert(b && !wg_series_data(b, WG_SUM_OUTCOMES, 6));
        y = wg_series_data(b, WG_OUTCOMES, 6)[5];
        q = wg_series_data(b, WG_QUANTILES, 12);
        log_hits += y >= q[10] && y <= q[11];
        wg_series_free(b);
        b = wg_series_sample(renewal, 23, 8, 6, seed, 0, levels, 2);
        assert(b && wg_series_data(b, WG_ARRIVAL_PROBABILITY, 6));
        y = wg_series_data(b, WG_OUTCOMES, 6)[5];
        double m = wg_series_data(b, WG_MEAN, 6)[5];
        errors += y-m;
        second += (y-m)*(y-m)-wg_series_data(b, WG_VARIANCE, 6)[5];
        wg_series_free(b);
    }
    printf("90%% interval hits VAR sum %d/10000, log ARMA %d/10000, renewal mean error %.6g, MSE minus variance %.6g\n",
           hits, log_hits, errors/10000, second/10000);
    assert(hits > 8800 && hits < 9200 && log_hits > 8800 && log_hits < 9200);
    assert(fabs(errors/10000) < .1 && fabs(second/10000) < 1.2);
}

static void check_class_controls(void) {
    double c[10], ctl[] = {-1, 4, 2, .1, .2, .7};
    wg_defaults(WG_CLASSIFICATION, c);
    c[3] = 3;
    assert(!wg_new_controlled(c, 0, 0, 0, 0, 0, NULL, 0, 5, ctl, 5));
    wg_process *g = wg_new_controlled(c, 0, 0, 0, 0, 0, NULL, 0, 5, ctl, 6);
    assert(g && fabs(wg_balance(g)[4]-.2) < 1e-9);
    wg_dataset *d = wg_sample_rows(g, 9, 0, 151);
    double probabilities[27];
    assert(d && wg_evaluate(g, wg_data(d, 0), 9, 10, 1, NULL, 0, probabilities));
    assert(!memcmp(probabilities, wg_data(d, 3), sizeof(probabilities)));
    wg_data_free(d);
    wg_free(g);
    wg_defaults(WG_BLOBS, c);
    c[3] = 128;
    g = wg_new(c);
    d = wg_sample_rows(g, 128, 77, UINT32_MAX-127);
    wg_dataset *part = wg_sample_rows(g, 27, 77, UINT32_MAX-26);
    assert(g && d && part && !wg_data(d, 3));
    int counts[128] = {0};
    for (int i = 0; i < 128; ++i) ++counts[(int)wg_data(d, 1)[i]];
    for (int i = 0; i < 128; ++i) assert(counts[i] == 1);
    assert(!memcmp(wg_data(d, 0)+1010, wg_data(part, 0), 270*sizeof(double)));
    wg_data_free(d);
    wg_data_free(part);
    wg_free(g);
}

static void check_designs(void) {
    double c[10], ctl[] = {-1, 3, .01, 2};
    wg_defaults(WG_CLASSIFICATION, c);
    assert(!wg_new_controlled(c, 0, 0, 0, 0, 0, NULL, 0, 5, ctl, 3));
    wg_process *g = wg_new_controlled(c, 0, 0, 0, 0, 0, NULL, 0, 5, ctl, 4);
    assert(g && fabs(wg_balance(g)[2]-.01) < 1e-12 && wg_balance(g)[3] < .01);
    wg_dataset *d = wg_sample_rows(g, 2, 0, UINT32_MAX-1);
    wg_dataset *last = wg_sample_rows(g, 1, 0, UINT32_MAX);
    assert(d && last && !wg_sample_rows(g, 2, 0, UINT32_MAX));
    assert(!memcmp(wg_data(d, 0)+10, wg_data(last, 0), 10*sizeof(double)));
    wg_data_free(d);
    wg_data_free(last);
    wg_free(g);

    double f[] = {7, 6, 96, 6, .75, 4, 17, 0, 1};
    double x[14], out[14], values[192], features[576], credit[14];
    assert(!wg_function_check(f, 8));
    assert(wg_function_sample(f, 2, 42, 0, x, out, values, features));
    assert(wg_function_query(f, 2, x, 2, credit));
    assert(!wg_function_query(f, 2, x, 1, credit));
    for (int i = 0; i < 2; ++i) {
        double sum = 0;
        for (int j = 0; j < 7; ++j) sum += credit[i*7+j];
        assert(fabs(sum-out[i]) < 1e-12 && credit[i*7+6] == 0);
    }
    f[2] = 97;
    assert(!wg_function_check(f, 9));
    double s[] = {16777216, 5, 2./16777216, 1, 1, 1, 2};
    assert(wg_sparse_width(s, 7) == 2 && !wg_sparse_width(s, 6));
    assert(!wg_sparse_sample(s, 2, 1, 11, 0, x, values, out, features));
    assert(wg_sparse_sample(s, 2, 2, 11, 0, x, values, out, features));
    assert(x[0] < x[1] && x[2] < x[3] && out[4]+out[5] == 1);
    double shift[] = {5, 1, .2, 1};
    assert(!wg_shift_check(shift, 3));
    assert(!wg_shift_sample(shift, 2, 1, UINT32_MAX, x, out));
    assert(wg_shift_sample(shift, 2, 1, 0, x, out));
    assert(isnan(x[1]) && isnan(x[3]) && out[10] == 1 && out[11] == 1);
}

int main(void) {
    check_designs();
    check_class_controls();
    check_dense();
    check_dynamics();
    double params[] = {6,2,1,3,1,0,3,32,1}, x[24], out[6];
    assert(wg_sequence_extended(params, 1, 0, 0, x, out));
    assert(out[4] == 0 && out[5] == 0);
    params[6] = 4;
    assert(!wg_sequence_extended(params, 1, 0, 0, x, out));
    return 0;
}
