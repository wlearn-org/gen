/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_table.h"
#include "gen_cloud.h"
#include "gen_internal.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    wg_column_config c[3] = {
        {0,0,-1,0,0,1,1,0,1,0,0},
        {7,0,0,2,0,1,1,.2,1,0,3},
        {0,0,-1,0,0,.1,1,0,1,3,0}
    };
    double effects[9] = {0,0,0,0,0,0,2,0,0};
    double corr[9] = {1,0,0,0,1,0,0,0,1}, weights[3] = {0,2,1};
    for (int round = 0; round < 1000; ++round) {
        c[2].function = round%5;
        c[1].distribution = round%8;
        c[1].weight_count = round%8 >= 6 ? 3 : 0;
        wg_table *g = wg_table_new(c, 3, effects, corr, weights, 3);
        assert(g);
        wg_table_batch *b = wg_table_sample(g, 37, (uint32_t)round, 20, NULL);
        assert(b);
        const double *v = wg_table_data(b, 0);
        for (int i = 0; i < 37; ++i) {
            assert(isfinite(v[3*i+1]));
            if (round%8 == 7) assert(isnan(wg_table_data(b, 1)[3*i+1]));
            else assert(isfinite(wg_table_data(b, 1)[3*i+1]));
            if (round%8 >= 6) assert(v[3*i+1] == 1 || v[3*i+1] == 2);
            assert(!wg_table_mask(b)[3*i]);
        }
        double intervention[3] = {3,NAN,NAN};
        wg_table_batch *other = wg_table_sample(g, 37, (uint32_t)round, 20, intervention);
        assert(other);
        for (int i = 0; i < 37; ++i) assert(wg_table_data(other,0)[3*i] == 3);
        wg_table_batch_free(other); wg_table_batch_free(b); wg_table_free(g);
    }
    assert(!wg_table_new(c, 0, effects, corr, weights, 3));
    corr[1] = .5;
    assert(!wg_table_new(c, 3, effects, corr, weights, 3));
    corr[1] = 0;
    c[0].missing_rate = .2;
    assert(!wg_table_new(c, 3, effects, corr, weights, 3));
    double centers[4] = {0,0,2,3}, covariance[8] = {1,.5,.5,2,0,0,0,0};
    double lines[4] = {0,0,1,2}, w[2] = {1,2};
    double x[74], y[37], locations[74], out[74]; uint8_t mask[74];
    for (int round = 0; round < 1000; ++round) {
        wg_cluster *g = wg_cluster_new(2, 2, centers, covariance, w, lines, round%2 ? 0 : 5);
        assert(g && wg_cluster_sample(g,37,(uint32_t)round,0,x,y,locations));
        assert(!wg_cluster_sample(g,37,0,UINT32_MAX,x,y,locations));
        for (int kind = 0; kind < 4; ++kind) {
            assert(wg_contaminate(x,37,2,kind,.3,5,(uint32_t)round,out,mask));
            for (int j = 0; j < 74; ++j) assert(isfinite(out[j]) && (mask[j] || x[j] == out[j]));
        }
        wg_cluster_free(g);
    }
    covariance[0] = -1;
    assert(!wg_cluster_new(2,2,centers,covariance,w,lines,0));
    x[0] = NAN;
    assert(!wg_contaminate(x,37,2,0,.1,5,0,out,mask));
    assert(wg_poisson_quantile(1-0x1p-52, 1.749174587293647) == 21);
    puts("2000 structured ownership probes, four contamination modes and invalid inputs passed");
    return 0;
}
