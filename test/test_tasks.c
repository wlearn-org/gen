/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_tasks.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    double config[] = {1, 4, 2, 8, 6, 2, 1, .6, -.6};
    double x[64], out[160], one[5], feature;
    double grid[] = {0, 1, 2, 4}, values[128];
    double sizes[] = {3, 5, 24}, cuts[] = {-.7, 0, .7};
    for (uint32_t seed = 0; seed < 1000; ++seed) {
        assert(wg_survival_sample(config, 1, 32, seed, 0, x, out));
        assert(wg_survival_sample(config, 1, 1, seed, 31, &feature, one));
        assert(feature == x[31]);
        for (int j = 0; j < 5; ++j) assert(one[j] == out[j*32+31]);
        assert(wg_survival_evaluate(config, 1, x, 32, WG_SURVIVAL, grid, 4, values));
        for (int i = 0; i < 32; ++i) {
            double *s = values + 4*i;
            assert(s[0] == 1 && s[1] >= s[2] && s[2] >= s[3]);
            assert(fabs(s[3] - exp(-.5*exp(.6*x[i])-2*exp(-.6*x[i]))) < 1e-14);
        }
        assert(wg_ranking_sample(sizes, 3, 32, seed, 0, cuts, 3, .2, x, out));
        assert(out[32] == 0 && out[35] == 1 && out[40] == 2);
        for (int i = 0; i < 32; ++i) {
            assert(out[i] >= 0 && out[i] <= 3);
            assert(out[64+i] == (x[2*i] > 0 ? x[2*i+1] : -x[2*i+1]));
        }
    }
    assert(isnan(wg_bayes_center(0, 1)));
    assert(fabs(wg_bayes_center(.1, 4)*2-1.2815515655446004) < 1e-12);
    assert(!wg_survival_sample(config, 1, 2, 0, UINT32_MAX, x, out));
    assert(!wg_survival_sample(config, 1, INT32_MAX, 0, 0, x, out));
    assert(!wg_survival_evaluate(config, 1, x, 32, WG_EVENT_QUANTILE, grid, 4, values));
    assert(!wg_survival_evaluate(config, 1, x, INT32_MAX, WG_HAZARD, grid, 4, values));
    assert(!wg_ranking_sample(sizes, 3, 31, 0, 0, cuts, 3, 0, x, out));
    assert(!wg_ranking_sample(sizes, 3, 33, 0, 0, cuts, 3, 0, x, out));
    assert(!wg_ranking_sample(sizes, 3, 32, 0, INT32_MAX, cuts, 3, 0, x, out));
    puts("1000 paired survival and ranking checks passed");
    return 0;
}
