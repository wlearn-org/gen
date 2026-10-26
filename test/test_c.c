#include "gen.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

int main(void) {
    double config[10];
    const int sizes[] = {1, 2, 3, 5, 19, 199, 200, 201, 1000};
    int draws = 0;
    for (int k = 0; k < 17; ++k) {
        assert(wg_defaults(k, config));
        wg_process *g = wg_new(config);
        assert(g);
        for (unsigned s = 0; s < sizeof(sizes)/sizeof(*sizes); ++s) {
            int n = sizes[s], p = wg_cols(g);
            wg_dataset *a = wg_sample(g, n, 0), *b = wg_sample(g, n, 0);
            assert(a && b);
            assert(!memcmp(wg_data(a, 0), wg_data(b, 0), (size_t)n*p*sizeof(double)));
            assert(!memcmp(wg_data(a, 1), wg_data(b, 1), (size_t)n*sizeof(double)));
            for (int i = 0; i < n*p; ++i) assert(isfinite(wg_data(a, 0)[i]));
            for (int i = 0; i < n; ++i) assert(isfinite(wg_data(a, 1)[i]));
            wg_data_free(a); wg_data_free(b); ++draws;
        }
        assert(!wg_sample(g, 0, 0));
        assert(!wg_sample(g, INT32_MAX, 0));
        wg_free(g);
    }
    double x[] = {2, 100, .5, 2, .3};
    assert(fabs(wg_friedman(2, x) - atan((50-.005)/2)) < 1e-15);
    assert(fabs(wg_friedman(1, x) - hypot(2, 50-.005)) < 1e-14);
    assert(fabs(wg_friedman(0, x) - (10*sin(200*3.14159265358979323846)+20+1.5)) < 1e-14);
    assert(!wg_defaults(-1, config));
    wg_defaults(10, config);
    config[1] = NAN; assert(!wg_new(config));
    config[1] = 2; assert(!wg_new(config));
    config[2] = 2; config[5] = 1; assert(!wg_new(config));
    config[5] = 0; config[9] = -1; assert(!wg_new(config));
    wg_free(NULL); wg_data_free(NULL);
    wg_defaults(10, config);
    config[1] = 3; config[2] = 2; config[4] = 2;
    wg_process *g = wg_new_extended(config, 0, 1, .5, 7, 3, NULL, 0, 5);
    assert(g);
    double input[] = {0, 0, 0, 1, 2, 3}, output[6], levels[] = {.1, .5, .9};
    assert(wg_evaluate(g, input, 2, 3, 0, NULL, 0, output));
    assert(output[0] == 7);
    assert(fabs(output[1] - (wg_parameters(g)[0]+2*wg_parameters(g)[1]+13)) < 1e-14);
    assert(wg_evaluate(g, input, 2, 3, 2, levels, 3, output));
    assert(fabs(output[0] - (7+2*log(.2)/sqrt(2))) < 1e-14);
    assert(output[1] == 7);
    assert(!wg_evaluate(g, input, INT32_MAX, 3, 0, NULL, 0, output));
    assert(!wg_evaluate(g, input, 2, 3, 2, levels, 1025, output));
    assert(!wg_evaluate(g, input, 2, 2, 0, NULL, 0, output));
    assert(!wg_evaluate(g, input, 2, 3, 1, NULL, 0, output));
    assert(!wg_evaluate(g, input, 2, 3, 0, NULL, 0, NULL));
    input[0] = NAN;
    assert(!wg_evaluate(g, input, 2, 3, 0, NULL, 0, output));
    wg_free(g);
    assert(!wg_new_extended(config, 1, 0, 0, 0, 0, NULL, 0, 5));
    wg_defaults(9, config);
    double weights[] = {0, 1, 0};
    g = wg_new_extended(config, 1, 0, 0, 0, 0, weights, 3, 5);
    assert(g);
    weights[1] = 0;
    wg_dataset *draw = wg_sample(g, 200, 9);
    assert(draw && wg_data(draw, 3));
    for (int i = 0; i < 200; ++i) {
        assert(wg_data(draw, 1)[i] == 1);
        assert(wg_data(draw, 3)[3*i+1] == 1);
    }
    wg_data_free(draw); wg_free(g);
    assert(!wg_new_extended(config, 1, 0, 0, 0, 0, weights, 3, 5));
    assert(!wg_new_extended(config, 1, 0, 0, 0, 0, NULL, 3, 5));
    printf("%d deterministic edge-size cases plus formula/validation checks passed\n", draws);
    return 0;
}
