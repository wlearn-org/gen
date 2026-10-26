#include "gen.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
/* Invalid configurations and repeated ownership paths under sanitizers. */
int main(void) {
    double c[10];
    uint32_t state = 17;
    for (int round = 0; round < 3000; ++round) {
        state = state*1664525u+1013904223u;
        int kind = state%17;
        wg_defaults(kind, c);
        if (round%3 == 0) {
            double bad[] = {-1, NAN, INFINITY, 1e300, .5};
            c[(state>>8)%10] = bad[(state>>16)%5];
        }
        double weights[] = {1, 2, 3};
        wg_process *g = round%2 ? wg_new(c) : wg_new_extended(c, (state>>3)%2,
            (state>>5)%5, (state>>7)%3, (state>>10)%3, 0,
            round%5 ? NULL : weights, round%5 ? 0 : 3, 5);
        if (g) {
            wg_dataset *d = wg_sample(g, 1+(int)(state%257), state);
            assert(d);
            double out[128], levels[] = {.001, .5, .999};
            for (int operation = 0; operation < 4; ++operation) {
                /* Unsupported truth queries are expected for some families. */
                wg_evaluate(g, wg_data(d, 0), 1, wg_cols(g), operation,
                    operation == 2 ? levels : NULL, operation == 2 ? 3 : 0, out);
            }
            wg_data_free(d);
            wg_free(g);
        }
    }
    puts("3000 configuration/ownership probes passed");
}
