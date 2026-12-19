/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WG_PROCESS_H
#define WG_PROCESS_H
#include "gen_internal.h"

enum { CONFIG_SIZE = 10, MAX_FEATURES = 4096, MAX_CLASSES = 128 };
struct wg_process {
    double config[CONFIG_SIZE];
    int kind, p, informative, classes, count;
    double *parameters;
    int sampling, noise_distribution;
    double noise_slope, intercept, interaction, noise_df;
    double *class_weights;
    double *order, *display_parameters, *transition;
    double calibration[3];
    double balance[4], *multi;
};
struct wg_dataset {
    double *values;
    int rows, cols, classes, transition;
};

int wg_multiclass(wg_process *g, const double *target, double sd);
void wg_observed_probabilities(const wg_process *g, const double *original, double *out);
void wg_apply_controls(const wg_process *g, wg_dataset *d, uint32_t seed, int keyed, uint32_t offset);
#endif
