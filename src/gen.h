/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WLEARN_GEN_H
#define WLEARN_GEN_H
#include <stdint.h>
#if defined(_WIN32)
#define WG_API __declspec(dllexport)
#else
#define WG_API __attribute__((visibility("default")))
#endif
/* Stable kind IDs used by the C ABI and recipe bindings. Do not reorder. */
typedef enum {
    WG_FRIEDMAN1 = 0,
    WG_FRIEDMAN2 = 1,
    WG_FRIEDMAN3 = 2,
    WG_HASTIE = 3,
    WG_MOONS = 4,
    WG_SPIRALS = 5,
    WG_PEAK = 6,
    WG_RINGNORM = 7,
    WG_CIRCLES = 8,
    WG_BLOBS = 9,
    WG_REGRESSION = 10,
    WG_CLASSIFICATION = 11,
    WG_XOR = 12,
    WG_TWONORM = 13,
    WG_THREENORM = 14,
    WG_SWISS_ROLL = 15,
    WG_WAVEFORM = 16
} wg_kind;
/* Config doubles: kind, features, informative, classes, noise, correlation,
   cluster_std, separation, cycles, process_seed. Integer fields are validated.
   Handles own allocations. Dataset arrays remain valid until wg_data_free(). */
typedef struct wg_process wg_process;
typedef struct wg_dataset wg_dataset;
WG_API int wg_defaults(int kind, double *config);
WG_API wg_process *wg_new(const double *config);
/* Extension options are immutable and copied. sampling: 0 balanced, 1 IID;
   noise_distribution: 0 Gaussian, 1 unit-variance Laplace, 2 unit-variance logistic,
   3 centered unit-variance exponential, 4 unit-variance Student-t.
   noise_df: (2,1000], defaults to 5; other noise kinds require the default.
   class_weights (optional) are nonnegative relative mixture weights, IID only. */
WG_API wg_process *wg_new_extended(const double *config, int32_t sampling,
    int32_t noise_distribution, double noise_slope, double intercept,
    double interaction, const double *class_weights, int32_t class_weight_count, double noise_df);
/* Optional controls: shuffle seed (-1 disables), calibration (0 none, 1
   population R², 2 variance ratio, 3 binary classification), target (0 if
   disabled, class-1 prevalence in mode 3). Mode 3 also takes a log-odds SD.
   Mode 4 uses RMS pairwise log-odds SD followed by one probability per
   class (3..128) in place of the scalar target.
   Then optionally a square row-stochastic matrix from original to observed class. */
WG_API wg_process *wg_new_controlled(const double *config, int32_t sampling,
    int32_t noise_distribution, double noise_slope, double intercept,
    double interaction, const double *class_weights, int32_t class_weight_count,
    double noise_df, const double *controls, int32_t length);
/* Process-owned, NULL when disabled. Order maps displayed to original columns.
   Calibration holds signal variance, noise variance and baseline noise SD. */
WG_API const double *wg_feature_order(const wg_process *);
WG_API const double *wg_calibration(const wg_process *);
/* Population summaries before label corruption. Process owned. Binary:
   intercept, log-odds SD, prevalence, estimated Bayes error. Multiclass:
   k intercepts, k integrated prevalences, strength, estimated Bayes error. */
WG_API const double *wg_balance(const wg_process *);
WG_API void wg_free(wg_process *process);
WG_API wg_dataset *wg_sample(const wg_process *process, int32_t rows, uint32_t seed);
/* Absolute rows. Balanced mixtures permute one copy of each class per block. */
WG_API wg_dataset *wg_sample_rows(const wg_process *, int32_t rows, uint32_t seed, uint32_t offset);
WG_API void wg_data_free(wg_dataset *dataset);
/* Fields: 0 X, 1 y, 2 clean_target, 3 probabilities (softmax or IID Gaussian
   mixtures), 4 original labels and 5 original probabilities with a transition.
   Unsupported probability fields return NULL. */
WG_API const double *wg_data(const wg_dataset *dataset, int field);
WG_API int32_t wg_cols(const wg_process *process);
WG_API int32_t wg_classes(const wg_process *process);
/* Fixed parameters in displayed order: coefficient matrix or blob centers, otherwise empty. */
WG_API const double *wg_parameters(const wg_process *process);
WG_API int32_t wg_parameter_count(const wg_process *process);
WG_API const char *wg_error(void);
/* Arbitrary-X truth. operation: 0 mean, 1 probability, 2 quantile, 3 noise SD,
   4 original probability.
   X is row-major rows*cols. Caller owns output: rows doubles for mean/SD,
   rows*classes for both probabilities, rows*level_count for quantiles. No aliasing.
   Levels must be finite and strictly between 0 and 1; their order is preserved.
   Returns 0 on invalid/unsupported input; output is then unspecified. */
WG_API int wg_evaluate(const wg_process *process, const double *x, int32_t rows,
    int32_t cols, int32_t operation, const double *levels, int32_t level_count,
    double *output);
/* Positive center coordinate for equal-prior N(+/-m, I) with equal
   coordinates. Target error in (0, 0.5]. Returns NaN on invalid input. */
WG_API double wg_bayes_center(double error, int32_t p);
/* Pure, noise-free reference response; Friedman1 requires >=5 values. */
WG_API double wg_friedman(int kind, const double *x);
#endif
