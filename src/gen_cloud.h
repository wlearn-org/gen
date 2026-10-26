/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WG_CLOUD_H
#define WG_CLOUD_H
#include "gen.h"
typedef struct wg_cluster wg_cluster;
/* centers/lines: k*p; covariances: k*p*p. df=0 is Gaussian; df>2 is
   Student-t with this scale matrix (covariance is scale*df/(df-2)). */
WG_API wg_cluster *wg_cluster_new(int32_t k, int32_t p, const double *centers,
                          const double *covariances, const double *weights,
                          const double *lines, double df);
WG_API void wg_cluster_free(wg_cluster *);
WG_API int wg_cluster_sample(const wg_cluster *, int32_t n, uint32_t seed, uint32_t offset,
                      double *x, double *labels, double *locations);
/* Modes: global shift, local perturbation, dependency replacement, small cluster.
   Inputs are immutable. affected flags mark attempted injection, not detectability. */
WG_API int wg_contaminate(const double *x, int32_t n, int32_t p, int32_t mode,
                   double rate, double magnitude, uint32_t seed,
                   double *out, uint8_t *affected);
#endif
