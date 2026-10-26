/* SPDX-License-Identifier: Apache-2.0 */
#include "gen_internal.h"
#include <float.h>
/* Marsaglia-Tsang rejection sampler for shape>1. Here shape=df/2>1.
   Original implementation of the published algorithm, not copied library code. */
double wg_gamma_shape(rng *r, double shape) {
    double d = shape-1.0/3, c = 1/sqrt(9*d);
    for (int attempt = 0; attempt < 10000; ++attempt) {
        double z = normal(r), v = 1+c*z;
        if (v <= 0) continue;
        v = v*v*v;
        double u = uniform(r), z2 = z*z;
        if (u < 1-.0331*z2*z2 || log(u) < .5*z2+d*(1-v+log(v))) return d*v;
    }
    return NAN;
}
/* Incomplete beta continued fraction, DLMF 8.17.22, evaluated by modified
   Lentz iteration. Symmetry selects the well-converging tail. */
static double beta_fraction(double a, double b, double x) {
    const double tiny = 1e-300;
    double c = 1, d = 1-(a+b)*x/(a+1);
    if (fabs(d) < tiny) d = copysign(tiny, d);
    d = 1/d;
    double h = d;
    for (int m = 1; m <= 10000; ++m) {
        double term = m*(b-m)*x/((a+2*m-1)*(a+2*m));
        d = 1+term*d; c = 1+term/c;
        if (fabs(d) < tiny) d = copysign(tiny, d);
        if (fabs(c) < tiny) c = copysign(tiny, c);
        d = 1/d; h *= d*c;
        term = -(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1));
        d = 1+term*d; c = 1+term/c;
        if (fabs(d) < tiny) d = copysign(tiny, d);
        if (fabs(c) < tiny) c = copysign(tiny, c);
        d = 1/d;
        double change = d*c;
        h *= change;
        if (fabs(change-1) < 8*DBL_EPSILON) return h;
    }
    return NAN;
}
static double student_log_tail(double t, double df) {
    if (!t) return -log(2.0);
    double ratio = t/sqrt(df), logx, x;
    if (ratio < 1) logx = -log1p(ratio*ratio);
    else logx = -2*log(ratio)-log1p(1/ratio/ratio);
    x = exp(logx);
    double a = df*.5, b = .5;
    double logbeta = lgamma(a)+lgamma(b)-lgamma(a+b);
    if (x < (a+1)/(a+b+2)) {
        /* logx stays meaningful after x underflows in the extreme tail. */
        return -log(2.0)+a*logx+b*log1p(-x)-logbeta+
               log(beta_fraction(a,b,x)/a);
    }
    double complement = -expm1(logx);
    double log_other = b*log(complement)+a*logx-logbeta+
                       log(beta_fraction(b,a,complement)/b);
    return -log(2.0)+log(-expm1(log_other));
}
double wg_student_quantile(double u, double df) {
    if (u == .5) return 0;
    double target = log(u < .5 ? u : 1-u), lo = 0, hi = 1;
    while (student_log_tail(hi, df) > target && hi < DBL_MAX/2) hi *= 2;
    for (int i = 0; i < 80; ++i) {
        double mid = lo+(hi-lo)*.5;
        double tail = student_log_tail(mid, df);
        if (!isfinite(tail)) return NAN;
        if (tail > target) lo = mid;
        else hi = mid;
    }
    /* Standardize to variance one, consistent with the response-noise SD API. */
    return (u < .5 ? -1 : 1)*(lo+(hi-lo)*.5)*sqrt((df-2)/df);
}

/* Inverse Poisson CDF for 0<rate<=100. Summing the small tail directly avoids
   a rounded CDF ceiling below u. Stored masses also avoid reverse-recurrence
   underflow for tiny rates. The upper loop terminates well below 1024. */
double wg_poisson_quantile(double u, double rate) {
    double mass = exp(-rate);
    if (u <= .5) {
        double cumulative = mass;
        for (int k = 0; k < 1024; ++k) {
            if (cumulative >= u) return k;
            mass *= rate/(k+1);
            cumulative += mass;
        }
        return NAN;
    }
    double masses[1024], target = 1-u;
    masses[0] = mass;
    int last = 0;
    while (last < 1023 && (last <= rate || mass > target*1e-17)) {
        ++last;
        mass *= rate/last;
        masses[last] = mass;
    }
    if (last == 1023) return NAN;
    double tail = 0;
    for (int k = last; k >= 0; --k) {
        tail += masses[k];
        if (tail > target) return k;
    }
    return NAN;
}
