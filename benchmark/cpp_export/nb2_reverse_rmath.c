/* Bind the ordinary-Enzyme external math call to the R runtime. */
#include <Rmath.h>
#undef digamma
double digamma(double x) { return Rf_digamma(x); }
