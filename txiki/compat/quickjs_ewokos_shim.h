#ifndef EWOKOS_SHIM_H
#define EWOKOS_SHIM_H
#include <alloca.h>
#include <pthread.h>
#include <time.h>
double expm1(double);
double log1p(double);
#define signbit(x) __builtin_signbit(x)
#endif
