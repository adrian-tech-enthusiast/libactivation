/**
 * @file test_precision.c
 * @brief How exact a long double is on the machine that runs the tests.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include "test_precision.h"

/**
 * The rounding of the expected values in the tests, which have 25 digits. Some machines
 * have a long double with 34.
 */
#define EXPECTED_VALUE_EPSILON 1e-24

/** {@inheritdoc} */
double long_double_epsilon(void) {
  // With a 1 that stands here, the compiler would work out the sum itself.
  long double one = strtold("1", NULL);
  long double next = one + LDBL_EPSILON;
  if (next == one) {
    return DBL_EPSILON;
  }
  return fmax((double)LDBL_EPSILON, EXPECTED_VALUE_EPSILON);
}
