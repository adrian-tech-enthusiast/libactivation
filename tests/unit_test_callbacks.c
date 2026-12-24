#include <stdio.h>
#include <test.h>
#include "unit_test_callbacks.h"

/**
 * The room for a check's name: the name of a function and its input.
 */
#define NAME_SIZE 64

/**
 * The largest difference that passes. A float carries about seven digits, so its
 * tolerance is larger.
 */
#define TOLERANCE 1e-13
#define TOLERANCE_F 1e-7f
#define TOLERANCE_L 1e-13L

/** {@inheritdoc} */
int unit_test_callback(double input, double expected_output, const char *callback_name, double (*callback)(double)) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%g)", callback_name, input);  // A name that is cut still names the function.
  double result = callback(input);
  return unit_test_value(name, result, expected_output, TOLERANCE);
}

/** {@inheritdoc} */
int unit_test_callbackf(float input, float expected_output, const char *callback_name, float (*callback)(float)) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%g)", callback_name, (double)input);  // A name that is cut still names the function.
  float result = callback(input);
  return unit_test_valuef(name, result, expected_output, TOLERANCE_F);
}

/** {@inheritdoc} */
int unit_test_callbackl(long double input, long double expected_output, const char *callback_name, long double (*callback)(long double)) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg)", callback_name, input);  // A name that is cut still names the function.
  long double result = callback(input);
  return unit_test_valuel(name, result, expected_output, TOLERANCE_L);
}
