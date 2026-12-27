/**
 * @file gelu_unit_tests.c
 * @brief The tests of the functions that give GELU and its derivative in one call.
 *
 * known_value_unit_tests.c compares activation_gelu() and activation_gelu_derivative() with values that are
 * known. So it is enough here that the one call gives the same as these two.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/activation.h"
#include "gelu_unit_tests.h"

/**
 * The inputs go from -GRID_STEPS / GRID_STEPS_PER_UNIT to the same number above 0, here
 * from -40 to 40: they reach from one end, where the derivative is 0, to the other one,
 * where it is 1.
 */
#define GRID_STEPS 5120
#define GRID_STEPS_PER_UNIT 128

/**
 * What the place of the derivative holds before a call: no derivative of GELU is so large.
 */
#define UNTOUCHED 9.0L

/**
 * What the functions give for one input.
 */
struct gelu_results {

  /**
   * The value, from the call that gives the derivative too.
   *
   * @var long double value.
   */
  long double value;

  /**
   * The derivative, from the same call.
   *
   * @var long double derivative.
   */
  long double derivative;

  /**
   * The value, from the call without a place for the derivative.
   *
   * @var long double value_alone.
   */
  long double value_alone;

  /**
   * What the function for the value gives.
   *
   * @var long double expected_value.
   */
  long double expected_value;

  /**
   * What the function for the derivative gives.
   *
   * @var long double expected_derivative.
   */
  long double expected_derivative;
};

/**
 * Call the functions of one precision.
 *
 * @param long double x
 *   The input.
 *
 * @return struct gelu_results
 *   What they give.
 */
typedef struct gelu_results (*gelu_function)(long double x);

/**
 * Call the functions for double.
 *
 * @param long double x
 *   The input.
 *
 * @return struct gelu_results
 *   What they give.
 */
static struct gelu_results run_gelu(long double x) {
  double input = (double)x;
  double derivative = (double)UNTOUCHED;
  struct gelu_results results;
  results.value = activation_gelu_with_derivative(input, &derivative);
  results.derivative = derivative;
  results.value_alone = activation_gelu_with_derivative(input, NULL);
  results.expected_value = activation_gelu(input);
  results.expected_derivative = activation_gelu_derivative(input);
  return results;
}

/**
 * Call the functions for float.
 *
 * @param long double x
 *   The input.
 *
 * @return struct gelu_results
 *   What they give.
 */
static struct gelu_results run_geluf(long double x) {
  float input = (float)x;
  float derivative = (float)UNTOUCHED;
  struct gelu_results results;
  results.value = activation_gelu_with_derivativef(input, &derivative);
  results.derivative = derivative;
  results.value_alone = activation_gelu_with_derivativef(input, NULL);
  results.expected_value = activation_geluf(input);
  results.expected_derivative = activation_gelu_derivativef(input);
  return results;
}

/**
 * Call the functions for long double.
 *
 * @param long double x
 *   The input.
 *
 * @return struct gelu_results
 *   What they give.
 */
static struct gelu_results run_gelul(long double x) {
  long double derivative = UNTOUCHED;
  struct gelu_results results;
  results.value = activation_gelu_with_derivativel(x, &derivative);
  results.derivative = derivative;
  results.value_alone = activation_gelu_with_derivativel(x, NULL);
  results.expected_value = activation_gelul(x);
  results.expected_derivative = activation_gelu_derivativel(x);
  return results;
}

/**
 * Tell whether the one call gives the same as the two others, for one input.
 *
 * @param gelu_function run
 *   What calls the functions.
 * @param long double x
 *   The input.
 *
 * @return int
 *   1 when all numbers are the same, bit for bit; otherwise 0.
 */
static int has_same_results(gelu_function run, long double x) {
  struct gelu_results results = run(x);
  int is_same_value = unit_test_is_same_numberl(results.value, results.expected_value);
  int is_same_value_alone = unit_test_is_same_numberl(results.value_alone, results.expected_value);
  int is_same_derivative = unit_test_is_same_numberl(results.derivative, results.expected_derivative);
  return is_same_value != 0 && is_same_value_alone != 0 && is_same_derivative != 0;
}

/**
 * Compare the results for all inputs of the grid, and for the ones that aren't finite.
 *
 * @param const char *name
 *   The name of the function.
 * @param gelu_function run
 *   What calls the functions.
 *
 * @return int
 *   The number of failures.
 */
static int check_same_results(const char *name, gelu_function run) {
  int same_count = 0;
  for (int i = -GRID_STEPS; i <= GRID_STEPS; i++) {
    long double x = (long double)i / GRID_STEPS_PER_UNIT;
    same_count += has_same_results(run, x);
  }
  int failure_count = unit_test_report(name, same_count == 2 * GRID_STEPS + 1, "gives the value and the derivative of the two other functions");
  int is_same_at_ends = has_same_results(run, INFINITY) && has_same_results(run, -INFINITY);
  failure_count += unit_test_report(name, is_same_at_ends, "gives the same as they do for the infinities");
  int is_same_for_nan = has_same_results(run, NAN);
  failure_count += unit_test_report(name, is_same_for_nan, "gives the same as they do for NaN");
  return failure_count;
}

/** {@inheritdoc} */
int run_gelu_unit_tests(void) {
  int failure_count = check_same_results("activation_gelu_with_derivative()", run_gelu);
  failure_count += check_same_results("activation_gelu_with_derivativef()", run_geluf);
  failure_count += check_same_results("activation_gelu_with_derivativel()", run_gelul);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
