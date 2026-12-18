#include <stdio.h>
#include <stdlib.h>
#include "../include/activation.h"
#include "unit_test_callbacks.h"
#include "tanh_unit_tests.h"

/**
 * Unit testing for the itanh(x) function.
 *
 * @param double x
 *   The double value.
 * @param double expected
 *   The expected double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_itanh(double x, double expected) {
  return unit_test_callback(x, expected, "itanh", itanh);
}

/**
 * Unit testing for the itanhf(x) function.
 *
 * @param float x
 *   The float value.
 * @param float expected
 *   The expected float value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_itanhf(float x, float expected) {
  return unit_test_callbackf(x, expected, "itanhf", itanhf);
}

/**
 * Unit testing for the itanhl(x) function.
 *
 * @param long double x
 *   The long double value.
 * @param long double expected
 *   The expected long double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_itanhl(long double x, long double expected) {
  return unit_test_callbackl(x, expected, "itanhl", itanhl);
}

/**
 * Unit testing for the itanh_derivative(x) function.
 *
 * @param double x
 *   The double value.
 * @param double expected
 *   The expected double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_itanh_derivative(double x, double expected) {
  return unit_test_callback(x, expected, "itanh_derivative", itanh_derivative);
}

/**
 * Unit testing for the itanhf_derivative(x) function.
 *
 * @param float x
 *   The float value.
 * @param float expected
 *   The expected float value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_itanhf_derivative(float x, float expected) {
  return unit_test_callbackf(x, expected, "itanhf_derivative", itanhf_derivative);
}

/**
 * Unit testing for the itanhl_derivative(x) function.
 *
 * @param long double x
 *   The long double value.
 * @param long double expected
 *   The expected long double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_itanhl_derivative(long double x, long double expected) {
  return unit_test_callbackl(x, expected, "itanhl_derivative", itanhl_derivative);
}

/**
 * Unit testing for the tanh value table, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_tanh_values(void) {
  long double inputs_a[][2] = {
      // tanh(0) expected to be 0.
      {0.0, 0.0},
      // tanh(1) approx 0.7615941559558.
      {1.0, 0.7615941559558},
      // tanh(-1) approx -0.7615941559558.
      {-1.0, -0.7615941559558},
      // tanh(5) should be close to 1.
      {5.0, 0.9999092042626},
      // tanh(-5.0) should be close to -1.
      {-5.0, -0.9999092042626},
      // tanh(20.0) expected to be 1.
      {20.0, 1.0000000000000},
      // tanh(-20.0) expected to be -1.
      {-20.0, -1.0000000000000},
      // tanh(400.0) expected to be 1: exp(2 * 400) overflows a double, so
      // the function must pick a form whose exponential does not overflow.
      {400.0, 1.0000000000000},
      // tanh(1000.0) expected to be 1, for the same reason.
      {1000.0, 1.0000000000000},
      // tanh(-400.0) expected to be -1: it guards the negative branch.
      {-400.0, -1.0000000000000},
      // tanh(7000.0) expected to be 1: past this x even the long double
      // exponential overflows.
      {7000.0, 1.0000000000000},
  };
  // Count the rows of the value table: the loop reads its bound from the
  // table itself, so no row can be skipped.
  int value_row_count = sizeof inputs_a / sizeof inputs_a[0];
  for (int i = 0; i < value_row_count; i++) {
    if (unit_test_itanhl(inputs_a[i][0], inputs_a[i][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_itanhf((float)inputs_a[i][0], (float)inputs_a[i][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_itanh((double)inputs_a[i][0], (double)inputs_a[i][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the tanh derivative table, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_tanh_derivative_values(void) {
  double inputs_b[][2] = {
      // tanh'(0) should be close to 1.0.
      {0.0, 1.0000000000000},
      // tanh'(1) approx 0.4199743416140.
      {1.0, 0.4199743416140},
      // tanh'(-1.0) approx 0.4199743416140.
      {-1.0, 0.4199743416140},
      // tanh'(2.0) approx 0.0706508248532.
      {2.0, 0.0706508248532},
      // tanh'(-2.0) should 0.0706508248532.
      {-2.0, 0.0706508248532},
      // tanh'(5.0) should 0.0001815832309.
      {5.0, 0.0001815832309},
      // tanh'(-5.0) should 0.0001815832309.
      {-5.0, 0.0001815832309},
      // tanh'(400.0) expected to be 0: the true derivative, about
      // 4 * exp(-800), is negligible at this magnitude.
      {400.0, 0.0000000000000},
      // tanh'(7000.0) expected to be 0, for the same reason.
      {7000.0, 0.0000000000000},
  };
  // Count the rows of the derivative table: the loop reads its bound from
  // the table itself, so no row can be skipped.
  int derivative_row_count = sizeof inputs_b / sizeof inputs_b[0];
  for (int j = 0; j < derivative_row_count; j++) {
    if (unit_test_itanhl_derivative(inputs_b[j][0], inputs_b[j][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_itanhf_derivative((float)inputs_b[j][0], (float)inputs_b[j][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_itanh_derivative(inputs_b[j][0], inputs_b[j][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * {@inheritdoc}
 */
int run_tanh_unit_tests(void) {
  printf("Testing the tanh functions:\n");
  printf("------------------------------\n");
  if (unit_test_tanh_values() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("------------------------------\n");
  if (unit_test_tanh_derivative_values() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}
