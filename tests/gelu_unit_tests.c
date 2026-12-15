#include <stdio.h>
#include <stdlib.h>
#include "../include/activation.h"
#include "unit_test_callbacks.h"
#include "gelu_unit_tests.h"

/**
 * Unit testing for the igelu(x) function.
 *
 * @param double x
 *   The double value.
 * @param double expected
 *   The expected double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelu(double x, double expected) {
  return unit_test_callback(x, expected, "igelu", igelu);
}

/**
 * Unit testing for the igeluf(x) function.
 *
 * @param float x
 *   The float value.
 * @param float expected
 *   The expected float value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igeluf(float x, float expected) {
  return unit_test_callbackf(x, expected, "igeluf", igeluf);
}

/**
 * Unit testing for the igelul(x) function.
 *
 * @param long double x
 *   The long double value.
 * @param long double expected
 *   The expected long double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelul(long double x, long double expected) {
  return unit_test_callbackl(x, expected, "igelul", igelul);
}

/**
 * Unit testing for the igelu_derivative(x) function.
 *
 * @param double x
 *   The double value.
 * @param double expected
 *   The expected double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelu_derivative(double x, double expected) {
  return unit_test_callback(x, expected, "igelu_derivative", igelu_derivative);
}

/**
 * Unit testing for the igeluf_derivative(x) function.
 *
 * @param float x
 *   The float value.
 * @param float expected
 *   The expected float value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igeluf_derivative(float x, float expected) {
  return unit_test_callbackf(x, expected, "igeluf_derivative", igeluf_derivative);
}

/**
 * Unit testing for the igelul_derivative(x) function.
 *
 * @param long double x
 *   The long double value.
 * @param long double expected
 *   The expected long double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelul_derivative(long double x, long double expected) {
  return unit_test_callbackl(x, expected, "igelul_derivative", igelul_derivative);
}

/**
 * {@inheritdoc}
 */
int run_gelu_unit_tests() {
  printf("Testing the GELU functions:\n");
  printf("------------------------------\n");
  long double inputs_a[][2] = {
      // gelu(0) expected to be 0.
      {0.0, 0.0},
      // gelu(1) approx 0.8413447460685.
      {1.0, 0.8413447460685},
      // gelu(-1) approx -0.1586552539315.
      {-1.0, -0.1586552539315},
      // gelu(2) approx 1.9544997361036.
      {2.0, 1.9544997361036},
      // gelu(-2) approx -0.0455002638964.
      {-2.0, -0.0455002638964},
      // gelu(400) expected to be 400: erf(400 / sqrt(2)) is 1 at this
      // precision, so the result is exactly x.
      {400.0, 400.0000000000000},
      // gelu(-400) expected to be 0: erf(-400 / sqrt(2)) is -1, so
      // 1 + erf is 0 and the product underflows to a negative zero.
      {-400.0, 0.0},
  };
  for (int i = 0; i < 7; i++) {
    if (unit_test_igelul(inputs_a[i][0], inputs_a[i][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_igeluf((float)inputs_a[i][0], (float)inputs_a[i][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_igelu((double)inputs_a[i][0], (double)inputs_a[i][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  printf("------------------------------\n");
  double inputs_b[][2] = {
      // gelu'(0) expected to be 0.5: Phi(0) is 0.5 and x * phi(x) is 0.
      {0.0, 0.5000000000000},
      // gelu'(1) approx 1.0833154705877.
      {1.0, 1.0833154705877},
      // gelu'(-1) approx -0.0833154705877.
      {-1.0, -0.0833154705877},
      // gelu'(2) approx 1.0852318010782.
      {2.0, 1.0852318010782},
      // gelu'(-2) approx -0.0852318010782.
      {-2.0, -0.0852318010782},
      // gelu'(400) expected to be 1: Phi(400) is 1 and 400 * phi(400)
      // underflows to 0.
      {400.0, 1.0000000000000},
      // gelu'(-400) expected to be 0: both Phi(-400) and the density term
      // underflow to 0.
      {-400.0, 0.0},
  };
  for (int j = 0; j < 7; j++) {
    if (unit_test_igelul_derivative(inputs_b[j][0], inputs_b[j][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_igeluf_derivative((float)inputs_b[j][0], (float)inputs_b[j][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_igelu_derivative((double)inputs_b[j][0], (double)inputs_b[j][1]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}