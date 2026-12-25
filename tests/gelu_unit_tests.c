#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <test.h>
#include "../include/activation.h"
#include "unit_test_callbacks.h"
#include "gelu_unit_tests.h"

/**
 * The largest difference that passes in the left tail, as a part of the expected value.
 * A float carries about seven digits, so its tolerance is larger.
 */
#define RELATIVE_TOLERANCE 1e-13
#define RELATIVE_TOLERANCE_F 1e-6f
#define RELATIVE_TOLERANCE_L 1e-13L

/**
 * The numbers from -GRID_STEPS / GRID_STEPS_PER_UNIT to GRID_STEPS / GRID_STEPS_PER_UNIT, here
 * from -40 to 40: they reach from one tail, where the derivative is 0, to the other one.
 */
#define GRID_STEPS 5120
#define GRID_STEPS_PER_UNIT 128

/**
 * What the place of the derivative holds before a call: no derivative of the GELU is so large.
 */
#define UNTOUCHED 12345.0f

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
 * Unit testing for the igelu(x) function with a relative tolerance.
 *
 * The left-tail values are around 1e-23, far below the absolute tolerance the
 * other checks use, where any answer would pass; the comparison is relative.
 *
 * @param double x
 *   The double value.
 * @param double expected
 *   The expected double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelu_relative(double x, double expected) {
  double result = igelu(x);
  double tolerance = RELATIVE_TOLERANCE * fabs(expected);
  return unit_test_value("igelu(), the left tail", result, expected, tolerance);
}

/**
 * Unit testing for the igeluf(x) function with a relative tolerance.
 *
 * The left-tail values are around 1e-23, far below the absolute tolerance the
 * other checks use, where any answer would pass; the comparison is relative.
 *
 * @param float x
 *   The float value.
 * @param float expected
 *   The expected float value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igeluf_relative(float x, float expected) {
  float result = igeluf(x);
  float tolerance = RELATIVE_TOLERANCE_F * fabsf(expected);
  return unit_test_valuef("igeluf(), the left tail", result, expected, tolerance);
}

/**
 * Unit testing for the igelul(x) function with a relative tolerance.
 *
 * The left-tail values are around 1e-23, far below the absolute tolerance the
 * other checks use, where any answer would pass; the comparison is relative.
 *
 * @param long double x
 *   The long double value.
 * @param long double expected
 *   The expected long double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelul_relative(long double x, long double expected) {
  long double result = igelul(x);
  long double tolerance = RELATIVE_TOLERANCE_L * fabsl(expected);
  return unit_test_valuel("igelul(), the left tail", result, expected, tolerance);
}

/**
 * Unit testing for the igelu_derivative(x) function with a relative tolerance.
 *
 * The left-tail values are around 1e-22, far below the absolute tolerance the
 * other checks use, where any answer would pass; the comparison is relative.
 *
 * @param double x
 *   The double value.
 * @param double expected
 *   The expected double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelu_derivative_relative(double x, double expected) {
  double result = igelu_derivative(x);
  double tolerance = RELATIVE_TOLERANCE * fabs(expected);
  return unit_test_value("igelu_derivative(), the left tail", result, expected, tolerance);
}

/**
 * Unit testing for the igeluf_derivative(x) function with a relative
 * tolerance.
 *
 * The left-tail values are around 1e-22, far below the absolute tolerance the
 * other checks use, where any answer would pass; the comparison is relative.
 *
 * @param float x
 *   The float value.
 * @param float expected
 *   The expected float value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igeluf_derivative_relative(float x, float expected) {
  float result = igeluf_derivative(x);
  float tolerance = RELATIVE_TOLERANCE_F * fabsf(expected);
  return unit_test_valuef("igeluf_derivative(), the left tail", result, expected, tolerance);
}

/**
 * Unit testing for the igelul_derivative(x) function with a relative
 * tolerance.
 *
 * The left-tail values are around 1e-22, far below the absolute tolerance the
 * other checks use, where any answer would pass; the comparison is relative.
 *
 * @param long double x
 *   The long double value.
 * @param long double expected
 *   The expected long double value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelul_derivative_relative(long double x, long double expected) {
  long double result = igelul_derivative(x);
  long double tolerance = RELATIVE_TOLERANCE_L * fabsl(expected);
  return unit_test_valuel("igelul_derivative(), the left tail", result, expected, tolerance);
}

/**
 * Unit testing for the gelu value table, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_gelu_values(void) {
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
  // Count the rows of the value table: the loop reads its bound from the
  // table itself, so no row can be skipped.
  int value_row_count = sizeof inputs_a / sizeof inputs_a[0];
  for (int i = 0; i < value_row_count; i++) {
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
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the gelu derivative table, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_gelu_derivative_values(void) {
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
  // Count the rows of the derivative table: the loop reads its bound from
  // the table itself, so no row can be skipped.
  int derivative_row_count = sizeof inputs_b / sizeof inputs_b[0];
  for (int j = 0; j < derivative_row_count; j++) {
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
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the gelu left tail, at x = -10 in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_gelu_left_tail(void) {
  // The left tail: below about x = -8 in double, 1 + erf(x / sqrt(2))
  // cancels to 0 and loses every digit; the erfc form keeps them. Check
  // x = -10 against known answers with a relative tolerance, because the
  // values are around 1e-23, far below the absolute tolerance above. The
  // answers were computed in long double and cross-checked against
  // Python's math.erfc, then written to 13 significant digits.
  if (unit_test_igelul_relative(-10.0L, -7.619853024161e-23L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_igeluf_relative(-10.0f, -7.619853024161e-23f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_igelu_relative(-10.0, -7.619853024161e-23) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_igelul_derivative_relative(-10.0L, -7.618400096465e-22L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_igeluf_derivative_relative(-10.0f, -7.618400096465e-22f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_igelu_derivative_relative(-10.0, -7.618400096465e-22) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the igelu_with_derivative(x) function: it gives the same bits as
 * igelu(x) and igelu_derivative(x), with and without a place for the derivative.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelu_with_derivative(void) {
  int is_same = 1;
  for (int i = -GRID_STEPS; i <= GRID_STEPS; i++) {
    double x = (double)i / GRID_STEPS_PER_UNIT;
    double derivative = UNTOUCHED;
    double value = igelu_with_derivative(x, &derivative);
    double value_alone = igelu_with_derivative(x, NULL);
    double expected_value = igelu(x);
    double expected_derivative = igelu_derivative(x);
    int is_same_value = (value == expected_value) && (value_alone == expected_value);
    if ((is_same_value == 0) || (derivative != expected_derivative)) {
      is_same = 0;
    }
  }
  return unit_test_report("igelu_with_derivative()", is_same, "it gives the value and the derivative of the two other functions");
}

/**
 * Unit testing for the igeluf_with_derivative(x) function: it gives the same bits as
 * igeluf(x) and igeluf_derivative(x), with and without a place for the derivative.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igeluf_with_derivative(void) {
  int is_same = 1;
  for (int i = -GRID_STEPS; i <= GRID_STEPS; i++) {
    float x = (float)i / GRID_STEPS_PER_UNIT;
    float derivative = UNTOUCHED;
    float value = igeluf_with_derivative(x, &derivative);
    float value_alone = igeluf_with_derivative(x, NULL);
    float expected_value = igeluf(x);
    float expected_derivative = igeluf_derivative(x);
    int is_same_value = (value == expected_value) && (value_alone == expected_value);
    if ((is_same_value == 0) || (derivative != expected_derivative)) {
      is_same = 0;
    }
  }
  return unit_test_report("igeluf_with_derivative()", is_same, "it gives the value and the derivative of the two other functions");
}

/**
 * Unit testing for the igelul_with_derivative(x) function: it gives the same bits as
 * igelul(x) and igelul_derivative(x), with and without a place for the derivative.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_igelul_with_derivative(void) {
  int is_same = 1;
  for (int i = -GRID_STEPS; i <= GRID_STEPS; i++) {
    long double x = (long double)i / GRID_STEPS_PER_UNIT;
    long double derivative = UNTOUCHED;
    long double value = igelul_with_derivative(x, &derivative);
    long double value_alone = igelul_with_derivative(x, NULL);
    long double expected_value = igelul(x);
    long double expected_derivative = igelul_derivative(x);
    int is_same_value = (value == expected_value) && (value_alone == expected_value);
    if ((is_same_value == 0) || (derivative != expected_derivative)) {
      is_same = 0;
    }
  }
  return unit_test_report("igelul_with_derivative()", is_same, "it gives the value and the derivative of the two other functions");
}

/** {@inheritdoc} */
int run_gelu_unit_tests(void) {
  printf("Testing the GELU functions:\n");
  printf("------------------------------\n");
  if (unit_test_gelu_values() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("------------------------------\n");
  if (unit_test_gelu_derivative_values() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_gelu_left_tail() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  int failures = unit_test_igelu_with_derivative();
  failures += unit_test_igeluf_with_derivative();
  failures += unit_test_igelul_with_derivative();
  if (failures != 0) {
    return EXIT_FAILURE;
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}
