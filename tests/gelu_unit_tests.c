#include <stdio.h>
#include <stdlib.h>
#include <math.h>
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
  printf("igelu(%.1f):\n", x);
  printf("  Expected: %.13e \n", expected);
  printf("  Got:      %.13e \n", result);
  printf("  Result:   ");
  // Use a small relative tolerance for floating-point comparison.
  if (fabs((result - expected) / expected) < 0.0000000000001) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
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
  // The format takes a double; the float is promoted, so cast it explicitly.
  printf("igeluf(%.1f):\n", (double)x);
  printf("  Expected: %.9e \n", (double)expected);
  printf("  Got:      %.9e \n", (double)result);
  printf("  Result:   ");
  // Use a small relative tolerance for floating-point comparison; a float
  // carries about seven digits, so it is looser than the double one.
  if (fabs((result - expected) / expected) < 0.000001) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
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
  printf("igelul(%Lf):\n", x);
  printf("  Expected: %.13Le \n", expected);
  printf("  Got:      %.13Le \n", result);
  printf("  Result:   ");
  // Use a small relative tolerance for floating-point comparison.
  // fabsl would truncate the difference to a double; it keeps it a long double.
  if (fabsl((result - expected) / expected) < 0.0000000000001) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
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
  printf("igelu_derivative(%.1f):\n", x);
  printf("  Expected: %.13e \n", expected);
  printf("  Got:      %.13e \n", result);
  printf("  Result:   ");
  // Use a small relative tolerance for floating-point comparison.
  if (fabs((result - expected) / expected) < 0.0000000000001) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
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
  // The format takes a double; the float is promoted, so cast it explicitly.
  printf("igeluf_derivative(%.1f):\n", (double)x);
  printf("  Expected: %.9e \n", (double)expected);
  printf("  Got:      %.9e \n", (double)result);
  printf("  Result:   ");
  // Use a small relative tolerance for floating-point comparison; a float
  // carries about seven digits, so it is looser than the double one.
  if (fabs((result - expected) / expected) < 0.000001) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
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
  printf("igelul_derivative(%Lf):\n", x);
  printf("  Expected: %.13Le \n", expected);
  printf("  Got:      %.13Le \n", result);
  printf("  Result:   ");
  // Use a small relative tolerance for floating-point comparison.
  // fabsl would truncate the difference to a double; it keeps it a long double.
  if (fabsl((result - expected) / expected) < 0.0000000000001) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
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
 * {@inheritdoc}
 */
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
  // Tests Passed!.
  return EXIT_SUCCESS;
}
