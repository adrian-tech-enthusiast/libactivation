/**
 * @file known_value_unit_tests.c
 * @brief The tests of the functions that take one number.
 *
 * The expected values were calculated with 113 bits, by libquadmath of gcc, from the
 * definitions in the header. They have 25 digits, which is more than a long double keeps.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/activation.h"
#include "known_value_unit_tests.h"
#include "test_precision.h"

/**
 * The room for a check's name: the name of a function and its input.
 */
#define NAME_SIZE 64

/**
 * An input, and the result that is right for it. Each input is exact in a float too.
 */
struct known_value {

  /**
   * The input.
   *
   * @var long double x.
   */
  long double x;

  /**
   * The result.
   *
   * @var long double expected.
   */
  long double expected;
};

/**
 * A function in its three precisions, and the values that are known.
 */
struct known_function {

  /**
   * The name of the one for double.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The function for double.
   *
   * @var double (*for_double)(double).
   */
  double (*for_double)(double);

  /**
   * The function for float.
   *
   * @var float (*for_float)(float).
   */
  float (*for_float)(float);

  /**
   * The function for long double.
   *
   * @var long double (*for_long_double)(long double).
   */
  long double (*for_long_double)(long double);

  /**
   * The known values.
   *
   * @var const struct known_value *values.
   */
  const struct known_value *values;

  /**
   * How many there are.
   *
   * @var size_t value_count.
   */
  size_t value_count;

  /**
   * The largest error that passes, as a part of the result, counted in the
   * epsilon of the precision.
   *
   * @var int epsilon_count.
   */
  int epsilon_count;
};

/**
 * Values of the sigmoid.
 */
static const struct known_value sigmoid_values[] = {
  {0.0L, 0.5L},
  {1.0L, 0.7310585786300048792511592L},
  {-1.0L, 0.2689414213699951207488408L},
  {10.0L, 0.9999546021312975656054952L},
  {-10.0L, 4.539786870243439450477623e-05L},
  {-80.0L, 1.804851387845415172312128e-35L},
  {400.0L, 1.0L},
  {INFINITY, 1.0L},
  {-INFINITY, 0.0L},
  {NAN, NAN},
};

/**
 * Values of the derivative of the sigmoid: the same on both sides of 0.
 */
static const struct known_value sigmoid_derivative_values[] = {
  {0.0L, 0.25L},
  {1.0L, 0.1966119332414818525374247L},
  {-1.0L, 0.1966119332414818525374247L},
  {2.0L, 0.1049935854035065173486242L},
  {-2.0L, 0.1049935854035065173486242L},
  {10.0L, 4.539580773595167103244204e-05L},
  {30.0L, 9.357622968838423302763293e-14L},
  {-30.0L, 9.357622968838423302763293e-14L},
  {80.0L, 1.804851387845415172312128e-35L},
  {INFINITY, 0.0L},
  {-INFINITY, 0.0L},
  {NAN, NAN},
};

/**
 * Values of tanh. Near 0 it is nearly x.
 */
static const struct known_value tanh_values[] = {
  {0.0L, 0.0L},
  {0x1p-30L, 9.313225746154785153557355e-10L},
  {-0x1p-30L, -9.313225746154785153557355e-10L},
  {0x1p-10L, 0.0009765621895592602185840753L},
  {0.25L, 0.2449186624037091292778011L},
  {-0.25L, -0.2449186624037091292778011L},
  {1.0L, 0.7615941559557648881194583L},
  {-1.0L, -0.7615941559557648881194583L},
  {5.0L, 0.9999092042625951312109904L},
  {-5.0L, -0.9999092042625951312109904L},
  {20.0L, 0.9999999999999999915032915L},
  {-20.0L, -0.9999999999999999915032915L},
  {400.0L, 1.0L},
  {-400.0L, -1.0L},
  {7000.0L, 1.0L},
  {-7000.0L, -1.0L},
  {INFINITY, 1.0L},
  {-INFINITY, -1.0L},
  {NAN, NAN},
};

/**
 * Values of the derivative of tanh: the same on both sides of 0.
 */
static const struct known_value tanh_derivative_values[] = {
  {0.0L, 1.0L},
  {1.0L, 0.4199743416140260693944967L},
  {-1.0L, 0.4199743416140260693944967L},
  {2.0L, 0.07065082485316446568624766L},
  {-2.0L, 0.07065082485316446568624766L},
  {5.0L, 0.0001815832309438066841297682L},
  {-5.0L, 0.0001815832309438066841297682L},
  {8.0L, 4.501405975637291672681217e-07L},
  {16.0L, 5.065666219637541984377118e-14L},
  {-16.0L, 5.065666219637541984377118e-14L},
  {300.0L, 1.060158621201724326535472e-260L},
  {7000.0L, 0.0L},
  {INFINITY, 0.0L},
  {-INFINITY, 0.0L},
  {NAN, NAN},
};

/**
 * Values of ReLU.
 */
static const struct known_value relu_values[] = {
  {0.0L, 0.0L},
  {2.5L, 2.5L},
  {-2.5L, 0.0L},
  {1000.0L, 1000.0L},
  {-1000.0L, 0.0L},
  {0x1p-100L, 0x1p-100L},
  {-0x1p-100L, 0.0L},
  {INFINITY, INFINITY},
  {-INFINITY, 0.0L},
  {NAN, NAN},
};

/**
 * Values of the identity.
 */
static const struct known_value identity_values[] = {
  {0.0L, 0.0L},
  {2.5L, 2.5L},
  {-2.5L, -2.5L},
  {1000.0L, 1000.0L},
  {-1000.0L, -1000.0L},
  {0x1p-100L, 0x1p-100L},
  {-0x1p-100L, -0x1p-100L},
  {INFINITY, INFINITY},
  {-INFINITY, -INFINITY},
  {NAN, NAN},
};

/**
 * Values of GELU. At x = -10 it is so small that 1 + erf() would give 0.
 */
static const struct known_value gelu_values[] = {
  {0.0L, 0.0L},
  {1.0L, 0.8413447460685429485852325L},
  {-1.0L, -0.1586552539314570514147675L},
  {2.0L, 1.954499736103641585599435L},
  {-2.0L, -0.04550026389635841440056527L},
  {-5.0L, -1.433257859395969558368762e-06L},
  {-10.0L, -7.619853024160526065973343e-23L},
  {400.0L, 400.0L},
  {-400.0L, 0.0L},
  {INFINITY, INFINITY},
  {-INFINITY, 0.0L},
  {NAN, NAN},
};

/**
 * Values of the derivative of GELU.
 */
static const struct known_value gelu_derivative_values[] = {
  {0.0L, 0.5L},
  {1.0L, 1.083315470587686298383063L},
  {-1.0L, -0.08331547058768629838306274L},
  {2.0L, 1.085231801078196896700846L},
  {-2.0L, -0.08523180107819689670084576L},
  {-5.0L, -7.146946001792294627867446e-06L},
  {-10.0L, -7.6184000964648140856793e-22L},
  {400.0L, 1.0L},
  {-400.0L, 0.0L},
  {INFINITY, 1.0L},
  {-INFINITY, 0.0L},
  {NAN, NAN},
};

/**
 * Every function. GELU at x = -10 loses about two digits to the rounding of
 * x / sqrt(2), so more passes there.
 */
static const struct known_function known_functions[] = {
  {"isigmoid", isigmoid, isigmoidf, isigmoidl, sigmoid_values, sizeof(sigmoid_values) / sizeof(sigmoid_values[0]), 8},
  {"isigmoid_derivative", isigmoid_derivative, isigmoidf_derivative, isigmoidl_derivative, sigmoid_derivative_values, sizeof(sigmoid_derivative_values) / sizeof(sigmoid_derivative_values[0]), 8},
  {"itanh", itanh, itanhf, itanhl, tanh_values, sizeof(tanh_values) / sizeof(tanh_values[0]), 8},
  {"itanh_derivative", itanh_derivative, itanhf_derivative, itanhl_derivative, tanh_derivative_values, sizeof(tanh_derivative_values) / sizeof(tanh_derivative_values[0]), 8},
  {"irelu", irelu, ireluf, irelul, relu_values, sizeof(relu_values) / sizeof(relu_values[0]), 0},
  {"identity", identity, identityf, identityl, identity_values, sizeof(identity_values) / sizeof(identity_values[0]), 0},
  {"igelu", igelu, igeluf, igelul, gelu_values, sizeof(gelu_values) / sizeof(gelu_values[0]), 128},
  {"igelu_derivative", igelu_derivative, igeluf_derivative, igelul_derivative, gelu_derivative_values, sizeof(gelu_derivative_values) / sizeof(gelu_derivative_values[0]), 16},
};

/**
 * Give the largest difference that passes: a part of the expected value, however
 * small that is. An infinity and NaN have to be met exactly.
 *
 * @param long double expected
 *   The expected value.
 * @param double epsilon
 *   The epsilon of the precision.
 * @param int epsilon_count
 *   How many of them pass.
 *
 * @return long double
 *   The difference.
 */
static long double allowed_difference(long double expected, double epsilon, int epsilon_count) {
  if (!isfinite((double)expected)) {
    return 0.0L;
  }
  double part = epsilon * epsilon_count;
  return fabsl(expected) * (long double)part;
}

/**
 * Compare a function with one known value, in the three precisions.
 *
 * @param const struct known_function *function
 *   The function.
 * @param const struct known_value *known
 *   The input and the result.
 *
 * @return int
 *   The number of failures.
 */
static int check_known_value(const struct known_function *function, const struct known_value *known) {
  double double_result = function->for_double((double)known->x);
  float float_result = function->for_float((float)known->x);
  long double long_double_result = function->for_long_double(known->x);
  long double double_difference = allowed_difference(known->expected, DBL_EPSILON, function->epsilon_count);
  long double float_difference = allowed_difference(known->expected, (double)FLT_EPSILON, function->epsilon_count);
  double long_epsilon = long_double_epsilon();
  long double long_double_difference = allowed_difference(known->expected, long_epsilon, function->epsilon_count);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg) for a double", function->name, known->x);  // The room is enough for each name.
  int failure_count = unit_test_value(name, double_result, (double)known->expected, (double)double_difference);
  (void)snprintf(name, sizeof(name), "%s(%Lg) for a float", function->name, known->x);  // The same.
  failure_count += unit_test_valuef(name, float_result, (float)known->expected, (float)float_difference);
  (void)snprintf(name, sizeof(name), "%s(%Lg) for a long double", function->name, known->x);  // The same.
  failure_count += unit_test_valuel(name, long_double_result, known->expected, long_double_difference);
  return failure_count;
}

/** {@inheritdoc} */
int run_known_value_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(known_functions) / sizeof(known_functions[0]); i++) {
    for (size_t j = 0; j < known_functions[i].value_count; j++) {
      failure_count += check_known_value(&known_functions[i], &known_functions[i].values[j]);
    }
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
