/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file derivative_unit_tests.c
 * @brief The tests that compare each derivative with the slope of its function.
 *
 * The known values are right at a few inputs. This says that there is no mistake between them:
 * the slope is measured at many inputs, most of which aren't whole numbers.
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/activation.h"
#include "../include/activation_float.h"
#include "../include/activation_long_double.h"
#include "derivative_unit_tests.h"
#include "function_types.h"

/**
 * The inputs go from -INPUT_LIMIT / INPUTS_PER_UNIT to the same number above 0, here from -6
 * to 6. A tenth isn't exact in any precision.
 */
#define INPUT_LIMIT 60
#define INPUTS_PER_UNIT 10.0

/**
 * How many inputs that are.
 */
#define INPUT_COUNT (2 * INPUT_LIMIT + 1)

/**
 * The room for a check's name.
 */
#define NAME_SIZE 64

/**
 * A function and its derivative, in the three precisions.
 */
struct derived_function {

  /**
   * The name of the function for double.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The function for double.
   *
   * @var double_function value.
   */
  double_function value;

  /**
   * Its derivative.
   *
   * @var double_function derivative.
   */
  double_function derivative;

  /**
   * The function for float.
   *
   * @var float_function valuef.
   */
  float_function valuef;

  /**
   * Its derivative.
   *
   * @var float_function derivativef.
   */
  float_function derivativef;

  /**
   * The function for long double.
   *
   * @var long_double_function valuel.
   */
  long_double_function valuel;

  /**
   * Its derivative.
   *
   * @var long_double_function derivativel.
   */
  long_double_function derivativel;
};

/**
 * A function at one input.
 */
struct function_input {

  /**
   * The function.
   *
   * @var const struct derived_function *function.
   */
  const struct derived_function *function;

  /**
   * The input, which unit_test_measure_slopes() moves.
   *
   * @var double x.
   */
  double x;
};

/**
 * A precision, and how a slope is measured in it.
 */
struct slope_precision {

  /**
   * What stands behind the name of each function.
   *
   * @var const char *suffix.
   */
  const char *suffix;

  /**
   * Gives the value of a struct function_input.
   *
   * @var unit_test_loss_function value.
   */
  unit_test_loss_function value;

  /**
   * Gives its derivative.
   *
   * @var unit_test_loss_function derivative.
   */
  unit_test_loss_function derivative;

  /**
   * How far the input is moved.
   *
   * @var double step.
   */
  double step;

  /**
   * The largest difference between a derivative and a slope that passes.
   *
   * @var double tolerance.
   */
  double tolerance;
};

/**
 * Give the value of a function for double.
 *
 * @param void *context
 *   The struct function_input.
 *
 * @return double
 *   The value.
 */
static double give_value(void *context) {
  const struct function_input *input = context;
  return input->function->value(input->x);
}

/**
 * Give the derivative of a function for double.
 *
 * @param void *context
 *   The struct function_input.
 *
 * @return double
 *   The derivative.
 */
static double give_derivative(void *context) {
  const struct function_input *input = context;
  return input->function->derivative(input->x);
}

/**
 * Give the value of a function for float.
 *
 * @param void *context
 *   The struct function_input.
 *
 * @return double
 *   The value.
 */
static double give_valuef(void *context) {
  const struct function_input *input = context;
  float value = input->function->valuef((float)input->x);
  return (double)value;
}

/**
 * Give the derivative of a function for float.
 *
 * @param void *context
 *   The struct function_input.
 *
 * @return double
 *   The derivative.
 */
static double give_derivativef(void *context) {
  const struct function_input *input = context;
  float derivative = input->function->derivativef((float)input->x);
  return (double)derivative;
}

/**
 * Give the value of a function for long double.
 *
 * @param void *context
 *   The struct function_input.
 *
 * @return double
 *   The value.
 */
static double give_valuel(void *context) {
  const struct function_input *input = context;
  long double value = input->function->valuel((long double)input->x);
  return (double)value;
}

/**
 * Give the derivative of a function for long double.
 *
 * @param void *context
 *   The struct function_input.
 *
 * @return double
 *   The derivative.
 */
static double give_derivativel(void *context) {
  const struct function_input *input = context;
  long double derivative = input->function->derivativel((long double)input->x);
  return (double)derivative;
}

/**
 * The functions that have a derivative.
 */
static const struct derived_function derived_functions[] = {
  {"activation_sigmoid_derivative", activation_sigmoid, activation_sigmoid_derivative, activation_sigmoidf, activation_sigmoid_derivativef, activation_sigmoidl, activation_sigmoid_derivativel},
  {"activation_tanh_derivative", activation_tanh, activation_tanh_derivative, activation_tanhf, activation_tanh_derivativef, activation_tanhl, activation_tanh_derivativel},
  {"activation_gelu_derivative", activation_gelu, activation_gelu_derivative, activation_geluf, activation_gelu_derivativef, activation_gelul, activation_gelu_derivativel},
};

/**
 * The precisions. The values of a float have few digits, so their slope needs a larger step.
 */
static const struct slope_precision slope_precisions[] = {
  {"", give_value, give_derivative, 1e-3, 1e-11},
  {"f", give_valuef, give_derivativef, 0.05, 1e-4},
  {"l", give_valuel, give_derivativel, 1e-3, 1e-11},
};

/**
 * Compare a derivative with the slope of its function at every input, in one precision.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param const struct slope_precision *precision
 *   The precision.
 *
 * @return int
 *   The number of failures.
 */
static int check_slopes(const struct derived_function *function, const struct slope_precision *precision) {
  double derivatives[INPUT_COUNT];
  double slopes[INPUT_COUNT];
  int failed_count = 0;
  for (int i = 0; i < INPUT_COUNT; i++) {
    struct function_input input = {.function = function, .x = (i - INPUT_LIMIT) / INPUTS_PER_UNIT};
    derivatives[i] = precision->derivative(&input);
    slopes[i] = NAN;
    failed_count += unit_test_measure_slopes(&input.x, 1, precision->step, precision->value, &input, &slopes[i]);
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s%s()", function->name, precision->suffix); // The room is enough for each name.
  int failure_count = unit_test_report(name, failed_count == 0, "belongs to a function whose slope can be measured");
  return failure_count + unit_test_array(name, derivatives, slopes, INPUT_COUNT, precision->tolerance);
}

/** {@inheritdoc} */
int run_derivative_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(derived_functions) / sizeof(derived_functions[0]); i++) {
    for (size_t j = 0; j < sizeof(slope_precisions) / sizeof(slope_precisions[0]); j++) {
      failure_count += check_slopes(&derived_functions[i], &slope_precisions[j]);
    }
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
